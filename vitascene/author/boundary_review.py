"""Short model feedback backed by the complete, local, read-only boundary report."""

from copy import copy

import numpy as np

from ..floorplan import _levels
from .boundary_floor import floor_points
from .boundary_frontier import frontier
from .boundary_trial import suggest
from .observation_boundary import detached, review
from .wall_guard import shell


def _nearest(points, plane):
    u = int(plane["axis"] == "y")
    a, b = plane["start"], plane["end"]
    if not len(points):
        return None
    d = np.maximum(a[u] - points[:, u], points[:, u] - b[u]).clip(0)
    return round(float(np.hypot(d, points[:, 1 - u] - a[1 - u]).min()), 2)


class BoundaryReview:
    """Compute horizontal support once without changing the scan used by acceptance."""

    def __init__(self, scan):
        self.scan = copy(scan)
        path = scan.photos.parent / "dynamic.npy"
        if path.is_file():
            mask = np.load(path, mmap_mode="r")
            if mask.dtype != bool or mask.shape != scan.valid.shape:
                raise ValueError("Expected a boolean dynamic mask aligned with the scan")
            self.scan.valid = scan.valid & ~mask
        self.ground = floor_points(self.scan)
        self.frontier = frontier(self.scan, self.ground, 0)

    def opening(self, planes):
        xy, _ = self.ground
        ranges = []
        for p in planes.values():
            distance = _nearest(xy, p)
            if distance is None or distance <= 0.50:
                continue
            ranges.append(
                [p["id"], distance, _nearest(self.scan.eyes, p), p.get("reference_frames", [])[:2]]
            )
        cells, counts = np.unique(np.floor(xy / 0.45).astype(int), axis=0, return_counts=True)
        # Include only positive observations. Never propose the hull as a floor.
        bands = []
        for x, y in sorted(cells[counts >= 5].tolist(), key=lambda p: (p[1], p[0])):
            if bands and bands[-1][0] == y and bands[-1][2] == x:
                bands[-1][2] = x + 1
            else:
                bands.append([y, x, x + 1])
        return dict(
            floor_cells=len(xy),
            pitch_m=0.09,
            isolated_faces=sorted(ranges, key=lambda q: -q[1])[:8],
            observed_runs=sorted(bands, key=lambda r: r[1] - r[2])[:32],
            foreground_spans=sum(e["kind"] == "occluded" for e in self.frontier),
            guide="Observed runs [y,x0,x1] use 0.45 m bins from world zero, upper x1 excluded. Only the 32 longest "
            "runs of observed floor patches are shown. Missing bins mean unknown. "
            "Isolated faces give plane, nearest observed horizontal support and nearest camera in XY metres, RGB IDs. "
            "Sparse support may reflect occlusion. Verify the floor and wall foot before treating a distant face "
            "as a room wall. Never extend the house merely to reach a remote patch. Keep uncertainty explicit.",
        )

    def measure(self, scene, planes, labels):
        groups = _levels(scene)
        if len(groups) != 1 or any(abs(f[5]) > 1e-6 for f in groups[0]):
            return dict(edges=[], detached=[], skipped="single_ground_level_required")
        floors = groups[0]
        walls = shell(scene)
        edges = review(scene, self.scan, floors, self.ground)
        for e in edges:
            e.update(suggest(e, walls, planes.values(), labels))
        return dict(edges=edges, detached=detached(scene, self.scan, floors, self.ground[0]))


def brief(data):
    """Small priority list, never a requirement to change uncertain geometry."""
    if "skipped" in data:
        return dict(skipped=data["skipped"])
    notes = []
    for kind, limit in [
        ("candidate", 2),
        ("crossing", 1),
        ("floor_beyond", 2),
        ("through", 1),
        ("limit", 1),
    ]:
        matches = [e for e in data["edges"] if e["kind"] == kind]
        for e in sorted(matches, key=lambda r: -r["length_m"])[:limit]:
            if kind not in ("crossing", "candidate") and e["length_m"] < 0.36:
                continue
            q = dict(
                kind=kind,
                axis=e["axis"],
                at_m=round(e["at_m"], 4),
                span_m=[round(v, 4) for v in e["span_m"]],
                outward=e["outward"],
                frames=e["frames"],
            )
            if kind == "candidate":
                q.update(
                    {
                        k: e[k]
                        for k in ("plane", "plane_kind", "trial", "reason", "cited", "box")
                        if k in e
                    }
                )
            if kind == "floor_beyond":
                q["outside_cells"] = e["outside"]
            notes.append(q)
    detached_walls = [
        dict(
            key=r["key"],
            gap_m=round(r["floor_gap_m"], 2),
            check="floor_extent" if r["action"] == "review_floor" else "distant_support",
        )
        for r in data["detached"][:6]
    ]
    return dict(check=notes, detached=detached_walls)
