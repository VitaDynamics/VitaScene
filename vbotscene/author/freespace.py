"""Test a proposal against calibrated cameras and measured first-hit depths.

A sampled camera is direct evidence of empty space. A chord between cameras is
an approximation, and depth from a model can be wrong. Keep the latter two
diagnostics separate from the hard test, especially near glass and occlusions.
"""

from collections import defaultdict

import numpy as np

from .contacts import TOL, _bodies, _inside


def _solid(body, point):
    if body.triangles is None:
        return True
    # Require clearance in each axial direction, not just inclusion in an AABB.
    grid = _inside(body.triangles, [x + np.array([-TOL, 0, TOL]) for x in point])
    return bool(grid[:, 1, 1].all() and grid[1, :, 1].all() and grid[1, 1, :].all())


def camera_path(mesh, eyes, wall_sources=None):
    """Inspect cut walls and actual component volumes, never virtual door clearances."""
    eyes = np.asarray(eyes, float).reshape(-1, 3)
    steps = np.diff(eyes, axis=0)
    short = np.linalg.norm(steps, axis=1) <= 0.4
    hits, chords = [], []
    frames = set()
    for body in _bodies(mesh, ()):
        if body.role in ("glass", "curtain"):
            continue
        lo, hi = body.bounds[0] + TOL, body.bounds[1] - TOL
        if np.any(hi <= lo):
            continue
        key = (wall_sources or {}).get(body.key, body.key)
        candidates = ((eyes > lo) & (eyes < hi)).all(1)
        inside = [int(i) for i in np.flatnonzero(candidates) if _solid(body, eyes[i])]
        if inside:
            frames.update(inside)
            hits.append(
                dict(
                    key=key,
                    count=len(inside),
                    frames=inside[:8],
                    xyz=eyes[inside[0]].round(3).tolist(),
                    piece_bounds=body.bounds.ravel().round(3).tolist(),
                )
            )
        # Clip the segment to the eroded solid. Never interpolate across a jump.
        a, b = eyes[:-1], eyes[1:]
        possible = short & (np.maximum(a, b) > lo).all(1) & (np.minimum(a, b) < hi).all(1)
        for i in np.flatnonzero(possible):
            if i in inside or i + 1 in inside:
                continue
            moving = np.abs(steps[i]) > 1e-10
            if not moving.any():
                continue
            ts = (np.array([lo, hi]) - a[i])[:, moving] / steps[i, moving]
            enter = max(0, ts.min(0).max())
            leave = min(1, ts.max(0).min())
            if enter >= leave:
                continue
            point = a[i] + steps[i] * (enter + leave) * 0.5
            if _solid(body, point):
                chords.append(dict(key=key, frames=[int(i), int(i + 1)], xyz=point.round(3).tolist()))
    return dict(
        blockers=len(hits),
        inside_frames=len(frames),
        inside=hits,
        short_crossings=len(chords),
        crossings=chords[:8],
    )


class Sightlines:
    """Rank repeated early opaque hits on a single authored component across views."""

    def __init__(self, mesh, sources):
        index = {}
        lookup = []
        self.rows = defaultdict(list)
        self.assets = {}
        for part in mesh.parts:
            key = sources.get(part["component"], part["component"])
            lookup.append(index.setdefault(key, len(index)))
            self.assets[key] = part["asset"]
        self.keys = list(index)
        self.ids = np.asarray(lookup, dtype="i4")[mesh.ids]
        self.n = len(index)

    def observe(self, scan, i, owner, depth, hit, near):
        if not near.any():
            return None
        early = np.bincount(owner[near], minlength=self.n)
        # Aggregate material slots and wall pieces before comparing evidence.
        visible = np.bincount(owner[hit], minlength=self.n)
        min_pixels = max(32, int(scan.valid[i].sum() * 0.005))
        strong = near & (depth + np.maximum(0.22, scan.z[i] * 0.075) < scan.z[i])
        count = np.bincount(owner[strong], minlength=self.n)
        for j in np.flatnonzero((count >= min_pixels) & (count >= 0.60 * visible)):
            mask = (owner == j) & strong
            y, x = np.nonzero(mask)
            sample = np.argmin((x - np.median(x)) ** 2 + (y - np.median(y)) ** 2)
            self.rows[j].append(
                dict(
                    frame=int(i),
                    uv=[int(x[sample]), int(y[sample])],
                    pixels=int(count[j]),
                    fraction=round(float(count[j] / visible[j]), 3),
                    model_z=round(float(np.median(depth[mask])), 3),
                    measured_z=round(float(np.median(scan.z[i][mask])), 3),
                )
            )
        return self.keys[int(early.argmax())].split("/")[0]

    def report(self, eyes):
        results = []
        for j, rows in self.rows.items():
            order = sorted(rows, key=lambda r: -r["pixels"])
            best = order[0]
            others = [
                r for r in order[1:] if np.linalg.norm(eyes[r["frame"]] - eyes[best["frame"]]) >= 0.20
            ]
            if not others:
                continue
            results.append(
                dict(
                    key=self.keys[j],
                    asset=self.assets[self.keys[j]],
                    frames=len(rows),
                    pixels=sum(r["pixels"] for r in rows),
                    examples=[best, others[0]],
                )
            )
        return sorted(results, key=lambda r: -r["pixels"])[:6]
