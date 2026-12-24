"""Metric surface anchors from multiple camera views, independent of an asset mesh."""

import re

import numpy as np

from ..raster import render
from .object_review import TOL, _span
from .protocol import array, tool, validate
from .scan import _codes
from .view_planning import _supported

GUIDE = """
Fixed-asset workflow. Follow this order for every room.
1. Open complementary RGBs and inspect vertical planes. Distinguish a wall from a
   cabinet face, a closed leaf and a through passage. Check the sides and doorway.
2. Identify physical instances BEFORE choosing templates. In a later turn call
   locate_asset per TV, console, bed, storage unit, fridge, washer, desk/table or
   sofa. Batch independent calls. Give tight visible rectangles from 2-6 distinct
   opened frames. Reserve group/items/index or group/boxes/index starting at zero.
   Example: tv_unit/items/0 (tv) and tv_unit/items/1 (console) share assembly tv_unit.
   Keep indices stable. For a single available view cite just that one and expect
   an unresolved flag. Never invent a second observation. For stairs, first use
   stair_profile on each flight. For wardrobes and closets use storage, tables use desk.
   Recheck bedrooms for built-in cabinets even when the face looks like a plain wall.
3. Read the world-space surface and its extent. Check support and the unobserved
   back, then search_assets, check asset_axes and submit the measured arrangement.
   A surface gives a lower bound on dimensions. Compare both sofa returns.
   Link cabinet plane labels to their actual furniture group. Preserve doors.
4. Follow the required checks in each audit. If a component disappears behind a wall,
   inspect the named first hit. Revisit both the wall and the asset. Re-measure
   changed identities. New measurements bind on the next submit from your chosen base.
5. Reserve one revision for corrections after a preview when possible.
   Set scene_palette. Call review_layout alone for a clear version. If floor_finish
   is auto, use floors to assign oak, tile, stone, concrete or carpet by floor group.
   If a finish is fixed, omit floors. Inspect RGB,
   submitted and fitted views. Review the proposed wall merges, trimming, positions
   and all remaining issues. Check the inventory against the photos for omissions.
   An empty category may be genuinely absent. Revise if needed. Finally call select alone with that
   version, layout (authored or fitted) and its exact unresolved list. The export
   uses the chosen geometry. Material maps and node interactions are applied at export.
"""


def anchor_tool():
    text = dict(type="string")
    return tool(
        "locate_asset",
        "Locate a fixed object before choosing its template. Give tight visible rectangles "
        "[frame, left, top, right, bottom] in 2-6 opened RGBs (right/bottom exclusive). "
        "One view records an unresolved instance. "
        "Use a proposed group/items/index or group/boxes/index key. Related objects share assembly.",
        dict(
            key=text,
            assembly=text,
            category=dict(
                type="string",
                enum=[
                    "tv",
                    "console",
                    "bed",
                    "storage",
                    "fridge",
                    "washer",
                    "stairs",
                    "desk",
                    "sofa",
                    "shelf",
                    "appliance",
                ],
            ),
            rectangles=array(array(dict(type="integer", minimum=0), 5, 5), 1, 6),
        ),
        ["key", "assembly", "category", "rectangles"],
    )


def _points(scan, frame, rect, step):
    x0, y0, x1, y1 = rect
    v, u = np.nonzero(scan.valid[frame, y0:y1:step, x0:x1:step])
    x, y = x0 + step * u, y0 + step * v
    z = scan.z[frame, y, x]
    valid = (z > 0.15) & (z <= 7.0)
    rays = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(scan.K[frame]).T
    return scan.eyes[frame] + (rays[valid] * z[valid, None]) @ scan.poses[frame, :3, :3].T


def _voxels(points, eyes, pitch):
    cells = [np.unique(_codes(np.floor(p / pitch))) for p in points]
    ids, inverse = np.unique(np.concatenate(cells), return_inverse=True)
    sets = np.split(inverse.ravel(), np.cumsum(list(map(len, cells)))[:-1])
    stable = _supported(sets, eyes, len(ids))
    xyz = (ids.view("<i4").reshape(-1, 3) + 0.5) * pitch
    return xyz, sets, stable


def locate_asset(scan, seen, *, key, assembly, category, rectangles):
    row = dict(key=key, category=category, assembly=assembly, rectangles=rectangles)
    validate(row, anchor_tool()["function"]["parameters"])
    if not re.fullmatch(r"[A-Za-z0-9_-]+/(items|boxes)/(0|[1-9][0-9]*)", key):
        raise ValueError("Use a stable group/items/index or group/boxes/index key starting at zero")
    frames = [r[0] for r in rectangles]
    if len(set(frames)) != len(frames) or not set(frames) <= seen:
        raise ValueError("Use distinct previously observed RGB frames")
    points = []
    for i, x0, y0, x1, y1 in rectangles:
        if not (0 <= x0 < x1 <= scan.width and 0 <= y0 < y1 <= scan.height):
            raise ValueError("Use a positive rectangle inside each original frame")
        points.append(_points(scan, i, (x0, y0, x1, y1), max(1, scan.width // 240)))
    if len(frames) == 1:
        return dict(row, status="single_view", cells=0)
    pitch = 0.06
    xyz, _, supported = _voxels(points, scan.eyes[frames], pitch)
    cells = xyz[supported]
    if len(cells) < 6:
        return dict(row, status="insufficient_shared_surface", cells=len(cells))
    # Remove isolated depth returns and disconnected background through open furniture.
    grid = np.floor(cells / pitch).astype(int)
    lookup = {tuple(p): j for j, p in enumerate(grid)}
    clusters = []
    while lookup:
        start, idx = lookup.popitem()
        pending, group = [start], [idx]
        while pending:
            p = pending.pop()
            for dim in range(3):
                for direction in (-1, 1):
                    q = list(p)
                    q[dim] += direction
                    other = lookup.pop(tuple(q), None)
                    if other is not None:
                        group.append(other)
                        pending.append(q)
        clusters.append(group)
    clusters.sort(key=len, reverse=True)
    best = cells[clusters[0]]
    if len(best) < 6 or (len(clusters) > 1 and len(clusters[1]) > 0.7 * len(best)):
        return dict(row, status="ambiguous_surface", cells=len(best))
    lo, hi = np.quantile(best, [0.025, 0.975], axis=0)
    return dict(
        row,
        status="measured_surface",
        cells=len(best),
        visible_bounds_m=np.r_[lo - pitch / 2, hi + pitch / 2].round(4).tolist(),
        center_m=np.median(best, axis=0).round(4).tolist(),
    )


def check_observations(view, anchors):
    """Reproject every referenced instance after compiling the current wall cuts."""
    mesh, scan = view.full, view.scan
    parts = [p["component"] for p in mesh.parts]
    by_frame = {}
    results = {}
    for key, evidence in anchors.items():
        results[key] = dict(category=evidence["category"], assembly=evidence["assembly"], views=[])
        for i, *bounds in evidence["rectangles"]:
            by_frame.setdefault(i, []).append((key, bounds))
    for i, requests in by_frame.items():
        camera = scan.poses[i], scan.K[i], scan.width, scan.height
        _, depth, owners = render(mesh.xyz, mesh.rgba, mesh.ids, *camera)
        for key, (x0, y0, x1, y1) in requests:
            region = np.s_[y0:y1, x0:x1]
            valid = scan.valid[i][region]
            labels = owners[region]
            keep = np.array([part == key for part in parts] + [False])[labels] & valid
            hit = keep & (abs(depth[region] - scan.z[i][region]) <= TOL)
            # A broad rectangle can enclose a neighbouring surface. Restrict
            # spatial receipts to their actual near, visible, calibrated rays.
            if "sample_pixels" in anchors[key]:
                y, x = np.divmod(anchors[key]["sample_pixels"].get(str(i), []), scan.width)
                focus = np.zeros_like(valid)
                if len(x):
                    focus[y - y0, x - x0] = True
                valid = valid & focus
                keep &= focus
                hit &= focus
            covered = labels[valid & ~keep & (labels >= 0)]
            other = parts[np.bincount(covered).argmax()] if len(covered) else None
            results[key]["views"].append(
                dict(
                    frame=i,
                    target_pixels=int(keep.sum()),
                    aligned_pixels=int(hit.sum()),
                    valid_pixels=int(valid.sum()),
                    other_first_hit=view.wall_sources.get(other, other),
                )
            )
    for key, result in results.items():
        witnesses = [
            v["frame"] for v in result["views"] if v["aligned_pixels"] >= max(6, v["valid_pixels"] * 0.1)
        ]
        if key not in parts:
            result["status"] = "missing_component"
        elif _span(scan.eyes[witnesses]) >= 0.20:
            result["status"] = "supported"
        else:
            result["status"] = "review_visibility"
    return results


class SurfaceIndex:
    """One sparse, multi-baseline map per house. Keep validation cameras out of the index."""

    def __init__(self, scan):
        self.fit = np.arange(scan.n) % 3 != 1
        self.pitch = 0.09
        bounds = (0, 0, scan.width, scan.height)
        step = max(1, scan.width // 96)
        samples = [_points(scan, int(i), bounds, step) for i in np.flatnonzero(self.fit)]
        xyz, sets, supported = _voxels(samples, scan.eyes[self.fit], self.pitch)
        self.centers = xyz[supported]
        lookup = np.cumsum(supported) - 1
        self.views = [lookup[ids[supported[ids]]] for ids in sets]

    def near(self, bounds, pad):
        lo, hi = bounds
        region = ((self.centers >= lo - pad) & (self.centers <= hi + pad)).all(1)
        counts = np.zeros(len(self.fit), int)
        counts[self.fit] = [int(region[v].sum()) for v in self.views]
        return self.centers[region], counts
