"""Floor recovery on a metric, Manhattan-aligned building footprint.

Height estimates use one lower-envelope sample per observed XY cell. A second
optional pass can infer a slab behind occluders from an overhead panel, opposing
wall runs and an adjoining floor. It never treats a point cloud hull as a floor.
"""

from collections import deque
from copy import deepcopy

import numpy as np

from .casework import mount_warnings

_SOURCE = "vbotscene.floor_recovery"
PITCH = 0.09
Z_TOL = 0.12  # Maximum departure from an authored reference plane, in metres.


def _xyz(values):
    points = np.asarray(values, dtype=float).reshape(-1, 3)
    return points[np.isfinite(points).all(1)]


def _surface(points):
    """Reject wall traces by testing local flatness in two horizontal directions."""
    if not len(points):
        return points
    cells = np.floor(points[:, :2] / PITCH).astype(np.int64)
    origin = cells.min(0)
    cells -= origin
    width = int(cells[:, 1].max()) + 3
    index = cells[:, 0] * width + cells[:, 1]
    order = np.lexsort((points[:, 2], index))
    ids, starts, counts = np.unique(index[order], return_index=True, return_counts=True)
    low = points[order[starts + (counts - 1) // 5]]
    z = low[:, 2]
    flat = np.ones(len(ids), dtype=bool)
    for step in (1, width):
        supported = np.zeros_like(flat)
        for direction in (-step, step):
            j = np.minimum(np.searchsorted(ids, ids + direction), len(ids) - 1)
            supported |= (ids[j] == ids + direction) & (np.abs(z - z[j]) < 0.075)
        flat &= supported
    return low[flat]


def _contains(points, rect):
    x, y = points[:, :2].T
    return (x >= rect[0]) & (x <= rect[3]) & (y >= rect[1]) & (y <= rect[4])


def _coverage(points, floors, check_z=True):
    covered = np.zeros(len(points), dtype=bool)
    for floor in floors:
        mask = _contains(points, floor)
        if check_z:
            mask &= np.abs(points[:, 2] - floor[5]) <= Z_TOL
        else:
            mask &= points[:, 2] >= floor[5]
        covered |= mask
    return covered


def _planes(samples, eyes, floors):
    """Use authored elevations, or a supported mode below the trajectory."""
    if floors:
        return np.unique([b[5] for b in floors]).astype(float)
    if not len(eyes):
        return np.empty(0)
    low = samples[samples[:, 2] < np.median(eyes[:, 2]) - 0.15, 2]
    if len(low) < 12:
        return np.empty(0)
    modes, counts = np.unique(np.round(low / PITCH), return_counts=True)
    z = modes[counts.argmax()] * PITCH
    cluster = low[abs(low - z) <= PITCH]
    if len(cluster) < 12:
        return np.empty(0)
    return np.array([np.median(cluster)])


def _wall_span(panel, walls, axis, side):
    """Union length of wall runs near one edge. Overlapping runs count once."""
    other = 1 - axis
    edge = panel[axis + 3 * side]
    intervals = []
    for w in walls:
        if w[axis] - Z_TOL <= edge <= w[axis + 3] + Z_TOL:
            if w[axis + 3] - w[axis] < w[other + 3] - w[other]:
                intervals.append((max(w[other], panel[other]), min(w[other + 3], panel[other + 3])))
    length, end = 0.0, panel[other]
    for a, b in sorted(intervals):
        length += max(0.0, b - max(a, end))
        end = max(end, b)
    return length / (panel[other + 3] - panel[other])


def _overlap(a, b):
    return np.minimum(a[3:5], b[3:5]) - np.maximum(a[:2], b[:2])


def _structural(panel, floors, walls, obstructions, surface):
    # Require a shared seam or area, not just a nearby corner.
    adjacent = [
        b
        for b in floors
        if _overlap(b, panel).min() >= -0.20
        and _overlap(b, panel).max() >= 0.45
        and 1.8 <= panel[2] - b[5] <= 4.5
    ]
    if not adjacent:
        return None
    supported = [
        w for w in walls if w[5] - w[2] >= 0.5 and any(abs(b[5] - w[2]) <= Z_TOL for b in adjacent)
    ]
    pairs = [[_wall_span(panel, supported, axis, s) for s in (0, 1)] for axis in (0, 1)]
    span = max(pairs, key=min)
    if min(span) < 0.55:
        return None
    target = np.median([w[2] for w in supported if _overlap(w, panel).min() >= -Z_TOL])
    z = min((b[5] for b in adjacent), key=lambda v: abs(v - target))
    if any(_overlap(panel, b).min() > 0 for b in obstructions):
        return None
    # A distinct lower surface inside the room can be a landing, pit or stairwell.
    below = (surface[:, 2] < z - Z_TOL) & _contains(surface, panel)
    if below.sum() >= 4:
        return None
    return dict(
        bounds_xy=[*panel[:2], *panel[3:5]],
        height_m=float(z),
        opposite_wall_fractions=[round(t, 3) for t in span],
        ceiling_m=panel[2],
        adjoining_floor_m=float(z),
    )


def _groups(mask):
    """Four-connected regions. A corner is not a passage through a wall."""
    live = mask.copy()
    for i, j in np.argwhere(mask):
        if not live[i, j]:
            continue
        q = deque([(i, j)])
        live[i, j] = False
        region = []
        while q:
            x, y = q.popleft()
            region.append((x, y))
            for u, v in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= u < live.shape[0] and 0 <= v < live.shape[1] and live[u, v]:
                    live[u, v] = False
                    q.append((u, v))
        yield tuple(np.asarray(region).T)


def _rectangles(mask, x, y):
    """Tile a footprint without changing its boundary, preferring wide strips."""
    live = mask.copy()
    for i, j in np.argwhere(mask):
        if not live[i, j]:
            continue
        u = i + 1
        while u < len(x) - 1 and live[u, j]:
            u += 1
        v = j + 1
        while v < len(y) - 1 and live[i:u, v].all():
            v += 1
        live[i:u, j:v] = False
        yield float(x[i]), float(y[j]), float(x[u]), float(y[v])


def _extensions(surface, levels, eyes, floors, prior, walls, barriers, panels, infer):
    # Preserve exact architectural edges even when a doorway is narrower than a tile.
    edges = floors + prior + walls + barriers + panels
    axes = []
    for a in range(2):
        coords = [b[d] for b in edges for d in (a, a + 3)]
        if len(surface):
            coords += [surface[:, a].min() - PITCH / 2, surface[:, a].max() + PITCH / 2]
        lo, hi = min(coords), max(coords)
        if hi - lo > 250:
            raise ValueError("Expected one indoor footprint under 250 m per side")
        steps = np.arange(lo, hi, 3 * PITCH)
        # Snap coarse cuts to nearby architectural boundaries, avoiding thin ledges.
        keep = np.min(abs(steps[:, None] - np.asarray(coords)), axis=1) > PITCH / 2
        axes.append(np.unique(np.r_[coords, steps[keep]]))
    x, y = axes
    area = np.diff(x)[:, None] * np.diff(y)[None, :]
    shape = area.shape
    xx, yy = ((v[1:] + v[:-1]) / 2 for v in axes)

    def footprint(b):
        return ((xx >= b[0]) & (xx < b[3]))[:, None] & ((yy >= b[1]) & (yy < b[4]))[None, :]

    def scatter(points, grid):
        a, b = [np.searchsorted(v, points[:, d], side="right") - 1 for d, v in enumerate(grid)]
        sizes = tuple(len(v) - 1 for v in grid)
        good = (a >= 0) & (b >= 0) & (a < sizes[0]) & (b < sizes[1])
        counts = np.zeros(sizes, dtype=int)
        np.add.at(counts, (a[good], b[good]), 1)
        return counts

    inside, blocked = np.zeros(shape, bool), np.zeros(shape, bool)
    for f in floors:
        inside |= footprint(f)
    for w in walls + barriers:
        blocked |= footprint(w)
    available = ~inside & ~blocked
    for b in prior:
        available &= ~footprint(b)
    ground = surface[np.min(abs(surface[:, 2, None] - levels), axis=1) <= Z_TOL]
    # Estimate support on a regular grid before clipping to the architectural
    # edges. This keeps a thin tile at a door from needing >1 sample per column.
    coarse = [np.arange(v[0], v[-1] + 3 * PITCH, 3 * PITCH) for v in axes]
    bins = [np.searchsorted(v, c) - 1 for v, c in zip(coarse, (xx, yy), strict=False)]
    observations = scatter(ground, coarse)
    measured = (observations >= 3)[np.ix_(*bins)]
    camera = scatter(eyes, axes) > 0
    samples = scatter(ground, axes)
    anchored = camera | (inside & (samples > 0))
    proposed = np.full(shape, np.nan)
    reasons = []
    for panel in panels if infer else ():
        envelope = footprint(panel)
        mask = available & envelope & np.isnan(proposed)
        if not mask.any():
            continue
        record = _structural(panel, floors, walls, barriers, surface)
        if not record:
            continue
        ix, iy = np.where(envelope)
        for region in _groups(mask):
            # A bounded internal cutout could be a shaft. Only cover its
            # directly measured portions, regardless of the overhead slab.
            a, b = region
            enclosed = (
                a.min() > ix.min() and a.max() < ix.max() and b.min() > iy.min() and b.max() < iy.max()
            )
            if enclosed:
                continue
            if area[region].sum() < 0.05 and not camera[region].any():
                continue
            proposed[region] = record["height_m"]
            unknown = area[region][~measured[region]].sum()
            reasons.append(
                dict(
                    record,
                    area_m2=round(float(area[region].sum()), 4),
                    inferred_area_m2=round(float(unknown), 4),
                )
            )

    # Direct observations must connect to an authored plane or a camera.
    supported = measured & ~blocked
    for region in _groups(supported):
        if not anchored[region].any():
            supported[region] = False
    direct = supported & available & np.isnan(proposed)
    # When the room extents are known, avoid growing an overhang beyond a
    # wall from stray points at its foot. Narrow seams may lie between panels.
    if panels:
        shell = np.zeros(shape, bool)
        for panel in panels:
            shell |= footprint(panel)
        for axis in (0, 1):
            for delta in (-0.20, 0.20):
                for f in floors:
                    shifted = list(f)
                    shifted[axis] += delta
                    shifted[axis + 3] += delta
                    shell |= footprint(shifted)
        direct &= shell | camera

    # Do not average a level change across a connected region. Cluster nearby
    # authored heights (which can differ slightly due to camera drift).
    if direct.any():
        bands = np.split(levels, np.flatnonzero(np.diff(levels) >= Z_TOL) + 1)
        distance = abs(ground[:, 2, None] - levels)
        nearest = levels[np.argmin(distance, axis=1)]
        votes = [scatter(ground[np.isin(nearest, band)], coarse) for band in bands]
        winner = np.argmax(votes, axis=0)[np.ix_(*bins)]
        u, v = [np.searchsorted(edges, ground[:, k], side="right") - 1 for k, edges in enumerate(axes)]
        for j, band in enumerate(bands):
            for region in _groups(direct & (winner == j)):
                if area[region].sum() < 0.07 and not camera[region].any():
                    continue
                q = np.zeros(shape, bool)
                q[region] = True
                heights = ground[q[u, v], 2]
                if not len(heights):
                    continue
                median = np.median(heights)
                proposed[region] = band[np.argmin(abs(band - median))]

    added = []
    for z in np.unique(proposed[np.isfinite(proposed)]):
        refs = [b for b in floors if b[5] == z]
        for a, b, c, d in _rectangles(proposed == z, x, y):
            # Prefer a nearby matching finish as a fallback before image sampling.
            rect = [a, b, 0, c, d]
            f = (
                min(refs, key=lambda r: np.linalg.norm(np.minimum(0, _overlap(r, rect))))
                if refs
                else None
            )
            base = f[2] if f else float(z) - PITCH
            color = f[6] if f else "#B9B3A8"
            added.append([a, b, base, c, d, float(z), color])
    measured_area = area[np.isfinite(proposed) & measured].sum()
    return added, float(measured_area), reasons


def support_warnings(scene):
    """Check raised mounts and coverage of ground-level asset footprints without moving objects.

    A local wall can separate a cabinet from the nearest room. Do not extend
    flooring across that wall simply because the draft placed an item outside.
    """
    floors = [b for g in scene["objects"] if g["role"] == "floor" for b in g.get("boxes", [])]
    warnings = []
    for g in scene["objects"]:
        for i, (asset, x, y, z, w, d, _, turn) in enumerate(g.get("items", [])):
            if asset.lower().startswith(("stair", "ramp")):
                continue
            if turn % 2:
                w, d = d, w
            nearby = [b for b in floors if abs(z - b[5]) <= Z_TOL]
            if floors and not nearby:
                continue  # A desk lamp, shelf or wall-mounted item may intentionally be raised.
            rect = [x - w / 2, y - d / 2, z, x + w / 2, y + d / 2]
            slabs = [b for b in nearby if _overlap(b, rect).min() > 0]
            # Partition the footprint at slab boundaries to count overlapping floors once.
            cuts = []
            for axis in (0, 1):
                lo, hi = rect[axis], rect[axis + 3]
                cuts.append(
                    np.unique(
                        [lo, hi] + [c for b in slabs for c in (b[axis], b[axis + 3]) if lo < c < hi]
                    )
                )
            u, v = cuts
            xx, yy = np.meshgrid((u[1:] + u[:-1]) / 2, (v[1:] + v[:-1]) / 2, indexing="ij")
            mask = np.zeros(xx.shape, bool)
            for b in slabs:
                mask |= (xx >= b[0]) & (xx <= b[3]) & (yy >= b[1]) & (yy <= b[4])
            ratio = float(np.outer(np.diff(u), np.diff(v))[mask].sum() / (w * d))
            if ratio < 0.75:
                warnings.append(
                    dict(
                        key=f"{g['id']}/items/{i}",
                        asset=asset,
                        covered_fraction=round(ratio, 4),
                        bottom_center=[x, y, z],
                    )
                )
    return mount_warnings(scene) + sorted(warnings, key=lambda a: a["covered_fraction"])


def repair_floors(scene: dict, points: np.ndarray, eyes: np.ndarray, infer=True):
    """Return a separate scene and a JSON-safe audit of measured and inferred area.

    Supply metric XYZ surface points and camera centers in the same Z-up frame.
    Inferred areas require a ceiling, two opposed wall runs and an adjacent level.
    Set infer=False for a measured-only result. No source box is modified.
    """
    result = deepcopy(scene)
    groups = scene["objects"]
    # Previously compiled geometry counts toward coverage but must never
    # bootstrap another inference or extend the original room boundary.
    anchors, prior = [], []
    for g in groups:
        if g["role"] == "floor":
            # Older exports use the same recovery tag under a different package name.
            source = g.get("source")
            recovered = isinstance(source, str) and source.endswith(".floor_recovery")
            target = prior if recovered else anchors
            target.extend(g.get("boxes", []))
    floors = anchors + prior
    eyes = _xyz(eyes)
    surface = _surface(_xyz(points))
    levels = _planes(surface, eyes, anchors)
    added, reasons, measured = [], [], 0.0
    if len(levels):
        walls, panels, barriers = [], [], []
        for g in groups:
            role = g["role"]
            if role == "floor":
                continue
            for b in g.get("boxes", []):
                if (
                    role in ("wall", "ceiling", "other")
                    and b[5] - b[2] <= 0.45
                    and min(b[3] - b[0], b[4] - b[1]) >= 0.55
                    and np.any((b[2] - levels >= 1.8) & (b[2] - levels <= 4.5))
                ):
                    panels.append(b)
                if role == "wall" and b[2] < levels.max() + 0.40 and b[5] > levels.min():
                    walls.append(b)
                elif role in ("stairs", "void") or (
                    role == "other" and b[2] <= levels.max() + 0.15 and b[5] > levels.min()
                ):
                    barriers.append(b)
            for name, x, y, z, w, d, h, turn in g.get("items", []):
                if name.lower().startswith(("stair", "ramp")):
                    if turn % 2:
                        w, d = d, w
                    barriers.append([x - w / 2, y - d / 2, z, x + w / 2, y + d / 2, z + h])
        if len(surface) or anchors:
            added, measured, reasons = _extensions(
                surface, levels, eyes, anchors, prior, walls, barriers, panels, infer
            )
        surface = surface[np.min(abs(surface[:, 2, None] - levels), axis=1) <= Z_TOL]
    else:
        surface = surface[:0]
    if added:
        ident = "floor_extension"
        while any(g["id"] == ident for g in groups):
            ident += "_"
        result["objects"].append(
            dict(
                id=ident, label="Recovered flooring", role="floor", boxes=added, items=[], source=_SOURCE
            )
        )
    all_floors = floors + added
    area = sum((b[3] - b[0]) * (b[4] - b[1]) for b in added)
    return result, dict(
        levels_m=levels.tolist(),
        added_boxes=len(added),
        added_area_m2=round(area, 4),
        measured_area_m2=round(measured, 4),
        inferred_area_m2=round(max(0.0, area - measured), 4),
        observed_cells=len(surface),
        covered_before=int(_coverage(surface, floors).sum()),
        covered_after=int(_coverage(surface, all_floors).sum()),
        uncovered_cameras_before=np.flatnonzero(~_coverage(eyes, floors, False)).tolist(),
        uncovered_cameras_after=np.flatnonzero(~_coverage(eyes, all_floors, False)).tolist(),
        inference=reasons,
    )
