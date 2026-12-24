"""Independent, near-view evidence for stepped faces, before semantic assignment.

The layout grid and its coverage denominator are never changed. Coordinates refer
to measured faces, not centre lines. A pair is a hypothesis, not proof of a
continuous slab, a fixed attachment, a function or a room boundary.
"""

import numpy as np

from .profile_frame import local_scan, world_path
from .surface_filter import NEAR_M, _supported

_COARSE = 0.06
_FINE = _COARSE / 2


def _grid(scan, pitch, regions=None):
    """Distinct voxels per camera. Re-sample original depths for local refinement."""
    keys = []
    step = max(1, scan.width // 240) if regions is None else 1
    for i, eye in enumerate(scan.eyes):
        y, x = np.nonzero(scan.valid[i, ::step, ::step])
        x, y = x * step, y * step
        rays = np.c_[x, y, np.ones(len(x))] @ scan.unproject[i].T
        delta = rays * scan.z[i, y, x, None]
        xyz = delta + eye
        keep = (xyz[:, 2] >= 0.09) & (xyz[:, 2] <= 2.49)
        keep &= np.einsum("ij,ij->i", delta, delta) <= NEAR_M**2
        vox = np.floor(xyz[keep] / pitch).astype("i8")
        if regions is not None:
            # 60 cm XY tiles never imply occupancy. Only original returns vote.
            vox = vox[np.isin(_tile(vox[:, :2] // 20), regions)]
        # Signed XY cells, non-negative Z, no allocation proportional to world extent.
        keys.append(np.unique((vox[:, 0] << 32) + (vox[:, 1] << 8) + vox[:, 2]))
    packed, inv = np.unique(np.concatenate(keys), return_inverse=True)
    groups = np.split(inv.ravel(), np.cumsum(list(map(len, keys)))[:-1])
    k = packed[_supported(groups, scan.eyes, len(packed))]
    y = ((k >> 8) + (1 << 23)) % (1 << 24) - (1 << 23)
    return np.c_[(k - (y << 8)) >> 32, y, k % 256]


def _tile(xy):
    return (xy[:, 0] << 32) + xy[:, 1]


def _tracks(grid, tangent):
    """Pair supported vertical runs along either Manhattan tangent, without a wall prior."""
    normal = 1 - tangent
    order = np.argsort(grid[:, normal])
    v = grid[order]
    depths = v[:, normal]
    lower, upper = [], []
    for d in np.unique(depths):
        a, b = np.searchsorted(depths, [d - 1, d + 2])
        band = v[a:b]
        # Collapse any apparent thickness before counting vertical support.
        bins = np.unique(band[:, tangent] * 64 + band[:, 2])
        # A lintel above the same sill must not join its base across free space.
        first = np.r_[0, np.flatnonzero(np.diff(bins) > 2) + 1]
        count = np.diff(np.r_[first, len(bins)])
        col = bins[first] // 64
        start = bins[first] % 64
        end = bins[first + count - 1] % 64
        solid = count >= 0.55 * (end - start + 1)
        for target, good in (
            (lower, (start <= 4) & (end >= 5) & (end <= 18) & (count >= 4)),
            (upper, (end >= 14) & (count >= 6)),
        ):
            valid = solid & good
            selected, idx = np.unique(col[valid], return_index=True)
            zmax = end[valid][idx]
            if len(selected) < 6:
                continue
            for run in np.split(selected, np.flatnonzero(np.diff(selected) > 2) + 1):
                if len(run) < 6:
                    continue
                z = np.median(zmax[np.searchsorted(selected, run)])
                target.append((int(d), int(run[0]), int(run[-1] + 1), float(z)))
    proposals = []
    for d, a, b, z in lower:
        for back, c, e, height in upper:
            if not 4 <= abs(back - d) <= 17 or height - z < 6:
                continue
            lo, hi = max(a, c), min(b, e)
            if hi - lo >= 6:
                proposals.append((hi - lo, d, back, lo, hi, z, height))
    keep = []
    for _, d, back, lo, hi, z, height in sorted(proposals, reverse=True):
        if any(
            abs(d - p) <= 2 and abs(back - q) <= 2 and min(b, hi) - max(a, lo) >= 0.5 * (hi - lo)
            for p, q, a, b, *_ in keep
        ):
            continue
        keep.append((d, back, lo, hi, z, height))
    return keep


def _regions(proposals):
    tiles = []
    for axis, d, back, lo, hi, *_ in proposals:
        for a in range(lo // 10, (hi - 1) // 10 + 1):
            for b in range((min(d, back) - 2) // 10, (max(d, back) + 2) // 10 + 1):
                tiles.append((b, a) if axis else (a, b))
    return np.unique(_tile(np.asarray(tiles, dtype="i8")))


def _face(points, depth, lo, hi, z0, z1):
    """Find a sustained vertical band, distinguishing a separate upper lintel."""
    eligible = (abs(points[:, 0] - depth) < 0.12) & (points[:, 1] >= z0) & (points[:, 1] < z1)
    q = points[eligible]
    if not len(q):
        return
    # Each along-path strip votes just once at any given height.
    k = np.floor(q[:, 2] / _COARSE) * 128 + np.floor(q[:, 1] / _FINE)
    levels = np.unique(k).astype(int) % 128
    support = np.bincount(levels)
    bins = np.flatnonzero(support >= max(3, 0.42 * (hi - lo) / _COARSE))
    if not len(bins):
        return
    runs = np.split(bins, np.flatnonzero(np.diff(bins) > 3) + 1)
    run = max(runs, key=lambda r: support[r].sum())
    if len(run) < 6:
        return
    bottom = run[0] * _FINE
    top = (run[-1] + 1) * _FINE
    d = q[(q[:, 1] >= bottom) & (q[:, 1] < top), 0]
    return float(np.median(d)), float(bottom), float(top)


def _validate(scan, axis, start, end, lower, upper):
    """Reproject each face separately. Require two independent *shared* near witnesses."""
    along = np.arange(start + 0.03, end, _COARSE)
    pts = []
    for depth, bottom, top in (lower, upper):
        pts.extend((x, depth, z) for x in along for z in np.linspace(bottom + 0.05, top - 0.05, 4))
    xyz = np.array(pts)[:, [axis, 1 - axis, 2]]
    front, back = lower[0], upper[0]
    direction = np.sign(back - front)
    mid = xyz.mean(axis=0)
    distance = np.linalg.norm(scan.eyes - mid, axis=1)
    normal = direction * (front - scan.eyes[:, 1 - axis])
    views = np.flatnonzero((distance <= NEAR_M) & (normal > 0.25 * distance))
    weights = []
    through = []
    # A continuous base cannot straddle a measured camera route at base height.
    t = scan.eyes[:, axis]
    n = direction * (scan.eyes[:, 1 - axis] - front)
    inside = (start < t) & (t < end) & (n > 0) & (n < abs(back - front))
    if (inside & (scan.eyes[:, 2] <= lower[2])).any():
        return

    for i in views:
        cam = (xyz - scan.eyes[i]) @ scan.poses[i, :3, :3]
        valid = (cam[:, 2] > 0.12) & (np.linalg.norm(cam, axis=1) <= NEAR_M)
        uv = (cam @ scan.K[i].T)[:, :2] / np.maximum(cam[:, 2:], 0.12)
        x, y = np.rint(uv).astype(int).T
        valid &= (x >= 0) & (x < scan.width) & (y >= 0) & (y < scan.height)
        idx = np.flatnonzero(valid)
        pixel = (i, y[idx], x[idx])
        err = scan.z[pixel] - cam[idx, 2]
        match = np.zeros(len(cam), bool)
        match[idx] = scan.valid[pixel] & (np.abs(err) <= 0.09)
        clear = np.zeros(len(cam), bool)
        clear[idx] = scan.valid[pixel] & (err > 0.15)
        through.append(np.flatnonzero(clear))
        match = match.reshape(2, len(along), 4)
        score = match.mean(axis=(1, 2))
        if score.min() >= 0.45:
            weights.append((float(score.min()), int(i)))
    conflicts = _supported(through, scan.eyes[views], len(xyz)).reshape(2, len(along), 4)
    if (conflicts.sum(axis=2) >= 3).mean(axis=1).max() > 0.15:
        return
    witnesses = []
    for _, i in sorted(weights, reverse=True):
        if all(np.linalg.norm(scan.eyes[i] - scan.eyes[j]) >= 0.20 for j in witnesses):
            witnesses.append(i)
        if len(witnesses) >= 4:
            break
    if len(witnesses) >= 2:
        return witnesses


def _refine(scan, xyz, proposal):
    axis, d, rear, a, b, z, height = proposal
    lo, hi = a * _COARSE, b * _COARSE
    t, n = xyz[:, axis], xyz[:, 1 - axis]
    front, back = (d + 0.5) * _COARSE, (rear + 0.5) * _COARSE
    band = (t >= lo) & (t < hi) & (n > min(front, back) - 0.14) & (n < max(front, back) + 0.14)
    q = xyz[band][:, [1 - axis, 2, axis]]
    lower = _face(q, front, lo, hi, 0.09, (z + 3) * _COARSE)
    if lower is None or lower[1] > 0.25 or lower[2] < 0.30:
        return
    upper = _face(q, back, lo, hi, lower[2] + 0.03, (height + 3) * _COARSE)
    if upper is None or upper[2] - lower[2] < 0.36:
        return
    front, back = lower[0], upper[0]
    if not 0.19 <= abs(back - front) <= 1.03:
        return
    frames = _validate(scan, axis, lo, hi, lower, upper)
    if not frames:
        return
    row = dict(
        axis="xy"[axis],
        span=[round(lo, 3), round(hi, 3)],
        front=round(front, 3),
        back=round(back, 3),
        low=round(lower[2], 3),
        high=round(upper[2], 3),
        back_bottom=round(upper[1], 3),
        frames=frames,
    )
    if upper[1] - lower[2] > 0.24:
        between = q[(q[:, 0] > min(front, back) + 0.15) & (q[:, 0] < max(front, back) - 0.15)]
        middle = _face(between, (front + back) / 2, lo, hi, lower[2], upper[1])
        if middle is not None:
            row["middle"] = [round(v, 3) for v in middle]
    return row


def _fit_basis(scan, yaw_deg):
    """Use the survey's dynamic-masked scan. Return geometry candidates, never asset labels."""
    if yaw_deg:
        scan = local_scan(scan, yaw_deg)
    grid = _grid(scan, _COARSE)
    proposals = [(u, *pair) for u in (0, 1) for pair in _tracks(grid, u)]
    if yaw_deg:
        # Tiny diagonal slices through an orthogonal corner produce false paired faces.
        # Exclude them before revisiting depth pixels at the fine pitch.
        proposals = [p for p in proposals if (p[4] - p[3]) * _COARSE >= 0.90 - 1e-6]
    if not proposals:
        return []
    xyz = (_grid(scan, _FINE, _regions(proposals)) + 0.5) * _FINE
    rows = []
    for p in proposals:
        row = _refine(scan, xyz, p)
        if row:
            rows.append(row)
        elif p[4] - p[3] >= 38:
            # A single close camera pair need not see both ends of a long path.
            # Retry once on disjoint spans. Never inherit support from the parent.
            mid = (p[3] + p[4]) // 2
            for lo, hi in ((p[3], mid), (mid, p[4])):
                part = _refine(scan, xyz, (*p[:3], lo, hi, *p[5:]))
                if part:
                    rows.append(dict(part, local_span=True))
    if yaw_deg:
        for row in rows:
            row["yaw_deg"] = yaw_deg
            row["path_xy"] = world_path(row, row["back"])
    return rows


def fit_sections(scan):
    """Search the room axes and both diagonals with identical near-view thresholds."""
    rows = _fit_basis(scan, 0) + _fit_basis(scan, 45)

    def priority(r):
        length = r["span"][1] - r["span"][0]
        return length * (1 + 0.1 * len(r["frames"])) * (1.5 if "middle" in r else 1), r["high"]

    def same_front(a, b):
        if a.get("yaw_deg") != b.get("yaw_deg"):
            return False
        if a["axis"] != b["axis"] or abs(a["front"] - b["front"]) > 0.15:
            return False
        lo, hi = a["span"]
        left, right = b["span"]
        return min(hi, right) - max(lo, left) >= 0.5 * min(hi - lo, right - left)

    result = []
    # Keep established face IDs stable across the addition of rotated or split witnesses.
    # Priority determines what the model sees first, never which surface an ID denotes.
    ranked = sorted(rows, key=priority, reverse=True)
    for row in sorted(ranked, key=lambda r: bool(r.get("local_span") or r.get("yaw_deg"))):
        if not any(same_front(row, prev) for prev in result):
            result.append(dict(id=f"F{len(result) + 1:03d}", **row))
    return sorted(result, key=priority, reverse=True)
