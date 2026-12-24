"""Measure the visible lower run of a stair from calibrated, static depth.

The coarse stair profile is a search window. Do not turn the nominal rise, width
or a second-storey destination into geometry. Every returned edge must have its
own vertical patch, supported across its width by separated camera pairs.
"""

from itertools import combinations

import numpy as np


def _samples(scan, ids, rect, origin, basis, floor, extent, pad):
    """Local (uphill, left, height, frame, upright) samples and raw edge depths."""
    parts = []
    for i in ids:
        mask = scan.valid[i]
        y, x = np.nonzero(mask[2:-2, 2:-2])
        x, y = x + 2, y + 2
        good = scan.z[i, y, x] <= 4
        x, y = x[good], y[good]
        A = scan.poses[i, :3, :3] @ np.linalg.inv(scan.K[i])

        def project(u, v, i=i, A=A):
            return scan.eyes[i] + (np.c_[u, v, np.ones_like(u)] @ A.T) * scan.z[i, v, u, None]

        p = project(x, y)
        near = (
            ((p[:, :2] >= rect[:2] - pad) & (p[:, :2] <= rect[2:] + pad)).all(1)
            & (p[:, 2] > floor)
            & (p[:, 2] < floor + extent)
            & ((p[:, :2] - scan.eyes[i, :2]) @ basis[0] > 0.12)
        )
        p, x, y = p[near], x[near], y[near]
        ok = mask[y, x - 2] & mask[y, x + 2] & mask[y - 2, x] & mask[y + 2, x]
        x, y = x[ok], y[ok]
        normal = np.cross(project(x + 2, y) - project(x - 2, y), project(x, y + 2) - project(x, y - 2))
        front = np.zeros(len(p), dtype=bool)
        front[ok] = (normal[:, :2] @ basis[0]) > 0.86 * np.linalg.norm(normal, axis=1)
        parts.append(np.c_[(p[:, :2] - origin) @ basis.T, p[:, 2] - floor, np.full(len(p), i), front])
    return np.vstack(parts)


def _strips(points, level, rise):
    """Balance cameras before fitting and reject thin rails or isolated returns."""
    core = points[(points[:, 4] > 0) & (abs(points[:, 2] - (level - 0.5) * rise) <= 0.34 * rise), :4]
    if not len(core):
        return
    # Each cell contributes at most one median point per camera.
    cells = np.floor(core[:, 1] / 0.06).astype(int)
    idx = np.lexsort((cells, core[:, 3]))
    cuts = (np.diff(cells[idx]) != 0) | (np.diff(core[idx, 3]) != 0)
    for j in np.split(idx, np.flatnonzero(cuts) + 1):
        if len(j) < 6:
            continue
        lower, upper = np.quantile(core[j, :3], [0.08, 0.92], axis=0)
        if upper[0] - lower[0] > 0.06 or upper[2] - lower[2] < 0.18 * rise:
            continue
        yield (*np.median(core[j], axis=0), cells[j[0]], lower[1], upper[1])


def _front(points, level, rise, pairs):
    """Robustly fit an independent horizontal line and trim it to shared support."""
    rows = np.asarray(list(_strips(points, level, rise)))
    if len(rows) < 10:
        return
    u, v, _, ids, cells, low, high = rows.T
    i, j = np.nonzero(v[:, None] - v > 0.18)
    if not len(i):
        return
    # Widely separated strips constrain the yaw even on a winding stair.
    slope = np.median((u[i] - u[j]) / (v[i] - v[j]))
    intercept = np.median(u - slope * v)
    band = {}
    inlier = abs(u - slope * v - intercept) < 0.027
    for cell in np.unique(cells[inlier]):
        which = np.flatnonzero((cells == cell) & inlier)
        for i, j in combinations(which, 2):
            if (ids[i], ids[j]) not in pairs or abs((u[i] - u[j]) - slope * (v[i] - v[j])) > 0.035:
                continue
            lo, hi = max(low[i], low[j]), min(high[i], high[j])
            if hi - lo >= 0.02:
                band.setdefault(cell, []).append((i, j, lo, hi))
    if not band:
        return
    keys = np.asarray(sorted(band))
    run = max(np.split(keys, np.flatnonzero(np.diff(keys) > 1) + 1), key=len)
    a, b = min(t[2] for t in band[run[0]]), max(t[3] for t in band[run[-1]])
    if b - a < 0.28:
        return
    keep = sorted({k for c in run for i, j, _, _ in band[c] for k in (i, j)})
    slope, intercept = np.polyfit(v[keep], u[keep], 1)
    if abs(slope) > 0.55:
        return
    frames = sorted(set(ids[keep].astype(int).tolist()))
    # At an edge the tangents straddle different planes. Revisit valid raw
    # depths, requiring a separated pair to witness both first contact and top.
    x, y, z, cam, _ = points.T
    patch = (y >= a) & (y <= b) & (abs(x - slope * y - intercept) < 0.032)
    tops = {}
    for i in frames:
        selected = patch & (cam == i)
        labels = np.floor(y[selected] / 0.06)
        idx = np.argsort(labels)
        strips = np.split(idx, np.flatnonzero(np.diff(labels[idx])) + 1)
        if len(strips) < 3:
            continue
        heights = z[selected]
        bottom, top = np.median([np.quantile(heights[s], [0.04, 0.97]) for s in strips], axis=0)
        if (level == 1 and bottom > 0.26 * rise) or abs(top - level * rise) > 0.24 * rise:
            continue
        tops[i] = top
    agreed = {
        k
        for i, j in pairs
        if i in tops and j in tops and abs(tops[i] - tops[j]) <= 0.20 * rise
        for k in (i, j)
    }
    if not agreed:
        return
    return slope, intercept, a, b, float(np.median([tops[i] for i in agreed])), frames


def measured_run(scan, hint, floor=0.0):
    """Only inspect the hint's calibrated views. Return ordered right-to-left fronts or None."""
    ids = sorted(set(hint["frames"]))
    rise, tread, count = hint["rise_m"], hint["tread_m"], hint["risers"]
    rect = np.asarray(hint["observed_rect"], float)
    origin = np.asarray(hint["first_visible_xy"], float)
    axis = np.asarray(hint["ascent_xy"], float)
    if (
        len(ids) < 2
        or len(ids) > 24
        or ids[0] < 0
        or ids[-1] >= scan.n
        or not 0.065 <= rise <= 0.32
        or not 0.105 <= tread <= 0.52
        or not 3 <= count <= 64
        or not 0.98 <= np.linalg.norm(axis) <= 1.02
        or not ((origin >= rect[:2] - 0.01) & (origin <= rect[2:] + 0.01)).all()
    ):
        return None
    pairs = {
        (i, j) for i, j in combinations(ids, 2) if np.linalg.norm(scan.eyes[i] - scan.eyes[j]) >= 0.18
    }
    if not pairs:
        return None
    axis = axis / np.linalg.norm(axis)
    basis = np.array([axis, [-axis[1], axis[0]]])
    cloud = _samples(scan, ids, rect, origin, basis, floor, (count + 1.3) * rise, 2 * tread)
    fronts, stations, heights = [], [], []
    previous = None
    # A coarse profile can begin on the second riser. Require direct depth at
    # the floor in either case and stop at the first missing or inconsistent edge.
    anchor = 1
    for level in range(1, count + 2):
        if level >= count + anchor:
            break
        expected = (level - anchor) * tread
        z, u = cloud[:, 2], cloud[:, 0]
        take = (z > (level - 1.2) * rise) & (z < (level + 0.4) * rise)
        take &= (u > expected - (2 if level == 1 else 1.2) * tread) & (u < expected + 1.2 * tread)
        here = _front(cloud[take], level, rise, pairs)
        if here is None:
            break
        slope, pos, a, b, top, frames = here
        if previous is None:
            anchor = 2 if pos < -0.5 * tread else 1
        else:
            old_slope, old_pos, low, high, old_top, _ = previous
            left, right = max(low, a), min(high, b)
            stride = pos - old_pos + (slope - old_slope) * np.array([left, right])
            if (
                right - left < 0.25
                or abs(np.arctan(slope) - np.arctan(old_slope)) > 0.23
                or min(stride) < 0.5 * tread
                or max(stride) > 1.65 * tread
                or abs(top - old_top - rise) > 0.32 * rise
            ):
                break
        if (level == anchor and (a > 0.06 or b < -0.06)) or abs(
            pos - (level - anchor) * tread
        ) > 0.5 * tread:
            break
        ends = origin + np.array([[pos + slope * a, a], [pos + slope * b, b]]) @ basis
        first, last = ends.round(3).tolist()
        fronts.append(dict(a=first, b=last, z=round(floor + top, 3), frames=frames))
        stations.append(pos)
        heights.append(top)
        previous = here
    if len(fronts) < 3:
        return None
    return dict(
        fronts=fronts,
        frames=sorted({i for f in fronts for i in f["frames"]}),
        ascent_xy=axis.round(4).tolist(),
        rise_m=round(float(np.median(np.diff([0.0, *heights]))), 3),
        tread_m=round(float(np.median(np.diff(stations))), 3),
    )
