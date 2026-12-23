"""Read-only upright plane hypotheses in the ground-aligned scan frame.

Plane IDs refer to measured surfaces. They imply neither thickness nor class.
Samples along a segment are independently reprojected at each HEIGHTS level.
"""

from itertools import product

import numpy as np

from .view_planning import _supported

HEIGHTS = (0.3, 0.8, 1.2, 1.6, 2.0)
_PAD = 5  # Test five additional columns beyond either end of each trace.


def _normals(grid):
    """PCA of occupied neighbours within two cells, without a dense world grid."""
    shape = np.ptp(grid, axis=0) + 5
    stride = np.array([shape[1] * shape[2], shape[2], 1])
    keys = (grid - grid.min(0) + 2) @ stride
    order = keys.argsort()
    keys = keys[order]
    # Accumulate local moments using offsets from the query, avoiding large
    # absolute coordinates and an N x neighbourhood x 3 point tensor.
    moments = np.zeros((len(keys), 4, 4))
    for delta in product(range(-2, 3), repeat=3):
        goal = keys + delta @ stride
        idx = np.searchsorted(keys, goal).clip(max=len(keys) - 1)
        moments[keys[idx] == goal] += np.outer((*delta, 1), (*delta, 1))
    mean = moments[:, :3, 3] / moments[:, 3, 3, None]
    cov = moments[:, :3, :3] / moments[:, 3:, 3:] - mean[:, :, None] * mean[:, None, :]
    w, v = np.linalg.eigh(cov)
    planar = (moments[:, 3, 3] >= 8) & (w[:, 1] >= 0.38) & (w[:, 0] < 0.30 * w[:, 1])
    normal = np.zeros((len(grid), 3))
    normal[order[planar]] = np.abs(v[planar, :, 0])
    return normal


def _traces(points, pitch):
    """Snap local upright surfaces to horizontal axes. Retain gaps for ray tests."""
    if len(points) < 25:
        return []
    grid = np.floor(points / pitch).astype(np.int64)
    normals = _normals(grid)
    proposals = []
    for t in (0, 1):
        n = 1 - t
        upright = grid[(normals[:, n] > 0.90) & (normals[:, 2] < 0.3)]
        for offset in np.unique(upright[:, n]):
            band = upright[np.abs(upright[:, n] - offset) <= 1]
            # Distinct height bins per column avoid counting surface thickness.
            cols, counts = np.unique(np.unique(band[:, [t, 2]], axis=0)[:, 0], return_counts=True)
            cols = cols[counts >= 3]
            for run in np.split(cols, np.flatnonzero(np.diff(cols) > 1.5 / pitch) + 1):
                if len(run) < 6 or len(run) < 0.38 * (run[-1] - run[0] + 1):
                    continue
                pts = band[np.isin(band[:, t], run)]
                if len(pts) < 25 or np.ptp(pts[:, 2]) * pitch < 0.54:
                    continue
                d = (np.mean(pts[:, n]) + 0.5) * pitch
                z = (np.array([min(pts[:, 2]), max(pts[:, 2])]) + 0.5) * pitch
                proposals.append((len(pts), t, d, int(run[0]), int(run[-1]) + 1, z.tolist()))

    kept = []
    for row in sorted(proposals, reverse=True):
        _, t, d, lo, hi, _ = row
        if any(
            t == axis
            and abs(d - other) < 1.7 * pitch
            and min(hi, b) - max(lo, a) >= 0.5 * min(hi - lo, b - a)
            for _, axis, other, a, b, _ in kept
        ):
            continue
        kept.append(row)
    return kept


def _samples(trace, pitch):
    _, t, d, lo, hi, _ = trace
    along = (np.arange(lo - _PAD, hi + _PAD) + 0.5) * pitch
    xyz = np.empty((len(along), len(HEIGHTS), 3))
    xyz[:, :, t] = along[:, None]
    xyz[:, :, 1 - t] = d
    xyz[:, :, 2] = HEIGHTS
    return xyz.reshape(-1, 3)


def _evidence(scan, points, normal_axis):
    """Return signed per-view votes and independently supported hit and clear masks."""
    votes = np.zeros((scan.n, len(points)), np.int8)
    normal_index = (np.arange(len(points)), normal_axis)
    for i, eye in enumerate(scan.eyes):
        delta = points - eye
        camera = delta @ scan.poses[i, :3, :3]
        front = (camera[:, 2] > 0.1) & (abs(delta[normal_index]) > 0.22 * np.linalg.norm(delta, axis=1))
        indices = np.flatnonzero(front)
        uv = (camera[indices] @ scan.K[i].T)[:, :2] / camera[indices, 2:]
        x, y = np.rint(uv).astype(int).T
        inside = (x >= 0) & (y >= 0) & (x < scan.width) & (y < scan.height)
        j = indices[inside]
        pixels = (i, y[inside], x[inside])
        depth = scan.z[pixels]
        good = scan.valid[pixels] & np.isfinite(depth) & (depth > 0)
        diff = depth - camera[j, 2]
        tol = np.maximum(1.35 * scan.pitch, 0.035 * camera[j, 2])
        votes[i, j[good & (abs(diff) <= tol)]] = 1
        votes[i, j[good & (diff > 1.5 * tol)]] = -1

    def confirmed(sign):
        return _supported([np.flatnonzero(row == sign) for row in votes], scan.eyes, len(points))

    hit, clear = confirmed(1), confirmed(-1)
    # Disputed samples are inconclusive, including reflective or moving returns.
    return votes, hit & ~clear, clear & ~hit


def _references(eyes, votes, hit, clear):
    """Prefer broad visible support, then new regions and independent baselines."""
    support = (votes == 1) & hit
    visible = support | ((votes == -1) & clear)
    counts = support.sum((1, 2))
    chosen = []
    seen = np.zeros_like(hit)
    distance = np.full(len(eyes), 2.0)
    for _ in range(4):
        gain = (visible & ~seen).sum((1, 2))
        score = (gain + 0.4 * counts) * (0.4 + np.minimum(distance, 2.0))
        score[(counts < 2) | (distance < 0.2)] = 0
        i = int(np.argmax(score))
        if not score[i]:
            break
        chosen.append(i)
        distance = np.minimum(distance, np.linalg.norm(eyes - eyes[i], axis=1))
        seen |= visible[i]
    return chosen


def _openings(hit, clear, pitch):
    """A possible opening needs through rays and measured flanks on both sides."""
    gaps = np.flatnonzero(clear.sum(1) >= 2)
    result = []
    for group in np.split(gaps, np.flatnonzero(np.diff(gaps) > 1) + 1):
        if len(group) * pitch < 0.40:
            continue
        a, b = int(group[0]), int(group[-1]) + 1
        levels = (clear[a:b].mean(0) >= 0.60) & ~hit[a:b].any(0)
        flanked = hit[:a].any(0) & hit[b:].any(0)
        if (flanked & levels).sum() >= 2:
            result.append(
                dict(
                    start_m=round(a * pitch, 3),
                    end_m=round(b * pitch, 3),
                    clear_heights_m=np.asarray(HEIGHTS)[levels].tolist(),
                )
            )
    return result


def _candidate(scan, trace, votes, hit, clear):
    count, t, d, lo, hi, z = trace
    n = 1 - t
    pitch = scan.pitch
    confirmed = hit.sum(1) >= 2
    left, right = _PAD, len(hit) - _PAD
    while left and confirmed[left - 1]:
        left -= 1
    while right < len(hit) and confirmed[right]:
        right += 1
    blocked = (clear.sum(1) >= 2) & ~confirmed
    while left < right and blocked[left]:
        left += 1
    while right > left and blocked[right - 1]:
        right -= 1
    hit, clear, votes = hit[left:right], clear[left:right], votes[:, left:right]
    if len(hit) < 6 or hit.sum() < max(8, 0.5 * len(hit)):
        return None
    frames = _references(scan.eyes, votes, hit, clear)
    if len(frames) < 2:
        return None
    start = np.full(2, d)
    start[t] = (lo - _PAD + left) * pitch
    end = start.copy()
    end[t] += len(hit) * pitch
    weights = ((votes == 1) & hit).sum((1, 2))
    # A draft may have exhausted the photo budget before asking about a plane.
    # Retain its other camera witnesses ranked by confirmed sample count.
    alternatives = [
        int(i) for i in np.argsort(-weights, kind="stable") if weights[i] >= 3 and i not in frames
    ]
    normal = [0, 0]
    normal[n] = 1 if np.sign(scan.eyes[:, n] - d) @ weights >= 0 else -1
    return dict(
        axis="xy"[t],
        start=start.round(3).tolist(),
        end=end.round(3).tolist(),
        length_m=round(len(hit) * pitch, 3),
        normal=normal,
        z_range_m=np.round(z, 3).tolist(),
        surface_cells=count,
        extension_m=[round(max(0, lo * pitch - start[t]), 3), round(max(0, end[t] - hi * pitch), 3)],
        height_support=hit.mean(0).round(3).tolist(),
        height_clear=clear.mean(0).round(3).tolist(),
        height_unknown=(~(hit | clear)).mean(0).round(3).tolist(),
        openings=_openings(hit, clear, pitch),
        reference_frames=frames,
        alternate_frames=alternatives,
    )


def fit_planes(scan, plan):
    """Derive deterministic JSON-safe hypotheses from Scan and ViewPlan.

    The tangent increases from start to end. Normal points toward the better
    observed side. Opening intervals are relative to start. Each height reports
    fractions of span with support, through rays, and unresolved measurements.
    """
    stable = scan.centers[plan.layout]
    stable = stable[(stable[:, 2] > 0.12) & (stable[:, 2] < 2.45)]
    traces = _traces(stable, scan.pitch)
    if not traces:
        return []
    samples = [_samples(trace, scan.pitch) for trace in traces]
    axes = np.repeat([1 - row[1] for row in traces], list(map(len, samples)))
    votes, hit, clear = _evidence(scan, np.concatenate(samples), axes)
    planes = []
    offset = 0
    for trace, points in zip(traces, samples, strict=True):
        sl = slice(offset, offset + len(points))
        offset += len(points)
        shape = (-1, len(HEIGHTS))
        row = _candidate(
            scan,
            trace,
            votes[:, sl].reshape(scan.n, *shape),
            hit[sl].reshape(shape),
            clear[sl].reshape(shape),
        )
        if row:
            planes.append(dict(id=f"P{len(planes) + 1:03d}", **row))
    return planes
