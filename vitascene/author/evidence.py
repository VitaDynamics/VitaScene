"""Read-only vertical surface measurements in the scan's metric world frame."""

import numpy as np


def vertical_runs(centers, pitch, limit=24):
    """Summarize dense horizontal traces without filling gaps or identifying wall types."""
    # Cluster heights in each XY column and give each column one vote. Flat
    # floors cannot form a wall, even if supported by thousands of views.
    xy = np.floor(centers[:, :2] / pitch).astype("i8")
    xy = np.ascontiguousarray(xy)
    _, first, inv, count = np.unique(
        xy.view("V16").ravel(), return_index=True, return_inverse=True, return_counts=True
    )
    lo = np.full(len(count), np.inf)
    hi = np.full(len(count), -np.inf)
    np.minimum.at(lo, inv.ravel(), centers[:, 2])
    np.maximum.at(hi, inv.ravel(), centers[:, 2])
    use = (count >= 8) & (hi - lo >= 1.2)
    cols = xy[first[use]]
    if not len(cols):
        return []
    lo, hi, count = lo[use], hi[use], count[use]
    result = []
    for i in (0, 1):
        j = 1 - i
        offsets, freq = np.unique(cols[:, j], return_counts=True)
        # Use occupied bins rather than an array sized by the scene's extent.
        support = dict(zip(offsets.tolist(), freq.tolist(), strict=True))
        for offset, votes in support.items():
            if votes < 5 or votes <= support.get(offset - 1, 0) or votes < support.get(offset + 1, 0):
                continue
            indices = np.flatnonzero(np.abs(cols[:, j] - offset) <= 1)
            indices = indices[np.argsort(cols[indices, i])]
            for segment in np.split(indices, np.flatnonzero(np.diff(cols[indices, i]) > 2) + 1):
                extent = cols[segment, i]
                length = int(extent[-1] - extent[0] + 1)
                if length * pitch < 0.9 or len(np.unique(extent)) < length * 0.65:
                    continue
                weights = count[segment].astype(float)
                normal = np.average(cols[segment, j] + 0.5, weights=weights) * pitch
                values = [
                    normal,
                    extent[0] * pitch,
                    (extent[-1] + 1) * pitch,
                    np.median(lo[segment]),
                    np.median(hi[segment]),
                ]
                result.append((weights.sum(), ["xy"[i], *np.round(values, 3).tolist()]))
    return [r for _, r in sorted(result, reverse=True)[:limit]]


def elevation(scan, axis, offset, span, heights):
    """Compare the submitted probe plane against registered axial depth in every usable view."""
    if axis not in ("x", "y") or span[1] <= span[0] or heights[1] <= heights[0]:
        raise ValueError("Use axis x or y and increasing span and heights")
    if not np.isfinite([offset, *span, *heights]).all():
        raise ValueError("Use finite metric coordinates")
    nx, nz = np.clip(
        np.ceil(np.array([np.ptp(span), np.ptp(heights)]) / scan.pitch), 1, [56, 24]
    ).astype(int)
    along = span[0] + (np.arange(nx) + 0.5) * np.ptp(span) / nx
    z = heights[1] - (np.arange(nz) + 0.5) * np.ptp(heights) / nz
    points = np.empty((nz, nx, 3))
    i = int(axis == "y")
    points[:, :, i] = along
    points[:, :, 1 - i] = offset
    points[:, :, 2] = z[:, None]
    points = points.reshape(-1, 3)
    votes = np.zeros((3, len(points)), "i4")
    frames = []
    for idx, (pose, k) in enumerate(zip(scan.poses, scan.K, strict=True)):
        world = points - pose[:3, 3]
        camera = world @ pose[:3, :3]
        # Reject grazing incidence, where a one-pixel shift can cross the plane.
        valid = (camera[:, 2] > 0.05) & (abs(world[:, 1 - i]) > 0.2 * np.linalg.norm(world, axis=1))
        cells = np.flatnonzero(valid)
        uv = (camera[cells] @ k.T)[:, :2] / camera[cells, 2:]
        x, y = np.rint(uv).astype(int).T
        ok = (x >= 0) & (x < scan.width) & (y >= 0) & (y < scan.height)
        x, y, cells = x[ok], y[ok], cells[ok]
        ok = scan.valid[idx, y, x]
        cells = cells[ok]
        if len(cells) == 0:
            continue
        dz = scan.z[idx, y[ok], x[ok]] - camera[cells, 2]
        samples = np.array([abs(dz) <= 0.135, dz > 0.135, dz < -0.135])
        votes[:, cells] += samples
        frames.append([idx, *samples.sum(axis=1).tolist()])
    surface, through, blocked = votes
    grid = np.full(len(points), "?", dtype="U1")
    grid[blocked > 0] = "-"
    grid[surface > 0] = "S"
    grid[through > 0] = "T"
    grid[(surface > 0) & (through > 0)] = "*"
    return dict(
        axis=axis,
        offset=offset,
        span=span,
        heights=heights,
        step_m=np.round([np.ptp(span) / nx, np.ptp(heights) / nz], 4).tolist(),
        legend="Cell centers. Rows top down, columns increasing along axis. S surface within 13.5 cm, "
        "T depth beyond plane, * both, - nearer only, ? unseen. Beyond may be glass. Check RGB.",
        grid=["".join(row) for row in grid.reshape(nz, nx)],
        view_columns=["frame", "surface", "beyond", "nearer"],
        views=sorted(frames, key=lambda f: f[1] + f[2], reverse=True)[:6],
    )


def wall_pixels(scan, frame, axis, offset, uv):
    """Intersect calibrated image rays with a world plane, independently of observed depth."""
    pixels = np.asarray(uv, dtype=float)
    if np.any(pixels < 0) or np.any(pixels >= [scan.width, scan.height]):
        raise ValueError("Use coordinates inside the original RGB frame")
    pose = scan.poses[frame]
    eye = pose[:3, 3]
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(scan.K[frame]).T @ pose[:3, :3].T
    tangent = int(axis == "y")
    normal = 1 - tangent
    result = []
    for ray in rays:
        if abs(ray[normal]) < 0.12 * np.linalg.norm(ray):
            result.append(None)
            continue
        t = (offset - eye[normal]) / ray[normal]
        result.append((eye + t * ray).round(4).tolist() if t > 0.05 else None)
    return dict(
        xyz=result,
        axis=axis,
        offset=offset,
        camera_side="positive" if eye[normal] > offset else "negative",
        note="Hypothetical wall intersections, not measured depths. Null means grazing or behind the camera.",
    )


def revisit(scan, seen, scores, limit=6):
    """Rank unseen cameras by missing coverage, poor fit and viewpoint diversity."""
    unseen = set(scores) - seen
    if not unseen:
        return []
    remaining = np.ones(len(scan.centers), bool)
    for i in seen:
        remaining[scan.cells[i]] = False
    candidates = []
    chosen = sorted(seen)
    for _ in range(min(limit, len(unseen))):
        ids = sorted(unseen)
        counts = np.array([int(remaining[scan.cells[i]].sum()) for i in ids])
        missed = np.array([1.0 - scores[i] for i in ids])
        if chosen:
            distance = np.linalg.norm(scan.eyes[ids, None] - scan.eyes[chosen], axis=-1)
            cosine = scan.poses[ids, :3, 2] @ scan.poses[chosen, :3, 2].T
            diversity = np.clip(distance / 0.8 + (1 - cosine) / 0.35, 0, 1).min(1)
        else:
            diversity = np.ones(len(ids))
        quality = (0.55 * counts / max(1, int(counts.max())) + 0.45 * missed) * (0.25 + 0.75 * diversity)
        k = int(np.argmax(quality))
        i = ids[k]
        candidates.append(
            dict(
                frame=i,
                extra_cells=int(counts[k]),
                match=scores[i],
                xyz=scan.eyes[i].round(2).tolist(),
                forward=scan.poses[i, :3, 2].round(2).tolist(),
            )
        )
        remaining[scan.cells[i]] = False
        chosen.append(i)
        unseen.remove(i)
    return candidates
