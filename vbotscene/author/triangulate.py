"""Locate one RGB landmark in the authoring world. Depth stays independent evidence."""

from itertools import combinations

import numpy as np

MIN_BASELINE_M = 0.18
MIN_ANGLE_DEG = 6.0
MAX_ERROR_PX = 4.0


def _pixels(scan, seen, observations):
    if not isinstance(observations, (list, tuple)) or not 2 <= len(observations) <= 8:
        raise ValueError("Give 2 to 8 observations of the same landmark")
    frames = set()
    for row in observations:
        if not isinstance(row, (list, tuple)) or len(row) != 3 or any(type(v) is not int for v in row):
            raise ValueError("Use integer [frame, u, v] observations")
        i, u, v = row
        if not 0 <= i < len(scan.poses) or i not in seen or i in frames:
            raise ValueError("Use distinct frames previously opened with observe")
        if not (0 <= u < scan.width and 0 <= v < scan.height):
            raise ValueError("Pick pixels inside the original RGB frame")
        frames.add(i)
    return np.asarray(observations, dtype=int).T


def triangulate(scan, seen, observations):
    """Fit the same point from separated OpenCV views with deterministic pair consensus.

    The strongest support must be unique and cover a strict majority. A positive
    result describes geometric consistency, not the identity of the landmark.
    """
    ids, u, v = _pixels(scan, seen, observations)
    depths = np.where(scan.valid[ids, v, u], scan.z[ids, v, u], np.nan)
    views = [
        dict(frame=i, measured_z_m=round(float(d), 4) if np.isfinite(d) else None)
        for (i, _, _), d in zip(observations, depths, strict=True)
    ]

    def unknown(reason):
        return dict(usable=False, reason=reason, xyz=None, views=views)

    pose, K = scan.poses[ids], scan.K[ids]
    eyes = pose[:, :3, 3]
    uv = np.column_stack((u, v))
    rotation = pose[:, :3, :3].transpose(0, 2, 1)
    camera = K @ rotation
    pixels = np.column_stack((uv, np.ones(len(ids))))
    rays = np.linalg.solve(K, pixels[..., None])
    rays = (pose[:, :3, :3] @ rays)[..., 0]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    pairs = []
    for i, j in combinations(range(len(ids)), 2):
        baseline = np.linalg.norm(eyes[i] - eyes[j])
        # Nearly opposing rays are as ill-conditioned as parallel rays.
        angle = np.degrees(np.arccos(min(1.0, abs(rays[i] @ rays[j]))))
        if baseline >= MIN_BASELINE_M and angle >= MIN_ANGLE_DEG:
            pairs.append((i, j, angle, baseline))
    if not pairs:
        return unknown("insufficient_parallax")

    # For each observation, K R^T (X - eye) must equal z * [u, v, 1].
    # Reweight by the fitted axial depths to compare residuals in image pixels.
    A = camera[:, :2] - uv[:, :, None] * camera[:, 2:3]
    b = (A @ eyes[:, :, None])[..., 0]
    solutions = {}
    for i, j, _, _ in pairs:
        keep = np.zeros(len(ids), dtype=bool)
        keep[[i, j]] = True
        weight = np.ones(len(ids))
        for step in range(5):
            a = A[keep] * weight[keep, None, None]
            y = b[keep] * weight[keep, None]
            xyz, _, rank, _ = np.linalg.lstsq(a.reshape(-1, 3), y.ravel(), rcond=None)
            if rank < 3:
                break
            projected = (camera @ (xyz - eyes)[..., None])[..., 0]
            z = projected[:, 2]
            weight = np.divide(1.0, z, out=np.zeros_like(z), where=z > 0.05)
            error = np.linalg.norm(projected[:, :2] * weight[:, None] - uv, axis=1)
            inside = (z > 0.05) & (error <= MAX_ERROR_PX)
            if not (inside[i] and inside[j]) or 2 * inside.sum() <= len(ids):
                break
            if step and np.array_equal(inside, keep):
                solutions[tuple(np.flatnonzero(inside))] = xyz, z, error, inside
                break
            keep = inside
    if not solutions:
        return unknown("no_forward_consensus")
    best = max(solutions, key=len)
    if sum(len(k) == len(best) for k in solutions) > 1:
        return unknown("ambiguous_correspondences")
    xyz, z, error, inside = solutions[best]
    for i, view in enumerate(views):
        agrees = bool(abs(depths[i] - z[i]) <= 0.135) if inside[i] and np.isfinite(depths[i]) else None
        view.update(
            inlier=bool(inside[i]),
            error_px=round(float(error[i]), 2) if z[i] > 0.05 else None,
            predicted_z_m=round(float(z[i]), 4),
            depth_agrees=agrees,
        )
    angle, baseline = max((a, d) for i, j, a, d in pairs if inside[i] and inside[j])
    return dict(
        usable=True,
        xyz=xyz.round(4).tolist(),
        parallax_deg=round(float(angle), 2),
        baseline_m=round(float(baseline), 3),
        views=views,
    )
