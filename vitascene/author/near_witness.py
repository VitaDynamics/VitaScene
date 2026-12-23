"""Suggest independent near views for structure measurements. Never open or cite a frame."""

import numpy as np

RADIUS = 4.0
BASELINE = 0.20


def _static(scan, f, x, y):
    # The caller supplies survey.static, whose valid mask already excludes dynamic pixels.
    ok = scan.valid[f, y, x] & np.isfinite(scan.z[f, y, x]) & (scan.z[f, y, x] >= 0.25)
    dynamic = getattr(scan, "dynamic", None)
    if dynamic is not None:
        ok &= ~dynamic[f, y, x]
    return ok


def _sources(scan, measurements, seen, projection):
    """Verify that each rounded world point maps back to its measured static source ray."""
    unique = {}
    for f, x, y, xyz in measurements:
        if xyz is None or f not in seen or not 0 <= f < scan.n:
            continue
        if not 0 <= x < scan.width or not 0 <= y < scan.height:
            continue
        unique[f, x, y] = xyz
    if not unique:
        return None
    pixels = np.array(list(unique), dtype=int)
    xyz = np.asarray(list(unique.values()), dtype=float)
    f, x, y = pixels.T
    src = np.einsum("nij,nj->ni", projection[f], xyz - scan.eyes[f])
    valid = _static(scan, f, x, y) & np.isfinite(src).all(1) & (src[:, 2] > 0)
    valid &= abs(src[:, 2] - scan.z[f, y, x]) <= 0.002
    valid &= (abs(src[:, :2] - pixels[:, 1:] * src[:, 2:]) <= 0.75 * src[:, 2:]).all(1)
    return (pixels[valid], xyz[valid]) if valid.any() else None


def _project(scan, projection, pixels, xyz):
    """Return sparse point/target pairs. Reject silhouettes, mixed depth, and grazing errors."""
    delta = xyz[None] - scan.eyes[:, None]
    distance = np.linalg.norm(delta, axis=2)
    baseline = np.linalg.norm(scan.eyes[:, None, :2] - scan.eyes[pixels[:, 0], :2], axis=2)
    f, j = np.nonzero((distance <= RADIUS) & (baseline >= BASELINE))
    q = np.einsum("nij,nj->ni", projection[f], delta[f, j])
    u, v, z = q.T
    # Reserve a one-pixel border for a cross of static, consistent depth samples.
    ok = (z >= 0.25) & (u >= z) & (u <= (scan.width - 2) * z) & (v >= z) & (v <= (scan.height - 2) * z)
    f, j, z = f[ok], j[ok], z[ok]
    x, y = np.rint(q[ok, :2] / z[:, None]).astype(int).T
    depth = scan.z[f, y, x]
    error = abs(depth - z)
    # Bound the residual along the actual ray as well as in camera Z.
    limit = np.clip(0.04 * z, 0.035, 0.135)
    keep = _static(scan, f, x, y) & (error <= limit) & (error * distance[f, j] <= 0.135 * z)
    depth = np.where(keep, depth, 0.0)
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        keep &= _static(scan, f, x + dx, y + dy)
        keep &= abs(scan.z[f, y + dy, x + dx] - depth) <= np.maximum(0.025, 0.035 * depth)
    return f[keep], j[keep], x[keep], y[keep], distance[f, j][keep], error[keep]


def summarize(scan, measurements, seen):
    """Summarize unique source pixels against a calibrated, dynamically masked survey.

    near_confirmed includes far source pixels confirmed from an independent nearby camera.
    Only new coverage beyond already opened views can generate an inspect_only suggestion.
    A depth agreement alone establishes neither object identity nor architectural meaning.
    """
    if not measurements or not all(hasattr(scan, k) for k in ("K", "poses", "eyes", "valid", "z")):
        return {}
    # VitaScene scans use aligned pinhole images. Do not project raw distorted imagery as pinhole.
    if not getattr(scan, "undistorted", False) and any(
        np.any(getattr(scan, k, None))
        for k in ("distortion", "dist_coeffs", "distCoeffs", "distortion_coefficients")
    ):
        return {}
    projection = scan.K @ np.linalg.inv(scan.poses[:, :3, :3])
    sources = _sources(scan, measurements, seen, projection)
    if sources is None:
        return {}
    pixels, xyz = sources
    far = np.linalg.norm(xyz - scan.eyes[pixels[:, 0]], axis=1) > RADIUS
    f, j, x, y, distance, error = _project(scan, projection, pixels, xyz)
    covered = np.zeros(len(pixels), dtype=bool)
    covered[j] = True
    already = np.zeros_like(covered)
    already[j[np.isin(f, list(seen))]] = True
    suggestions = []
    # Greedily cover different unresolved points. Prefer a close, low-residual view on ties.
    keep = ~already[j]
    for _ in range(2):
        if not keep.any():
            break
        votes = np.bincount(f[keep], minlength=scan.n)
        cost = distance + error * 10
        costs = np.bincount(f[keep], weights=cost[keep], minlength=scan.n)
        tied = np.flatnonzero(votes == votes.max())
        best = int(tied[costs[tied].argmin()])
        ids = np.flatnonzero(keep & (f == best))
        sample = ids[cost[ids].argmin()]
        suggestions.append(
            dict(
                frame=best,
                supports=len(ids),
                source=pixels[j[sample]].tolist(),
                uv=[int(x[sample]), int(y[sample])],
            )
        )
        keep &= ~np.isin(j, j[ids])
        keep &= np.linalg.norm(scan.eyes[f, :2] - scan.eyes[best, :2], axis=1) >= BASELINE
    return dict(
        valid=len(pixels),
        near_confirmed=int(covered.sum()),
        seen_confirmed=int(already.sum()),
        far=int(far.sum()),
        far_unconfirmed=int((far & ~covered).sum()),
        inspect_only=suggestions,
    )
