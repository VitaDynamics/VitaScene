"""Near-field horizontal observations in a calibrated, Z-up frame."""

import numpy as np

from ..floors import PITCH


def _cells(scan, i, uv, z, dynamic, radius):
    depth = scan.z[i]
    valid = scan.valid[i] & (depth >= 0.25) & (depth <= 6.0)
    if dynamic is not None:
        valid &= ~dynamic[i]
    # The centre and both endpoints of each tangent must be static and measured.
    keep = valid[1:-1, 1:-1] & valid[1:-1, :-2] & valid[1:-1, 2:] & valid[:-2, 1:-1] & valid[2:, 1:-1]
    eye = scan.eyes[i]
    rays = scan.poses[i, :3, :3] @ np.linalg.inv(scan.K[i])
    offsets = uv @ rays.T
    offsets *= np.where(valid, depth, 0)[..., None]
    keep &= np.abs(offsets[1:-1, 1:-1, 2] + eye[2] - z) <= 0.06
    if keep.sum() < 4:
        return ()
    p = offsets[1:-1, 1:-1][keep]
    u = offsets[1:-1, 2:][keep] - offsets[1:-1, :-2][keep]
    v = offsets[2:, 1:-1][keep] - offsets[:-2, 1:-1][keep]
    normal = np.cross(u, v)
    flat = (
        (np.abs(normal[:, 2]) > 0.90 * np.linalg.norm(normal, axis=1))
        & (np.linalg.norm(u, axis=1) < 0.18)
        & (np.linalg.norm(v, axis=1) < 0.18)
        & (np.linalg.norm(p, axis=1) <= radius)
    )
    ij = np.floor((p[flat, :2] + eye[:2]) / PITCH).astype(np.int64)
    cells, counts = np.unique(ij, axis=0, return_counts=True)
    return cells[counts >= 4]


def floor_points(scan, z=0.0, *, dynamic=None, radius=3.0):
    """Return measured 9 cm cell centres and two separated witness frames per cell.

    A frame votes once per cell. Require three votes and a 50 cm baseline on
    one horizontal axis. No slab, room or reachability is inferred here.
    """
    if dynamic is not None and (dynamic.shape != scan.z.shape or dynamic.dtype != bool):
        raise ValueError("Expected a boolean dynamic mask aligned with scan.z")
    if scan.n < 3:
        return np.empty((0, 2)), []
    uv = np.ones((scan.height, scan.width, 3))
    uv[..., 1], uv[..., 0] = np.ogrid[: scan.height, : scan.width]
    # Keep four extrema per observed cell, independent of trajectory length.
    votes = {}
    for i in range(scan.n):
        x_view = (scan.eyes[i, 0], i)
        y_view = (scan.eyes[i, 1], i)
        initial = (0, x_view, x_view, y_view, y_view)
        for key in map(tuple, _cells(scan, i, uv, z, dynamic, radius)):
            count, west, east, south, north = votes.get(key, initial)
            votes[key] = (
                count + 1,
                min(west, x_view),
                max(east, x_view),
                min(south, y_view),
                max(north, y_view),
            )
    cells, witnesses = [], []
    for key, (count, west, east, south, north) in sorted(votes.items()):
        if count < 3:
            continue
        lo, hi = (west, east) if east[0] - west[0] >= north[0] - south[0] else (south, north)
        if hi[0] - lo[0] >= 0.50:
            cells.append(key)
            witnesses.append([lo[1], hi[1]])
    return (np.asarray(cells, float).reshape(-1, 2) + 0.5) * PITCH, witnesses
