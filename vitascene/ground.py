"""Estimate one rigid ground frame for a calibrated, approximately Z-up scan."""

import numpy as np

from .scan import Scan

_CELL = 0.15  # m, independent horizontal surface samples


def _observations(scan: Scan):
    """One lower-surface observation per frame, with its supporting footprint."""
    step = max(1, scan.width // 120)
    r = max(1, step // 2)
    rays = scan.poses[:, :3, :3] @ np.linalg.inv(scan.K)
    for i, eye in enumerate(scan.eyes):
        valid = scan.valid[i]
        y, x = np.nonzero(valid[r:-r:step, r:-r:step])
        x, y = x * step + r, y * step + r
        ok = valid[y, x - r] & valid[y, x + r] & valid[y - r, x] & valid[y + r, x]
        x, y = x[ok], y[ok]

        def xyz(u, v, index=i):
            return (np.c_[u, v, np.ones(len(u))] @ rays[index].T) * scan.z[index, v, u, None]

        p = xyz(x, y)
        near = (p[:, 2] < -0.20) & (np.sum(p**2, axis=1) < 6.0**2)
        x, y, p = x[near], y[near], p[near]
        normal = np.cross(xyz(x + r, y) - xyz(x - r, y), xyz(x, y + r) - xyz(x, y - r))
        flat = np.abs(normal[:, 2]) > 0.95 * np.linalg.norm(normal, axis=1)
        points = p[flat] + eye
        if len(points) < 24:
            continue
        # Discard isolated low outliers and let a lower, partly occluded floor
        # compete with large horizontal surfaces such as seats or tables.
        z = points[:, 2]
        band = np.abs(z - np.quantile(z, 0.2, method="nearest")) <= 0.08
        cells, ids = np.unique(
            np.floor(points[band, :2] / _CELL).astype(np.int64), axis=0, return_index=True
        )
        if len(cells) >= 6 and band.sum() >= 16:
            n = normal[flat][band]
            slope = np.median(-n[:, :2] / n[:, 2:3], axis=0)
            yield i, float(np.median(z[band])), cells, points[band][ids], slope


def _candidates(scan, observations):
    """Separate disconnected height bands, never infer stairs from drift alone."""
    ordered = sorted(observations, key=lambda item: item[1])
    cuts = np.flatnonzero(np.diff([item[1] for item in ordered]) > 0.14) + 1
    for ids in np.split(np.arange(len(ordered)), cuts):
        frames, levels, cells, samples, slopes = zip(*(ordered[k] for k in ids), strict=True)
        eyes = scan.eyes[list(frames)]
        # Equal votes from distinct camera locations avoid overweighting
        # slow turns, stationary frames and repeated passes over one spot.
        _, bins = np.unique(np.floor(eyes[:, :2] / 0.30), axis=0, return_inverse=True)
        z = np.array(levels)
        bins = bins.ravel()
        sites = np.array([np.median(z[bins == b]) for b in np.unique(bins)])
        center = float(np.median(sites))
        footprint = np.unique(np.vstack(cells), axis=0)
        area = len(footprint) * _CELL**2
        # A long, narrow ledge can cover many cells along one axis.
        minor_variance = np.linalg.eigvalsh(np.cov(footprint.T))[0]
        spread = float(1.4826 * np.median(np.abs(sites - center)))
        candidate = {
            "z_m": center,
            "spread_m": spread,
            "p10_p90_m": np.quantile(z, [0.1, 0.9]).tolist(),
            "frames": len(frames),
            "camera_sites": len(sites),
            "footprint_m2": round(area, 3),
            "minor_axis_std_m": float(_CELL * np.sqrt(max(0.0, minor_variance))),
            "median_camera_clearance_m": float(np.median(eyes[:, 2] - z)),
        }
        yield candidate, samples, slopes


def _plane(samples, slopes):
    """Fit Z on measured XY, with equal leverage per occupied XY cell.

    A global gradient can also be produced by multiple horizontal terraces.
    Check local tangents independently of the spread of the global fit.
    """
    points = np.vstack(samples)
    cells = np.floor(points[:, :2] / _CELL)
    _, bins, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    weights = (1 / np.sqrt(counts[bins.ravel()]))[:, None]
    A = np.c_[points[:, :2], np.ones(len(points))]
    z = points[:, 2]
    keep = np.ones(len(z), dtype=bool)
    for _ in range(6):
        abc, _, rank, _ = np.linalg.lstsq(
            A[keep] * weights[keep], z[keep] * weights[keep, 0], rcond=None
        )
        if rank != 3:
            return None, {"reason": "degenerate_support"}
        residual = z - A @ abc
        sigma = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        mask = np.abs(residual) <= max(0.03, 2.5 * sigma)
        if np.array_equal(keep, mask):
            break
        keep = mask
    normal = np.array([-abc[0], -abc[1], 1.0])
    normal /= np.linalg.norm(normal)
    angle = float(np.degrees(np.arccos(normal[2])))
    tangent = np.median(slopes, axis=0)
    error = float(np.degrees(np.arctan(np.linalg.norm(tangent - abc[:2]))))
    before = float(np.ptp(np.quantile(z, [0.1, 0.9])))
    after = float(np.ptp(np.quantile(residual * normal[2], [0.1, 0.9])))
    support = float(np.mean(np.abs(residual) <= 0.04))
    # A sparsely viewed secondary level may contribute too few points to
    # change the cloud quantiles. Give every supporting view a separate vote.
    offsets = np.cumsum([len(p) for p in samples])[:-1]
    frame_residual = np.array([np.median(v) for v in np.split(residual * normal[2], offsets)])
    distant = np.abs(frame_residual) > 0.065
    consistent = float(np.mean(np.asarray(slopes) @ abc[:2] > 0))
    report = dict(
        coefficients_z_ax_by_c=abc.tolist(),
        normal=normal.tolist(),
        tilt_deg=angle,
        local_slope_error_deg=error,
        p90_minus_p10_before_m=before,
        p90_minus_p10_after_m=after,
        within_4cm=support,
        frame_residual_p10_p90_m=np.quantile(frame_residual, [0.1, 0.9]).tolist(),
        displaced_frames=int(distant.sum()),
        local_direction_agreement=consistent,
    )
    if not 1.0 <= angle <= 8.0:
        report["reason"] = "outside_tilt_range"
    elif distant.sum() >= max(3, len(samples) * 0.10):
        report["reason"] = "displaced_views"
    elif support < 0.85 or after > 0.08 or after > 0.55 * before:
        report["reason"] = "weak_consensus"
    elif error > 0.65 * angle or consistent < 0.70:
        report["reason"] = "local_tangents_disagree"
    else:
        # Shortest rotation mapping the measured unit normal onto world +Z.
        x, y, up = normal
        cross = np.array([[0.0, 0.0, -x], [0.0, 0.0, -y], [x, y, 0.0]])
        transform = np.eye(4)
        transform[:3, :3] += cross + (cross @ cross) / (1 + up)
        transform[2, 3] = -abc[2] * up
        report["reason"] = "supported"
        report["center_z_m"] = float(np.median(A @ abc))
        report["spread_m"] = float(1.4826 * np.median(np.abs(residual - np.median(residual))) * up)
        return transform, report
    return None, report


def normalize(scan: Scan) -> tuple[np.ndarray, dict]:
    """Return new_from_old and an evidence report, leaving the scan untouched.

    A single rigid transform preserves distances between all observed surfaces.
    Unsupported rotations fall back to one Z translation or identity.
    """
    transform = np.eye(4)
    observations = list(_observations(scan))
    groups = list(_candidates(scan, observations)) if observations else []
    groups.sort(key=lambda g: g[0]["camera_sites"] * g[0]["footprint_m2"], reverse=True)
    report = {
        "method": "low_horizontal_surfaces_by_camera_site",
        "applied": False,
        "rotation_applied": False,
        "plane": {"reason": "insufficient_support"},
        "floor_z_m": None,
        "spread_m": None,
        "reason": "insufficient_support",
        "frames": scan.n,
        "observed_frames": len(observations),
        "candidates": [group[0] for group in groups],
    }
    supported = [
        (c, samples, slopes)
        for c, samples, slopes in groups
        if c["frames"] >= max(3, scan.n * 0.1)
        and c["footprint_m2"] >= 0.50
        and c["camera_sites"] >= 2
        and c["minor_axis_std_m"] >= 0.10
    ]
    if supported:
        c, samples, slopes = supported[0]
        transform[2, 3] = -c["z_m"]
        span = c["p10_p90_m"][1] - c["p10_p90_m"][0]
        report.update(
            applied=True,
            floor_z_m=c["z_m"],
            spread_m=c["spread_m"],
            reason="broad_height_distribution" if span > 0.25 else "supported",
        )
        if len(supported) > 1:
            report["plane"]["reason"] = "multiple_levels"
        elif c["camera_sites"] >= 4 and c["minor_axis_std_m"] >= 0.35 and c["footprint_m2"] >= 3.0:
            aligned, plane = _plane(samples, slopes)
            report["plane"] = plane
            if aligned is not None:
                transform = aligned
                report.update(
                    rotation_applied=True,
                    method="rigid_ground_plane",
                    reason="supported",
                    floor_z_m=plane["center_z_m"],
                    spread_m=plane["spread_m"],
                )
    camera = scan.eyes @ transform[2, :3] + transform[2, 3]
    report["camera_z_min_median_max_m"] = [
        float(camera.min()),
        float(np.median(camera)),
        float(camera.max()),
    ]
    return transform, report
