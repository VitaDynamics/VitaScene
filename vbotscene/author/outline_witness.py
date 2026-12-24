"""Compare RGB parallax with the proposed supports, without issuing a contact vote."""

import numpy as np

from . import chroma_witness
from .item_surfaces import bounds
from .observation_coverage import BASELINE, TOL


def _ends(scan, i, hue, lo, hi):
    # Depth selects a seed. The outer edge itself may have no usable depth.
    inner = chroma_witness._photo(scan, i, hue)
    if inner is None:
        return {}
    y, x = np.nonzero(inner)
    if not len(y) or len(y) > 100_000:
        return {}
    xyz = chroma_witness._world(scan, i, np.c_[x, y])
    near = ((lo - TOL <= xyz) & (xyz <= hi + TOL)).all(axis=1)
    if near.sum() < 10:
        return {}
    mask = chroma_witness._photo(scan, i, hue, silhouette=True)
    if mask is None:
        return {}
    # Follow only the component with the strongest seed support. Do not
    # connect disjoint objects just because both match the requested colour.
    seeds = set(zip(y[near].tolist(), x[near].tolist(), strict=True))
    seen, best = set(), []
    score = 0
    for seed in sorted(seeds):
        if seed in seen:
            continue
        q = [seed]
        seen.add(seed)
        for v, u in q:
            if len(seen) > 65536:
                return {}
            for a, b in ((v - 1, u), (v + 1, u), (v, u - 1), (v, u + 1)):
                if 0 <= a < scan.height and 0 <= b < scan.width and mask[a, b] and (a, b) not in seen:
                    seen.add((a, b))
                    q.append((a, b))
        count = len(seeds.intersection(q))
        if count > score:
            best, score = q, count
    if score < len(seeds) * 0.60:
        return {}
    y, x = np.array(best).T
    bottom = int(y.max())
    if bottom >= scan.height - 2 or np.ptp(y) < 8:
        return {}
    strip = x[y >= bottom - max(1, round(scan.height / 90))]
    return {
        k: [int(u), bottom]
        for k, u in (("left", strip.min()), ("right", strip.max()))
        if 1 < u < scan.width - 2
    }


def triangulate(scan, pixels):
    """Refuse ill-conditioned, poorly reprojecting or unstable corner tracks."""
    if len(pixels) < 4:
        return None
    frames = sorted(pixels)
    eyes = scan.eyes[frames]
    uv = np.array([pixels[i] for i in frames])
    poses = scan.poses[frames, :3, :3]
    proj = scan.K[frames] @ poses.transpose(0, 2, 1)
    rays = np.linalg.solve(proj, np.c_[uv, np.ones(len(uv))][..., None])[..., 0]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    a = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    b = (a @ eyes[..., None])[..., 0]
    points = []
    for omit in range(-1, len(eyes)):
        use = np.arange(len(eyes)) != omit
        matrix = a[use].sum(0)
        xy = eyes[use, :2]
        separation = np.linalg.norm(xy[:, None] - xy[None, :], axis=2).max()
        if np.linalg.cond(matrix) > 500 or separation < BASELINE:
            return None
        points.append(np.linalg.solve(matrix, b[use].sum(0)))
    point = points[0]
    projected = (proj @ (point - eyes)[..., None])[..., 0]
    if np.any(projected[:, 2] < 0.25) or np.max(np.linalg.norm(point - eyes, axis=1)) > 4:
        return None
    error = np.linalg.norm(projected[:, :2] / projected[:, 2:] - uv, axis=1)
    rms = float(np.sqrt(np.mean(error**2)))
    spread = np.linalg.norm(np.array(points) - point, axis=1).max()
    if rms > max(2, scan.width / 200) or error.max() > max(4, scan.width / 100) or spread > 0.06:
        return None
    return dict(
        frames=frames,
        uv=uv.tolist(),
        xyz_m=point.round(4).tolist(),
        rms_px=round(rms, 2),
        max_shift_omitting_one_m=round(float(spread), 4),
    )


def report(scan, rows, option, frames):
    lead = option["lead"]
    load = dict(rows[lead]["item"], **option["changes"][lead])
    hue = chroma_witness._hue(load.get("color"))
    if hue is None or len(set(frames)) < 4 or not set(frames) <= set(rows[lead]["allowed"]):
        return {}
    lo, hi = bounds(load)
    tracks = {"left": {}, "right": {}}
    for i in sorted(set(frames)):
        for side, uv in _ends(scan, i, hue, lo, hi).items():
            tracks[side][i] = uv
    corners = {}
    for side, pixels in tracks.items():
        point = triangulate(scan, pixels)
        if point:
            corners[side] = point
    if not corners:
        return {}
    supports = {}
    for key, change in option["changes"].items():
        if key == lead:
            continue
        item = dict(rows[key]["item"], **change)
        supports[key] = np.array(bounds(item)).round(4).tolist()
    return dict(
        load=lead,
        rgb_lower_corners=corners,
        candidate_support_bounds_m=supports,
        note="Approximate RGB silhouette extrema. Check correspondence and perspective in the listed "
        "originals. Compare XYZ with the proposed supports and a position wholly behind them. "
        "Support bounds are model hypotheses. The camera cannot certify hidden contact.",
    )
