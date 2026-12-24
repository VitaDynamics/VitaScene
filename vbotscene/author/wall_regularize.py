"""Conservative Manhattan coordinates for measured faces. No changes to coverage or class."""

from itertools import combinations

import numpy as np

_MAX_SLOPE = np.tan(np.deg2rad(6.0))


def _fit(points, pitch, u, span, z, raw):
    """Balance tangent columns, not point counts. A thick or busy patch gets one vote."""
    n = 1 - u
    band = points[
        (points[:, u] >= span[0])
        & (points[:, u] <= span[1])
        & (points[:, 2] >= z[0] - 0.5 * pitch)
        & (points[:, 2] <= z[1] + 0.5 * pitch)
        & (abs(points[:, n] - raw) <= min(0.18, max(0.08, 1.7 * pitch)))
    ]
    if len(band) < 12:
        return raw, 0.0, "sparse"
    # Separate two resolved modes, but adjacent occupied layers on the voxel
    # lattice alone are not proof of a second surface.
    depths = np.sort(band[:, n])
    inset = len(depths) // 5
    gaps = np.diff(depths[inset:-inset])
    step = (depths - depths[0]) / pitch
    lattice = np.allclose(step, np.rint(step), atol=1e-6)
    if gaps.max() > max(0.025, 1.1 * pitch if lattice else 0):
        return raw, 0.0, "depth_layers"
    low = band[band[:, 2] < z[0] + 0.33 * (z[1] - z[0]), n]
    high = band[band[:, 2] > z[1] - 0.33 * (z[1] - z[0]), n]
    if min(len(low), len(high)) >= 8 and abs(low.mean() - high.mean()) > max(0.045, 0.8 * pitch):
        return raw, 0.0, "depth_layers"

    # Keep the pairwise slope calculation bounded even for a long partition.
    width = max(pitch, (span[1] - span[0]) / 48)
    bins = np.floor((band[:, u] - span[0]) / width).astype(int)
    order = bins.argsort()
    centers = []
    for c in np.split(band[order], np.flatnonzero(np.diff(bins[order])) + 1):
        if len(c) < 3 or np.ptp(c[:, 2]) < 0.28:
            continue
        # A median alone would move a well-supported face halfway between
        # two voxel bands all the way to one of their centres.
        trim = len(c) // 8
        depth = np.sort(c[:, n])[trim : len(c) - trim].mean()
        centers.append((np.median(c[:, u]), depth))
    if len(centers) < 4:
        return raw, 0.0, "sparse"
    x, y = np.array(centers).T
    if np.ptp(x) < 0.35 * (span[1] - span[0]):
        return raw, 0.0, "sparse"
    i, j = np.nonzero(x[:, None] - x > 0.35 * np.ptp(x))
    slope = np.median((y[i] - y[j]) / (x[i] - x[j]))
    if abs(slope) > _MAX_SLOPE or abs(slope) * np.ptp(x) > 0.18:
        return raw, 0.0, "oblique"
    offsets = y - slope * (x - sum(span) / 2)
    fit = np.median(offsets)
    if abs(fit - raw) > min(0.065, 0.75 * pitch) or np.median(abs(offsets - fit)) > 0.65 * pitch:
        return raw, 0.0, "unstable"
    return float(fit), float(slope), None


def regularize(planes, points, pitch):
    """Return face ID -> coordinate suggestion. A common family never fills a gap.

    With no stable sample set only the input geometry can support alignment.
    A sparse or ambiguous sample set is not permission to pull a face to its neighbour.
    """
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Expected a positive metric pitch")
    if points is not None:
        points = np.asarray(points, dtype=float).reshape(-1, 3)
    spans, heights, axes, sides, estimates, slopes, result = {}, {}, {}, {}, {}, {}, {}
    for pid, p in sorted(planes.items()):
        a, b = p["start"], p["end"]
        u = axes[pid] = int(p["axis"] == "y")
        n = 1 - u
        spans[pid] = sorted([a[u], b[u]])
        heights[pid] = p.get("z_range_m", [0.12, 2.45])
        normal = p["normal"]
        sides[pid] = np.sign(normal[n])
        raw = float((a[n] + b[n]) / 2)
        row = result[pid] = dict(raw_m=raw, at_m=raw, family=pid, status="plain")
        value, slope, reason = raw, 0.0, None
        if (
            not normal[n]
            or abs(normal[u]) > _MAX_SLOPE * abs(normal[n])
            or abs(a[n] - b[n]) > _MAX_SLOPE * abs(a[u] - b[u])
        ):
            reason = "oblique"
        elif points is not None:
            value, slope, reason = _fit(points, pitch, u, spans[pid], heights[pid], raw)
        if reason:
            row.update(status="layered" if reason == "depth_layers" else "uncertain", reason=reason)
        estimates[pid] = value
        slopes[pid] = slope

    # First protect coexisting depths, partial-height returns and opposite sides.
    # Even a pair of nearly coincident planes can represent two different layers.
    near = min(0.08, pitch)
    gap_limit = min(0.36, 3 * pitch)
    join = min(0.025, 0.5 * pitch)
    pairs = {}
    for a, b in combinations(result, 2):
        if axes[a] != axes[b]:
            continue
        gap = max(spans[a][0], spans[b][0]) - min(spans[a][1], spans[b][1])
        delta = abs(result[a]["raw_m"] - result[b]["raw_m"])
        if gap > gap_limit or delta > max(0.16, 2.5 * pitch):
            continue
        dz = max(abs(s - t) for s, t in zip(heights[a], heights[b], strict=True))
        change = abs(estimates[a] - estimates[b])
        # A small yaw can move the two midpoints apart. Compare both estimates
        # at the join as well, so a measured step is not treated as drift.
        seam = max(spans[a][0], spans[b][0]) - gap / 2
        da, db = (estimates[k] + slopes[k] * (seam - sum(spans[k]) / 2) for k in (a, b))
        if (
            sides[a] != sides[b]
            or dz > 0.35
            or (gap < -pitch and delta > join)
            or (delta <= near and (change > near or abs(da - db) > join))
        ):
            for key in (a, b):
                if result[key]["status"] == "plain":
                    result[key].update(status="layered", reason="distinct_faces")
            continue
        if delta > near or abs(slopes[a] - slopes[b]) > 0.05:
            continue
        # A transverse face ending between these fragments can be a short return.
        lo, hi = sorted((spans[a], spans[b]))
        if gap >= 0 and any(
            axes[k] != axes[a]
            and lo[1] - 0.01 <= p["raw_m"] <= hi[0] + 0.01
            and spans[k][0] - near <= estimates[a] <= spans[k][1] + near
            for k, p in result.items()
        ):
            continue
        pairs[a, b] = (change, delta, gap)

    # Complete linkage prevents a sequence of individually plausible snaps
    # from accumulating drift. Break ties by ID, independent of input order.
    families = {k: {k} for k, row in result.items() if row["status"] == "plain"}
    for a, b in sorted(pairs, key=pairs.get):
        if a not in families or b not in families or families[a] is families[b]:
            continue
        if all(tuple(sorted((i, j))) in pairs for i in families[a] for j in families[b]):
            group = families[a] | families[b]
            for key in group:
                families[key] = group
    for key, group in families.items():
        at = float(np.median([estimates[k] for k in group]))
        if len(group) > 1 or abs(at - result[key]["raw_m"]) > 0.005:
            result[key].update(family=min(group), at_m=round(at, 4), status="regularized")
    return result


def _view_errors(scan, plane, raw, fit):
    """Compare identical depth returns on a staggered grid between the survey slices."""
    u = int(plane["axis"] == "y")
    n = 1 - u
    side = plane["normal"][n]
    mid = (raw + fit) / 2
    z0, z1 = plane["z_range_m"]
    levels = [h for h in (0.50, 1.0, 1.4, 1.8, 2.2) if z0 - scan.pitch / 2 <= h <= z1 + scan.pitch / 2]
    t = np.arange(plane["start"][u] + 0.75 * scan.pitch, plane["end"][u], scan.pitch)
    if not levels or not len(t):
        return []
    xyz = np.full((len(t), len(levels), 3), mid)
    xyz[:, :, u] = t[:, None]
    xyz[:, :, 2] = levels
    xyz = xyz.reshape(-1, 3)
    cells = {}
    for i, eye in enumerate(scan.eyes):
        distance = (eye[n] - mid) * side
        if not 0 < distance <= 4:
            continue
        offset = xyz - eye
        r = np.linalg.norm(offset, axis=1)
        cam = offset @ scan.poses[i, :3, :3]
        j = np.flatnonzero((r <= 4) & (distance > 0.4 * r) & (cam[:, 2] > 0.20))
        if not len(j):
            continue
        uv = np.rint((cam[j] @ scan.K[i].T)[:, :2] / cam[j, 2:]).astype(int)
        inside = (uv >= 2).all(1) & (uv < [scan.width - 2, scan.height - 2]).all(1)
        x, y = uv[inside].T
        depth = scan.z[i, y, x]
        valid = (
            scan.valid[i, y, x]
            & (depth >= 0.25)
            & (depth <= 6)
            & (abs(depth - cam[j[inside], 2]) <= 0.135)
        )
        if valid.sum() < 4:
            continue
        rays = np.c_[x[valid], y[valid], np.ones(valid.sum())] @ np.linalg.inv(scan.K[i]).T
        pos = eye[n] + depth[valid] * (rays @ scan.poses[i, n, :3])
        key = tuple(np.floor(eye[:2] / 0.25))
        if key not in cells or len(pos) > len(cells[key][1]):
            cells[key] = (i, pos)
    return list(cells.values())


def verified(planes, points, scan):
    """Changing the fallback coordinate requires agreement from distinct camera neighbourhoods."""
    rows = regularize(planes, points, scan.pitch)
    failed = set()
    for key, row in rows.items():
        if row["status"] != "regularized" or row["raw_m"] == row["at_m"]:
            continue
        raw, fit = row["raw_m"], row["at_m"]
        views = _view_errors(scan, planes[key], raw, fit)
        ids = [i for i, _ in views]
        ok = False
        row.update(proposed_m=fit, view_cells=len(views))
        if len(ids) >= 3 and np.ptp(scan.eyes[ids, :2], axis=0).max() >= 0.5:
            errors = np.array([[np.median(abs(values - p)) for p in (raw, fit)] for _, values in views])
            gains = errors[:, 0] - errors[:, 1]
            row["median_gain_m"] = round(float(np.median(gains)), 5)
            ok = (
                np.median(gains) >= 0.005
                and (gains > 0.002).mean() >= 0.60
                and np.quantile(gains, 0.20) >= -0.005
            )
        if not ok:
            failed.add(row["family"])
    for key, row in rows.items():
        if row["family"] in failed:
            row.update(at_m=row["raw_m"], family=key, status="plain", reason="retain_measured")
    return rows
