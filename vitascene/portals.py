"""Connectivity evidence for metric floor plans. Never writes back a physical opening."""

import numpy as np

EPS = 1e-6


def _intersects(a, b, margin=EPS):
    return all(min(a[j + 3], b[j + 3]) - max(a[j], b[j]) > margin for j in range(3))


def _hits_cut(p, q, hole):
    """Clip the wall-interior chord against a cut, including its boundary."""
    start, end = 0.0, 1.0
    for j, d in enumerate(q - p):
        if abs(d) <= EPS:
            if not hole[j] - EPS <= p[j] <= hole[j + 3] + EPS:
                return False
            continue
        a, b = (hole[j] - p[j]) / d, (hole[j + 3] - p[j]) / d
        start, end = max(start, min(a, b)), min(end, max(a, b))
    return start <= end + EPS


def _occupied(box, holes, eyes):
    """Never recommend extending across an opening or a tracked short chord."""
    if any(_intersects(box, hole) for hole in holes):
        return True
    if not len(eyes):
        return False
    lo, hi = np.asarray(box).reshape(2, 3)
    if ((eyes >= lo) & (eyes <= hi)).all(1).any():
        return True
    p, q = eyes[:-1], eyes[1:]
    near = (np.maximum(p, q) >= lo) & (np.minimum(p, q) <= hi)
    short = np.linalg.norm(p - q, axis=1) <= 0.8 + EPS
    return any(_hits_cut(p[i], q[i], box) for i in np.flatnonzero(near.all(1) & short))


def crossings(eyes, u, at, lo, hi):
    """Short trajectory chords only. Require clean approach and departure across the plane."""
    if eyes is None:
        return
    eyes = np.asarray(eyes, dtype=float)
    n = 1 - u
    for i, (a, b) in enumerate(zip(eyes[:-1], eyes[1:], strict=True)):
        if (a[n] < at) == (b[n] < at) or np.linalg.norm(a - b) > 0.8:
            continue
        t = (at - a[n]) / (b[n] - a[n])
        along = float(a[u] + (b[u] - a[u]) * t)
        if not lo <= along <= hi:
            continue
        local = eyes[max(0, i - 2) : i + 4]
        if (np.linalg.norm(np.diff(local, axis=0), axis=1) > 0.8).any():
            local = eyes[i : i + 2]
        direction = 1 if b[n] > a[n] else -1
        k = 1 if len(local) == 2 else min(i + 1, 3)
        signed = direction * (local[:, n] - at)
        if signed[:k].min() <= -0.06 and signed[k:].max() >= 0.06:
            yield dict(
                frames=[i, i + 1],
                along_m=round(along, 3),
                eye_z_m=round(float(a[2] + t * (b[2] - a[2])), 3),
            )


def wall_runs(scene, z):
    return [
        (group["id"], i, b[:6])
        for group in scene["objects"]
        if group["role"] == "wall"
        for i, b in enumerate(group.get("boxes", ()))
        if b[2] <= z + 0.15 and b[5] >= z + 1.6
    ]


def bridge(op, rect, runs, z, eyes):
    """Only fill measured positive seams between two unique jambs of one host.

    A pose through an undeclared span, a window, or a single end is insufficient.
    The barrier belongs only to the 2D flood fill. All geometry keeps using rect.
    """
    if (
        op["kind"] not in ("door", "passage")
        or "box" in op
        or abs(op["center"][2] - z) > 0.08
        or op["height"] < 1.6
    ):
        return None
    u = int(op["axis"] == "y")
    n = 1 - u
    lo, hi = rect[u], rect[u + 2]
    at = op["center"][n]
    # Per-end tolerance in metres, limited by opening width and actual wall thickness.
    sides = [[], []]
    for group, idx, b in runs:
        if min(b[n + 3], rect[n + 2]) <= max(b[n], rect[n]):
            continue
        if min(hi, b[u + 3]) > max(lo, b[u]) + 1e-6:
            return None  # a different wall or a partial solid obstructs the aperture
        if not b[n] <= at <= b[n + 3] or (op.get("wall") and group != op["wall"]):
            continue
        thick = b[n + 3] - b[n]
        if (
            op["depth"] > thick + 0.10
            or b[u + 3] - b[u] <= thick
            or abs((b[n] + b[n + 3]) / 2 - at) > 0.02 + 1e-6
        ):
            continue
        for k, gap in enumerate((lo - b[u + 3], b[u] - hi)):
            if -1e-6 <= gap <= min(0.05, 0.06 * (hi - lo), 0.5 * thick) + 1e-6:
                sides[k].append((group, idx, b, gap))
    if any(len(rows) != 1 for rows in sides):
        return None
    (host, i, a, left), (host2, j, b, right) = [rows[0] for rows in sides]
    if host != host2 or i == j or max(abs(a[k] - b[k]) for k in (n, n + 3)) > 0.02 + 1e-6:
        return None
    hits = [
        p["frames"]
        for p in crossings(eyes, u, at, lo, hi)
        if z + 0.1 < p["eye_z_m"] < min(a[5], b[5], op["center"][2] + op["height"])
    ]
    if not hits:
        return None
    if not op.get("wall"):
        # For an omitted host ID, require tighter seams and an actual return trip.
        if max(left, right) > 0.03 + 1e-6 or not any(
            j0 - i0 >= 4 and (eyes[i0][n] < at) != (eyes[j0][n] < at) for i0, _ in hits for j0, _ in hits
        ):
            return None
    bounds = list(rect)
    bounds[u], bounds[u + 2] = a[u + 3], b[u]
    return dict(
        wall=host,
        inferred_host=not bool(op.get("wall")),
        barrier_bounds=bounds,
        jamb_boxes=[i, j],
        gap_m=[round(left, 5), round(right, 5)],
        span_m=round(b[u] - a[u + 3], 5),
        crossing_frames=hits,
    )


def thresholds(runs, eyes, z):
    """Traversed gaps between collinear jambs or two wall returns. Review only.

    In the latter case the two runs need not extend in the same direction.
    Never extrapolate a wall across the gap or assume a door from a trajectory.
    """
    if eyes is None or not len(eyes):
        return

    def axis(b):
        return int(b[4] - b[1] > b[3] - b[0])

    for group, i, a in runs:
        for u in (0, 1):
            n = 1 - u
            stop = a[u + 3]
            ends = []
            for other, j, b in runs:
                if b[u] <= stop or b[u] > stop + 1.70:
                    continue
                if axis(a) == axis(b) == u:
                    at = (a[n] + a[n + 3]) / 2
                    if not b[n] <= at <= b[n + 3]:
                        continue
                    kind = "collinear"
                elif axis(a) == axis(b) == n:
                    delta, p, q = min(
                        (abs(p - q), p, q) for p in (a[n], a[n + 3]) for q in (b[n], b[n + 3])
                    )
                    if delta > 0.15 or min(a[n + 3] - a[n], b[n + 3] - b[n]) < 0.5:
                        continue
                    at = (p + q) / 2
                    kind = "returns"
                else:
                    continue
                ends.append((b[u], at, kind, other, j))
            if not ends:
                continue
            end, at, kind, other, j = min(ends)
            if not 0.40 <= end - stop <= 1.70:
                continue
            if any(
                c[n] <= at <= c[n + 3] and min(end, c[u + 3]) - max(stop, c[u]) > 0.01
                for _, _, c in runs
            ):
                continue
            path = next(
                (p for p in crossings(eyes, u, at, stop, end) if z + 0.05 < p["eye_z_m"] < z + 2.4), None
            )
            if path:
                yield dict(
                    plane=None,
                    axis="xy"[u],
                    at_m=round(at, 4),
                    span_m=[stop, end],
                    path=path,
                    frames=path["frames"],
                    jamb=f"{group}/boxes/{i}",
                    other_jamb=f"{other}/boxes/{j}",
                    arrangement=kind,
                )
