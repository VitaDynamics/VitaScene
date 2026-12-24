"""Estimate the ascent of a visible flight from repeated stair riser faces.

Each measurement stays in the authoring world. Evidence in this module can
reject a direction or prompt another observation. It never edits the proposal.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .facing import facing_items

AXES = ("-Y", "+X", "+Y", "-X")


def _direction(delta):
    return ("+" if delta[np.argmax(abs(delta))] > 0 else "-") + "XY"[np.argmax(abs(delta))]


def flight_boxes(flight):
    """Construct a straight flight from the two edge midpoints, in ascending order."""
    a, b = np.asarray([flight["start"], flight["end"]], float)
    delta = b - a
    n, width = flight["steps"], flight["width"]
    if (
        not np.isfinite([a, b]).all()
        or np.count_nonzero(delta[:2]) != 1
        or delta[2] <= 0
        or width <= 0
        or type(n) is not int
        or not 2 <= n <= 64
    ):
        raise ValueError(
            "Use low and high edge midpoints on one X or Y line, positive width and 2 to 64 steps"
        )
    side = int(delta[0] != 0)
    points = np.linspace(a, b, n + 1)
    boxes = []
    for low, high in zip(points[:-1], points[1:], strict=True):
        left = np.minimum(low, high)
        right = np.maximum(low, high)
        left[2] = a[2]
        left[side] -= width / 2
        right[side] += width / 2
        boxes.append([*left.tolist(), *right.tolist(), flight["color"]])
    return boxes


def box_flights(scene):
    for g in scene["objects"]:
        if g["role"] not in ("other", "furniture") or not g.get("boxes"):
            continue
        b = np.array([v[:6] for v in g["boxes"]], float).reshape(-1, 2, 3)
        if "flight" in g:
            f = g["flight"]
            yield (
                g["id"],
                np.array([b[:, 0].min(0), b[:, 1].max(0)]),
                _direction(np.subtract(f["end"][:2], f["start"][:2])),
                list(range(len(b))),
            )
            continue
        # Legacy drafts can have a whole flight hidden among unrelated boxes.
        # Look for contiguous parallel strips with repeated rises, regardless of order.
        dims = b[:, 1] - b[:, 0]
        mid = b.mean(1)
        seen = set()
        for axis in (0, 1):
            side = 1 - axis
            strips = np.flatnonzero(
                (dims[:, axis] >= 0.07)
                & (dims[:, axis] <= 0.65)
                & (dims[:, side] >= 0.35)
                & (dims[:, side] > dims[:, axis] * 1.2)
            )
            for i in strips[np.argsort(b[strips, 1, 2])]:
                if i in seen:
                    continue
                similar = strips[
                    (np.max(abs(b[strips, :, side] - b[i, :, side]), axis=1) < 0.055)
                    & (abs(dims[strips, axis] - dims[i, axis]) < 0.05)
                ]
                seq = [int(i)]
                while True:
                    k = seq[-1]
                    rise = b[similar, 1, 2] - b[k, 1, 2]
                    step = mid[similar, axis] - mid[k, axis]
                    ok = (
                        (rise > 0.055)
                        & (rise < 0.40)
                        & (abs(abs(step) - 0.5 * (dims[similar, axis] + dims[k, axis])) < 0.035)
                    )
                    if len(seq) > 1:
                        ok &= (step * (mid[k, axis] - mid[seq[-2], axis]) > 0) & (
                            abs(rise - (b[k, 1, 2] - b[seq[-2], 1, 2])) < 0.06
                        )
                    candidates = [int(j) for j in similar[ok] if j not in seen]
                    if len(candidates) != 1:
                        break
                    seq.append(candidates[0])
                if len(seq) < 2:
                    continue
                if len(seq) == 2 and not any(
                    w in (g["id"] + " " + g.get("label", "")).lower()
                    for w in ("stair", "step", "楼梯", "台阶")
                ):
                    continue
                seen.update(seq)
                run = b[seq]
                yield (
                    g["id"] + "/boxes/" + str(seq[0]),
                    np.array([run[:, 0].min(0), run[:, 1].max(0)]),
                    _direction(mid[seq[-1], :2] - mid[i, :2]),
                    seq,
                )


def _flights(scene, assets):
    yield from box_flights(scene)
    for item in facing_items(scene, assets):
        if item.kind in ("stairs", "stairs_corner"):
            turn = item.data[-1]
            direction = AXES[(turn + item.front) % 4]
            if item.kind == "stairs_corner":
                direction += " then " + AXES[(turn + item.front + 1) % 4]
            yield item.key, item.bounds(turn), direction, []


def _facets(scan, lo, hi):
    """Sample valid, near-vertical patches with two local depth tangents."""
    chunks = []
    step = max(1, scan.width // 160)
    for i, mask in enumerate(scan.valid):
        y, x = np.nonzero(mask[2:-2:step, 2:-2:step])
        x = x * step + 2
        y = y * step + 2
        A = scan.poses[i, :3, :3] @ np.linalg.inv(scan.K[i])

        def xyz(u, v, i=i, A=A):
            return scan.eyes[i] + (np.c_[u, v, np.ones_like(u)] @ A.T) * scan.z[i, v, u, None]

        points = xyz(x, y)
        ok = (
            ((points >= lo) & (points <= hi)).all(1)
            & mask[y - 2, x]
            & mask[y + 2, x]
            & mask[y, x + 2]
            & mask[y, x - 2]
        )
        if not ok.any():
            continue
        x, y, points = x[ok], y[ok], points[ok]
        normal = np.cross(xyz(x + 2, y) - xyz(x - 2, y), xyz(x, y + 2) - xyz(x, y - 2))
        length = np.linalg.norm(normal, axis=1)
        for k in range(2):
            keep = (abs(normal[:, k]) > 0.90 * length) & (abs(points[:, k] - scan.eyes[i, k]) > 0.12)
            if keep.any():
                q = points[keep]
                sign = np.sign(q[:, k] - scan.eyes[i, k])
                chunks.append(np.c_[q, np.full(len(q), i), sign * (k + 1)])
    return np.vstack(chunks) if chunks else np.empty((0, 5))


@dataclass
class _Face:
    station: float
    z: float
    left: float
    right: float
    views: set


def _faces(points, axis):
    """Separate wall/rail contamination by narrow bins across each candidate riser."""
    if len(points) < 20:
        return
    coord = points[:, axis]
    origin = coord.min()
    bins = np.floor((coord - origin) / 0.01).astype(int)
    density = np.convolve(np.bincount(bins), np.ones(7), "full")[3 : 3 + bins.max() + 1]
    for _ in range(64):
        k = int(np.argmax(density))
        if density[k] < 20:
            break
        density[max(0, k - 8) : k + 9] = 0
        plane = points[abs(coord - (origin + (k + 0.5) * 0.01)) < 0.038]
        cells = np.floor(plane[:, 1 - axis] / 0.1).astype(int)
        idx = np.argsort(cells)
        slices = []
        for j in np.split(idx, np.flatnonzero(np.diff(cells[idx])) + 1):
            if len(j) < 5:
                continue
            z = plane[j, 2]
            low, mid, high = np.quantile(z, [0.09, 0.5, 0.91])
            if 0.024 < high - low < 0.275:
                slices.append((cells[j[0]], mid, j))
        start = 0
        for end in range(1, len(slices) + 1):
            if (
                end < len(slices)
                and slices[end][0] - slices[end - 1][0] <= 2
                and abs(slices[end][1] - slices[end - 1][1]) < 0.055
            ):
                continue
            band = slices[start:end]
            start = end
            if len(band) < 3:
                continue
            patch = plane[np.concatenate([s[2] for s in band])]
            left, right = np.quantile(patch[:, 1 - axis], [0.02, 0.98])
            if right - left < 0.27:
                continue
            ids, n = np.unique(patch[:, 3].astype(int), return_counts=True)
            yield _Face(
                float(np.median(patch[:, axis])),
                float(np.median(patch[:, 2])),
                float(left),
                float(right),
                set(ids[n >= 4].tolist()),
            )


def _sequences(faces, sign):
    """Prefer regularly spaced risers sharing a substantial lateral interval."""
    ordered = sorted(faces, key=lambda f: f.z)
    for a, b in combinations(ordered, 2):
        stride = sign * (b.station - a.station)
        rise = b.z - a.z
        if not (0.105 <= stride <= 0.52 and 0.065 <= rise <= 0.32):
            continue
        left, right = max(a.left, b.left), min(a.right, b.right)
        if right - left < 0.23:
            continue
        run = [a, b]
        for c in ordered:
            prev = run[-1]
            if (
                abs(c.z - prev.z - rise) > 0.052
                or abs(sign * (c.station - prev.station) - stride) > 0.04
            ):
                continue
            if min(c.right, right) - max(c.left, left) < 0.23:
                continue
            left, right = max(left, c.left), min(right, c.right)
            run.append(c)
        yield run, left, right


def stair_profile(scan, bounds, *, include_views=False):
    """Check all four directions. Return only supported flights, without extrapolating upper floors."""
    lo, hi = np.asarray(bounds, float).reshape(2, 3)
    if not np.isfinite([lo, hi]).all() or (hi <= lo).any() or (hi - lo > 12).any():
        raise ValueError("Choose a bounded stair region within 12 m per axis")
    p = _facets(scan, lo, hi)
    options = []
    for axis in range(2):
        for sign in (-1, 1):
            pts = p[p[:, 4] == sign * (axis + 1)]
            faces = list(_faces(pts, axis))
            runs = []
            for run, left, right in _sequences(faces, sign):
                # Each riser must be observed in the same two separated views.
                shared = sorted(set.intersection(*(f.views for f in run)))
                if len(shared) < 2:
                    continue
                eyes = scan.eyes[shared]
                distances = np.linalg.norm(eyes[:, None] - eyes, axis=2)
                i, j = np.unravel_index(np.argmax(distances), distances.shape)
                if distances[i, j] < 0.18:
                    continue
                rise = float(np.median(np.diff([f.z for f in run])))
                tread = abs(float(np.median(np.diff([f.station for f in run]))))
                row = dict(
                    ascent=("+" if sign > 0 else "-") + "XY"[axis],
                    risers=len(run),
                    frames=[shared[i], shared[j]],
                    shared_views=len(shared),
                    rise_m=round(rise, 3),
                    tread_m=round(tread, 3),
                    transverse_m=[
                        round(float(np.median([f.left for f in run])), 3),
                        round(float(np.median([f.right for f in run])), 3),
                    ],
                    face_position_height_m=[[round(f.station, 3), round(f.z, 3)] for f in run],
                )
                if include_views:
                    row["witness_frames"] = shared
                runs.append((len(run), len(shared), right - left, row))
            if runs:
                options.append(max(runs, key=lambda r: r[:3])[-1])
    options.sort(key=lambda v: (-v["risers"], -v["shared_views"]))
    reliable = bool(
        options and options[0]["risers"] >= 3 and not any(o["risers"] >= 3 for o in options[1:])
    )
    return dict(reliable=reliable, flights=options)


def _entrance_barriers(scene, run, base, key, treads):
    """Flag tall solid boxes across the foot of a flight, including solid railing proxies."""
    axis = int(run["ascent"][1] == "Y")
    side = 1 - axis
    start = run["face_position_height_m"][0][0]
    left, right = run["transverse_m"]
    found = []
    for g in scene["objects"]:
        if g["role"] not in ("furniture", "other"):
            continue
        for i, b in enumerate(g.get("boxes", [])):
            if key.split("/")[0] == g["id"] and i in treads:
                continue
            if (
                b[2] > base + 0.22
                or b[5] < base + 0.55
                or b[axis] > start + 0.24
                or b[axis + 3] < start - 0.28
            ):
                continue
            if min(b[side + 3], right) - max(b[side], left) > 0.75 * (right - left):
                found.append(f"{g['id']}/boxes/{i}")
    return found


def review_stairs(scene, scan, assets=None):
    """Block only a well-localized directional contradiction. Return ambiguous cases for review."""
    issues = []
    for key, bounds, direction, indices in _flights(scene, assets):
        if np.any(np.ptp(bounds, axis=0) > 10):
            issues.append(dict(key=key, authored=direction, blocking=False, status="split_long_flight"))
            continue
        lo, hi = bounds
        pad = np.array([0.62, 0.62, 0])
        profile = stair_profile(scan, [*(lo - pad), *(hi + pad)])
        candidate = next(iter(profile["flights"]), None)
        status = "unverified"
        details = {}
        if candidate:
            axis = int(candidate["ascent"][1] == "Y")
            a, b = candidate["transverse_m"]
            first = candidate["face_position_height_m"][0][1]
            stations = [q[0] for q in candidate["face_position_height_m"]]
            local = (
                min(b, hi[1 - axis]) - max(a, lo[1 - axis]) >= 0.16
                and min(max(stations), hi[axis]) - max(min(stations), lo[axis]) >= 0.20
                and first - lo[2] <= 0.35
            )
            if " then " in direction:
                status = "review_turning_flights"
            elif profile["reliable"] and local:
                status = "confirmed" if direction == candidate["ascent"] else "direction_conflict"
                if abs(first - lo[2] - candidate["rise_m"] / 2) < 0.08:
                    details["check_entry_barriers"] = _entrance_barriers(
                        scene, candidate, lo[2], key, indices
                    )
            elif direction == candidate["ascent"] and len(profile["flights"]) == 1:
                status = "limited_support"
            if (
                indices
                and direction == candidate["ascent"]
                and abs(first - lo[2] - candidate["rise_m"] / 2) < 0.08
            ):
                edge = lo[axis] if direction[0] == "+" else hi[axis]
                details["first_riser_offset_m"] = round(float(stations[0] - edge), 3)
                if abs(stations[0] - edge) > max(0.12, 0.6 * candidate["tread_m"]):
                    status = "check_entry_position"
        issues.append(
            dict(
                key=key,
                boxes=indices,
                authored=direction,
                blocking=status == "direction_conflict" or bool(details.get("check_entry_barriers")),
                status=status,
                **details,
                **profile,
            )
        )
    return dict(blockers=sum(row["blocking"] for row in issues), items=issues)
