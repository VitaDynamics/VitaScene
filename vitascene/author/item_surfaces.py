"""Local depth witnesses for contested objects and support assemblies.

The geometry is a hypothesis. Only show paired, nearby parts of measured
surfaces to the model. Wall coincidences do not justify deleting a wall.
"""

from itertools import combinations

import numpy as np


def bounds(item):
    size = np.array(item["size"], float)
    if item["turn"] % 2:
        size[:2] = size[1::-1]
    lo = np.array(item["position"], float)
    lo[:2] -= size[:2] * 0.5
    return lo, lo + size


def possible_supports(item, retired):
    """Find prior, still-unresolved surfaces that could physically bear this item."""
    x, y, z = item["position"]
    if z < 0.08:
        return
    for uid, old in retired.items():
        candidate = old["item"]
        if old["reason"] != "unresolved" or item["uid"] == uid:
            continue
        lo, hi = bounds(candidate)
        if abs(hi[2] - z) <= 0.04 and lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]:
            yield uid


def support_edges(item, current, faces, eyes):
    """Explain a nearby table-edge miss. Never infer a contact from the bounding boxes."""
    pos = np.array(item["position"], dtype=float)
    if pos[2] <= 0.04 or not item.get("assembly"):
        return []
    low, high = bounds(item)
    radius = (high - low)[:2] / 2
    results = []
    for uid, host in current.items():
        if uid == item["uid"] or host.get("assembly") != item["assembly"]:
            continue
        lo, hi = bounds(host)
        if abs(hi[2] - pos[2]) > 0.04:
            continue
        miss = pos[:2] - np.clip(pos[:2], lo[:2], hi[:2])
        if not miss.any():
            return []
        if np.count_nonzero(miss) != 1 or (np.abs(miss) >= radius).any():
            continue
        axis = int(np.flatnonzero(miss)[0])
        sign = np.sign(miss[axis])
        for face in faces:
            if face["axis"] != "XY"[axis] or "coincident_wall" in face:
                continue
            i, j = face["witness"]
            plane = face["at"]
            if np.min(sign * (eyes[[i, j], axis] - plane)) <= 0:
                continue
            a, b = np.asarray(face["extent"])
            slope = 1 - axis
            if min(b[2], high[2]) - max(a[2], low[2]) < (high[2] - low[2]) * 0.35:
                continue
            if min(b[slope], high[slope]) - max(a[slope], low[slope]) < radius[slope] * 0.5:
                continue
            candidate = pos.copy()
            candidate[axis] = plane - sign * radius[axis]
            candidate[2] = hi[2]
            xy = candidate[:2]
            if min(np.minimum(xy - lo[:2], hi[:2] - xy)) < 0.01:
                continue
            if abs(candidate[axis] - pos[axis]) > min(0.20, radius[axis]):
                continue
            overlap = np.minimum(hi[:2], xy + radius) - np.maximum(lo[:2], xy - radius)
            results.append(
                dict(
                    host=uid,
                    top_xy=[lo[:2].round(4).tolist(), hi[:2].round(4).tolist()],
                    axis=face["axis"],
                    outside_m=round(float(abs(miss[axis])), 4),
                    face_m=plane,
                    witness=[i, j],
                    bottom_center=candidate.round(4).tolist(),
                    footprint_overlap=round(float(np.prod(overlap / (2 * radius))), 3),
                )
            )
    return results if len(results) == 1 else []


def observations(scan, frame):
    """Subsample static surface interiors, avoiding tangents across missing pixels."""
    i = frame
    ys, xs = np.mgrid[2 : scan.height - 2 : 4, 2 : scan.width - 2 : 4]
    x, y = xs.ravel(), ys.ravel()
    uv = [(x, y), (x - 2, y), (x + 2, y), (x, y - 2), (x, y + 2)]
    good = np.logical_and.reduce([scan.valid[i, b, a] for a, b in uv])
    good &= (scan.z[i, y, x] >= 0.25) & (scan.z[i, y, x] <= 4)
    p, left, right, bottom, top = [scan._world(i, a[good], b[good]) for a, b in uv]
    a, b = right - left, top - bottom
    normal = np.abs(np.cross(a, b))
    axis = normal.argmax(axis=1)
    valid = normal.max(axis=1) > 0.88 * np.linalg.norm(normal, axis=1)
    valid &= np.maximum(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)) < 0.12
    return p[valid], axis[valid]


def _wall_hint(edges, axis, value, low, high, bottom, top):
    if axis == 2:
        return None
    for e in edges:
        if e.get("kind") not in ("low", "wall", "screen") or not (e.get("a") and e.get("b")):
            continue
        a, b = e["a"], e["b"]
        if abs(a[axis] - b[axis]) > 0.01:
            continue
        u = 1 - axis
        half = e.get("thickness", 0.12) / 2
        if abs(value - a[axis]) > half + 0.09 or bottom > e.get("height", 2.7):
            continue
        start = max(low, min(a[u], b[u]))
        stop = min(high, max(a[u], b[u]))
        if stop - start < 0.12:
            continue
        if any(
            min(stop, h["span"][1]) > max(start, h["span"][0])
            and top > h.get("sill", 0)
            and bottom < h.get("top", 2.7)
            for h in e.get("holes", [])
        ):
            continue
        return dict(edge=e["id"], faces=[round(a[axis] - half, 3), round(a[axis] + half, 3)])
    return None


def measured_faces(item, frames, samples, eyes, edges):
    """Require a common surface patch seen from independently spaced camera centres."""
    lo, hi = bounds(item)
    planes = []
    for axis in range(3):
        tangent = [a for a in range(3) if a != axis]
        rows = []
        for f in frames:
            p, axes = samples[f]
            keep = (axes == axis) & (p[:, 2] > 0.10)
            pad = np.array([0.12, 0.12, 0.09])
            pad[axis] = 0.40 if axis != 2 else 0.18
            keep &= ((p >= lo - pad) & (p <= hi + pad)).all(axis=1)
            if np.any(keep):
                rows.append((f, p[keep]))
        if len(rows) < 2:
            continue
        xyz = np.concatenate([p for _, p in rows])
        buckets, counts = np.unique(np.rint(xyz[:, axis] / 0.06), return_counts=True)
        prior = []
        for k in np.argsort(-counts, kind="stable")[:6]:
            if counts[k] < 10:
                continue
            pos = buckets[k] * 0.06
            if any(abs(pos - v) < 0.13 for v in prior):
                continue
            footprints = {}
            patches = {}
            for f, p in rows:
                patch = p[np.abs(p[:, axis] - pos) <= 0.045]
                if len(patch) < 5:
                    continue
                patches[f] = patch
                cells = np.floor(patch[:, tangent] / 0.09).astype(int)
                footprints[f] = set(map(tuple, cells))
            pairs = [
                (len(footprints[i] & footprints[j]), -i, -j)
                for i, j in combinations(footprints, 2)
                if np.linalg.norm(eyes[i, :2] - eyes[j, :2]) >= 0.2
                and (eyes[i, axis] - pos) * (eyes[j, axis] - pos) > 0
            ]
            if not pairs:
                continue
            common, i, j = max(pairs)
            if common < 3:
                continue
            pair = [-i, -j]
            patch = np.concatenate([patches[f] for f in pair])
            at = round(float(np.median(patch[:, axis])), 3)
            prior.append(at)
            box = np.quantile(patch, [0.05, 0.95], axis=0).round(3)
            result = dict(
                axis="XYZ"[axis], at=at, witness=pair, shared_cells=common, extent=box.tolist()
            )
            w = _wall_hint(edges, axis, at, *box[:, 1 - axis], *box[:, 2])
            if w:
                result["coincident_wall"] = w
            planes.append(result)
            if len(prior) == 2:
                break
    return sorted(planes, key=lambda v: -v["shared_cells"])[:5]


def _face_columns(sample, eye, axis, at, window, band, z_bounds, pitch):
    """Keep close, vertical returns in a narrow strip. Record over-height returns separately."""
    p, axes = sample
    u = 1 - axis
    valid = (
        (axes == axis)
        & (np.abs(p[:, axis] - at) <= pitch)
        & (p[:, u] >= window[0])
        & (p[:, u] <= window[1])
        & (p[:, 2] > 0.10)
    )
    strip = p[valid]
    strip = strip[np.linalg.norm(strip - eye, axis=1) <= 4.0]

    def columns(points):
        bins = np.floor(points[:, [u, 2]] / pitch).astype(int)
        levels = {}
        for col, z in bins:
            levels.setdefault(col, []).append(z)
        return {k: set(v) for k, v in levels.items() if len(v) >= 3 and len(set(v)) >= 2}

    z = strip[:, 2]
    measured = columns(strip[(z >= band[0]) & (z <= band[1])])
    outside = columns(strip[(z < z_bounds[0] - 3 * pitch) | (z > z_bounds[1] + 3 * pitch)])
    return measured, outside


def _face_run(profiles, seed):
    """Anchor the run in shared height bins. Never join two disjoint silhouette halves."""
    left, right = profiles
    shared = {k: left[k] & right[k] for k in left.keys() & right.keys()}
    runs = []
    for col in sorted(k for k, levels in shared.items() if len(levels) >= 2):
        if not runs or runs[-1][1] != col - 1 or not shared[col - 1] & shared[col]:
            runs.append([col, col])
        runs[-1][1] = col
    cores = [(a, b) for a, b in runs if min(seed[1], b) - max(seed[0], a) >= 2]
    if len(cores) != 1:
        return
    core = cores[0]
    ends = list(core)
    tails = []
    for side, step in enumerate((-1, 1)):
        start = core[side]
        for i, cols in enumerate(profiles):
            col = start
            levels = shared[col]
            while col + step in cols and col + step not in profiles[1 - i]:
                if not levels & cols[col + step]:
                    break
                col += step
                levels = cols[col]
            if col != start:
                ends[side] = col
                tails.append((i, min(start + step, col), max(start + step, col)))
    return core, ends, tails


def face_continuity(item, faces, seen, samples, eyes, edges, *, neighbors=None):
    """Check whether a nearby face extends beyond the crop used to find it.

    Reuse at most two existing witness pairs. Coordinates describe measured strips,
    never a dimension, a semantic assignment, or permission to move an object.
    """
    lo, hi = bounds(item)
    pitch = 0.045  # Half a coverage cell. Require vertical support at each step.
    vertical = [f for f in faces if f["axis"] in ("X", "Y") and "coincident_wall" not in f]
    for face in vertical[:2]:
        axis = "XY".index(face["axis"])
        u = 1 - axis
        pair, at = face["witness"], face["at"]
        if len(pair) != 2 or any(
            type(i) is not int or not 0 <= i < len(eyes) or i not in seen or i not in samples
            for i in pair
        ):
            continue
        i, j = pair
        if np.linalg.norm(eyes[i, :2] - eyes[j, :2]) < 0.2:
            continue
        facing = lo[axis] if eyes[i, axis] < at else hi[axis]
        if (eyes[i, axis] - at) * (eyes[j, axis] - at) <= 0 or abs(at - facing) > 3 * pitch:
            continue
        a, b = face["extent"]
        bottom, top = max(lo[2], 0.10, a[2] - pitch), min(hi[2], b[2] + pitch)
        if top - bottom < 2 * pitch:
            continue
        window = (lo[u] - 30 * pitch, hi[u] + 30 * pitch)
        seed = (int(np.floor(max(lo[u], a[u]) / pitch)), int(np.floor(min(hi[u], b[u]) / pitch)))
        columns = [
            _face_columns(samples[f], eyes[f], axis, at, window, (bottom, top), (lo[2], hi[2]), pitch)
            for f in pair
        ]
        run = _face_run([c for c, _ in columns], seed)
        if not run:
            continue
        core, (start, stop), tails = run
        lower, upper = start * pitch, (stop + 1) * pitch
        if max(lo[u] - lower, upper - hi[u]) <= 3 * pitch:
            continue
        # A clipped strip, a wall beyond the original crop or a taller surface
        # continuing past the object cannot establish a furniture endpoint.
        if lower <= window[0] + pitch or upper >= window[1] - pitch:
            continue
        if any(sum(start <= k <= stop for k in outside) >= 3 for _, outside in columns):
            continue
        if any(
            e.get("kind") not in ("open", "passage")
            and e.get("a")
            and e.get("b")
            and max(abs(e[k][axis] - at) for k in ("a", "b")) <= e.get("thickness", 0.12) / 2 + 0.09
            and max(lower, min(e["a"][u], e["b"][u])) < min(upper, max(e["a"][u], e["b"][u]))
            and e.get("height", 2.7) >= bottom
            for e in edges
        ):
            continue

        def span(first, last):
            return [round(float(first * pitch), 3), round(float((last + 1) * pitch), 3)]

        record = dict(
            axis=face["axis"],
            at=at,
            along="XY"[u],
            witness=pair,
            z_band=[round(float(bottom), 3), round(float(top), 3)],
            shared=span(*core),
            single_view=[dict(frame=pair[k], span=span(first, last)) for k, first, last in tails],
        )
        # Shared coplanar drawers, for example, can belong to two separate cabinets.
        nearby = []
        for uid, other in (neighbors or {}).items():
            if uid == item.get("uid"):
                continue
            l0, l1 = bounds(other)
            plane = l0[axis] if eyes[i, axis] < at else l1[axis]
            if abs(plane - at) > 2 * pitch or min(top, l1[2]) - max(bottom, l0[2]) < 2 * pitch:
                continue
            overlap = min(upper, l1[u]) - max(lower, l0[u])
            if overlap >= 2 * pitch:
                nearby.append((-overlap, uid))
        if nearby:
            record["adjacent_candidates"] = [k for _, k in sorted(nearby)[:2]]
        return [record]
    return []
