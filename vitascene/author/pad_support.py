"""Check physical foot pads against the assembled mesh without changing an item.

Only the caller's designated assets are tested. Mounting rules and the ordinary
full-scene collision checks still apply, including above the feet.
"""

from collections import defaultdict

import numpy as np

CONTACT_M = 0.002
MIN_COVER = 0.95
EPS = 1e-11


def _area(poly):
    """Signed area in XY, independent of the origin of the survey."""
    if len(poly) < 3:
        return 0.0
    x, y = (poly[1:, :2] - poly[0, :2]).T
    return float((x[:-1] @ y[1:] - y[:-1] @ x[1:]) * 0.5)


def _split(poly, distances):
    """Cut a convex polygon at a plane, preserving winding in both halves."""
    if np.all(distances >= 0):
        return poly, None
    if np.all(distances < 0):
        return None, poly
    inside, outside = [], []
    for i, here in enumerate(distances):
        last = distances[i - 1]
        if (last < 0) != (here < 0):
            cross = poly[i - 1] + last / (last - here) * (poly[i] - poly[i - 1])
            inside.append(cross)
            outside.append(cross)
        (inside if here >= 0 else outside).append(poly[i])
    return np.asarray(inside), np.asarray(outside)


def _cut(poly, triangle):
    """Subtract one counterclockwise triangle. Return the signed overlap and disjoint remainder."""
    pieces = []
    for i, b in enumerate(triangle):
        a = triangle[i - 1]
        dx, dy = b - a
        poly, rest = _split(poly, dx * (poly[:, 1] - a[1]) - dy * (poly[:, 0] - a[0]))
        if rest is not None and abs(_area(rest)) > EPS:
            pieces.append(rest)
        if poly is None:
            return 0.0, pieces
    return _area(poly), pieces


def _pads(triangles):
    """Join a pad's downward triangles by shared vertices, including across material slots."""
    parent = list(range(len(triangles)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for i, row in enumerate(triangles.round(6)):
        for xy in row:
            j = owner.setdefault(tuple(xy), i)
            parent[root(i)] = root(j)
    grouped = defaultdict(list)
    for i, tri in enumerate(triangles):
        grouped[root(i)].append(tri)
    return sorted(grouped.values(), key=lambda p: tuple(np.min(p, axis=(0, 1))))


def _intrusion(pad, z, faces, labels):
    """Signed projected area above the foot plane measures how much lies inside a solid.

    The two faces of a shelf floating above the pad cancel. A body penetrating
    the pad still has an upward exit but no matching entry above the cut.
    """
    winding = defaultdict(float)
    tops = {}
    for t, label in zip(faces, labels, strict=True):
        if t[:, 2].max() <= z + CONTACT_M:
            continue
        high, _ = _split(t, t[:, 2] - (z + CONTACT_M))
        area = sum(_cut(high[:, :2], p)[0] for p in pad)
        winding[label] += area
        if area > 0:
            tops[label] = min(tops.get(label, np.inf), t[:, 2].max())
    if winding:
        host = max(winding, key=winding.get)
        if winding[host] > EPS:
            return host, tops[host]
    return None


def _foot(index, pad, z, faces, labels, names):
    area = sum(_area(t) for t in pad)
    remaining = list(pad)
    nearest = (None, None)
    # Subtract only from the uncovered polygons. Overlapping tops cannot
    # count twice and a seam between two hosts does not split a foot.
    top = (np.ptp(faces[:, :, 2], axis=1) < 1e-6) & (faces[:, 0, 2] <= z + CONTACT_M)
    for i in np.argsort(abs(faces[:, 0, 2] - z), kind="stable"):
        if not top[i] or _area(faces[i]) <= EPS:
            continue
        height = faces[i, 0, 2]
        if nearest[0] is not None and height < z - CONTACT_M:
            break
        overlap = 0.0
        uncovered = []
        for piece in remaining:
            shared, left = _cut(piece, faces[i, :, :2])
            overlap += shared
            uncovered.extend(left)
        if overlap <= EPS:
            continue
        if nearest[0] is None:
            nearest = labels[i], height
        if height >= z - CONTACT_M:
            remaining = uncovered
            if not remaining:
                break
    coverage = float(np.clip(1 - sum(_area(t) for t in remaining) / area, 0, 1))
    intrusion = _intrusion(pad, z, faces, labels)
    if intrusion:
        reason = "penetrating"
        nearest = intrusion
    elif coverage >= MIN_COVER - 1e-8:
        return None
    elif coverage > 0:
        reason = "partial_support"
    elif nearest[0] is not None:
        reason = "floating"
    else:
        reason = "unsupported"
    host, height = nearest
    center = sum(_area(t) * t.mean(axis=0) for t in pad) / area
    return dict(
        index=index,
        xy=center.round(5).tolist(),
        z=round(float(z), 5),
        reason=reason,
        coverage=round(coverage, 5),
        host=names[host] if host is not None else None,
        top_z=round(float(height), 5) if height is not None else None,
        gap_m=round(float(z - height), 5) if height is not None else None,
    )


def issues(mesh, items, targets):
    """Return one blocker per requested UID with unsupported pads. Never fit a replacement."""
    targets = sorted(set(targets))
    if not targets:
        return []
    names = list(dict.fromkeys(p["component"].split("/")[0] for p in mesh.parts))
    index = {k: i for i, k in enumerate(names)}
    groups = np.array([index[p["component"].split("/")[0]] for p in mesh.parts], dtype=int)
    owners = groups[mesh.ids]
    support = np.array(
        [
            p["role"] == "floor" or (p["role"] == "furniture" and names[i] in items)
            for i, p in zip(groups, mesh.parts, strict=True)
        ],
        dtype=bool,
    )[mesh.ids]
    xyz = mesh.xyz
    opaque = mesh.rgba[:, 3] == 255
    a, b, c = xyz.transpose(1, 0, 2)
    projected = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    eligible = opaque & support & (abs(projected) > 2 * EPS)
    lo, hi = xyz.min(axis=1), xyz.max(axis=1)
    result = []
    for uid in targets:
        own = opaque & (owners == index.get(uid, -1))
        if uid not in items or not own.any():
            result.append(dict(check="pad_support", uid=uid, reason="missing_target_mesh", feet=[]))
            continue
        z = lo[own, 2].min()
        bottom = own & (hi[:, 2] <= z + 1e-6) & (projected < -2 * EPS)
        pads = _pads(xyz[bottom, ::-1, :2])
        if not pads:
            result.append(dict(check="pad_support", uid=uid, reason="no_flat_feet", z=float(z), feet=[]))
            continue
        failures = []
        for i, pad in enumerate(pads):
            start, end = np.min(pad, axis=(0, 1)), np.max(pad, axis=(0, 1))
            use = (
                eligible
                & ~own
                & (lo[:, 0] < end[0])
                & (lo[:, 1] < end[1])
                & (hi[:, 0] > start[0])
                & (hi[:, 1] > start[1])
            )
            bad = _foot(i, pad, z, xyz[use], owners[use], names)
            if bad:
                failures.append(bad)
        if failures:
            result.append(
                dict(check="pad_support", uid=uid, reason="invalid_foot_contact", feet=failures)
            )
    return result
