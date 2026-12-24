"""Read-only feedback on the submitted wall solids, before cutting or styling."""

import numpy as np

from ..portals import EPS, _hits_cut, _intersects
from ..section import _subtract, aperture

LIMIT = 5


def _remaining(box, cutters):
    pieces = [box]
    for cut in cutters:
        pieces = [part for p in pieces for part in _subtract(p, cut)]
    return pieces


def _review(record, cut, walls):
    """Measure union coverage in elevation, keeping separate wall layers distinct."""
    u = int(record["axis"] == "y")
    n = 1 - u
    issues = []
    layers = []
    suspect = False
    nearby = None
    for key, b, holes in sorted(walls, key=lambda row: row[1][n]):
        if _intersects(cut, b, -0.03):
            nearby = key
        width, thick = b[u + 3] - b[u], b[n + 3] - b[n]
        if thick >= 1.5 * width and _intersects(cut, b):
            suspect |= b[u] <= record["center"][u] <= b[u + 3]
        if width < 1.5 * thick or any(
            min(cut[j + 3], b[j + 3]) - max(cut[j], b[j]) <= EPS for j in (u, 2)
        ):
            continue
        if not layers or b[n] > layers[-1][1] + EPS:
            layers.append([b[n], b[n + 3], []])
        layers[-1][1] = max(layers[-1][1], b[n + 3])
        layers[-1][2].append((key, b, holes))

    best, host, span = 0.0, nearby, None
    active = 0
    for low, high, layer in layers:
        masks = []
        for _, b, _ in layer:
            if _intersects(cut, b):
                face = b.copy()
                face[n], face[n + 3] = cut[n], cut[n + 3]
                masks.append(face)
        if not masks:
            continue
        active += 1
        missing = sum((p[u + 3] - p[u]) * (p[5] - p[2]) for p in _remaining(cut, masks))
        support = 1 - missing / (record["width"] * record["height"])
        if support > best:
            best, host, span = support, layer[0][0], [round(low, 4), round(high, 4)]
        # Test the entire host thickness, including any attached second leaf.
        if low < cut[n] - EPS or high > cut[n + 3] + EPS:
            probe = cut.copy()
            probe[n], probe[n + 3] = low, high
            if any(_intersects(probe, p) for _, b, holes in layer for p in _remaining(b, holes)):
                issues.append("wall_not_cut_through")
    if not walls and record.get("wall") is not None:
        issues.append("missing_wall_group")
    elif not active:
        if suspect:
            issues.append("check_axis")
        else:
            issues.append("check_jambs_or_split_wall" if nearby else "off_wall")
    elif best < 1 - EPS:
        issues.append("partial_wall_support")
    if active > 1:
        issues.append("multiple_wall_layers")
    return dict(
        issues=list(dict.fromkeys(issues)),
        support=round(best, 6),
        wall=host or record.get("wall"),
        normal_span_m=span,
    )


def _crossings(walls, eyes):
    """Only short chords traversing both normal faces through solid material."""
    eyes = np.asarray(eyes, float).reshape(-1, 3)
    steps = np.diff(eyes, axis=0)
    short = np.linalg.norm(steps, axis=1) <= 0.8 + EPS
    found = {}
    for key, box, holes in walls:
        lo, hi = np.array(box, float).reshape(2, 3)
        size = hi - lo
        n = int(size[1] < size[0])
        if size[1 - n] < 1.5 * size[n]:
            continue
        a, b = eyes[:-1, n], eyes[1:, n]
        across = (np.minimum(a, b) < lo[n] - EPS) & (np.maximum(a, b) > hi[n] + EPS)
        for i in np.flatnonzero(short & across):
            p, q = [eyes[i] + steps[i] * ((v - a[i]) / steps[i, n]) for v in (lo[n], hi[n])]
            if any(min(p[j], q[j]) <= lo[j] + EPS or max(p[j], q[j]) >= hi[j] - EPS for j in (1 - n, 2)):
                continue
            if any(_hits_cut(p, q, hole) for hole in holes):
                continue
            found[int(i)] = dict(
                frames=[int(i), int(i + 1)], wall=key, xyz=((p + q) / 2).round(3).tolist()
            )
            if len(found) == LIMIT:
                return list(found.values())
    return list(found.values())


def shell_warnings(scene, eyes):
    """Flag candidates for visual review. Opening and frame indices are zero-based."""
    records = scene.get("openings", [])
    cuts = [aperture(r) for r in records]
    targets = [r.get("wall") for r in records]
    walls = []
    for group in scene["objects"]:
        if group["role"] != "wall":
            continue
        name = group["id"]
        for j, raw in enumerate(group.get("boxes", [])):
            box = raw[:6]
            holes = [
                c
                for c, t in zip(cuts, targets, strict=True)
                if t in (None, name) and _intersects(box, c)
            ]
            walls.append((f"{name}/boxes/{j}", box, holes))
    reviews, pairs = [], []
    complete = 0
    for i, cut in enumerate(cuts):
        target = targets[i]
        eligible = [w for w in walls if target is None or w[0].split("/")[0] == target]
        result = _review(records[i], cut, eligible)
        if result["issues"] and len(reviews) < LIMIT:
            reviews.append(dict(index=i, **result))
        complete += int(set(result["issues"]) <= {"multiple_wall_layers"})
        for j in range(i):
            if len(pairs) == LIMIT:
                break
            if (target is None or targets[j] in (None, target)) and _intersects(cut, cuts[j]):
                pairs.append([j, i])
    return dict(
        opening_count=len(cuts),
        full_through=complete,
        opening_review=reviews,
        overlap_pairs=pairs,
        wall_crossings=_crossings(walls, eyes),
    )
