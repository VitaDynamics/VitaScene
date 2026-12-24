"""Propose alternate groupings of early RGB observations, before any furniture is placed.

Box intersections only shortlist questions. No transitive same-object rule and no automatic
change to an identity. Work in the existing set of delivered cameras.
"""

import re
from itertools import combinations, product

import numpy as np

from .object_witness import _visible_in
from .observation_coverage import BASELINE, PITCH
from .photo_inventory import _samples, locate


def _kind(row):
    # Use the generic name as a retrieval hint only. Colour or an ID prefix never suffices.
    words = re.findall("[a-z]+", row["category"].lower())
    return words[-1] if words else None


def _gap(p, q):
    a, b = p
    c, d = q
    return float(np.linalg.norm(np.maximum(0, np.maximum(a - d, c - b))))


def _apart(boxes, bounds):
    """Require two disjoint, internally coherent sets. Never split on a single missing depth."""
    if len(boxes) < 2 or any(f not in bounds for f in boxes):
        return None
    frames = sorted(boxes)

    def gap(i, j):
        return _gap(bounds[i], bounds[j])

    i, j = max(combinations(frames, 2), key=lambda x: gap(*x))
    a = [f for f in frames if gap(i, f) <= gap(j, f)]
    b = [f for f in frames if f not in a]
    if not b:
        return None
    # Same one metre lower bound as the distant-frame warning in photo_inventory.
    separation = min(gap(x, y) for x, y in product(a, b))
    diameter = max((gap(x, y) for g in (a, b) for x, y in combinations(g, 2)), default=0)
    if separation <= 1 or diameter > PITCH:
        return None
    return a, b, separation


def _overlap(a, b):
    x, y, u, v = a
    left, t, r, d = b
    common = max(0, min(u, r) - max(x, left)) * max(0, min(v, d) - max(y, t))
    return common / max((u - x) * (v - y), (r - left) * (d - t))


def _pair(coverage, left, right):
    best = None
    for i, j in product(sorted(left), sorted(right)):
        if i == j:
            continue
        patch = locate(coverage, {i: left[i], j: right[j]})
        if patch:
            score = patch["overlap"] * patch["cells"] ** 0.5
            if not best or score > best[0]:
                best = score, dict(left=i, right=j, cells=patch["cells"], overlap=patch["overlap"])
    return best


def _witness(scan, points, i, seen):
    """Find a second camera with direct first-surface visibility. UV is a search region only."""
    best = None
    for f in sorted(seen):
        baseline = np.linalg.norm(scan.eyes[i, :2] - scan.eyes[f, :2])
        if baseline < BASELINE:
            continue
        ix, uv = _visible_in(scan, f, points)
        keep = np.linalg.norm(points[ix] - scan.eyes[f], axis=1) <= 4
        if keep.sum() < 5:
            continue
        uv = uv[keep]
        lo, hi = np.quantile((uv + 0.5) * [1000 / scan.width, 1000 / scan.height], [0.05, 0.95], axis=0)
        # Require more than a line of sampled depth pixels on a box edge.
        if np.any((hi - lo) * [scan.width, scan.height] / 1000 < 6):
            continue
        score = float(len(uv) * min(baseline, 0.6))
        if not best or score > best[0]:
            best = score, f, np.r_[np.floor(lo), np.ceil(hi)].astype(int).tolist()
    return best


def _views(coverage, boxes, seen):
    if p := locate(coverage, boxes):
        return p["frames"], None
    best = None
    for f in sorted(boxes):
        points = _samples(coverage, f, boxes[f])
        w = _witness(coverage.scan, points, f, seen - boxes.keys())
        if w and (not best or w[0] > best[0]):
            best = *w, f
    if best:
        _, j, box, i = best
        return [i, j], [j, *box]
    return None


def _new_id(uid, reserved):
    i = 2
    while (key := f"{uid[:40]}_part{i}") in reserved:
        i += 1
    reserved.add(key)
    return key


def candidates(coverage, rows, links, seen):
    """No scene, asset, UID string or draft history enters the choice of geometric candidates."""
    bounds = {}
    parts = {}
    for u, r in rows.items():
        boxes = r["boxes"]
        bounds[u] = {}
        for f, b in boxes.items():
            p = _samples(coverage, f, b)
            if len(p) >= 5:
                bounds[u][f] = np.quantile(p, [0.05, 0.95], axis=0)
        if split := _apart(boxes, bounds[u]):
            parts[u] = split

    linked = {frozenset((edge["source"], edge["target"])) for edge in links}
    associations = []
    for a, b in combinations(sorted(rows), 2):
        if frozenset((a, b)) in linked or not _kind(rows[a]) or _kind(rows[a]) != _kind(rows[b]):
            continue
        x, y = rows[a]["boxes"], rows[b]["boxes"]
        # Objects visible side by side cannot be collapsed through a third, mixed view.
        if any(_overlap(x[f], y[f]) < 0.65 for f in x.keys() & y.keys()):
            continue
        best = _pair(coverage, x, y)
        if best:
            score, pair = best
            associations.append(dict(a=a, b=b, score=round(score, 4), **pair))
    associations.sort(key=lambda r: (-r["score"], r["a"], r["b"]))
    issues = []
    reserved = set(rows)
    for u, (a, b, gap) in sorted(parts.items(), key=lambda p: -p[1][2]):
        groups = [a, b]
        match = None
        for r in associations:
            if u not in (r["a"], r["b"]):
                continue
            left = u == r["a"]
            peer = r["b"] if left else r["a"]
            if peer in parts:
                continue
            slot = int(r["left" if left else "right"] in b)
            other = groups[1 - slot]
            near = bounds[peer]
            # Transferring one source frame to a peer must not contaminate the other group.
            if not near or any(_gap(bounds[u][f], p) <= 1 for f in other for p in near.values()):
                continue
            if rows[u]["boxes"].keys() & rows[peer]["boxes"].keys():
                continue
            match = slot, peer, r
            break
        joined, peer, _ = match or (1, None, None)
        dest = peer or _new_id(u, reserved)
        questions = []
        for k, frames in enumerate(groups):
            target = dest if k == joined else u
            boxes = {f: rows[u]["boxes"][f] for f in frames}
            if k == joined and match:
                edge = match[2]
                pair = [edge["left"], edge["right"]]
                boxes.update(rows[peer]["boxes"])
                search = None
            elif result := _views(coverage, boxes, seen - set(groups[1 - k])):
                pair, search = result
            else:
                break
            q = dict(
                uid=target,
                hint=rows[u]["category"],
                frames=pair,
                visible_boxes=[[f, *boxes[f]] for f in pair if f in boxes],
                check="Possible distinct instances. Confirm this pair independently. Mark the same distinctive physical part in both views. Use uncertain if the two photos disagree.",
            )
            if search:
                q["search_area_only"] = search
            questions.append(q)
        if (
            len(questions) == 2
            and set(questions[0]["frames"]).isdisjoint(questions[1]["frames"])
            and set(groups[joined]) <= set(questions[joined]["frames"])
        ):
            issues.append(
                dict(
                    kind="split",
                    source=u,
                    destination=dest,
                    moved=groups[joined],
                    gap_m=round(gap, 3),
                    questions=questions,
                )
            )
    for edge in associations:
        a, b = edge["a"], edge["b"]
        if a in parts or b in parts:
            continue
        shared = rows[a]["boxes"].keys() & rows[b]["boxes"].keys()
        # Both merge directions would be unresolvable with only these two photos.
        if all(rows[u]["boxes"].keys() - shared - {edge["left"], edge["right"]} for u in (a, b)):
            continue
        questions = []
        for u, f in ((a, edge["left"]), (b, edge["right"])):
            other = b if u == a else a
            boxes = rows[u]["boxes"]
            pair = [f, edge["right"] if u == a else edge["left"]]
            questions.append(
                dict(
                    uid=u,
                    hint=rows[u]["category"],
                    frames=pair,
                    visible_boxes=[[i, *boxes[i]] for i in pair if i in boxes],
                    check=f"Check against {other}. Use duplicate only if they are the very same physical item. If so, give both views for the retained UID and mark the same distinctive part in each.",
                )
            )
        issues.append(dict(kind="compare", source=a, destination=b, questions=questions))
    return dict(
        issues=issues,
        alternatives=associations,
        distant=[dict(uid=k, groups=[a, b], gap_m=round(d, 3)) for k, (a, b, d) in parts.items()],
    )


def prioritize(graph, rows, *, slot_limit=4):
    """Keep disputes separate from ordinary placements. Never displace a part question."""
    used = set()
    frames = set()
    qs = []
    selected = []
    for r in graph["issues"]:
        ids = {q["uid"] for q in r["questions"]}
        photos = {f for q in r["questions"] for f in q["frames"]}
        if used & ids or len(used | ids) > slot_limit or len(frames | photos) > 2 * slot_limit:
            continue
        used.update(ids)
        selected.append(r)
        qs.extend(r["questions"])
        frames.update(photos)
    ids = {q["uid"] for q in qs}
    deferred = sorted(rows.keys() - ids)
    existing = {u: rows[u]["category"] for u in deferred if rows[u]["boxes"].keys() & frames}
    return dict(questions=qs, frames=sorted(frames), existing=existing, deferred=deferred), selected
