"""Resolve short seams as joint edits of the existing boundary graph.

This pass never invents a line.  Each affected arm must end on a supported
neighbour, be visible in its own right and survive a fresh whole-house audit.
"""

from collections import Counter
from copy import deepcopy
from itertools import combinations

from ..joinery import EPS, _overlap
from ..portals import _occupied
from .audit import Projection
from .structure_align import _protected
from .structure_compile import _edge, opening_clearance
from .structure_floor import orphan_area
from .structure_local import compile_reviewed, view_votes
from .structure_revise import digest, evaluate, guard, kept_openings
from .wallgraph import _connections

# Shorter than a passage. This is a search radius, never evidence of closure.
MAX_GAP = 0.45
MAX_CHECKS = 4
_ENDPOINTS = (("a", "start_node"), ("b", "end_node"))


def _legs(p, q):
    """Return both endpoint displacements or a T's stem. Keep the host axes."""
    if p.u == q.u:
        if abs(p.at - q.at) > min(p.half, q.half) / 2:
            return []
        if p.ends[0] > q.ends[0]:
            p, q = q, p
        gap = q.ends[0] - p.ends[1]
        if not EPS < gap <= MAX_GAP:
            return []
        t = round((p.ends[1] + q.ends[0]) / 2, 6)
        return [(p, 1, t), (q, 0, t)]
    legs = []
    for a, b in ((p, q), (q, p)):
        i = int(abs(a.ends[1] - b.at) < abs(a.ends[0] - b.at))
        gap = (b.at - a.ends[i]) * (2 * i - 1) - b.half
        if gap > MAX_GAP:
            return []
        if gap > EPS:
            legs.append((a, i, b.at))
    return legs


def _edit(doc, legs):
    """Only unshared endpoint nodes may move. Never silently move a third edge."""
    proposed = deepcopy(doc)
    table = {x["id"]: x for x in proposed["edges"]}
    nodes = {r["id"]: r for r in proposed.get("nodes", [])}
    uses = Counter(row[field] for row in doc["edges"] for _, field in _ENDPOINTS if row.get(field))
    for p, i, t in legs:
        row = table[p.key]
        key, field = _ENDPOINTS[i if row["a"][p.u] < row["b"][p.u] else 1 - i]
        node = row.get(field)
        if node and (uses[node] != 1 or node not in nodes or nodes[node]["xy"] != row[key]):
            return
        row[key] = list(row[key])
        row[key][p.u] = t
        if node:
            nodes[node]["xy"] = row[key].copy()
    return proposed


def _bodies(scene):
    return {g["id"]: g["boxes"] for g in scene["objects"] if g["role"] == "wall"}


def _additions(before, after, axes, pair):
    """Compare compiled boxes including automatic corner snaps. Addition only."""
    if before.keys() != after.keys():
        return
    parts = []
    for key, b in before.items():
        a = after[key]
        if b == a:
            continue
        if key not in pair or len(b) != 1 or len(a) != 1:
            return
        u = axes[key].u
        if any(a[0][i] != b[0][i] for i in range(6) if i not in (u, u + 3)):
            return
        for j in (u, u + 3):
            s = a[0][j] - b[0][j]
            if abs(s) <= EPS:
                continue
            if s * (1 if j == u else -1) > EPS or abs(s) > MAX_GAP + 2 * max(axes[k].half for k in pair):
                return
            box = list(b[0][:6])
            box[u], box[u + 3] = sorted((b[0][j], a[0][j]))
            parts.append((key, box))
    if parts and _connections({k: after[k][0] for k in pair})[pair[0]]:
        return parts


def _supported(scan, edge, box):
    u = edge.u
    span = [box[u], box[u + 3]]
    best = []
    crossed = []
    for at in [box[1 - u], box[4 - u]]:
        votes = view_votes(scan, "xy"[u], at, span, (0.25, min(1.95, edge.height - 0.08)))
        through = [r["frame"] for r in votes if r["through"] >= 5 and r["through"] > r["hit"]]
        if len(through) >= 2:
            crossed.extend(through)
        good = [r["frame"] for r in votes if r["hit"] >= 5 and r["through"] == 0]
        if len(good) > len(best):
            best = good
    return dict(wall=edge.key, span=span, frames=best, through=sorted(set(crossed)))


def _grounded(box, axis, floors):
    """Do not extend across a staircase, an unscanned hole or a slab cutoff."""
    n = 1 - axis
    at = (box[n] + box[n + 3]) / 2
    cursor = box[axis]
    for floor in sorted(floors, key=lambda f: f[axis]):
        if (
            floor[n] - EPS <= at <= floor[n + 3] + EPS
            and floor[axis] <= cursor + EPS
            and abs(floor[5] - box[2]) <= EPS
        ):
            cursor = max(cursor, floor[axis + 3])
    return cursor >= box[axis + 3] - EPS


def candidates(doc, scene, scan, held=()):
    """Enumerate only pairs that actually connect after recompilation."""
    before = _bodies(scene)
    floors = [b for g in scene["objects"] if g["role"] == "floor" for b in g["boxes"]]
    avoid = [*_protected(doc, scene), *(b for op in scene["openings"] for b in opening_clearance(op))]
    axes = {
        e["id"]: _edge(e["id"], e, doc.get("height", 2.7))
        for e in doc["edges"]
        if e["kind"] == "wall"
        and not e.get("transferred_to")
        and not e.get("recess")
        and len(before.get(e["id"], [])) == 1
    }
    axes = {k: e for k, e in axes.items() if e.height >= 1.35 and e.ends[1] - e.ends[0] >= 2 * e.half}
    connected = _connections({k: before[k][0] for k in axes})
    for pair in combinations(sorted(axes), 2):
        if pair[0] in connected[pair[1]]:
            continue
        if abs(axes[pair[0]].height - axes[pair[1]].height) > 0.09:
            continue
        legs = _legs(*(axes[k] for k in pair))
        if not legs:
            continue
        alt = _edit(doc, legs)
        if not alt:
            continue
        try:
            shell = compile_reviewed(alt)
        except ValueError:
            continue
        if not kept_openings(scene, shell) or not kept_openings(shell, scene):
            continue
        parts = _additions(before, _bodies(shell), axes, pair)
        if not parts:
            continue
        if any(
            not _grounded(b, axes[k].u, floors)
            or _occupied(b, avoid, scan.eyes)
            or any(_overlap(b, w) for key, boxes in before.items() if key not in pair for w in boxes)
            for k, b in parts
        ):
            continue
        # A pending or explicitly answered semantic interval owns its own geometry.
        if any(_intersects_claim(b, q) for q in held for _, b in parts):
            continue
        evidence = [_supported(scan, axes[k], b) for k, b in parts]
        yield (
            dict(
                id="join_" + digest([list(pair), evidence])[:12],
                walls=list(pair),
                arms=evidence,
                kind="joint_endpoints",
                extensions=[b for _, b in parts],
            ),
            alt,
            shell,
        )


def _intersects_claim(box, q):
    if not all(k in q for k in ("axis", "span", "at")):
        return False
    u = int(q["axis"] == "y")
    return box[1 - u] - 0.09 <= q["at"] <= box[4 - u] + 0.09 and min(box[u + 3], max(q["span"])) > max(
        box[u], min(q["span"])
    )


def review(survey, w, base, held=(), *, origin=None):
    """Each candidate is a sibling. Keep at most one independently grounded join."""
    from .joint_geometry import _joint_loss, _obstructed
    from .surface_delta import compare_views, protect_surface

    scan = survey.static
    proposals = []
    options = []
    for row, doc, shell in candidates(base["doc"], base["scene"], scan, held):
        row.update(status="held", reasons=[], parent_sha256=digest(base["doc"]))
        proposals.append(row)
        if any(e["through"] for e in row["arms"]):
            row["reasons"].append("opposing_clear_views")
            continue
        if any(len(e["frames"]) < 2 for e in row["arms"]):
            row["reasons"].append("unverified_arm")
            continue
        options.append((row, doc, shell))
    options.sort(
        key=lambda x: (
            -min(len(a["frames"]) for a in x[0]["arms"]),
            sum(a["span"][1] - a["span"][0] for a in x[0]["arms"]),
            x[0]["walls"],
        )
    )
    passed = []
    for i, (row, doc, shell) in enumerate(options):
        reasons = row["reasons"]
        if i >= MAX_CHECKS:
            reasons.append("trial_budget")
            continue
        row["status"] = "rejected"
        try:
            trial = evaluate(survey, w, doc, base)
            checks = guard(base, trial, "wall")
            reasons.extend(checks["violations"])
            if origin is not None and origin is not base:
                combined = evaluate(survey, w, doc, origin)
                reasons.extend(guard(origin, combined, "runs")["violations"])
                if (
                    combined["detail"]["change"]["early_delta"] > 0.0005
                    or orphan_area(combined) > orphan_area(origin) + 1e-5
                ):
                    reasons.append("cumulative_regression")
            if (
                base["detail"]["regions"] != trial["detail"]["regions"]
                or orphan_area(trial) > orphan_area(base) + 1e-5
                or trial["detail"]["blockers"]
            ):
                reasons.append("layout_regression")
            if _joint_loss(base["scene"], shell) or _obstructed(shell) - _obstructed(base["scene"]):
                reasons.append("lost_joint_or_opening")
            delta = compare_views(Projection(scan, base["scene"], None), Projection(scan, shell, None))
            row.update(delta=delta, witness=checks["witness_change"])
            reasons.extend(protect_surface(delta))
            if delta["gained"] <= delta["lost"]:
                reasons.append("no_new_match")
            row["reasons"] = list(dict.fromkeys(reasons))
            if not reasons:
                row["status"] = "alternate"
                score = (
                    trial["detail"]["physical"]["components"],
                    -checks["witness_change"]["gained_m"],
                    -delta["gained"],
                )
                passed.append((score, row, trial))
        except ValueError as exc:
            reasons.append(str(exc)[:240])
    if not passed:
        return base, proposals
    _, winner, result = min(passed, key=lambda t: t[0])
    winner["status"] = "accepted"
    return result, proposals
