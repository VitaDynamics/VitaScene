"""Local, reversible alternatives for a single face of an existing wall.

Keep the original jambs, host ID and opposite face when possible. An offset
beyond the back is always an explicit hypothesis, never a silent deletion.
"""

from collections import defaultdict
from copy import deepcopy

import numpy as np

from ..floors import PITCH
from .hybrid_evidence import separated_pair
from .observation_boundary import EPS, outline
from .scene_budget import budget_for
from .structure_compile import _edge, _floors, _profile_clear
from .structure_floor import _cells, _route_hits
from .support_options import _enters, _footprint, _lower_level, _rect, _seam, _supported_side


def _bay(survey, doc, edge, item, side):
    """Use only the measured exterior rim intersecting this very footprint."""
    if abs(item["position"][2]) > 0.04 or len(doc["floors"]) >= budget_for(survey).floors:
        return None
    slabs = _floors(doc["floors"])
    u = edge.u
    n = 1 - u
    b = _footprint(item)
    cells = None
    for axis, at, sign, start, stop in outline(slabs):
        if axis != u or side != -sign or abs(edge.at - at) > edge.half + EPS:
            continue
        lo, hi = b[u], b[u + 2]
        if start > lo + EPS or stop < hi - EPS or not 0.25 <= hi - lo <= 2.4:
            continue
        back, front = (b[n + 2], b[n]) if sign > 0 else (b[n], b[n + 2])
        distance = sign * (back - at)
        if not 0.05 <= distance <= 1.1 or sign * (front - at) > 0.25:
            continue
        if cells is None:
            cells = _cells(survey, slabs)
        support = _seam(cells, u, at, sign, lo, hi)
        if not support:
            continue
        reach, info = support
        patch = _rect(u, lo, hi, at, back)
        if (
            sign * (front - at) > reach + EPS
            or _route_hits(survey.static.eyes, patch)
            or _lower_level(survey, doc, patch)
            or any(_enters(patch, r[:2] + r[3:5]) for r in slabs)
        ):
            continue
        # Never extend over an independent observation limit, opening, or another wall.
        blocked = False
        for e in doc["edges"]:
            if e["id"] == edge.key:
                continue
            p = _edge(e["id"], e, doc.get("height", 2.7))
            half = 0 if e["kind"] in ("open", "unknown", "limit") else p.half
            if _enters(patch, _rect(p.u, *p.ends, p.at - half, p.at + half)):
                blocked = True
                break
        if blocked:
            continue
        return dict(
            **info,
            patch=patch,
            measured_m=round(min(reach, distance), 5),
            inferred_under_item_m=round(max(0, distance - reach), 5),
            side_slab=bool(_supported_side(doc, slabs, patch, u)),
        )


def _clusters(edge, record, items, eyes):
    """Combine adjacent objects on the same side. A long empty span is not support."""
    u = edge.u
    n = 1 - u
    sides = defaultdict(list)
    for uid, refs in record["pairs"].items():
        item = items[uid]
        b = _footprint(item)
        lo, hi = max(b[u], edge.ends[0]), min(b[u + 2], edge.ends[1])
        if hi - lo < 0.12:
            continue
        side = 1 if item["position"][n] >= edge.at else -1
        if uid in record["hidden"]:
            # Both cameras must be looking at the same side of the blocker.
            candidates = [i for i, _ in record["hidden"][uid]["by_frame"]]
            same = []
            for sign in (-1, 1):
                ids = [i for i in candidates if sign * (eyes[i, n] - edge.at) > edge.half]
                pair = separated_pair(ids, eyes, 0.20)
                if pair:
                    same.append(pair)
            if len(same) != 1:
                continue
            refs = same[0]
            record["pairs"][uid] = refs
            values = eyes[refs, n] - edge.at
            if np.min(values) > edge.half:
                side = 1
            elif np.max(values) < -edge.half:
                side = -1
            else:
                continue
        back = b[n if side == 1 else n + 2]
        needed = round(edge.half - side * (back - edge.at) + 0.01, 5)
        if not 0.001 < needed <= 0.65:
            continue
        sides[side].append((lo, hi, uid, needed))

    def adjacent(a, b):
        first, second = items[a[2]], items[b[2]]
        za, zb = first["position"][2], second["position"][2]
        return (
            max(a[0], b[0]) - min(a[1], b[1]) <= PITCH
            and max(za, zb) - min(za + first["size"][2], zb + second["size"][2]) <= PITCH
        )

    for side, rows in sorted(sides.items()):
        # Connected on the face in both coordinates. A wall cabinet is not
        # continuous with the base cabinet below an empty backsplash.
        remaining = sorted(rows)
        while remaining:
            cluster = [remaining.pop(0)]
            for part in cluster:
                near = [r for r in remaining if adjacent(part, r)]
                cluster.extend(near)
                remaining = [r for r in remaining if r not in near]
            yield side, sorted(cluster)


def _height_band(edge, members, items):
    bottom = max(0.0, min(items[k]["position"][2] for k in members) - 0.025)
    top = min(edge.height, max(items[k]["position"][2] + items[k]["size"][2] for k in members) + 0.025)
    if edge.height - top < 0.15:
        top = edge.height
    return round(bottom, 5), round(top, 5)


def _span(edge, cluster, deep, bottom=0.0, top=None, *, joined=None):
    a, b = edge.ends
    lo = min(p[0] for p in cluster) - 0.015
    hi = max(p[1] for p in cluster) + 0.015
    # A deep return must fit in an existing jamb and have lateral backing.
    if deep:
        # The corner compiler clips the stem and extends the through wall.
        # Reserve backing within that actual solid, not the nominal centreline.
        if joined is not None:
            a, b = joined[edge.u], joined[edge.u + 3]
        jamb = max(0.06, min(edge.half, 0.10))
        if lo - a < jamb or b - hi < jamb:
            return None
    else:
        if lo - a < edge.half * 2:
            lo = a
        if b - hi < edge.half * 2:
            hi = b
    if not _profile_clear(edge, lo, hi, bottom, edge.height if top is None else top, deep):
        return None
    return [round(lo, 6), round(hi, 6)]


def _refit(record, doc, items, cluster, side, n):
    members = [x[2] for x in cluster]
    distance = max(p[3] for p in cluster)
    if len(members) < 2 or distance > min(0.30, *[min(items[k]["size"][:2]) / 2 for k in members]):
        return
    poses = {}
    for uid in members:
        pos = list(items[uid]["position"])
        pos[n] = round(pos[n] + side * distance, 5)
        poses[uid] = pos
    yield dict(
        kind="group_refit",
        uid=members[0],
        issues=["wall"],
        doc=doc,
        positions=poses,
        evidence=dict(
            wall=record["wall"], members=members, frames=record["frames"], delta_m=distance, side=side
        ),
        automatic=True,
    )


def _whole_run(edge, cluster, side, depth, doc, record):
    # A nearly covered free run has no jamb in which to end a recess.
    # Trial a parallel offset only when no opening or node would be detached.
    row = edge.data
    if (
        len(cluster) < 2
        or depth > min(2 * edge.half, 0.25)
        or any(row.get(k) for k in ("holes", "start_node", "end_node"))
    ):
        return None
    start, total = edge.ends[0], 0.0
    for lo, hi, _, _ in cluster:
        total += max(0.0, hi - max(lo, start))
        start = max(start, hi)
    if total < 0.8 * (edge.ends[1] - edge.ends[0]):
        return None
    plan = deepcopy(doc)
    host = next(e for e in plan["edges"] if e["id"] == edge.key)
    for k in ("a", "b"):
        host[k][1 - edge.u] = round(host[k][1 - edge.u] - side * depth, 6)
    for k in ("plane", "run"):
        host.pop(k, None)
    members = [t[2] for t in cluster]
    return dict(
        kind="wall_offset",
        doc=plan,
        uid=members[0],
        issues=["wall"],
        automatic=False,
        evidence=dict(
            wall=edge.key,
            members=members,
            frames=list(dict.fromkeys(i for k in members for i in record["pairs"][k])),
            span=edge.ends,
            depth=depth,
            side=side,
            top=edge.height,
            hidden=[],
        ),
    )


def options(session, doc, state, records):
    """Propose a finite opposing face or an assembled translation, never a whole-wall mask."""
    items = state["items"]
    table = {e["id"]: e for e in doc["edges"]}
    compiled = {
        g["id"]: g["boxes"][0]
        for g in getattr(state.get("view"), "original", {}).get("objects", [])
        if g["role"] == "wall" and len(g["boxes"]) == 1
    }
    walls = []
    moves = []
    for record in records:
        host = table.get(record["wall"])
        if not host or host["kind"] != "wall" or host.get("recess") or host.get("transferred_to"):
            continue
        edge = _edge(host["id"], host, doc.get("height", 2.7))
        record = dict(record, pairs=dict(record["pairs"]))
        for side, cluster in _clusters(edge, record, items, session.scan.eyes):
            members = [t[2] for t in cluster]
            if any(k in doc.get("support_witnesses", {}) for k in members):
                continue
            hidden = [u for u in members if u in record["hidden"]]
            if not hidden:
                moves.extend(_refit(record, doc, items, cluster, side, 1 - edge.u))
            bottom, top = _height_band(edge, members, items)
            if top - bottom < 0.15:
                continue
            depth = max(t[3] for t in cluster)
            deep = depth > 2 * edge.half - 0.04
            span = _span(edge, cluster, deep, bottom, top, joined=compiled.get(edge.key))
            if not span:
                if not hidden and deep and not bottom:
                    offset = _whole_run(edge, cluster, side, depth, doc, record)
                    if offset:
                        walls.append(offset)
                continue
            uid = (hidden or members)[0]
            refs = list(dict.fromkeys(i for k in [uid, *members] for i in record["pairs"][k]))
            if not separated_pair(refs, session.scan.eyes, 0.20):
                continue
            base = dict(side=side, span=span, depth=depth, bottom=bottom, top=top)
            info = dict(wall=edge.key, members=members, hidden=hidden, frames=refs, **base)
            plan = deepcopy(doc)
            next(e for e in plan["edges"] if e["id"] == edge.key)["recess"] = base
            flag = "occlusion" if hidden else "wall"
            change = dict(
                kind="wall_recess" if deep else "wall_face",
                doc=plan,
                uid=uid,
                issues=[flag],
                evidence=info,
                automatic=not deep,
            )
            # A deeper offset beyond the old exterior surface needs another
            # judgement even if it improves the furnished camera views.
            if hidden:
                slab = _bay(session.survey, doc, edge, items[uid], side)
                if slab:
                    plus = deepcopy(plan)
                    plus["floors"].append(slab["patch"])
                    walls.append(
                        dict(
                            change,
                            kind="wall_recess_floor",
                            doc=plus,
                            evidence={**info, **slab},
                            automatic=not deep and not slab["inferred_under_item_m"],
                        )
                    )
            walls.append(change)

    def order(o):
        ev = o["evidence"]
        return (-bool(ev.get("hidden")), -len(ev["members"]), -bool(ev.get("patch")), ev.get("depth", 0))

    # Prefer a second independent wall over a second variation of the same zone.
    distinct, other = [], []
    for opt in sorted(walls, key=order):
        (
            other
            if any(a["evidence"]["wall"] == opt["evidence"]["wall"] for a in distinct)
            else distinct
        ).append(opt)
    return distinct + other, sorted(moves, key=order)
