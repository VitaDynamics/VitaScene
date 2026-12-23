"""Fit the same footprint against intersecting wall faces in a single transaction."""

from collections import defaultdict
from copy import deepcopy
from math import hypot

from .structure_compile import _edge
from .support_options import _footprint
from .wall_options import _height_band, _span
from .wallgraph import _connections


def _constraints(hosts, edges, item):
    """Return one side per normal. An opposed squeeze needs semantic review."""
    signs = {}
    constraints = []
    for key in sorted(hosts):
        p = edges[key]
        n = 1 - p.u
        side = 1 if item["position"][n] >= p.at else -1
        if signs.setdefault(n, side) != side:
            return []
        b = _footprint(item)
        needed = round(p.half - side * (b[n if side > 0 else n + 2] - p.at) + 0.01, 6)
        if needed > 0:
            constraints.append((p, n, side, needed))
    return constraints if len({n for _, n, _, _ in constraints}) == 2 else []


def _fit(doc, uid, item, constraints, fraction):
    # Exact minimum-displacement solution for two independent normal constraints.
    # Reserve at least half of each physical thickness and at least 4 cm.
    shift = [0.0, 0.0]
    for p, n, side, needed in constraints:
        allowed = fraction * max(0.0, min(p.half - 0.02, 2 * p.half - 0.04))
        shift[n] = round(side * max(abs(shift[n]), needed - allowed), 6)
    distance = hypot(*shift)
    if distance > min(0.30, 0.5 * min(item["size"][:2])) or distance and abs(item["position"][2]) > 0.04:
        return
    pos = [round(item["position"][i] + shift[i], 6) for i in range(2)] + [item["position"][2]]
    bounds = _footprint(dict(item, position=pos))
    plan = deepcopy(doc)
    rows = {e["id"]: e for e in plan["edges"]}
    relief = []
    for p, n, side, d in constraints:
        rem = round(d - abs(shift[n]), 6)
        if rem <= 0.001:
            continue
        a, b = max(bounds[p.u], p.ends[0]), min(bounds[p.u + 2], p.ends[1])
        if b <= a:
            continue
        bottom, top = _height_band(p, [uid], {uid: item})
        span = _span(p, [(a, b, uid, rem)], False, bottom, top)
        if not span or top - bottom < 0.15:
            return
        spec = dict(span=span, depth=rem, side=side, bottom=bottom, top=top)
        rows[p.key]["recess"] = spec
        relief.append(dict(wall=p.key, **spec))
    for profile in relief:
        name = profile["wall"]
        others = [r["wall"] for r in relief if r["wall"] != name]
        if others:
            rows[name]["recess"]["joint"] = others
    return plan, pos if distance else None, relief


def corner_options(doc, state, records):
    """Use a shared observed object to seed a connected L or T, never a distant pair."""
    if not records:
        return []
    edges = {
        e["id"]: _edge(e["id"], e, doc.get("height", 2.7))
        for e in doc["edges"]
        if e["kind"] == "wall" and not e.get("recess") and not e.get("transferred_to")
    }
    touching = defaultdict(dict)
    for r in records:
        for uid in r["contacts"]:
            touching[uid][r["wall"]] = r["pairs"].get(uid)
    out = []
    for uid, hosts in sorted(touching.items()):
        if (
            len(hosts) < 2
            or not hosts.keys() <= edges.keys()
            or not all(hosts.values())
            or uid in doc.get("support_witnesses", {})
        ):
            continue
        item = state["items"][uid]
        normals = _constraints(hosts, edges, item)
        if not normals:
            continue
        boxes = {
            g["id"]: g["boxes"][0]
            for g in state["view"].original["objects"]
            if g["id"] in hosts and len(g.get("boxes", [])) == 1
        }
        if boxes.keys() != hosts.keys():
            continue
        graph = _connections(boxes)
        # Do not let a long item's two independent ends seed a fictitious corner.
        if not any(near >= hosts.keys() - {k} for k, near in graph.items()):
            continue
        frames = list(dict.fromkeys(i for k in sorted(hosts) for i in hosts[k]))
        # Local relief first, then trade some relief for a smaller wall change.
        # A pure translation remains a diagnostic alternative, not a wall repair.
        for fraction in (1.0, 0.5, 0.0):
            fit = _fit(doc, uid, item, normals, fraction)
            if not fit:
                continue
            trial, pos, profiles = fit
            if not profiles and not pos:
                continue
            out.append(
                dict(
                    uid=uid,
                    kind="wall_corner" if profiles else "corner_refit",
                    issues=["wall"],
                    evidence=dict(
                        walls=sorted(hosts),
                        wall=profiles[0]["wall"] if profiles else min(hosts),
                        profiles=profiles,
                        members=[uid],
                        frames=frames,
                    ),
                    doc=trial,
                    positions={uid: pos} if pos else {},
                    automatic=True,
                )
            )
            break
    return sorted(out, key=lambda x: (bool(x["positions"]), -len(x["evidence"]["walls"]), x["uid"]))
