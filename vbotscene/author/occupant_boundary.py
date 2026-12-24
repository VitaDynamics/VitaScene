"""Challenge a provisional shell from measured occupants. Never use an asset as floor evidence."""

from collections import defaultdict
from copy import deepcopy

from ..floors import PITCH
from ..joinery import _without
from .scene_budget import budget_for
from .structure_compile import _edge, _floors
from .structure_floor import _barriers, _cells, _route_hits
from .structure_local import compile_reviewed
from .support_options import _enters, _footprint, _lower_level, _tail


def challenges(doc, items, hard, rays):
    """Coalesce full/low contacts without hiding a competing measured wall."""
    walls = {e["id"]: e for e in doc.get("edges", ())}
    conflicts = defaultdict(set)
    floor = {}
    for issue in hard:
        if not isinstance(issue, dict):
            continue
        if "covered_fraction" in issue:
            floor[issue["key"].split("/")[0]] = issue["covered_fraction"]
        if issue.get("check") not in ("full", "low", "front"):
            continue
        for c in issue.get("examples", ()):
            if not c.get("blocking", True):
                continue
            uid = c.get("a", c.get("key", "")).split("/")[0]
            host = (c.get("source_wall") or c.get("wall") or c.get("b", "")).split("/")[0]
            if host in walls:
                conflicts[uid].add(host)
    rows = []
    for uid in sorted((conflicts.keys() | floor.keys()) & items.keys()):
        item = items[uid]
        prior = sorted(k for k in conflicts[uid] if walls[k].get("evidence") == "inferred")
        peers = sorted(conflicts[uid].difference(prior))
        pair = rays.get(uid, {}).get("cited_depth_pair", [])
        if not prior and uid not in floor:
            continue
        rows.append(
            dict(
                uid=uid,
                inferred=prior,
                protected=peers,
                floor_fraction=floor.get(uid),
                frames=pair,
                footprint_m=[round(v, 4) for v in _footprint(item)],
                next="Recheck the short return and slab together. Compare the visible furniture face "
                "with the wall above. Preserve measured hosts and real openings. Do not shrink "
                "a confirmed object to clear a prior."
                if pair
                else "Verify pose in two near images first. A floor edge alone is not a placement cue.",
            )
        )
    return rows


def _ground_patch(survey, doc, footprint):
    slabs = _floors(doc["floors"])
    missing = _without([*footprint[:2], -0.12, *footprint[2:], 0, "#FFFFFF"], slabs)
    if len(missing) != 1 or len(doc["floors"]) >= budget_for(survey).floors:
        return
    box = missing[0]
    rect = [round(float(box[i]), 6) for i in (0, 1, 3, 4)]
    if min(rect[2] - rect[0], rect[3] - rect[1]) < PITCH:
        return
    if not any(
        abs(box[axis + 3 * side] - b[axis + 3 * (1 - side)]) <= 1e-5
        and b[1 - axis] <= box[1 - axis]
        and b[4 - axis] >= box[4 - axis]
        for b in slabs
        for axis in (0, 1)
        for side in (0, 1)
    ):
        return
    if _lower_level(survey, doc, rect) or _route_hits(survey.static.eyes, rect):
        return
    if any(_enters(rect, b) for b in _barriers(doc, {"scene": compile_reviewed(doc)})):
        return
    cells = _cells(survey, slabs)
    # Every cell centre under the missing footprint needs independent local ground.
    from math import ceil

    x, y, a, b = [ceil(v / PITCH - 0.5) for v in rect]
    if min(a - x, b - y) < 2 or (a - x) * (b - y) > 100:
        return
    if all((i, j) in cells for i in range(x, a) for j in range(y, b)):
        return rect


def options(survey, doc, items, rows, ledger):
    """Only trial free ends of unobserved inferred walls. Joined ends still face the graph guard."""
    measured = {r["id"]: r for r in ledger.get("edges", ())}
    for row in rows:
        uid = row["uid"]
        item = items[uid]
        if len(row["frames"]) < 2 or abs(item["position"][2]) > 0.04:
            continue
        trial = deepcopy(doc)
        affected = []
        footprint = _footprint(item)
        for e in trial["edges"]:
            if e["id"] not in row["inferred"] or e["kind"] != "wall" or e.get("holes"):
                continue
            evidence = measured.get(e["id"], {})
            if evidence.get("hit") != 0 or evidence.get("pending_recheck") or e.get("recess"):
                continue
            edge = _edge(e["id"], e, trial.get("height", 2.7))
            lo, hi = (
                max(edge.ends[0], footprint[edge.u] - 0.015),
                min(edge.ends[1], footprint[edge.u + 2] + 0.015),
            )
            cut = _tail(edge, lo, hi)
            if not cut or lo >= hi or hi - lo > 0.65:
                continue
            end, limit = cut
            e[end][edge.u] = limit
            for k in ("plane", "run", "start_node" if end == "a" else "end_node"):
                e.pop(k, None)
            affected.append(e["id"])
        patch = None
        if row["floor_fraction"] is not None:
            try:
                patch = _ground_patch(survey, trial, footprint)
            except ValueError:
                continue
            if not patch:
                continue
            trial["floors"].append(patch)
        if not (affected or patch):
            continue
        # Changing or removing this occupant restores its exact parent document.
        trial.setdefault("support_witnesses", {})[uid] = {
            k: deepcopy(item[k]) for k in ("asset", "position", "turn", "size")
        }
        yield dict(
            kind="occupant_boundary",
            uid=uid,
            issues=["floor" if patch else "wall"],
            doc=trial,
            automatic=True,
            evidence=dict(walls=affected, patch=patch, frames=row["frames"]),
        )
