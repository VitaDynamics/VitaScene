"""Measure one rejected elevated proposal in the next local review, without applying it."""

from copy import copy

from ..casework import TEMPLATES
from ..facing import _DIRECTIONS
from .item_preflight import _size_problem
from .surface_delta import compare_views

GUIDE = """
wall_trial measures the previous elevated proposal with a compatible wall template. Pixel changes
use the same static depth rays out to four metres. affected_items names previously matched
neighbours losing first hits. route_hits lists blocked path locations in world XYZ.
Check the wall, fixtures and support in both photos. If verified,
explicitly refit with region_presence=present, the listed asset and an elevated position. A trial
does not change your base item. Preserve observed neighbours, avoid the route and correct any
contradicted pose. Leave the identity pending if uncertain."""


def backed(item, box):
    """Require one unbroken cut wall face behind the entire proposed back."""
    x, y, z = item["position"]
    w, d, h = item["size"]
    if min(w, d, h) <= 0 or z <= 0.04:
        return False
    direction = _DIRECTIONS[item["turn"]]
    axis = int(direction[1] != 0)
    side = 1 - axis
    sign = direction[axis]
    face = axis + 3 if sign > 0 else axis
    center = (x, y)
    gap = sign * (center[axis] - box[face]) - d / 2
    return (
        -0.01 - 1e-8 <= gap <= 0.08 + 1e-8
        and box[side] <= center[side] - w / 2
        and center[side] + w / 2 <= box[side + 3]
        and box[2] <= z
        and z + h <= box[5]
    )


def _option(session, view, row, proposal):
    source = row["item"]
    if row["mount"] != "floor" or any(
        source.get(k) != proposal.get(k) for k in ("uid", "assembly", "asset")
    ):
        return
    category = session.offers[source["asset"]].get("anchor_category")
    for name, spec in TEMPLATES.items():
        if spec.mounting != "wall" or spec.category != category:
            continue
        if _size_problem(session.catalog, name, proposal["size"]):
            continue
        offers = session.catalog.combined(name, mounting="wall", limit=1)
        if not offers or offers[0].get("name") != name:
            continue
        offer = session.offers.get(name, offers[0])
        if (offer.get("tier"), offer.get("anchor_category"), offer.get("mounting")) != (
            "native",
            category,
            "wall",
        ):
            continue
        for g in view.scene["objects"]:
            if g["role"] == "wall":
                for box in g.get("boxes", ()):
                    if backed(proposal, box):
                        return offer, g["id"], box[:6]


def probe(session, view, rows, history):
    """One read-only attempt. A prior RGB judgement never grants new citation permissions."""
    if not history:
        return
    for uid, proposal in history[-1].get("raised_fits", {}).items():
        if uid not in rows:
            continue
        row = rows[uid]
        option = _option(session, view, row, proposal)
        if not option:
            continue
        offer, wall, box = option
        name = offer["name"]
        item = dict(proposal, asset=name)
        scratch = copy(session)
        scratch.offers = {**session.offers, name: offer}
        try:
            state = scratch.assess(
                session.shell, {**session.current, uid: item}, session.saved[-1]["measure"]
            )
        except ValueError:
            # An invalid trial must not prevent other objects from reaching review.
            return
        delta = compare_views(view, state["view"], moving=[uid], trace_neighbors=True)
        votes = state["rays"][uid]
        row["wall_trial"] = dict(
            asset=name,
            wall=wall,
            backing=box,
            position=item["position"],
            size=item["size"],
            turn=item["turn"],
            severe=votes["severe"],
            positive_pair=bool(votes["positive_pair"]),
            room_blockers=len(state["hard"]),
            previous_blockers=len(session.saved[-1]["hard"]),
            route_hits=[
                dict(check=issue["check"], xyz=hit["xyz"])
                for issue in state["hard"]
                if isinstance(issue, dict) and issue.get("check") in ("full_walk", "low_walk")
                for hit in issue.get("hits", ())
                if hit.get("key", "").split("/")[0] == uid and "xyz" in hit
            ][:2],
            affected_items=dict(list(delta["affected_items"].items())[:3]),
            **{k: delta[k] for k in ("gained", "lost", "new_early", "lost_stationary_item")},
        )
        row["mount_alternatives"].append(offer)
        session.offers.setdefault(name, offer)
        return


def verify(trial, decision, item):
    if decision.get("region_presence") != "present" or "position" not in decision:
        raise ValueError(f"{item['uid']} verify presence and specify the wall-mounted position")
    if not backed(item, trial["backing"]):
        raise ValueError(f"{item['uid']} place the full back on the listed solid wall face")
    if trial.get("route_hits") and all(trial[k] == item[k] for k in ("position", "size", "turn")):
        raise ValueError(
            f"{item['uid']} this exact pose blocks the measured path at {trial['route_hits'][0]['xyz']}. "
            "Revise geometry against the visible face and path or keep the identity pending. "
            "Do not repeat the trial or change citations alone."
        )


def changed_proposal(entry):
    """A repeated floor constraint may hide a different, supported wall pose."""
    for uid, trial in entry.get("wall_trials", {}).items():
        item = entry.get("raised_fits", {}).get(uid)
        if item and backed(item, trial["backing"]):
            if any(item[k] != trial[k] for k in ("position", "size", "turn")):
                return True
    return False
