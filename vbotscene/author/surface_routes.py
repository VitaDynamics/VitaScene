"""Keep semantic votes and the measured position of a never-matched patch independent."""

import numpy as np

from .item_surfaces import bounds
from .observation_coverage import TOL
from .surface_checks import _distance


def _distance_to_item(p, item):
    return float(np.linalg.norm(p - np.clip(p, *bounds(item))))


def _nearby(p, doc):
    near = []
    for e in doc["edges"]:
        if e.get("kind") in ("limit", "unknown", "open") or not e.get("a") or not e.get("b"):
            continue
        if p[2] > e.get("height", doc.get("height", 2.7)) + TOL:
            continue
        gap = max(0.0, _distance(p, e) - e.get("thickness", 0.12) / 2)
        if gap <= TOL:
            near.append((gap, e["id"]))
    return [k for _, k in sorted(near)]


def route(patch, decision, doc, items):
    """Classify the next check. A label, a nearby wall or an envelope is never a hit."""
    p = np.asarray(patch["witness"]["xyz"])
    out = dict(route="unresolved", measured=False, nearby_edges=_nearby(p, doc), decision=decision)
    if decision is None:
        return dict(out, reason="missing_vote")
    label = decision["choice"]
    if label == "existing":
        key = decision.get("uid")
        if key not in items:
            return dict(out, reason="unknown_uid")
        gap = _distance_to_item(p, items[key])
        return dict(
            out,
            route="refit" if gap <= TOL else "check_identity_and_pose",
            distance_to_item_m=round(gap, 4),
        )
    if label == "structure":
        return dict(out, route="inspect_boundary" if out["nearby_edges"] else "locate_structure")
    if label == "reflection_or_dynamic":
        return dict(out, route="verify_reflection_or_motion")
    if label == "missing_item":
        if not decision.get("query", "").strip():
            return dict(out, reason="missing_query")
        return dict(out, route="retrieve")
    return out
