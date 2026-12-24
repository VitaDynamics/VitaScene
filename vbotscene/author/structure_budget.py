"""Budget pre-draft evidence in model turns, not in individual tool calls."""

from copy import deepcopy

from .scene_budget import DEFAULT

OPENING_TURNS = DEFAULT.inspect_turns
SAMPLE_TURNS = DEFAULT.landmark_turns


def geometry_limits(budget):
    """Scale whole-scene lists within the parser bounds in structure_compile."""
    return dict(
        edges=budget.edges,
        rooms=min(50 * budget.factor, 256),
        floors=budget.floors,
        reserve=48 * budget.factor,
        pending=20 * budget.factor,
        stairs=16 * budget.factor,
    )


def photo_batch(budget):
    """Independent view requests can return more images on a larger survey."""
    return budget.photo_batch


def remaining(trace, compiled, limits=DEFAULT):
    if compiled:
        return {}
    reads = {r["turn"] for r in trace if r["tool"] == "inspect_structure"}
    measured = {r["turn"] for r in trace if r.get("landmarks")}
    # Permit one targeted lookup after a failed draft, with the complete schema.
    # An invalid inspection alone cannot reset the budget.
    attempts = [r["turn"] for r in trace if r["tool"] in ("draft_structure", "revise_structure")]
    if attempts and not any(i > max(attempts) for i in reads):
        return dict(
            inspection_turns=1,
            landmark_turns=1,
            next="Correct the failed edit. Inspect only the missing evidence if necessary.",
        )
    left = max(0, limits.inspect_turns - len(reads)) if not attempts else 0
    pixels = min(left, max(0, limits.landmark_turns - len(measured)))
    return dict(
        inspection_turns=left,
        landmark_turns=pixels,
        next=(
            "Submit the whole draft now. Keep uncertain spans pending. Inspections reopen after the draft."
            if not left
            else "Draft now or inspect uncovered RGB, runs and profile sections together. Landmark queries reopen after the draft."
            if not pixels
            else "Batch independent views and landmark lists. Submit one whole draft as soon as the main runs are known."
        ),
    )


def tools(schemas, choices, budget, *, saved=0, rejected=False):
    """Derive per-turn contracts without mutating the full schema used by later revisions."""
    result = []
    for name in choices:
        schema = schemas[name]
        if name == "revise_structure":
            if not saved and not rejected:
                continue
            # A compiled draft with blockers is still a saved version. Only a
            # failed edit retained by Session.submit has a separate repair target.
            schema = deepcopy(schema)
            fn = schema["function"]
            props = fn["parameters"]["properties"]
            if saved:
                props["base"]["maximum"] = saved - 1
                fn["description"] += f" Saved base 0..{saved - 1}, default {saved - 1}."
            else:
                props.pop("base")
                props["returned"]["enum"] = [True]
                fn["parameters"]["required"].append("returned")
            if rejected:
                fn["description"] += " Use returned:true to patch the rejected candidate."
            else:
                props.pop("returned")
        if name == "inspect_structure" and budget:
            if not budget["inspection_turns"]:
                continue
            if not budget["landmark_turns"]:
                schema = deepcopy(schema)
                fn = schema["function"]
                for field in ("pixels", "regions"):
                    fn["parameters"]["properties"].pop(field)
                fn["description"] = (
                    "Batch uncovered RGB frames, B runs, P planes or height sections. Landmark measurements reopen after the draft."
                )
        result.append(schema)
    return result
