"""Preserve model-authored geometry for diagnostic placement only."""

import json

from .draft_recovery import RequestBudgetExhausted
from .output_budget import TruncationLimit

STALL_TURNS = 3


def preferred(versions):
    """Rank compiled drafts for inspection. This must never choose an official export."""

    def rank(item):
        d = item["detail"]
        slab = d["slab"]
        return (
            bool(d["blockers"]),
            not d["spaces"],
            bool(d.get("path_conflicts") or any(r.get("reason") == "track" for r in d["hard"])),
            d["blockers"],
            slab["outside_m2"],
            d["depth"]["early"],
            -(slab.get("paired_covered_m") or 0),
            -item["id"],
        )

    return min(versions, key=rank)


def advanced(batch):
    """A whole turn can have many tools. Cached evidence and rejected edits add nothing."""
    return any(
        row.get("accepted")
        and (
            row.get("version") is not None
            or row.get("opened")
            or row.get("new_samples")
            or row.get("depth_groups")
            or reply.get("sections")
        )
        for row, reply, _ in batch
    )


def interruption(error, complete, previous_event, *, stage="structure"):
    """Recover only known ceilings or a new, explicitly metered transport interruption."""
    if isinstance(error, RequestBudgetExhausted):
        return "structure_request_reserve"
    if isinstance(error, TruncationLimit):
        return "truncated_twice"
    events = getattr(complete, "events", None)
    if not isinstance(events, list) or not events or events[-1] is previous_event:
        return None
    event = events[-1]
    if event.get("stage") != stage:
        return None
    info = event.get("interruption", {})
    if info.get("error") != type(error).__name__ or getattr(error, "filename", None):
        return None
    if info.get("http_status") not in (None, 408, 429, 500, 502, 503, 504):
        return None
    # Meter appends before persisting. A storage timeout during that write must
    # propagate, even if the model service itself also timed out.
    try:
        persisted = json.loads(complete.log.read_bytes())
    except (AttributeError, OSError, ValueError):
        return None
    if not isinstance(persisted, list) or len(persisted) != len(events) or persisted[-1] != event:
        return None
    return "transport_interrupted"
