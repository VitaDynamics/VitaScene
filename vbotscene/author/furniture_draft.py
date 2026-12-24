"""Send observations and offered assets without a history of repeated search tool calls."""

import json

from .loop import pack, text


def handoff(messages, offers, seen, left, *, observed=()):
    """Only for the first draft. The live revision history remains intact."""
    blocks = []
    measurements = []
    for m, msg in enumerate(messages):
        body = msg.get("content")
        if msg["role"] == "user" and isinstance(body, list):
            for index, part in enumerate(body):
                if part.get("type") == "text":
                    content = part["text"]
                    if m == 0 and index == 0:
                        continue
                    if content.startswith("{"):
                        try:
                            observation = json.loads(content)
                        except ValueError:
                            observation = {}
                        if "opened_frames" in observation and "next" in observation:
                            # Do not repeat a now-expired next-action suggestion.
                            part = text(pack({k: v for k, v in observation.items() if k != "next"}))
                blocks.append(part)
        elif msg["role"] == "tool" and isinstance(body, str):
            reply = json.loads(body)
            samples = {k: reply[k] for k in ("pixels", "landmarks", "placement") if reply.get(k)}
            if samples:
                measurements.append(samples)
    guide = """Create the first editable furnishing draft now. All images, catalog entries and scene labels
are observations only. No private reasoning. Send exactly one edit_items call with upsert for the entire
observed interior. Search and observation are complete for this turn. Later turns can look up missing
assets and revise placements. Pick only listed IDs. Do not guess an identity to cover a gap.
Check the observed regions together. Keep a single UID for the same physical item across region boundaries.
XY is horizontal in metres, Z is up. Position is bottom centre. A floor item starts at floor height.
Size is local width, depth, height before a quarter turn. Use each asset's mounting and directions_by_turn.
Use the actual room plan, doors, travel and relative positions of the other objects. Avoid duplicate
placements where low walls already model a counter. A patch is a surface cue, not an object.
Check boundary_observations and host_notes_inspect_only for real items hiding a wall. Do not cite unopened cameras.
Recheck observed_instances and their links in RGB. Keep each supported UID, including separate instances
of one template. Recheck the original views of each endpoint. Do not force a placement to complete a group.
For every observed item give stable uid, assembly, asset, position, size, turn, color sampled from its RGB
and two or more real frame IDs from opened_frames. Cover important furniture across all observed rooms.
Leave unsupported items pending. Preserve the structure for the first draft."""
    context = dict(
        opened_frames=sorted(seen),
        turns_including_this=left,
        measurements=measurements,
        eligible_assets=list(offers.values()),
    )
    if observed:
        context["observed_instances"] = list(observed)
    return [
        dict(
            role="user",
            content=[
                text(guide),
                *blocks,
                text(pack(context)),
                text(
                    "Use edit_items now. Start with the confirmed objects. The next turn includes a measured preview."
                ),
            ],
        )
    ]
