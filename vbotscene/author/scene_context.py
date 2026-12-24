"""One photo inventory shared across independent structure and placement histories."""

import json
from types import SimpleNamespace

from ..compiler import dump
from . import photo_inventory
from .loop import text
from .observation_coverage import Coverage
from .protocol import array, record
from .spatial_observations import SpatialObservations

MODES = ("off", "opening", "joint")
CUES = (
    "cabinet_face",
    "mounted",
    "window_sill",
    "fixed_seating",
    "glass_frame",
    "door_casing",
    "continuous_finish",
    "floor_transition",
    "ceiling_return",
    "freestanding",
)
USES = ("sleep", "bath", "cooking", "living", "work", "dining", "storage", "circulation", "unknown")
GUIDE = """Use the same item IDs throughout. Complete the inventory first. Optional cues concern large
items whose surroundings help distinguish structure from furniture. Give one visible clue per item,
referencing a photo containing it. Base finish continuity on baseboards, ceiling seams or continuous
texture. A floor transition or change of use alone does not imply a wall. Omit uncertain cues.
Use only the specified enums. Never supply coordinates beyond the requested visible boxes."""


def add_cues(context, tools, frames, factor):
    """Add optional bounded observations without changing the inventory call or its required fields."""
    cue = record(
        dict(
            uid=dict(type="string", maxLength=48),
            frame=dict(type="integer", enum=sorted(frames)),
            cue=dict(type="string", enum=list(CUES)),
            use=dict(type="string", enum=list(USES)),
        ),
        ["uid", "frame", "cue", "use"],
    )
    tools[0]["function"]["parameters"]["properties"]["cues"] = array(cue, 0, 6 * factor)
    context[0]["content"].insert(1, text(GUIDE))


def read_cues(calls, report, factor):
    if not report["items"]:
        return []
    try:
        args = json.loads(calls[0]["function"]["arguments"], object_pairs_hook=photo_inventory._strict)
        raw = args.get("cues")
    except (TypeError, ValueError, KeyError, IndexError, AttributeError):
        return []
    result, used = [], set()
    for row in (raw if isinstance(raw, list) else [])[: 6 * factor]:
        if not isinstance(row, dict):
            continue
        uid, frame, cue, use = (row.get(k) for k in ("uid", "frame", "cue", "use"))
        if not isinstance(uid, str) or uid in used or uid not in report["items"]:
            continue
        if type(frame) is not int or frame not in report["items"][uid]["boxes"]:
            continue
        if cue in CUES and use in USES:
            result.append(dict(uid=uid, frame=frame, cue=cue, use=use))
            used.add(uid)
    return result


def initial_frames(survey, obs):
    limit = min(survey.static.n, survey.budget.opening, survey.budget.photos)
    initial = obs.choose(limit)
    plan = getattr(survey, "spatial_plan", None)
    return plan.select(initial, limit) if plan is not None else initial


def prime(survey, out, call, mode):
    """Reuse the normal opening views. Optional observation failure never consumes editing turns."""
    out.mkdir(exist_ok=False)
    coverage = Coverage(survey.static)
    obs = SpatialObservations(survey.static, coverage)
    frames = initial_frames(survey, obs)
    session = SimpleNamespace(
        seen=set(frames), scan=survey.static, budget=survey.budget, out=out, coverage=coverage
    )
    stage = call.stage
    call.stage = "inventory"
    try:
        report = photo_inventory.collect(session, call, early=True)
    finally:
        call.stage = stage
    if report is not None:
        dump(out / "photo_inventory.json", dict(frames=sorted(frames), **report))
    survey.condition_mode = mode
    survey.prior_inventory = report
    survey.item_inputs = (coverage, obs, frames)
    return dict(
        mode=mode,
        frames=frames,
        objects=len(report["items"]) if report else 0,
        patches=sum(bool(r.get("patch")) for r in report["items"].values()) if report else 0,
        cues=len(report.get("cues", [])) if report else 0,
        status="available" if report and report["items"] else "no_conditions",
    )


def conditions(survey, graph, seen):
    from . import structure_conditions

    report = getattr(survey, "prior_inventory", None)
    if not report or not report["items"]:
        return {}
    data = structure_conditions.build(survey, graph, report, seen)
    if not data:
        return {}
    cues = {x["uid"]: x for x in report.get("cues", [])}
    for item in data["objects"]:
        if cue := cues.get(item["uid"]):
            item["visual_hypothesis"] = {
                "cue": cue["cue"],
                "use": cue["use"],
                "citable_rgb" if cue["frame"] in seen else "inspect_only": cue["frame"],
            }
    return data


def extra_views(data, seen, limit):
    """Complete nearby pairs first. A new pair must fit as a unit."""
    result = []
    for item in sorted(data.get("objects", []), key=lambda r: len(r.get("inspect_only", []))):
        pair = [i for i in item.get("inspect_only", []) if i not in seen and i not in result]
        if pair and len(pair) <= limit - len(result):
            result.extend(pair)
    return result
