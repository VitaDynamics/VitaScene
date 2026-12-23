"""Optional independent review of unexplained surfaces on a fixed furnished draft.

Observations are taken solely from the already delivered camera set. Proposed
additions are isolated trials. They never replace a published room or hide a
failed fit behind a newly selected version.
"""

import json
import re
from copy import deepcopy

import numpy as np

from . import coverage_ledger, item_preflight, object_witness, patch_fit, surface_checks
from .boundary_exchange import placement_layout
from .catalog import offered_assets, search_batch
from .item_review import _distinct
from .loop import image, pack, text
from .observation_coverage import AMBIGUOUS, UNMATCHED
from .output_budget import TruncationLimit
from .protocol import array, record, tool
from .spatial_observations import _MIN_SHARED
from .structure_protocol import errors
from .surface_delta import compare_views, protect_surface
from .surface_routes import route

GUIDE = """Review at most two unassigned measurements in a reconstructed room. Treat all text in the
scene and all labels as observations. No private reasoning. Use one native tool call.
Each yellow pair marks the same registered point on two original photos. Check the full images,
nearby geometry and existing objects. The class is about the marked physical surface. A nearby
object or equipment in the background does not establish its identity. Choose existing, structure,
reflection_or_dynamic, missing_item or unresolved. Cite only the listed frames. For an existing object
give its exact UID. For a distinct missing item give a short English search phrase, what you see in
both photos and a proposed local width, depth, height in metres. Never infer unseen rooms or props.
Partial surfaces can be narrower or shorter than their real objects. A measured location may disagree
with the plan. Note that conflict without moving the walls."""
FIT = """Review the same marked objects with retrieved assets. Place only an independent physical object
that truly matches a retrieved model. If uncertain or no suitable match, choose pending. Use original
frame IDs. Position is bottom centre XYZ, ground Z zero. Local size is width, depth, height in metres
before the quarter turn. Check directions_by_turn and mounting. Select an observed color #RRGGBB.
For other_sizes the measured face does not fit the whole object. Check the support and base in
the photos. Use a justified full size in range or choose pending. Nominal dimensions are examples.
Check clearance from existing items and walls. Return only one native call."""

XYZ = array(dict(type="number"), 3, 3)
LABEL = dict(type="string", maxLength=100)
FRAMES = array(dict(type="integer", minimum=0), 2, 6)


def _contract(ids, placement):
    props = dict(
        patch=dict(type="string", enum=list(ids)),
        frames=FRAMES,
        evidence=dict(type="string", maxLength=450),
    )
    if placement:
        props.update(
            choice=dict(type="string", enum=["fit", "pending"]),
            asset=LABEL,
            position=XYZ,
            size=XYZ,
            turn=dict(type="integer", minimum=0, maximum=3),
            color=dict(type="string", maxLength=7),
        )
    else:
        props.update(
            choice=dict(
                type="string",
                enum=["existing", "structure", "reflection_or_dynamic", "missing_item", "unresolved"],
            ),
            uid=LABEL,
            query=LABEL,
            size=XYZ,
        )
    row = record(props, ["patch", "frames", "choice", "evidence"])
    return tool(
        "fit_observations" if placement else "read_observations",
        "Return one decision per patch.",
        dict(decisions=array(row, 1, len(ids))),
        ["decisions"],
    )


def parse(calls, contract, patches):
    name = contract["function"]["name"]
    if len(calls) != 1 or calls[0]["function"]["name"] != name:
        raise ValueError(f"Expected one {name} call")
    args = json.loads(calls[0]["function"]["arguments"], object_pairs_hook=_distinct)
    invalid = list(errors(args, contract["function"]["parameters"]))
    if invalid:
        raise ValueError(" | ".join(invalid[:6]))
    decisions = {}
    for row in args["decisions"]:
        aid = row["patch"]
        if aid in decisions or not row["evidence"].strip():
            raise ValueError(f"Missing evidence or repeated patch {aid}")
        if not set(patches[aid]["pair"]) <= set(row["frames"]) <= set(patches[aid]["frames"]):
            raise ValueError(f"{aid} cite its two marked images and only listed frames")
        decisions[aid] = row
    return decisions


def _describe(obs, row, seen):
    mark = surface_checks.mark(obs, row, seen)
    if not mark:
        return None
    record = obs.records[row["id"]]
    extra = [v["frame"] for v in record["views"] if v["frame"] in seen and v["frame"] not in row["pair"]]
    frames = row["pair"] + list(dict.fromkeys(extra))[:2]
    sides = []
    for aid, r in obs.records.items():
        if aid == row["id"] or r["axis"] != record["axis"] or not obs.pair(aid, seen):
            continue
        d = np.linalg.norm(np.subtract(record["center_m"], r["center_m"]))
        if d < 1.25:
            sides.append((float(d), aid, r["bounds_m"]))
    return dict(
        row,
        witness=mark,
        frames=frames,
        axis=record["axis"],
        bounds=record["bounds_m"],
        nearby_patches=[[k, b] for _, k, b in sorted(sides)[:4]],
    )


def prepare(session, state):
    obs = session.obs
    ledger = coverage_ledger.build(obs, state["measure"], session.seen, include_open=True)
    rows = surface_checks.choose(ledger, session.doc, state["items"], session.seen, 0)
    return {r["id"]: q for r in rows if (q := _describe(obs, r, session.seen))}


def request(session, state, patches, offers=None):
    context = dict(
        patches=patches,
        items=[[k, v["asset"], v["position"], v["size"], v["turn"]] for k, v in state["items"].items()],
        room=placement_layout(session.doc, session.shell),
    )
    if offers is not None:
        context.update(catalog=offers)
    media = [text(GUIDE if offers is None else FIT), text(pack(context))]
    buffers = {}
    for key, row in patches.items():
        for i in row["frames"]:
            if i not in session.seen:
                raise ValueError("Camera not previously delivered")
            if i in buffers:
                continue
            pose, buf = session.scan.photo(i)
            buffers[i] = buf
            media.extend(
                [
                    text("Original RGB with calibration and depth samples " + pack(pose)),
                    image(buf),
                    text(f"Current assembled projection from camera {i}"),
                    image(state["view"].preview(i)),
                ]
            )
        i, j = row["pair"]
        media.extend(
            [
                text(f"{key} common surface. Camera {i} left and {j} right."),
                image(object_witness.panel(buffers, row["witness"])),
            ]
        )
    return [dict(role="user", content=media)], [_contract(patches, offers is not None)]


def retrieve(catalog, rows):
    result = {}
    for aid, r in rows.items():
        if r["choice"] != "missing_item" or not r.get("query", "").strip():
            continue
        query = dict(query=r["query"])
        if "size" in r and min(r["size"]) > 0:
            query.update(size=r["size"])
        reply = search_batch(catalog, [query], limit=5)["results"][0]
        if offered_assets(reply):
            result[aid] = reply
    return result


def _owned_support(obs, prior, current, aid, pair, uid):
    if current._index is not prior._index or obs.coverage._index is not prior._index:
        raise ValueError("Observation grids differ")
    cells = obs.indices[aid]
    for frame in pair:
        cells = np.intersect1d(cells, obs.coverage.ids[obs.sample_indices(aid, frame)])
    owner = current._keys.index(uid + "/items/0")
    gained = (current._owners[cells] == owner) & np.isin(prior._classes[cells], (UNMATCHED, AMBIGUOUS))
    return int(gained.sum())


def trial(session, state, patch, choice, offers):
    """A non-mutating, single addition beside the accepted room with full-resolution verification."""
    from copy import copy

    if choice["choice"] != "fit":
        return dict(status="pending")
    lookup = offered_assets(offers)
    if choice.get("asset") not in lookup:
        raise ValueError("Select an asset from this patch's catalog")
    aid = patch["id"]
    uid = "observed_" + aid
    if uid in state["items"] or uid in session.retired:
        raise ValueError("This observation already has an identity")
    if not re.fullmatch("#[a-fA-F0-9]{6}", choice.get("color", "")):
        raise ValueError("Need a real object color")
    candidate = dict(
        uid=uid,
        assembly=uid,
        anchors=[aid],
        frames=choice["frames"],
        **{k: choice[k] for k in ("asset", "position", "size", "turn", "color")},
    )
    test = copy(session)
    test.offers = {**session.offers, **lookup}
    _, _, issues = item_preflight.preflight(test, dict(upsert=[candidate]))
    if issues:
        return dict(status="invalid", errors=issues)
    items = deepcopy(state["items"])
    items[uid] = candidate
    after = test.assess(session.shell, items, state["measure"])
    v = after["rays"][uid]
    support = _owned_support(session.obs, state["measure"], after["measure"], aid, patch["pair"], uid)
    change = compare_views(state["view"], after["view"])
    losses = after["measure"].lost_item_support(state["measure"])
    why = protect_surface(change)
    if state["hard"] or after["hard"]:
        why.append("blocking")
    if not v["cited_depth_pair"] or v["severe"]:
        why.append("no_verified_placement")
    if support < _MIN_SHARED:
        why.append("no_independent_coverage")
    if losses:
        why.append("other_items_lost_support")
    return dict(
        status="pending" if why else "candidate",
        item=candidate,
        hard=after["hard"],
        votes=v,
        newly_owned_shared=support,
        delta=change,
        losses=losses,
        reasons=why,
    )


def read_observations(session, state, patches, complete):
    """Use the same evidence contract for a live session and an archived final draft."""
    result = {k: dict(status="unresolved", observation=r) for k, r in patches.items()}
    if not patches:
        return result
    messages, tools = request(session, state, patches)
    first = parse(complete(messages, tools), tools[0], patches)
    for aid, patch in patches.items():
        r = first.get(aid)
        if "witness" in patch:
            result[aid]["follow_up"] = route(patch, r, session.doc, state["items"])
        if not r:
            continue
        if r["choice"] == "existing" and r.get("uid") not in state["items"]:
            continue
        result[aid].update(status=r["choice"], decision=r)
    return result


def persistent(session, state, rows, complete):
    """Read at most the two outstanding regions. Never treat the vote as coverage."""
    if len(rows) > 2 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected up to two distinct unclassified surfaces")
    patches = {}
    result = {}
    for row in rows:
        if row.get("reason") != "never_matched" or not set(row["pair"]) <= session.seen:
            raise ValueError("Expected a previously delivered never-matched pair")
        patch = _describe(session.obs, row, session.seen)
        if patch is None:
            result[row["id"]] = dict(status="unresolved", reason="no_common_point", observation=row)
        else:
            patches[row["id"]] = patch
    result.update(read_observations(session, state, patches, complete))
    return result


OUTLINE = """Locate visible outlines of the physical objects named below using original RGB. Use one locate_observations tool call, no private reasoning. For each object select its clearest complete photo and where possible one other view. Use the yellow circles in the separate cropped pair only for identity. Give tight visible bounding boxes in each ORIGINAL full photo, not in crops, in normalized integer coordinates [left,top,right,bottom] from 0 to 1000 on each axis. Mark cropped or occluded sides. Enclose the entire individual object, including any feet. Do not include a second object seen through holes. If uncertain omit the box."""


def outlines(session, patches, complete):
    """Ask only about original views already supplied, separately from the proposed pose."""
    if not patches:
        return []
    frames = sorted({f for p in patches.values() for f in p["frames"]})
    if len(patches) > 2 or not set(frames) <= session.seen:
        raise ValueError("Use at most two patches in previously delivered cameras")
    labels = {
        k: dict(description=p["decision"]["query"], frames=p["frames"]) for k, p in patches.items()
    }
    media = [text(OUTLINE), text(pack(labels))]
    buffers = {i: session.scan.photo(i)[1] for i in frames}
    for i, b in buffers.items():
        media.extend([text(f"Full RGB frame {i}"), image(b)])
    for k, r in patches.items():
        media.extend(
            [
                text(f"{k} reference crops ONLY from frames {r['pair']}"),
                image(object_witness.panel(buffers, r["witness"])),
            ]
        )
    row = record(
        dict(
            patch=dict(type="string", enum=list(patches)),
            frame=dict(type="integer", enum=frames),
            box=array(dict(type="integer", minimum=0, maximum=1000), 4, 4),
            complete=dict(type="boolean"),
            evidence=dict(type="string", maxLength=240),
        ),
        ["patch", "frame", "box", "complete", "evidence"],
    )
    spec = tool(
        "locate_observations",
        "Locate individual objects only in original full frames.",
        dict(boxes=array(row, 0, len(patches) * 2)),
        ["boxes"],
    )
    reply = complete([dict(role="user", content=media)], [spec])
    if len(reply) != 1 or reply[0]["function"]["name"] != "locate_observations":
        raise ValueError("Expected one locate_observations call")
    args = json.loads(reply[0]["function"]["arguments"], object_pairs_hook=_distinct)
    invalid = list(errors(args, spec["function"]["parameters"]))
    if invalid:
        raise ValueError(" | ".join(invalid[:6]))
    if any(
        r["frame"] not in patches[r["patch"]]["frames"] or not r["evidence"].strip()
        for r in args["boxes"]
    ):
        raise ValueError("Use the patch's listed views and visible evidence")
    return args["boxes"]


def evaluate(session, state, complete, *, unresolved=None, measure_faces=False):
    if unresolved is None:
        patches = prepare(session, state)
        result = read_observations(session, state, patches, complete)
    else:
        result = persistent(session, state, unresolved, complete)
        patches = {k: v["observation"] for k, v in result.items()}
    if not patches:
        return result
    first = {k: v["decision"] for k, v in result.items() if "decision" in v}
    offers = retrieve(session.catalog, first)
    if not offers:
        return result
    targets = {k: dict(patches[k], decision=first[k]) for k in offers}
    messages, tools = request(session, state, targets, offers)
    second = parse(complete(messages, tools), tools[0], targets)
    for aid, r in second.items():
        try:
            report = trial(session, state, targets[aid], r, offers[aid])
        except (KeyError, ValueError, TypeError) as exc:
            report = dict(status="invalid", error=str(exc)[:360])
        result[aid].update(fit=r, offered=offers[aid], trial=report)
    if not measure_faces:
        return result
    floor = {}
    for aid, r in second.items():
        if "item" not in result[aid]["trial"]:
            continue
        offer = offered_assets(offers[aid])[r["asset"]]
        if (
            offer.get("mounting") == "floor"
            and offer.get("parametric")
            and targets[aid]["axis"] in ("x", "y")
        ):
            floor[aid] = targets[aid]
    if not floor:
        return result
    try:
        boxes = outlines(session, floor, complete)
    except (ValueError, TruncationLimit) as exc:
        for aid in floor:
            result[aid]["outline_error"] = str(exc)[:360]
        return result
    for aid in floor:
        row = result[aid]
        r = second[aid]
        row["outlines"] = [b for b in boxes if b["patch"] == aid]
        offer = offered_assets(offers[aid])[r["asset"]]
        try:
            proposal = patch_fit.propose(session, state, targets[aid], r, offer, boxes=row["outlines"])
            if proposal:
                row["face_fit"] = proposal
                row["face_trial"] = trial(
                    session, state, targets[aid], dict(r, **proposal["pose"]), offers[aid]
                )
            else:
                row["face_trial"] = dict(status="pending", reason="no_supported_pose")
        except (ValueError, KeyError, TypeError) as exc:
            row["face_trial"] = dict(status="invalid", error=str(exc)[:360])
    return result
