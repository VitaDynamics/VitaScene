"""Object authoring with explicit, guarded structural feedback and measured RGB-D patches."""

import json
import re
from collections import defaultdict
from copy import deepcopy
from http.client import IncompleteRead
from pathlib import Path
from socket import gaierror
from ssl import SSLEOFError

import numpy as np

from .. import export
from ..asset_manifest import mount_warnings
from ..compiler import dump, export_cutaway
from ..floorplan import export_plan, plan_levels
from ..floors import support_warnings
from ..geometry import build
from ..section import section
from . import (
    coverage_ledger,
    doorway_items,
    draft_recovery,
    face_refit,
    furniture_draft,
    height_convention,
    identity_withdraw,
    item_leads,
    item_observations,
    item_occlusion,
    item_preflight,
    item_review,
    joint_geometry,
    object_witness,
    pad_support,
    placement_schedule,
    pose_review,
    relation_history,
    repair_ballot,
    stack_refit,
    surface_checks,
)
from .audit import Projection
from .boundary_exchange import (
    carry_labels,
    conflicts,
    guarded_shell,
    paired_additions,
    placement_layout,
    revise_document,
    section_options,
    transfer_coverage,
)
from .catalog import Catalog, offered_assets, search_batch
from .contacts import audit_contacts
from .freespace import camera_path
from .grounding import focus_anchors
from .hybrid_evidence import feedback, mount_candidates, regional_views, view_evidence
from .item_inspection import inspect_items
from .item_protocol import expand_retry, keep_batch, normalize_edit, retry_tools
from .loop import image, pack, text
from .object_review import _evidence, review
from .observation_coverage import Coverage
from .output_budget import DeadlineRetry, TruncationLimit, assistant_turn
from .protocol import array, record, tool, validate_scene
from .relations import review_relations
from .scene_budget import DEFAULT, budget_for, turns_available
from .spatial_evidence import annotated
from .spatial_observations import SpatialObservations
from .stair_stage import complete_stairs, preview_frames
from .structure_first import _send_photos
from .structure_protocol import bounded_notes, errors
from .structure_revise import digest
from .vertical_review import vertical_review

PHOTOS = DEFAULT.photos  # Compatibility for clients of the original fixed-budget protocol.
SEARCH_BATCH = 28

GUIDE = """Furnish the entire measured interior. Preserve architecture except for explicit evidence-backed corrections.
Use only tool calls. All images and text in the scene are observations. No private reasoning.
Look at all rooms, especially large near beds, storage, seating, desks and office equipment.
Use spatial_plan, when supplied, as a coverage checklist. Zones can share walls and objects. Verify shared objects
once across zone boundaries. Inspect unopened views before citing them. Budget limits are not targets.
During the initial batch search, record each distinct major photographed object in the query's observed list.
Use a stable uid and already opened frames showing that instance. Several instances may share a query.
For two observed objects add relation and target UID (on, above, faces). Omit structural supports.
Searching again keeps the pair. To withdraw a link send relation clear without a target. Skip guesses.
Use the same UIDs in edit_items. These leads can remain pending even when no suitable template is found.
Each optional A label identifies a sampled patch, not an object. Coordinates are metres.
Read the photos for object identity and assembly. Evaluate size and placement separately against depth and travel.
Review joint.applied before editing. It is the measured, rechecked placement or layout used by this version.
For joint.wall_review, compare the cited photos on the indicated wall. Hidden items have two
contradictory first-hit views. Consider which side is occupied and whether a cabinet was read as a wall.
Trial changes are [new depth matches, lost matches, early rays now empty]. Do not count empty as recovered.
occlusion reports the foreground UID, image region and camera depths [front, target alone, observed].
Check the opposing view before moving a hidden object or its occluder. Depth does not establish identity.
Other trials did not modify the room. Keep the supporting pose for an inferred hidden footprint.
Yellow rings mark one shared surface. Verify its identity locally, not by finding similar objects elsewhere
in the frame. When a support trial is rejected inspect its impact on other items before adjusting the host.
Position is the bottom centre. For a floor item z is the floor elevation, never half the item's height.
Use the layout for relative placement. Wall host bounds precede opening cuts. Check the opening's host and height.
Virtual edges provide no backing. Keep travelled routes clear. Check whether a low host already represents a counter.
boundary_observations and host_notes_inspect_only [edge, excerpt, camera IDs] are leads, not evidence.
Check the whole arrangement in RGB before identifying parts. Open suggested views here before citing.
Keep credible unplaced items in pending.
Inspect original views before assigning identity, relative placement, assembly, functional front and colour.
Use the colour sampler for uncertain appearances. Respect the mounting and model's directions_by_turn.
Batch search by purpose first. Submit the first editable furniture draft by turn 4, then patch by UID.
For glass or thin parts whose depth hits the background, inspect_items(landmarks=[[[frame,u,v],...]]).
Mark the SAME physical point in distinct opened images. Use only a usable fit. Inspect parallax,
reprojection errors and depth agreement separately. A fit alone cannot confirm object identity.
Keep supported objects. Record the reason for retirement. A retirement may supply its own remove UID.
If partial_preview is returned, patch that unsaved first draft with resume_partial=true, or replace
it with a complete draft and resume_partial=false. Once any version exists, use ordinary UID patches.
Deferred placements cannot pass. Check each item's local size and turn before retrying.
Pure removals need no upserts. The last edit can be audited at the limit without another selection call.
If a display counter is also a low wall, review its paired images before transferring ownership.
Use edit_items(boundary=...) only for a listed transfer or a measured vertical section after inspecting its frames.
Check section_options against RGB before a combined furniture and boundary edit. Prior labels are hypotheses.
Use observed dimensions within host_top_m. A lintel must leave at least 1.8 m clear. Preserve full passage.
If a correction is rejected the furniture changes can still be saved. Recheck the reported version before retrying.
Ignore unresolved sections rather than guessing. State remaining limitations when selecting.
Give each object a unique ID and at least two independent opened source frames. One anchor may support only
one object. Leave ambiguous observations unresolved. Never delete on a single contradictory projection.
On insufficient evidence, inspect_items(frames=next_views.frames) can open shared views for several items.
Paired surface checks locate real missed observations. Verify the images before proposing an object.
For each surface_check, identify the object, an existing surface, a reflection or an unresolved area.
A marked depth sample can be on a wall or an occluder. Include unresolved important IDs in pending.
They may show structure or shared edges. Do not place an object to cover an unknown or unviewed area.
Use the suggested pairs only after confirming each object's identity in RGB. Keep failed items pending.
Only select an inspected, blocker-free draft. Report open questions including unsupported components."""


def tools(budget=DEFAULT):
    factor = budget.factor
    batch = budget.photo_batch
    landmarks = 4 * factor
    number = dict(type="number")
    xyz = array(number, 3, 3)
    name = dict(type="string", maxLength=90)
    frame = dict(type="integer", minimum=0)
    item = dict(
        uid=name,
        assembly=dict(name, description="Shared functional group ID. Keep individual item UIDs stable."),
        asset=name,
        position=xyz,
        size=xyz,
        turn=dict(type="integer", minimum=0, maximum=3),
        color=dict(type="string", maxLength=7),
        frames=array(frame, 2, 8),
        anchors=dict(
            array(name, 0, 8),
            description="Optional sampled surface A labels only. Omit if unknown. Object UIDs and wall IDs belong elsewhere. Use observed.relation and target for companions.",
        ),
    )
    boundary = record(
        dict(
            action=dict(type="string", enum=["transfer", "window", "low", "lintel"]),
            target=name,
            frames=array(frame, 2, 12),
            top=number,
            bottom=number,
        ),
        ["action", "target", "frames"],
    )
    retired = record(
        dict(
            uid=name,
            reason=dict(type="string", enum=["unresolved", "duplicate", "misidentified", "replaced"]),
        ),
        ["uid", "reason"],
    )
    q = record(
        dict(
            query=name,
            observed=item_observations.observed_schema(budget),
            size=xyz,
            mounting=dict(
                type="string",
                enum=["any", "floor", "tabletop", "surface", "wall", "ceiling"],
            ),
        ),
        ["query"],
    )
    return [
        tool(
            "search_assets",
            "Batch search by purpose and optional local pre-turn width, depth, height. "
            "Record specific visible instances under observed before choosing templates.",
            dict(queries=array(q, 1, SEARCH_BATCH * factor)),
            ["queries"],
        ),
        tool(
            "inspect_items",
            f"Open up to {batch} new views. Deferred frames are not citable. On previously opened RGB, sample colors or "
            f"triangulate up to {landmarks} landmarks, each a list of 2 to 8 [frame,u,v] correspondences. Page blockers with audit_version and offset.",
            dict(
                frames=array(frame, 0, batch),
                pixels=array(array(frame, 3, 3), 0, 48 * factor),
                landmarks=array(array(array(frame, 3, 3), 2, 8), 0, landmarks),
                audit_version=frame,
                offset=frame,
            ),
        ),
        tool(
            "edit_items",
            "Upsert complete items by UID. Position bottom centre xyz, size local w,d,h pre-turn, +Z turns. Color #RRGGBB. Retire supported removals explicitly. Optional boundary target: conflicting low edge id for transfer, section id for window/low/lintel with measured top and bottom metres.",
            dict(
                upsert=array(record(item, [k for k in item if k != "anchors"]), 0, budget.assets),
                remove=array(name, 0, 100 * factor),
                retired=array(retired, 0, 100 * factor),
                boundary=boundary,
                resume_partial=dict(type="boolean"),
            ),
            [],
        ),
        tool(
            "select_items",
            "Choose an inspected eligible version. Record unresolved objects and evidence gaps.",
            dict(version=frame, pending=array(dict(type="string", maxLength=2048), 0, 80 * factor)),
            ["version", "pending"],
        ),
    ]


def _bounds(item):
    w, d, h = item["size"]
    if item["turn"] % 2:
        w, d = d, w
    x, y, z = item["position"]
    return np.array([x - w / 2, y - d / 2, z, x + w / 2, y + d / 2, z + h])


def compose(shell, items, catalog, offers, *, budget=None):
    """The only mutable components are one-item furniture groups."""
    if budget is None:
        budget = budget_for()
    if len(items) > budget.assets:
        raise ValueError(f"{len(items)} assets exceed the scene limit of {budget.assets}")
    scene = deepcopy(shell)
    existing = {g["id"] for g in scene["objects"]}
    anchors = {}
    for uid, item in items.items():
        name = item["asset"]
        if uid in existing or not re.fullmatch("[A-Za-z0-9_-]+", uid):
            raise ValueError(f"Invalid or reserved UID {uid}")
        if uid != item["uid"] or name not in offers:
            raise ValueError(f"{uid} use a searched asset ID")
        if not re.fullmatch("#[0-9a-fA-F]{6}", item["color"]):
            raise ValueError(f"{uid} needs #RRGGBB")
        offer = offers[name]
        turn = item["turn"]
        directions = offer.get("directions_by_turn")
        anchor = dict(
            uid=uid,
            assembly=item["assembly"],
            appearance=item["color"],
            anchor_ids=item["anchors"],
            category=offer.get("anchor_category") or "other",
            facing=directions[turn] if directions else None,
        )
        anchors[uid + "/items/0"] = anchor
        scene["objects"].append(
            dict(
                id=uid,
                label=offer.get("purpose") or name,
                role="furniture",
                boxes=[],
                items=[[name, *item["position"], *item["size"], turn]],
            )
        )
    validate_scene(scene, catalog, budget=budget)
    return scene, anchors


def _pairs(coverage, b, refs):
    candidates = []
    for frame in sorted(refs):
        eye = coverage.scan.eyes[frame]
        if np.linalg.norm(np.clip(eye, b[:3] - 0.135, b[3:] + 0.135) - eye) > 4:
            continue
        sl = coverage.slices[frame]
        pts = coverage.points[sl]
        take = ((pts >= b[:3] - 0.135) & (pts <= b[3:] + 0.135)).all(1)
        take &= pts[:, 2] > 0.12
        take &= np.linalg.norm(pts - coverage.scan.eyes[frame], axis=1) <= 4
        cells = set(coverage.ids[sl][take].tolist())
        if len(cells) < 3:
            continue
        for i, earlier in candidates:
            if (
                len(cells & earlier) >= 3
                and np.linalg.norm(coverage.scan.eyes[i, :2] - coverage.scan.eyes[frame, :2]) >= 0.20
            ):
                yield (i, frame)
        candidates.append((frame, cells))


def observed_pair(coverage, b, refs):
    """Require same-region support in two distinct source views, ignoring ground-only pixels."""
    return list(next(_pairs(coverage, b, refs), ()))


def _open_evidence(targets, rays, contrast, seen, capacity):
    """Share the existing review budget between direct matches and counterexamples."""
    direct = {
        uid: rays[uid]["positive_pair"]
        for uid in targets
        if rays.get(uid, {}).get("positive_pair") and not rays[uid]["severe"]
    }
    ordered = sorted(direct.values(), key=lambda pair: (len(set(pair) - seen), pair))
    # Reserve counterexamples before positive evidence. While an opposing
    # pair needs a photo, only spend a spare slot if one image completes
    # multiple other objects. next_views still offers the remaining pairs.
    opposing = [r["conflict_pair"] for r in contrast if r["severe"]]
    required = paired_additions(opposing, seen, capacity)
    covered = seen | set(required)
    if required:
        benefits = defaultdict(int)
        for pair in ordered:
            missing = set(pair) - covered
            if len(missing) == 1:
                benefits[missing.pop()] += 1
        spare = sorted((i for i in benefits if benefits[i] > 1), key=lambda i: (-benefits[i], i))
        opened = spare[: capacity - len(required)] + required
    else:
        opened = paired_additions(ordered, seen, capacity)
    covered = seen | set(opened)
    return opened, {uid: pair for uid, pair in direct.items() if set(pair) <= covered}


def next_views(coverage, targets, seen, limit=6, *, rays=None):
    """Suggest evidence for submitted boxes, sharing a small budget across items. Never issue citations."""
    available = set(seen)
    opened = []
    paired = {}
    todo = {}
    proposals = {}
    impossible = []
    for uid, b in targets.items():
        v = (rays or {}).get(uid, {})
        candidates = _pairs(coverage, b, range(len(coverage.slices)))
        # An exhausted photo budget is not evidence against a placement. One
        # real pair anywhere in the scan is enough to keep the question open.
        if limit <= 0:
            if not v.get("positive_pair") and not next(iter(candidates), None):
                impossible.append(uid)
            continue
        todo[uid] = list(candidates)
        if v.get("positive_pair") and not v.get("severe"):
            pair = tuple(v["positive_pair"])
            todo[uid].insert(0, pair)
            proposals[uid] = pair
        if not todo[uid] and not v.get("positive_pair"):
            impossible.append(uid)
    while todo:
        votes = defaultdict(set)
        for uid, pairs in list(todo.items()):
            # Count a target once per possible action, irrespective of the number of frame pairs.
            options = set()
            for pair in pairs:
                need = tuple(i for i in pair if i not in available)
                if not need:
                    paired[uid] = list(pair)
                    del todo[uid]
                    break
                if len(need) + len(opened) <= limit:
                    options.add(need)
            else:
                for option in options:
                    votes[option].add(uid)
        if not votes:
            break

        def rank(opt, votes=votes):
            gain = len(votes[opt].union(*(votes.get((i,), ()) for i in opt)))
            return (-gain / len(opt), len(opt), opt)

        take = min(votes, key=rank)
        opened.extend(take)
        available.update(take)
    result = dict(frames=opened, pairs=paired)
    if impossible:
        result["no_pair_at_pose"] = sorted(impossible)
    request = {
        uid: list(pair)
        for uid, pair in proposals.items()
        if set(pair).intersection(opened) and set(pair) <= available
    }
    if request:
        result.update(
            inspect_only_rendered=request,
            instruction="Use inspect_items on missing frames first. Only cite delivered views after checking identity.",
        )
    return result


def _local_top(mesh, uid, footprint):
    """Upper bound on the support height inside a footprint, excluding distant backrests.

    Triangle bounds intentionally err on the generous side. Failure proves a gap, but
    a possible contact here never overrides the full collision and foot checks.
    """
    owner = np.array([p["component"] == uid + "/items/0" for p in mesh.parts], dtype=bool)
    xyz = mesh.xyz[owner[mesh.ids]]
    if not len(xyz):
        return None
    lo, hi = xyz.min(axis=1), xyz.max(axis=1)
    intersects = ((hi[:, :2] > footprint[:2]) & (lo[:, :2] < footprint[3:5])).all(axis=1)
    if not intersects.any():
        return None
    return float(hi[intersects, 2].max())


def _support(items, offers, mesh=None):
    # A bed's nominal top can be its headboard. A sofa's top can be the back,
    # nowhere under the proposed item. Test the actual local gap on these hosts.
    soft_hosts = {"bed", "sofa", "chair", "armchair"}
    for uid, item in items.items():
        b = _bounds(item)
        offer = offers[item["asset"]]
        mount = offer.get("mounting", "any")
        if mount in ("ceiling", "wall", "counter-cutout"):
            continue
        if b[2] < -0.02 or (mount == "floor" and b[2] > 0.04):
            yield f"{uid} wrong floor elevation"
        if b[2] > 0.04:
            center = np.asarray(item["position"][:2])
            hosts = [
                k
                for k, v in items.items()
                if k != uid
                for t in [_bounds(v)]
                if abs(t[5] - b[2]) <= 0.04 and (t[:2] <= center).all() and (t[3:5] >= center).all()
            ]
            if not hosts:
                yield f"{uid} needs supporting furniture"
            elif mesh is not None:
                gaps = {}
                for host in hosts:
                    metadata = offers[items[host]["asset"]]
                    if not soft_hosts.intersection(
                        (
                            metadata.get("anchor_category"),
                            metadata.get("family"),
                            metadata.get("profile"),
                        )
                    ):
                        break
                    top = _local_top(mesh, host, b)
                    if top is not None and b[2] - top <= 0.040001:
                        break
                    gaps[host] = None if top is None else round(float(b[2]) - top, 4)
                else:
                    yield dict(
                        check="support",
                        uid=uid,
                        minimum_gap_m=gaps,
                        tolerance_m=0.04,
                        action="No supporting surface under footprint at this height. The host maximum "
                        "may be a backrest. Inspect local support or leave the child unresolved.",
                    )
        elif mount == "tabletop":
            yield f"{uid} needs a tabletop"


def _checks(view, items, offers):
    low, aliases, _ = section(view.scene, infer_portals=False)
    mesh = build(low, view.assets)
    sources = {k: view.wall_sources.get(v, v) for k, v in aliases.items()}
    contacts = audit_contacts(mesh, view.original["openings"], sources)
    issues = []
    for label, result in [
        ("full", view.contacts),
        ("low", contacts),
        ("door", view.network),
        ("front", view.fronts),
    ]:
        if result.get("blockers"):
            issues.append(dict(check=label, count=result["blockers"], examples=result.get("issues", [])))
    for label, result in [("full", view.path), ("low", camera_path(mesh, view.scan.eyes, sources))]:
        if result["inside"] or result["crossings"]:
            issues.append(dict(check=label + "_walk", hits=(result["inside"] + result["crossings"])[:6]))
    issues.extend(mount_warnings(view.scene, view.assets))
    issues.extend(support_warnings(view.scene))
    issues.extend(_support(items, offers, view.full))
    feet = [uid for uid, item in items.items() if item["asset"] == "warningSignTabletop"]
    if feet:
        issues.extend(pad_support.issues(view.full, items, feet))
    return issues


def _transport_interruption(exc, turn):
    """Identify recoverable failures at the model boundary without recording request data."""
    kind = type(exc).__name__
    event = dict(stage="items", turn=turn, error=kind)
    if isinstance(exc, draft_recovery.RequestBudgetExhausted):
        return event
    if isinstance(exc, (ConnectionError, TimeoutError, gaierror, SSLEOFError, IncompleteRead)):
        if getattr(exc, "filename", None) is not None:
            return None
        if isinstance(getattr(exc, "errno", None), int):
            event["errno"] = exc.errno
        return event
    # Match the native client and batch adapter status envelopes exactly. Authentication,
    # policy, unexpected response, receipt-writing and application failures must propagate.
    if type(exc) is RuntimeError:
        status = re.fullmatch(r"Model service returned HTTP (408|429|5[0-9]{2})", str(exc))
    elif kind == "TransportError":
        status = re.fullmatch(r"HTTP (408|429|5[0-9]{2})", str(exc))
    else:
        return None
    return dict(event, http_status=int(status[1])) if status else None


class Furnishing:
    identity_review = "off"
    budget = DEFAULT
    diagnostic_structure = None

    def __init__(
        self, survey, shell, doc, assets, out, *, graph=None, previous_sections=None, lintel_audit=None
    ):
        self.survey = survey
        self.budget = budget_for(survey)
        self.scan = survey.static
        self.shell = shell
        self.doc = doc
        self.graph = graph
        self.lintel_audit = lintel_audit or {}
        self.sections = vertical_review(survey, doc, graph)["questions"] if graph else []
        previous_sections = previous_sections or {}
        self.local_review = previous_sections.get("local_review", {})
        prior = {
            row["id"]: row.get("choice")
            for row in previous_sections.get("decisions", [])
            if row["status"] == "answered"
        }
        self.sections = carry_labels(
            self.sections,
            [
                dict(q, prior_label=prior.get(q["id"], "unknown"))
                for q in previous_sections.get("questions", [])
            ],
        )
        self.conflicts = []
        self.retired = {}
        self.unmatched = {}
        self.assets = Path(assets)
        self.out = Path(out)
        self.catalog = Catalog.load(assets)
        if hasattr(survey, "item_inputs"):
            self.coverage, self.obs, self.inventory_frames = survey.item_inputs
            self.prior_inventory = survey.prior_inventory
        else:
            self.coverage = Coverage(self.scan)
            self.obs = SpatialObservations(self.scan, self.coverage)
        self.seen = set()
        self.stair_source = None
        self.stair_receipt = None
        self.stair_log = None
        self.conflict_photos = 0
        self.offers = {}
        self.observed = {}
        self.current = {}
        self.saved = []
        self.support_history = {}
        self.tools = tools(self.budget)
        self.schemas = {t["function"]["name"]: t["function"]["parameters"] for t in self.tools}
        if (plan := getattr(survey, "spatial_plan", None)) is not None:
            plan.enable_queries(self.schemas["inspect_items"])
        self.out.mkdir(parents=True, exist_ok=False)

    def photos(self, frames, media):
        added = _send_photos(self.survey, frames, self.seen, media)
        for i in added:
            ids = focus_anchors(self.obs, i, self.seen, limit=6)
            marks = []
            table = []
            for aid in ids:
                r = self.obs.records[aid]
                marks.append((aid, next(v for v in r["views"] if v["frame"] == i)))
                table.append([aid, r["bounds_m"], self.obs.pair(aid, self.seen) or r["pair"]])
            if marks:
                media.extend(
                    [
                        text(f"RGB {i} patches [id,bounds_xyzXYZ,near_pair] " + pack(table)),
                        image(annotated(self.scan, self.obs, i, marks)),
                    ]
                )
        return added

    def _stair_photos(self, media):
        """Complete a depth proposal using only photos in the two actual message histories."""
        source = self.stair_source
        if source is None:
            return []
        proposed = preview_frames(self.survey, self.doc, self.shell, source)
        needed = set(proposed) - source
        missing = sorted(needed - self.seen)
        extra = []
        if missing and len(missing) <= min(2, self.budget.photos - len(self.seen)):
            extra = _send_photos(self.survey, missing, self.seen, media)
        delivered = needed & self.seen
        self.doc, self.shell, trials = complete_stairs(
            self.survey, self.doc, self.shell, source | delivered
        )
        self.stair_receipt = dict(
            from_structure=sorted(source),
            from_opening=sorted(delivered),
            added=extra,
            missing=sorted(needed - delivered),
            trials=trials,
        )
        return extra

    def opening(self):
        tested = self.lintel_audit.get("cases", [])
        witnessed = section_options(self.doc, self.sections)
        options = [q for q in witnessed if not (tested and q["action"] == "lintel")]
        heads = [
            dict(
                frames=c.get("frames", []),
                span=c.get("observed_span"),
                status=c["status"],
                reasons=c["reasons"],
            )
            for c in tested
        ]
        limit = min(self.scan.n, self.budget.opening, self.budget.photos)
        batch = self.budget.photo_batch
        plan = getattr(self.survey, "spatial_plan", None)
        if hasattr(self, "inventory_frames"):
            initial = list(self.inventory_frames)
        else:
            initial = self.obs.choose(limit)
            if plan is not None:
                initial = plan.select(initial, limit)
        photos = []
        initial = self.photos(initial, photos)
        # The classifier and editor receive separate message histories. Reopen
        # nearby witnesses even if their lintel is inadmissible.
        extra = paired_additions(
            (q["frames"] for q in witnessed), self.seen, min(batch, self.budget.photos - len(self.seen))
        )
        opened = _send_photos(self.survey, extra, self.seen, photos)
        opened.extend(self._stair_photos(photos))
        guidance = dict(limits=self.budget.as_dict())
        if evidence := self.shell.get("structure_evidence"):
            guidance["structure_evidence"] = dict(
                edges=[[e["id"], e["evidence"]] for e in evidence["edges"]],
                floors=[[f["rect"], f["evidence"]] for f in evidence["floors"]],
                rule="Priors are provisional geometry. Inferred walls and floors are never evidence for "
                "an object. Inspect conflicting near views before editing a boundary or its occupants.",
            )
        if points := self.doc.get("points"):
            guidance["structural_points"] = [
                dict(p, frames=[i for i in p["frames"] if i in self.seen]) for p in points
            ]
            guidance["points_rule"] = (
                "Existing fixed columns, not furnishings. Keep these footprints clear."
            )
        if fixed := self.doc.get("fixed_profiles"):
            guidance["fixed_profiles"] = fixed
            guidance["fixed_rule"] = (
                "These measured profiles are already built with persistent IDs. Keep them clear."
                " Unknown function does not mean missing geometry. Do not place a duplicate."
            )
        if ledger := self.doc.get("profile_review"):
            guidance["profile_review"] = [
                {k: v for k, v in item.items() if k != "held_geometry"} for item in ledger
            ]
            if any("held_geometry" in item for item in ledger):
                guidance["held_profiles"] = (
                    "Pending profiles with supported local_projection did not pass the global check. "
                    "Keep their identities unresolved, do not duplicate them with furniture."
                )
        if plan is not None:
            guidance["spatial_plan"] = plan.context(self.seen)
            if plan.regions:
                guidance["regional_review"] = (
                    "Check missing regions and shared boundaries before placing items. "
                    "Use inspect_items with zones for local photos. A region is not a room. "
                    "Cite only opened frames. Keep one identity for a real object seen across regions."
                )
        media = [
            text(GUIDE + self.catalog.guide()),
            text(
                pack(
                    dict(
                        rooms=self.doc["rooms"],
                        floors=self.doc["floors"],
                        reserves=self.doc.get("reserve", []),
                        storey_height_m=self.doc.get("height", 2.7),
                        layout=placement_layout(self.doc, self.shell),
                        sections=self.sections,
                        section_options=options,
                        checked_lintels=heads,
                        photos=self.scan.n,
                        **guidance,
                    )
                )
            ),
            image(self.survey.map(self.shell, plan_levels(self.shell, eyes=self.scan.eyes))),
            *photos,
        ]
        seed = list(initial) + opened
        room_limit = min(self.budget.photos, len(seed) + batch)
        more = regional_views(self.scan, self.doc["rooms"], seed, room_limit)[len(seed) :]
        # Suggest complementary views together. Only opened frames are citable.
        surfaces = self.obs.choose(room_limit - len(seed) - len(more), seen=self.seen.union(more))
        media.append(
            text(
                pack(
                    dict(
                        opened_frames=sorted(self.seen),
                        photos_left=self.budget.photos - len(self.seen),
                        inspect_only_for_more_surfaces=surfaces,
                        inspect_only_for_undercovered_regions=more,
                        next="Batch searches. Then edit with observations already seen.",
                    )
                )
            )
        )
        dump(self.out / "patches.json", self.obs.records)
        dump(
            self.out / "opening.json",
            dict(
                initial=initial,
                supplemental=opened,
                **guidance,
                sections=self.sections,
                section_options=options,
                checked_lintels=heads,
            ),
        )
        return [dict(role="user", content=media)]

    def evidence(self, items, rays=None):
        occupied = {}
        issues = []
        for uid, item in items.items():
            refs = set(item["frames"])
            b = _bounds(item)
            if not refs <= self.seen or len(refs) < 2:
                issues.append(f"{uid} use two different opened views")
            elif not (rays or {}).get(uid, {}).get("cited_depth_pair") and not observed_pair(
                self.coverage, b, refs
            ):
                pair = observed_pair(self.coverage, b, self.seen)
                issues.append(
                    dict(
                        uid=uid,
                        reason="No shared near surface in cited frames",
                        inspect_pair=pair,
                        action="Inspect nearby views. Check the position or leave unresolved.",
                    )
                )
            for aid in item["anchors"]:
                if aid not in self.obs.records:
                    issues.append(f"{uid} unknown anchor {aid}")
                    continue
                if not self.obs.pair(aid, self.seen) and not (rays or {}).get(uid, {}).get(
                    "cited_depth_pair"
                ):
                    issues.append(f"{uid} needs an opened shared view pair for {aid}")
                if aid in occupied:
                    issues.append(f"{uid} shares {aid} with {occupied[aid]}")
                occupied[aid] = uid
                cells = self.coverage.centers[self.obs.indices[aid]]
                if not np.any(((cells >= b[:3] - 0.135) & (cells <= b[3:] + 0.135)).all(1)):
                    issues.append(f"{uid} placement misses observed patch {aid}")
            votes = (rays or {}).get(uid, {})
            if votes.get("severe"):
                issues.append(
                    dict(
                        check="projection",
                        uid=uid,
                        **votes,
                        action="Inspect the opposing views. Refit size, position or facing. Keep identity pending if unresolved.",
                    )
                )
        for rejection in item_observations.incompatible_substitutes(
            getattr(self, "observed", {}), items.values(), getattr(self, "offers", {})
        ):
            issues.append(dict(check="incompatible_substitute", **rejection))
        return issues

    def assess(self, shell, items, previous=None):
        scene, anchors = compose(shell, items, self.catalog, self.offers, budget=self.budget)
        view = Projection(self.scan, scene, self.assets, seen=self.seen)
        rays = view_evidence(_evidence(view), items)
        for uid, item in items.items():
            weak = [
                a
                for a in item["anchors"]
                if a not in self.obs.records or not self.obs.pair(a, self.seen)
            ]
            if weak:
                anchor = anchors[uid + "/items/0"]
                anchor["unverified_patches"] = weak
                anchor["anchor_ids"] = [a for a in item["anchors"] if a not in weak]
        issues = self.evidence(items, rays) + _checks(view, items, self.offers)
        measurement = self.coverage.measure(view.scene, view.full, previous, track_hits=True)
        return dict(view=view, items=items, anchors=anchors, rays=rays, hard=issues, measure=measurement)

    def snap(self, shell, state, previous):
        """Correct only a witnessed short normal drift, in isolation with full remeasurement."""
        actions = []
        options = list(mount_candidates(state["view"].scene, state["items"]))
        for candidate in options:
            uid = candidate["uid"]
            key = uid + "/items/0"
            if not any(
                isinstance(row, dict) and row.get("key") == key and row.get("mounting") == "wall"
                for row in state["hard"]
            ):
                continue
            attempt = dict(candidate, status="needs_review")
            actions.append(attempt)
            before = state["rays"].get(uid, {})
            if "position" not in candidate or not before.get("positive_pair") or len(actions) > 4:
                continue
            changed = deepcopy(state["items"])
            changed[uid]["position"] = candidate["position"]
            trial = self.assess(shell, changed, previous)
            after = trial["rays"][uid]
            m = state["measure"]
            corrected = trial["measure"]
            losses = corrected.lost_item_support(m)

            def cells(record, key=key):
                return next(o["cells"] for o in record.report["components"] if o["key"] == key)

            # No support may be borrowed from another component. Small voxel transitions on the
            # translated part are allowed only with non-decreasing, calibrated first-hit evidence.
            reasons = []
            if any(k["key"] != key for k in losses):
                reasons.append("other_object_lost_support")
            if cells(corrected) < 0.85 * cells(m):
                reasons.append("local_surface_loss")
            if (
                after["matched_pixels"] < before["matched_pixels"]
                or after["early_pixels"] > before["early_pixels"]
                or not after["positive_pair"]
            ):
                reasons.append("depth_regression")

            def signatures(rows):
                return {json.dumps(r, sort_keys=True) for r in rows}

            if signatures(trial["hard"]) - signatures(state["hard"]) or len(trial["hard"]) >= len(
                state["hard"]
            ):
                reasons.append("failed_recheck")
            attempt.update(
                before=before,
                after=after,
                before_cells=cells(m),
                after_cells=cells(corrected),
                reasons=reasons,
            )
            if not reasons:
                attempt["status"] = "applied"
                state = trial
        return state, actions

    def try_boundary(self, change, state, previous):
        doc = self.doc
        items = state["items"]
        conflicts_now = conflicts(doc, state["view"], items, state["rays"])
        revised = revise_document(
            doc, change, conflicts_now, self.sections, items, self.seen, self.scan.eyes
        )
        updated = guarded_shell(self.survey, doc, revised)
        trial = self.assess(updated, items, previous)
        if trial["measure"].lost_item_support(state["measure"]):
            raise ValueError("Boundary unchanged. Existing object support would be lost.")

        def safety(record):
            for q in record["hard"]:
                if not isinstance(q, dict):
                    continue
                if q.get("check") in ("full", "low"):
                    for issue in q["examples"]:
                        if issue.get("blocking"):
                            yield (q["check"], issue["a"], issue["b"])
                elif (
                    q.get("check") in ("full_walk", "low_walk", "door", "front", "projection")
                    or "mounting" in q
                ):
                    yield (q.get("check", "mount"), json.dumps(q, sort_keys=True))

        if set(safety(trial)) - set(safety(state)):
            raise ValueError("Boundary unchanged. Resolve contacts and maintain circulation.")
        if change["action"] == "transfer":
            target = next(e for e in revised["edges"] if e["id"] == change["target"])
            fraction, _ = transfer_coverage(target, items, target["transferred_to"], trial["rays"])
            if fraction < 0.8:
                raise ValueError("Transfer no longer has two-view replacement coverage")
        return updated, revised, trial

    def edit(self, args, media, *, refits=None, deferred=None, issues=None):
        items = deepcopy(self.current)
        touched = [v["uid"] for v in args["upsert"]] + args.get("remove", [])
        if len(touched) != len(set(touched)):
            raise ValueError("Each UID may be edited once per request")
        incompatible = item_observations.incompatible_substitutes(
            getattr(self, "observed", {}), args["upsert"], self.offers
        )
        if incompatible:
            # Preserve independent placements. Never commit a linked removal, boundary transfer
            # or local vote if its replacement is not a usable representation of the observation.
            rejected = {r["uid"] for r in incompatible}
            valid = [item for item in args["upsert"] if item["uid"] not in rejected]
            linked = any(args.get(k) for k in ("remove", "retired", "boundary"))
            if not valid or refits is not None or linked:
                raise ValueError(f"Nothing changed. incompatible_substitutes: {incompatible[:8]}")
            args = dict(args, upsert=valid)
            for rejection in incompatible:
                rejection["state"] = "prior_retained" if rejection["uid"] in items else "unplaced"
        retired = deepcopy(self.retired)
        unmatched = deepcopy(self.unmatched)
        unmatched.update(deepcopy(deferred or {}))
        for k in args.get("remove", []):
            unmatched.pop(k, None)
            old = items.pop(k, None)
            if old:
                retired[k] = dict(item=old, reason="unresolved", confirmed=False)
        for v in args["upsert"]:
            if v["asset"] not in self.offers:
                unmatched[v["uid"]] = v
                continue
            unmatched.pop(v["uid"], None)
            items[v["uid"]] = {"anchors": [], **v}
            retired.pop(v["uid"], None)
        for r in args.get("retired", []):
            if r["uid"] not in retired:
                raise ValueError("Retire a removed UID only")
            retired[r["uid"]].update(reason=r["reason"], confirmed=True)
        active = len(items.keys() | unmatched.keys())
        if active > self.budget.assets:
            raise ValueError(
                f"{active} active or deferred UIDs exceed the scene limit of {self.budget.assets}. "
                "Revise existing UIDs or clear unsupported entries first."
            )
        if not items:
            raise ValueError(
                "No placeable furniture. Search exact asset IDs or revise assignments: "
                + str(list(unmatched)[:12])
            )
        if (
            items == self.current
            and self.saved
            and self.saved[-1]["seen"] == self.seen
            and retired == self.retired
            and unmatched == self.unmatched
            and "boundary" not in args
        ):
            if incompatible:
                raise ValueError(f"Nothing changed. incompatible_substitutes: {incompatible[:8]}")
            raise ValueError("No change. Inspect a new frame, edit an item or select.")
        previous = self.saved[-1]["measure"] if self.saved else None
        doc, shell, undone = joint_geometry.restore_parent(
            self.doc, self.shell, items, self.support_history
        )
        state = self.assess(shell, items, previous)
        height = None
        if not self.saved:
            state, height = height_convention.guarded(
                state, self.offers, doc, lambda trial: self.assess(shell, trial, previous)
            )
            items = state["items"]
        change = args.get("boundary")
        rejected = None
        if change:
            try:
                if undone:
                    raise ValueError(
                        "Stale footprint rolled back. Review the restored plan before changing a wall."
                    )
                shell, doc, state = self.try_boundary(change, state, previous)
            except ValueError as exc:
                # A failed structural patch cannot erase independent furniture work.
                if items == self.current and retired == self.retired and unmatched == self.unmatched:
                    raise
                rejected = dict(request=change, error=str(exc)[:500], status="unchanged")
                change = None
        state, actions = self.snap(shell, state, previous)
        stack = None
        if refits and self.saved and not (change or undone or unmatched or actions) and state["hard"]:
            state, stack = stack_refit.recover(
                self.saved, state, refits, self.seen, lambda trial: self.assess(shell, trial, previous)
            )
        face_trial = None
        if (
            refits
            and self.saved
            and not (change or rejected or undone or unmatched or actions or stack or args.get("remove"))
            and not doc.get("support_witnesses")
            and not any(e.get("transferred_to") for e in doc["edges"])
        ):
            state, face_trial = face_refit.recover(
                self, state, refits, lambda trial: self.assess(shell, trial, previous), retired
            )
        original_doc, original_shell = doc, shell
        pose_trials = []
        if (
            self.saved
            and refits is None
            and not (change or rejected or undone or unmatched or actions)
            and not self.saved[-1].get("reviewed_refits")
            and not doc.get("support_witnesses")
            and not any(e.get("transferred_to") for e in doc["edges"])
        ):
            state, pose_trials = pose_review.recover(
                self.saved[-1],
                state,
                lambda trial: self.assess(shell, trial, previous),
                seen=self.seen,
                offers=self.offers,
                registry=getattr(self, "observed", {}),
                retired=retired,
            )
            for row in pose_trials:
                row["source"] = len(self.saved) - 1
        doc, shell, state, joint = joint_geometry.solve(self, doc, shell, state, previous)
        joint["restored"] = undone
        layout_changed = bool(change or undone) or doc != original_doc
        items = state["items"]
        view = state["view"]
        hard = state["hard"]
        hard.extend(joint_geometry.check_bindings(doc, items))
        if unmatched:
            hard.append(
                dict(
                    check="unoffered",
                    items={k: i.get("asset") for k, i in unmatched.items()},
                    action="Correct each deferred UID or remove unplaced entries. Earlier valid placements retained.",
                )
            )
        result = state["measure"]
        retained = {}
        if self.saved:
            retained.update(self.saved[-1].get("reviewed_refits", {}))
        for uid, rays in (refits or {}).items():
            if uid not in retained or rays.get("cited_depth_pair"):
                retained[uid] = rays
        retained = {k: v for k, v in retained.items() if k in items}
        hard.extend(item_review.refit_issues(retained, items, state["rays"], result.report))
        # A transferred physical host must remain represented by its replacement, even after later edits.
        for edge in doc["edges"]:
            if owners := edge.get("transferred_to"):
                fraction, _ = transfer_coverage(edge, items, owners, state["rays"])
                if fraction < 0.8:
                    hard.append(
                        dict(
                            check="loss",
                            uids=owners,
                            edge=edge["id"],
                            action="Restore support for the transferred host",
                        )
                    )
        lost = [k for k, d in retired.items() if not d["confirmed"]]
        if lost:
            hard.append(
                dict(
                    check="loss",
                    uids=lost,
                    action="Restore supported objects or record retired uid and reason",
                )
            )
        targets = {
            row["uid"]: _bounds(items[row["uid"]])
            for row in hard
            if isinstance(row, dict) and row.get("inspect_pair") == []
        }
        ev = _evidence(view)
        objects = [ev.summary(i) for i, k in enumerate(ev.keys) if k.split("/")[0] in items]
        warnings = review(view, self.seen)
        contrast = sorted(
            (dict(uid=k, **v) for k, v in state["rays"].items() if v["conflict_pair"]),
            key=lambda v: (not v["severe"], -v["early_pixels"]),
        )[:2]
        relations = review_relations(view.scene, view.contacts, self.assets, mesh=view.full)
        links = conflicts(doc, view, items, state["rays"])
        # Send the actual counterexamples to the next turn. Never spend the whole
        # budget on conflict checks or count a view as seen for this draft.
        spare = 0
        if refits is None:
            spare = min(
                4 * self.budget.factor - self.conflict_photos, self.budget.photos - len(self.seen)
            )
        extra, direct = _open_evidence(targets, state["rays"], contrast, self.seen, max(0, spare))
        after = self.seen.union(extra)
        plan = next_views(
            self.coverage,
            {k: v for k, v in targets.items() if k not in direct},
            after,
            max(0, min(self.budget.photo_batch, self.budget.photos - len(after))),
            rays=state["rays"],
        )
        if direct:
            plan["pairs"].update(direct)
            plan["rendered_pairs"] = direct
            plan["action"] = (
                "Rendered depth agrees in both supplied frames. Inspect identity in RGB before "
                "citing this pair. No automatic placement or approval."
            )
        for issue in hard:
            if (
                isinstance(issue, dict)
                and issue.get("inspect_pair") == []
                and issue["uid"] in plan.get("no_pair_at_pose", ())
            ):
                issue.update(
                    no_pair_at_pose=True,
                    action="No near pair anywhere at this pose. Recheck geometry and occluders or "
                    "keep pending. Changing citations alone cannot fix it. This does not prove absence.",
                )
        index = len(self.saved)
        if groups := item_observations.group_review(items, hard):
            plan["group_review"] = groups
        if refits is None:
            local = object_witness.trajectory_checks(self.coverage, items, hard, after, version=index)
            if local:
                plan["local_checks"] = local
                plan["local_action"] = (
                    "Measured patches identify a region, not an object. Inspect RGB before citing. "
                    "Check overlapping UIDs separately. No patch in shortlist is inconclusive."
                )
                extra.extend(
                    object_witness.reserve_pair(plan, after, spare - len(extra), self.budget.photos)
                )
        brief = feedback(hard)
        hidden = sorted(
            k
            for k in item_review.involved(hard)
            if k in items and not state["rays"][k]["cited_depth_pair"]
        )
        obstructions = (
            item_occlusion.explain(view, items, hidden[:5], self.seen)
            if hidden and refits is None
            else {}
        )
        coverage = coverage_ledger.build(
            self.obs, result, self.seen, previous=previous, include_open=refits is None
        )
        recent = {k for v in self.saved[-2:] for k in v.get("shown_surfaces", [])}
        checks = (
            surface_checks.choose(
                coverage,
                doc,
                items,
                after,
                max(0, self.budget.photos - len(after)),
                recent,
                prior_checks=[v.get("surface_checks", []) for v in self.saved],
                persistent=coverage_ledger.never_matched(
                    self.obs, result, (v["measure"] for v in self.saved), self.seen
                ),
            )
            if refits is None
            else []
        )
        shown = [r["id"] for r in checks if not r["missing_frames"]]
        if refits is None:
            for r in checks:
                if r["id"] in recent or r["missing_frames"]:
                    continue
                mark = surface_checks.mark(self.obs, r, self.seen)
                if mark:
                    r["witness"] = mark
                    break
        dump(self.out / f"surfaces_v{index}.json", coverage)
        protected = {}
        if self.saved:
            prior = self.saved[-1]
            protected = {uid: row for uid, row in prior["protected"].items() if uid in retired}
            protected.update(item_review.earlier_losses(self.saved, retired, result))
            protected.update(item_review.protected(prior, retired, result.report))
        # Check separately that updating the structural graph did not invalidate later questions.
        sections = self.sections
        if layout_changed and self.graph:
            sections = carry_labels(
                vertical_review(self.survey, doc, self.graph)["questions"], self.sections
            )
        witness = {}
        if refits is None and (hard or protected):
            witness = item_review.draft_witnesses(self, items, state["rays"], hard, protected, media)
        joint_summary = joint_geometry.brief(joint)
        registry = getattr(self, "observed", {})
        evidence = _evidence(view)
        instances = item_observations.audit(registry, items, retired, self.offers, evidence)
        origins = item_occlusion.registration_gaps(view, registry, state["rays"], evidence, self.seen)
        for subject in instances:
            if origin := origins.get(subject["uid"]):
                subject["original_views"] = origin
        snapshot = relation_history.snapshot(view, items, self.offers)
        pair_evidence = relation_history.pair_evidence(snapshot, instances, state["rays"])
        pairs = relation_history.contested(
            pair_evidence,
            items,
            self.seen,
            [q for draft in self.saved for q in draft.get("pair_questions", [])],
        )
        prior_links = self.saved[-1].get("links") if self.saved else None
        changes = relation_history.compare(prior_links, snapshot)
        earlier = [q for draft in self.saved for q in draft.get("instance_questions", [])]
        continuity = item_observations.feedback(
            instances, changes, earlier, pairs=pairs, factor=self.budget.factor
        )
        lead = None
        if self.identity_review != "off" and refits is None and self.saved:
            lead = item_leads.question(
                self.coverage,
                result,
                view.scene,
                self.seen,
                retired,
                protected,
                self.saved,
                active=items if self.identity_review == "early" else None,
                rays=state["rays"],
            )
            if lead:
                continuity["uncertain_identity"] = lead
        approaches = doorway_items.inspect_approaches(view.full, view.original.get("openings", ()))
        access = doorway_items.review_hints(approaches)
        row = dict(
            observed_instances=instances,
            **({"diagnostic_structure": self.diagnostic_structure} if self.diagnostic_structure else {}),
            **({"incompatible_substitutes": incompatible} if incompatible else {}),
            pair_evidence=pair_evidence,
            links=snapshot,
            link_changes=changes,
            furniture_clearance=approaches,
            needs_review=sorted(protected),
            rgb_witnesses=witness,
            paired_surfaces=coverage["summary"],
            surface_checks=checks,
            occlusion=obstructions,
            height_review=height,
            items=items,
            anchors=state["anchors"],
            blocking=hard,
            feedback=brief,
            next_views=plan,
            review=warnings,
            objects=objects,
            relations=relations,
            coverage=result.report,
            raw_views=state["rays"],
            boundary_conflicts=links,
            near_conflicts=contrast,
            conflict_photos=extra,
            boundary_change=change,
            rejected_boundary=rejected,
            joint=joint,
            structure=doc,
            mounts=actions,
            retired=retired,
            unoffered=unmatched,
            deferred_items=issues or [],
        )
        if lead:
            row["uncertain_identity"] = lead
        if stack:
            row["support_review"] = stack
        if face_trial:
            row["face_refit"] = face_trial
        if pose_trials:
            row["pose_trials"] = pose_trials
        dump(self.out / f"v{index}.json", row)
        if doc != original_doc:
            self.support_history[digest(doc)] = (original_doc, original_shell)
        self.current, self.retired, self.conflicts, self.sections = items, retired, links, sections
        self.unmatched = unmatched
        self.doc, self.shell = doc, shell
        self.saved.append(
            dict(
                items=items,
                measure=result,
                eligible=not hard and not self.diagnostic_structure,
                protected=protected,
                reviewed_refits=retained,
                prior_fits=list(pose_review.for_review(pose_trials, items, self.seen))
                if not layout_changed
                else [],
                measured_trials=[t for t in joint_summary["trials"] if "fit" in t],
                shown_surfaces=shown,
                surface_checks=checks,
                rays=state["rays"],
                links=snapshot,
                observed_instances=instances,
                link_changes=changes,
                instance_questions=continuity.get("review_instances", []),
                **({"lead_uid": lead["uid"]} if lead else {}),
                pair_questions=pairs,
                seen=set(self.seen),
                doc=doc,
                shell=shell,
                retired=retired,
                hard=hard,
            )
        )
        # A local resolution starts a fresh context. Only its next request can deliver new photos.
        if refits is None:
            self.conflict_photos += len(_send_photos(self.survey, extra, self.seen, media))
            for check in checks:
                if focus := check.get("witness"):
                    i, j = focus["frames"]
                    panel = object_witness.panel({f: self.scan.photo(f)[1] for f in (i, j)}, focus)
                    media.extend(
                        [
                            text(
                                f"Unexplained patch {check['id']}, RGB {i} left / {j} right. "
                                "Check both full frames before assigning identity."
                            ),
                            image(panel),
                        ]
                    )
            priority = [
                i
                for r in contrast
                if r["severe"] and set(r["conflict_pair"]) <= self.seen
                for i in r["conflict_pair"]
            ]
            for i in list(dict.fromkeys(priority + [f for row in warnings for f in row["seen_frames"]]))[
                :3
            ]:
                media.extend(
                    [text(f"Object draft v{index} projection at RGB {i}"), image(view.preview(i))]
                )
        alternatives = pose_review.summary(pose_trials)
        if alternatives:
            details = dict(
                previous=index - 1,
                alternatives=alternatives,
                note="Retained means the last cited pose was kept before joint checks. Inspect means "
                "unchanged. Verify linked identities in RGB before editing. Never delete on this alone.",
            )
        return dict(
            version=index,
            **({"incompatible_substitutes": incompatible} if incompatible else {}),
            **({"pose_review": details} if alternatives else {}),
            **({"instance_review": continuity} if continuity else {}),
            **({"access_review": access} if access else {}),
            **({"support_review": stack} if stack else {}),
            **({"face_refit": face_trial} if face_trial else {}),
            eligible=item_review.eligible(self.saved[-1]),
            supported_retirements=sorted(protected),
            rgb_witnesses=witness,
            deferred_items=issues or [],
            surface_checks=checks,
            occlusion=obstructions,
            bottom_convention=dict(
                corrected=[r["uid"] for r in height["changes"]],
                check_original_z=[r["uid"] for r in height["proposed"] if r not in height["changes"]],
            )
            if height and height["proposed"]
            else None,
            items=len(items),
            **brief,
            next_views=plan,
            coverage=result.brief,
            review=warnings,
            relations=relations["issues"],
            near_conflicts=contrast,
            opened=extra,
            boundary_conflicts=links,
            applied_boundary=change,
            joint=dict(joint_summary, restored=undone),
            updated_layout=dict(placement_layout(doc, shell), floors=doc["floors"])
            if layout_changed
            else None,
            rejected_boundary=rejected,
            mounts=actions,
            sections=sections if layout_changed else [],
            section_options=section_options(doc, sections) if layout_changed else [],
        )

    def call(self, name, args, media, available=None, *, refits=None):
        if name not in self.schemas:
            raise ValueError("Unknown tool")
        if (
            name == "search_assets"
            and isinstance(args, dict)
            and set(args) == {"queries"}
            and isinstance(args["queries"], list)
            and args["queries"]
        ):
            limit = SEARCH_BATCH * self.budget.factor
            queries, recorded, rejected = item_observations.extract(
                args["queries"][:limit],
                self.seen if available is None else available,
                self.observed,
                budget=self.budget,
            )
            result = search_batch(self.catalog, queries, limit=4)
            if len(args["queries"]) > limit:
                result["deferred_ranges_inclusive"] = {"queries": [limit, len(args["queries"]) - 1]}
            for part in result["results"]:
                self.offers.update(offered_assets(part))
            if not self.offers and hasattr(self, "prior_inventory"):
                # Recover from an over-constrained query using only purposes already
                # observed. These are lookup suggestions. Preflight still checks size.
                names = dict.fromkeys(r["purpose"] for r in item_observations.latest(self.observed))
                fallback = search_batch(
                    self.catalog, [dict(query=k) for k in list(names)[:limit]], limit=2
                )
                for row in fallback["results"]:
                    self.offers.update(offered_assets(row))
                if self.offers:
                    result["observed_alternatives"] = fallback["results"]
                    result["note"] = (
                        "Observed purposes only. Verify identity, mounting and dimensions before using."
                    )
            if recorded:
                result["registered"] = recorded
                dump(self.out / "observed_objects.json", self.observed)
            if rejected:
                result["observation_errors"] = rejected[:12]
            return item_preflight.search_feedback(self.catalog, queries, result)
        if name == "select_items":
            args, _ = bounded_notes(args)
        if name == "inspect_items" and isinstance(args, dict):
            return inspect_items(self, args, media, available)
        if name == "edit_items":
            original = args = item_preflight.resume_preview(self, args)
            args, deferred, issues = item_preflight.preflight(self, args)
            if issues and refits is not None:
                # Local resolution includes confirmations of prior removals. Keep the whole
                # linked vote pending if its proposed replacement is not even compilable.
                raise ValueError(
                    "Repair first: "
                    + " | ".join(r["uid"] + ": " + ", ".join(r["errors"]) for r in issues)
                )
            if deferred and not args["upsert"] and not self.current:
                return dict(
                    error="No compilable items. Nothing saved. Resubmit a complete first draft.",
                    deferred_items=issues,
                    working_uids=[],
                )
            withdrawn = []
            observed = getattr(self, "observed", {}) if refits is None else ()
            if self.identity_review == "repair" and refits is None:
                args, withdrawn = identity_withdraw.partition(self, args)
                # Only the guarded split above may annotate a never-placed UID in repair mode.
                observed = ()
            args = normalize_edit(
                args,
                self.current,
                self.retired,
                self.unmatched,
                self.schemas[name],
                observed=observed,
            )
        bad = list(errors(args, self.schemas[name]))
        if bad:
            raise ValueError(" | ".join(bad[:20]))
        if name == "edit_items":
            # Adaptive conditioned runs retain all compilable rows as a working draft.
            # Unresolved rows remain hard blockers under their original UIDs in edit().
            if deferred and not self.saved and not self.current and not hasattr(self, "prior_inventory"):
                return item_preflight.preview(self, original, args, deferred, issues, media)
            result = self.edit(args, media, refits=refits, deferred=deferred, issues=issues)
            notes = [r for r in original.get("retired", []) if r not in args.get("retired", [])]
            if withdrawn:
                result["observation_notes"] = identity_withdraw.notice(withdrawn)
            elif notes:
                result["observation_notes"] = dict(
                    ignored_retirements=notes,
                    action="These observations were never placed. They stay pending. Retire scene UIDs only.",
                )
            self.preview_rows = None
            self.uid_repairs = 0
            return result
        if name == "select_items":
            if self.diagnostic_structure:
                raise ValueError("Diagnostic structure cannot be selected")
            v = args["version"]
            if v >= len(self.saved) or not item_review.eligible(self.saved[v]):
                raise ValueError("Choose an inspected eligible draft")
            return dict(selection=v, pending=args["pending"])

    def _surface_review(self, saved, measure):
        gaps = coverage_ledger.never_matched(
            self.obs, measure, (s["measure"] for s in self.saved), self.seen
        )
        review = surface_checks.choose({"candidates": gaps}, saved["doc"], saved["items"], self.seen, 0)
        for row in review:
            witness = surface_checks.mark(self.obs, row, self.seen)
            if witness:
                row["witness"] = witness
        return gaps, review

    def publish(self, v, pending, *, selected_by="model", interruption=None):
        if self.diagnostic_structure:
            raise ValueError("Diagnostic structure cannot be published")
        saved = self.saved[v]
        if not item_review.eligible(saved):
            raise ValueError("Cannot publish an unreviewed or blocked draft")
        items = saved["items"]
        final = self.assess(saved["shell"], items)
        view, anchors = final["view"], final["anchors"]
        scene = view.original
        extra = item_review.refit_issues(
            saved.get("reviewed_refits", {}), items, final["rays"], final["measure"].report
        )
        if (
            not items
            or not final["measure"].report["supported_items"]
            or final["hard"]
            or any(extra)
            or joint_geometry.check_bindings(saved["doc"], items)
        ):
            raise ValueError("Final room audit failed")
        earliest = self.saved[0]["measure"]
        surfaces = coverage_ledger.build(self.obs, final["measure"], self.seen, previous=earliest)
        gaps, review = self._surface_review(saved, final["measure"])
        surfaces["never_matched"] = gaps
        folder = self.out / "export"
        cut = export_cutaway(
            view.scene, view.full, self.assets, folder, infer_portals=False, asset_anchors=anchors
        )
        palette = export.save(folder / "full.glb", view.full, {}, cut.swatches, asset_anchors=anchors)
        colored = {
            k.rsplit("/", 1)[0] for k, slot in palette.items() if slot.get("mode") == "instance_rgb"
        } & set(anchors)
        export_plan(scene, folder, eyes=self.scan.eyes)
        dump(folder / "refined_scene.json", scene)
        dump(folder / "structure.json", saved["doc"])
        dump(folder / "surfaces.json", surfaces)
        approaches = doorway_items.inspect_approaches(view.full, scene.get("openings", ()))
        dump(folder / "furniture_clearance.json", approaches)
        registry = getattr(self, "observed", {})
        evidence = _evidence(view)
        instances = item_observations.audit(registry, items, saved["retired"], self.offers, evidence)
        if schedule := getattr(self, "placement_queue", None):
            for entry in instances:
                if entry.get("state") == "unplaced":
                    entry["pending_reason"] = schedule.unresolved.get(
                        entry["uid"], "No accepted placement in the selected version"
                    )
        links = relation_history.snapshot(view, items, self.offers)
        dump(
            folder / "instance_review.json",
            dict(
                selected=v,
                observed=instances,
                original_views=item_occlusion.registration_gaps(
                    view, registry, final["rays"], evidence, self.seen
                ),
                pair_evidence=relation_history.pair_evidence(links, instances, final["rays"]),
                links=links,
                changes_from_first=relation_history.compare(self.saved[0].get("links"), links),
                changes_from_latest=relation_history.compare(self.saved[-1].get("links"), links),
            ),
        )
        dump(
            folder / "evidence.json",
            dict(
                items=items,
                asset_anchors=anchors,
                pending=pending,
                unclassified_surfaces=review,
                retired=saved["retired"],
                local_review=self.local_review,
                item_review=getattr(self, "item_review", []),
            ),
        )
        report = dict(
            selected=v,
            selected_by=selected_by,
            registered_instances=len(instances),
            unplaced_instances=[r["uid"] for r in instances if r["state"] == "unplaced"],
            door_reviews=approaches["door_reviews"],
            passage_reviews=approaches["passage_reviews"],
            paired_surfaces=surfaces["summary"],
            never_matched_patches=len(gaps),
            items=len(items),
            color_tags=len(anchors),
            colored=len(colored),
            without_tinted_slot=sorted(set(anchors) - colored),
            frames=sorted(self.seen),
            pending=pending,
            coverage=self.saved[v]["measure"].brief,
        )
        if interruption is not None:
            report["interruption"] = interruption
        dump(folder / "selection.json", report)
        return report

    def _audit_at_limit(self, trace, turn, *, interruption=None):
        """Only model-authored, eligible full drafts compete. Re-run the same publication checks."""

        if self.diagnostic_structure:
            if not self.saved:
                raise RuntimeError("No editable furniture draft on diagnostic structure")
            result = dict(
                status="diagnostic",
                reason=self.diagnostic_structure,
                selected=None,
                diagnostic_version=len(self.saved) - 1,
                items=len(self.saved[-1]["items"]),
                versions=len(self.saved),
                turns=turn,
            )
            if interruption:
                result["interruption"] = interruption
            dump(self.out / "diagnostic.json", result)
            return result
        pool = [v for v, s in enumerate(self.saved) if item_review.eligible(s)]
        if not pool:
            if self.saved:
                last = self.saved[-1]
                gaps, review = self._surface_review(last, last["measure"])
                dump(
                    self.out / "unclassified_surfaces.json",
                    dict(
                        diagnostic_version=len(self.saved) - 1,
                        never_matched=gaps,
                        unclassified_surfaces=review,
                    ),
                )
            raise RuntimeError("No approved full-room draft. See per-version audit files.")
        return draft_recovery.publish_best(self, trace, turn, interruption=interruption)

    @draft_recovery.record_on_failure
    def run(self, complete, limit=None, *, review_attempts=3, inventory=None):
        policy = getattr(complete, "placement_policy", None)
        if limit is not None or not isinstance(policy, placement_schedule.Reserves):
            policy = None
        queue = None
        if policy:
            plan = getattr(self.survey, "spatial_plan", None)
            queue = placement_schedule.Queue(policy, getattr(plan, "regions", ()))
            self.placement_queue = queue
        if limit is None:
            limit = self.budget.item_turns
        if limit < 1:
            raise ValueError("At least one object turn is required")
        messages = self.opening()
        if self.diagnostic_structure:
            messages.append(
                dict(
                    role="user",
                    content=(
                        "Structure validation is unresolved. Work in diagnostic mode. Prioritize visible "
                        "furniture by region, including incomplete regions. Do not spend turns trying to "
                        "approve the shell. Keep conflicts unresolved. Selection is disabled."
                    ),
                )
            )
        if inventory is not None:
            from .photo_inventory import prepare

            prepare(self, messages, inventory)
        conditioned = bool(policy and hasattr(self, "prior_inventory"))
        if policy:
            deadline = policy.draft_by - (policy.retry_margin if conditioned else 0)
            complete.hold = policy.finish
            messages.append(
                dict(
                    role="user",
                    content=(
                        f"Save the main furniture draft within {max(1, deadline - complete.attempts)} "
                        f"requests, preferably by object turn 4. Reserve {policy.placement_rounds} rounds for "
                        "adding missing groups by region. A query or moving existing items does not add a group. "
                        "Keep bedding as appearance when no compatible template exists. Check real supporting "
                        "surfaces. Never stretch a storage box into fabric or a headboard."
                    ),
                )
            )
        initial_turns = turns_available(complete, limit)
        if initial_turns < limit:
            messages.append(
                dict(role="user", content=f"Remaining object turns including this one: {initial_turns}.")
            )
        trace = []
        empty = 0
        answered = 0
        empty_lookups = 0
        compact_pending = compact_used = False
        batch = None
        for turn in range(policy.requests if policy else limit):
            if policy and turn >= limit and self.saved and queue.productive():
                limit += 2
            left = turns_available(complete, limit - turn)
            if not left:
                break
            before = self.saved[-1] if self.saved else None
            focused = {}
            deferred = []
            if queue and before:
                focused = queue.focus(before.get("observed_instances", ()), left)
                if (
                    self.diagnostic_structure
                    and not focused
                    and len(queue.events) >= 2
                    and not queue.productive()
                ):
                    break
            protect = bool(focused and left > 1 and queue.completed < policy.placement_rounds)
            choices = [
                t
                for t in self.tools
                if t["function"]["name"] != "select_items"
                or (
                    not self.diagnostic_structure
                    and not protect
                    and any(map(item_review.eligible, self.saved))
                )
            ]
            if focused:
                choices.append(placement_schedule.defer_tool())
                if protect and queue.active_turns:
                    # Preserve an actual write opportunity even after a read-heavy turn.
                    choices = [
                        t for t in choices if t["function"]["name"] in {"edit_items", "defer_items"}
                    ]
                    focused["now"] = (
                        "Submit additions or state the missing evidence. No further lookup this turn."
                    )
            # Discarded envelopes still spend turns, but supply no new measurements.
            # Keep the last slot for the draft if an interruption delayed observation.
            previous = next((r["tool"] for r in reversed(trace) if r["tool"] != "output_recovery"), None)
            draft_slot = (
                (answered >= 3 or left == 1 or (policy and complete.attempts >= deadline - 1))
                and not self.saved
                and getattr(self, "offers", None)
                and (previous != "edit_items" or (policy and complete.attempts >= deadline - 1))
            )
            if draft_slot:
                choices = [t for t in choices if t["function"]["name"] == "edit_items"]
            lookup_slot = bool(
                policy
                and not before
                and not getattr(self, "offers", None)
                and (answered >= 2 or complete.attempts >= deadline - 2)
            )
            if lookup_slot:
                choices = [t for t in choices if t["function"]["name"] == "search_assets"]
            choices = retry_tools(choices, batch)
            context = messages
            if focused:
                context = [*messages, dict(role="user", content=pack(dict(placement_focus=focused)))]
            if draft_slot and not any(row["tool"] == "edit_items" for row in trace):
                context = furniture_draft.handoff(
                    messages,
                    self.offers,
                    self.seen,
                    left,
                    observed=item_observations.latest(getattr(self, "observed", {})),
                )
            if empty:
                # Apply the reminder to the actual outgoing context, including compact handoff.
                if not self.saved and not getattr(self, "offers", None):
                    action = "Call search_assets first. No asset IDs have been offered yet."
                elif getattr(self, "preview_rows", None) and not self.saved:
                    action = "Use edit_items with resume_partial=true to repair the unsaved preview."
                elif draft_slot or self.saved:
                    action = "Return one complete edit_items call."
                else:
                    action = "Continue search_assets or inspect_items as needed, or submit edit_items."
                note = f"No valid tool call. No change. {action} Turns including this one: {left}."
                context = [*context, dict(role="user", content=note)]
            if compact_pending:
                compact_pending = False
                compact_used = True
                choices = [deepcopy(t) for t in self.tools if t["function"]["name"] == "edit_items"]
                choices[0]["function"]["parameters"]["properties"]["upsert"]["maxItems"] = 4
                context = DeadlineRetry(
                    [
                        *context,
                        dict(
                            role="user",
                            content=(
                                "Start a smaller draft now. Send only 1 to 4 clearly supported major items "
                                "from one region. Later edits can add the other groups. No boundary changes."
                            ),
                        ),
                    ]
                )
                draft_slot = True
            exhausted = None
            can_split = conditioned and not compact_used and not self.saved and bool(self.offers)
            events = getattr(complete, "events", None)
            previous_event = events[-1] if isinstance(events, list) and events else None
            try:
                calls = complete(context, choices)
            except TruncationLimit as exc:
                exhausted = exc
                calls = []
            except Exception as exc:
                interruption = _transport_interruption(exc, turn + 1)
                if interruption is None:
                    raise
                trace.append(dict(tool="transport_interruption", **interruption))
                dump(self.out / "trace.json", trace)
                if can_split and turns_available(complete, left - 1):
                    from .diagnostic_shell import interruption as verified_interruption

                    if (
                        verified_interruption(exc, complete, previous_event, stage="items")
                        == "transport_interrupted"
                    ):
                        compact_pending = True
                        continue
                if not any(map(item_review.eligible, self.saved)) and not (
                    self.diagnostic_structure and self.saved
                ):
                    raise
                # Finish locally without another model call. Keep the transport failure as
                # context if a recheck fails, and mark any successful selection as interrupted.
                return self._audit_at_limit(trace, turn + 1, interruption=interruption)
            if turn == 0 and getattr(self, "stair_receipt", None):
                dump(self.out / "stair_receipt.json", self.stair_receipt)
                if self.stair_log:
                    dump(self.stair_log, self.stair_receipt["trials"])
            if not calls:
                error = (
                    "truncated_twice"
                    if exhausted is not None
                    else getattr(calls, "receipt", {}).get("output_error", "empty")
                )
                trace.append(dict(turn=turn + 1, tool="output_recovery", error=error))
                dump(self.out / "trace.json", trace)
                if exhausted is not None:
                    if can_split and turns_available(complete, left - 1):
                        compact_pending = True
                        continue
                    if not self.saved:
                        raise exhausted
                    break
                if error not in ("empty", "incomplete_batch"):
                    raise RuntimeError(f"Unexpected object response failure: {error}")
                empty += 1
                if empty >= 2 or (not protect and any(map(item_review.eligible, self.saved))):
                    break
                continue
            empty = 0
            answered += 1
            messages.append(assistant_turn(calls))
            media = []
            edited = False
            available = set(self.seen)
            for c in calls:
                f = c["function"]
                try:
                    if lookup_slot and f["name"] != "search_assets":
                        raise ValueError(
                            "Use search_assets to obtain templates for the first editable draft."
                        )
                    if f["name"] == "select_items" and protect:
                        raise ValueError(
                            "Review the focused observations before selecting. Report evidence gaps with defer_items."
                        )
                    if protect and queue.active_turns and f["name"] not in {"edit_items", "defer_items"}:
                        raise ValueError("Use this turn for edit_items or defer_items.")
                    if draft_slot and not edited and f["name"] != "edit_items":
                        raise ValueError(
                            "Use edit_items to save the first editable draft before more queries"
                        )
                    if (edited or media) and f["name"] in ("edit_items", "select_items"):
                        raise ValueError("Inspect the latest result before your next edit or selection")
                    args = json.loads(f["arguments"])
                    if f["name"] == "defer_items":
                        if not focused or deferred or edited or media:
                            raise ValueError(
                                "Only defer pending observations in the current focus once."
                            )
                        deferred = placement_schedule.deferrals(args, focused)
                        edited = True
                        result = dict(pending=deferred, changed=False)
                    elif f["name"] == "edit_items":
                        version = len(self.saved) - 1
                        args = expand_retry(args, batch, version)
                        try:
                            result = self.call(f["name"], args, media, available)
                        except (ValueError, KeyError, TypeError, IndexError):
                            if version >= 0 and len(self.saved) == version + 1:
                                batch = keep_batch(args, self.schemas["edit_items"], version, turn + 1)
                            raise
                        batch = None
                    else:
                        result = self.call(f["name"], args, media, available)
                    if "selection" in result:
                        exported = self.publish(result["selection"], result["pending"])
                        trace.append(dict(turn=turn + 1, tool=f["name"], selected=result["selection"]))
                        dump(self.out / "trace.json", trace)
                        return exported
                    edited |= "version" in result or "partial_preview" in result
                except (ValueError, KeyError, TypeError, IndexError) as exc:
                    result = dict(error=str(exc)[:1200], working_uids=list(self.current))
                    if batch and f["name"] == "edit_items":
                        result.update(
                            reuse_upserts=batch["key"],
                            cached_uids=[r["uid"] for r in batch["rows"]],
                            retry="Nothing applied. To keep all cached upserts, send only reuse_upserts and complete remove and retired lists. Omit reuse_upserts for any other edit.",
                        )
                        edited = True
                trace.append(
                    dict(
                        turn=turn + 1,
                        tool=f["name"],
                        **{
                            k: result[k]
                            for k in (
                                "version",
                                "eligible",
                                "blocking_counts",
                                "items",
                                "opened",
                                "deferred_frames",
                                "deferred_ranges_inclusive",
                                "deferred_pixel_indices",
                                "deferred_items",
                                "incompatible_substitutes",
                                "partial_preview",
                                "reuse_upserts",
                                "cached_uids",
                                "observation_notes",
                                "rejected_parts",
                                "error",
                            )
                            if k in result
                        },
                    )
                )
                dump(self.out / "trace.json", trace)
                if queue and self.saved and before is None:
                    limit = max(limit, turn + 1 + policy.after_draft)
                result["turns_left"] = turns_available(complete, limit - turn - 1)
                result["photos_left"] = max(0, self.budget.photos - len(self.seen))
                result["citable_rgb"] = sorted(self.seen)
                if getattr(self, "unmatched", None):
                    result["unresolved_edits"] = {
                        "not_yet_placed": sorted(self.unmatched.keys() - self.current.keys()),
                        "old_placement_kept": sorted(self.unmatched.keys() & self.current.keys()),
                        "action": "Correct under the ORIGINAL UID. A new UID does not clear an earlier edit. "
                        "If a never-placed UID was superseded, explicitly include it in remove, without a retirement.",
                    }
                if result.get("supported_retirements"):
                    result["priority"] = (
                        "Restore observed items in supported_retirements where possible. Unresolved removals "
                        "with prior multi-view support require a second visual review before publication."
                    )
                elif not self.saved and (answered >= 3 or result["turns_left"] == 1):
                    if not getattr(self, "offers", None):
                        result["priority"] = (
                            "Use search_assets to find eligible templates before editing."
                        )
                    elif getattr(self, "preview_rows", None):
                        result["priority"] = "Repair the unsaved preview or explicitly replace it."
                    else:
                        result["priority"] = (
                            "Submit an editable draft now from confirmed observations. Keep unsupported items pending."
                        )
                elif (
                    self.saved
                    and result["turns_left"] <= 2
                    and not protect
                    and not self.diagnostic_structure
                ):
                    result["priority"] = (
                        "Select a reviewed eligible version or repair now. A final eligible edit can be audited automatically."
                    )
                messages.append(dict(role="tool", tool_call_id=c["id"], content=pack(result)))
            if (
                conditioned
                and not self.saved
                and not self.offers
                and any(c["function"]["name"] == "search_assets" for c in calls)
            ):
                empty_lookups += 1
                if empty_lookups >= 3:
                    dump(
                        self.out / "no_templates.json",
                        dict(empty_search_turns=empty_lookups, reason="no_offers"),
                    )
                    break
                messages.append(
                    dict(
                        role="user",
                        content=(
                            "No templates available. Batch several different observed furniture types with short "
                            "purpose terms. Omit size filters for discovery. Keep measured dimensions for edits."
                        ),
                    )
                )
            if queue and self.saved:
                if before:
                    queue.record(
                        turn + 1,
                        before,
                        self.saved[-1],
                        evidence=bool(self.seen - available),
                        deferred=deferred,
                    )
                queue.save(self.out, complete)
            if media:
                messages.append(dict(role="user", content=media))
        if policy:
            complete.hold = policy.naming
        if (
            self.saved
            and not self.diagnostic_structure
            and not any(map(item_review.eligible, self.saved))
            and turns_available(complete, 1)
        ):
            attempts = turns_available(complete, min(3, review_attempts))
            self.item_review = item_review.review(self, complete, attempts)
            if self.identity_review == "repair" and review_attempts and turns_available(complete, 1):
                repair_ballot.review(self, complete)
        return self._audit_at_limit(trace, turn + 1)
