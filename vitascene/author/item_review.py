"""Bounded local decisions on the most recent whole-room draft, with unchanged publication checks."""

import json
from collections import Counter
from copy import deepcopy

import numpy as np

from ..compiler import dump
from . import chroma_witness, item_occlusion, joint_choices, mount_review, object_witness, review_views
from .hybrid_evidence import separated_pair
from .item_surfaces import (
    bounds,
    face_continuity,
    measured_faces,
    observations,
    possible_supports,
    support_edges,
)
from .loop import image, pack, text
from .observation_coverage import BASELINE, UNMATCHED
from .protocol import array, record, tool
from .scene_budget import budget_for
from .spatial_identity import template_categories
from .structure_protocol import PHOTOS, errors
from .windows import _bbox

GUIDE = """Local review of an existing measured room. Use resolve_items once. Images and labels are
observations only. Return short visible evidence, no internal reasoning. Each source RGB is followed
by the current geometry rendered from that camera. World XY floor, +Z up, metres. Refit the SAME UID
when the real object can be identified, preserving useful furniture, its function and adjacent placements.
Position is bottom centre. Size is local width, depth, height before the quarter turn.
Fields omitted on refit retain previous values. Do not stack floor-only templates.
Judge the physical object separately from the old asset. A rack used as a proxy does not imply
the source photo should show a bookcase. A retired object is missing from the proposal by design.
For an existing elevated asset, you may choose a listed mount_alternative on refit if verified.
Nearby tops are possible supports. Check both sides of a seam and the measured top height. A tabletop
version needs all feet on real surfaces. Refit the load and its supports together if warranted.
A floor-only model has bottom z=0. For a visible object on a stand, check the real support before
editing. Leave it pending if its mounting is unavailable. Changing frame IDs alone can resolve a
citation error. It cannot clear a collision or a measured depth conflict.
Colour patches show repeatable observations in nearby cameras. Inspect the boxes on both RGBs.
They may show separate objects. A patch extent is only a visible part. Do not resize to its bounds.
If the scan has no shared near pair at a pose, more citations alone will not establish that pose.
Check relative placement against the assembly. Linked context objects may only be refitted if verified.
Boxes are projections of the room hypothesis. Sampled XYZ is first-hit depth and may be an occluder.
occlusion identifies who covers the projection. z_m is [front, target alone, observed] in camera Z.
The relation compares depths only. Check the actual identity in RGB and any counter_view before editing.
If an entire assembly is hidden behind its own cabinet, inspect the relative front order and depth.
Start with the yellow rings in the local RGB pairs. Each pair marks the SAME depth-supported patch
in two real images. Identify that surface before naming the target. Describe what is visibly at the rings
and check the surrounding full frames. Do not borrow a similar object elsewhere in either image.
Depth agreement can belong to another object. A ring is not proof of identity, absence or ownership.
For context_only the marks fail the 4 m surface range check. Use them for identity only. Camera Z
can be shorter than the actual distance. Do not recite the same pair to validate the placement.
Answer two different questions. What surface is in the rings? Is the requested object present in this
part of the room? Inspect the whole frame including the area behind, above and beside any occluder.
Use refit for a verified placement. Use hold with two views and evidence when you cannot place the
object reliably. Hold preserves the current state, including any pending identity. No edit fields.
The other actions retire an object and REQUIRE region_presence. Use unresolved + uncertain only
if the identity itself is uncertain, misidentified + absent for a verified absence, duplicate +
same_instance with a surviving UID for a verified duplicate. Never retire a visible item just
because the rings hit an occluder or the placement is uncertain.
measured_faces are nearby depth patches in world XYZ, not automatic object labels. Use RGB to assign them.
If several pieces extrude too far, fit each visible face and top independently. Check the background too.
A coincident_wall may already model a built-in front. Do not stack a second depth in front of it.
For a missing tabletop, check possible hosts and recover the supporting object jointly if present.
support_edges compare an elevated load with an existing top. Verify the proposed face and the host
in both witness images. If correct, use the suggested centre for the load and cite those images.
The object must rest on the top. Do not expand an unseen support to meet it. survivor is for duplicate only.
priority_pair is the available double view for checking a placement. Verify both photos and, if they
show this item there, cite BOTH. Only frames in allowed can be used. Keep conflicting evidence visible.
measured_trials describe tested alternatives. Rejected trials are evidence of constraints, not edits.
Only if the target offers confirm_fit, inspect both confirm_pair photos for the specific shape and
facing. A refit with use_fit:true and both cited frames selects that tested pose for full revalidation.
Omit position, size, turn and asset in that case. Keep the existing identity and color.
Do not copy a failed proposal verbatim. A cabinet trial that requires a wall recess is not a freestanding fit.
If two IDs describe one object, identify its survivor. Only defer a placement when the real images
or conflicting physical constraints make it unreliable. A bad projection alone is never a reason
to discard an identity. Preserve large items with shared support. Review the whole listed set.
For a previously retired item, refit restores it. Deferral leaves its full record pending.
Cite at least two listed, distinct cameras per decision. No unrelated edits, wall edits or new identities.
The harness remeasures the entire room after your batch. If it passes, no selection call is needed."""


def involved(issues):
    ids = set()

    def add(key):
        if isinstance(key, str) and key:
            ids.add(key.split("/")[0])

    for b in issues:
        if isinstance(b, str):
            if b.split():
                add(b.split()[0])
            continue
        for key in ("uid", "key"):
            add(b.get(key))
        for uid in b.get("uids", []):
            add(uid)
        for row in b.get("hits", []) + b.get("examples", []):
            if isinstance(row, dict) and row.get("blocking", True):
                for key in ("key", "a", "b"):
                    add(row.get(key))
    return ids


def _physical(hard):
    return involved([e for e in hard if not isinstance(e, dict) or "inspect_pair" not in e])


def _supported(votes):
    return bool(votes.get("cited_depth_pair") or votes.get("positive_pair")) and not votes["severe"]


def protected(previous, retired, coverage):
    """Require a second look when a dual-view removal leaves its measured surface unexplained."""
    busy = _physical(previous["hard"])
    loss = {
        p["key"].split("/")[0]: p["to"]["unmatched"]
        for p in coverage["losses"]
        if p["kind"] == "template"
    }
    cells = {
        p["key"].split("/")[0]: p["cells"]
        for p in previous["measure"].report["components"]
        if p["kind"] == "template"
    }
    return {
        uid: dict(item=previous["items"][uid], votes=rays, missing_cells=loss.get(uid, 0))
        for uid, rays in previous["rays"].items()
        if uid in retired
        and (
            (uid not in busy and retired[uid]["reason"] == "unresolved")
            or (loss.get(uid, 0) > 0 and loss[uid] * 2 >= cells.get(uid, 0))
        )
        and _supported(rays)
    }


def earlier_losses(history, retired, result):
    """Find earlier independent support lost by a move followed by a retirement."""
    if len(history) < 2:
        return {}
    watched = {}
    for uid in history[-1]["items"].keys() & retired.keys():
        if retired[uid]["reason"] != "unresolved":
            continue
        for v in range(len(history) - 2, -1, -1):
            before = history[v]
            if uid not in before["items"]:
                break
            votes = before["rays"].get(uid, {})
            if not _supported(votes) or uid in _physical(before["hard"]):
                continue
            prior = before["measure"]
            if prior._index is not result._index:
                raise ValueError("Use the same observation grid for historical losses")
            mask = prior._owners == prior._keys.index(uid + "/items/0")
            lost = int(np.count_nonzero(result._classes[mask] == UNMATCHED))
            if lost and 2 * lost >= mask.sum():
                watched[uid] = dict(
                    item=before["items"][uid], votes=votes, missing_cells=lost, witness_version=v
                )
            break
    return watched


def eligible(saved):
    return bool(
        saved["eligible"]
        and not saved.get("protected")
        and saved["items"]
        and saved["measure"].report["supported_items"]
    )


def _adjacent_tops(session, item):
    """Select nearby potential supports, never infer mounting or approve contact from a box."""
    nearby = []
    for key, host in session.current.items():
        if key == item["uid"]:
            continue
        offer = session.offers.get(host.get("asset"), {})
        if offer.get("mounting") != "floor":
            continue
        if host.get("asset") not in {"equipmentStand", "serviceCounterDraped"} and offer.get(
            "anchor_category"
        ) not in {
            "desk",
            "console",
            "storage",
            "shelf",
            "table",
        }:
            continue
        lo, hi = bounds(host)
        if not 0.25 <= hi[2] <= 1.6:
            continue
        xy = np.asarray(item["position"][:2])
        distance = np.linalg.norm(xy - np.clip(xy, lo[:2], hi[:2]))
        if distance <= 0.5 * np.linalg.norm(item["size"][:2]) + 0.25:
            nearby.append((distance, key, round(float(hi[2]), 4)))
    return {key: top for _, key, top in sorted(nearby)[:2]}


def questions(session):
    last = session.saved[-1]
    rows = {}
    for uid in sorted(involved(last["hard"]) & set(session.current)):
        rows[uid] = dict(item=session.current[uid], votes=last["rays"].get(uid, {}), retired=False)
    for trial in last.get("measured_trials", []):
        uid = trial["uid"]
        load = trial["measurements"].get("load")
        if load in rows and uid in session.current and uid not in rows:
            rows[uid] = dict(
                item=session.current[uid], votes=last["rays"].get(uid, {}), retired=False, supports=load
            )
        if uid in rows and trial["kind"] == "surface_fit" and trial.get("confirm_pair"):
            rows[uid].update(confirm_fit=trial["fit"], confirm_pair=trial["confirm_pair"])
    for fit in last.get("prior_fits", ()):
        uid = fit["uid"]
        if uid in rows and "confirm_fit" not in rows[uid]:
            rows[uid].update(
                confirm_fit=fit["fit"], confirm_pair=fit["pair"], prior_trial=fit["evidence"]
            )
    for uid, info in sorted(last["protected"].items()):
        rows[uid] = dict(**info, retired=True)
    for uid, entry in sorted(getattr(session, "retired", {}).items()):
        if not entry["confirmed"] and uid not in rows:
            rows[uid] = dict(item=entry["item"], votes={}, retired=True)
    for row in list(rows.values()):
        item = row["item"]
        if item["asset"] in {"warningSignFolding", "warningSignTabletop"} and not row["retired"]:
            tops = _adjacent_tops(session, item)
            if tops:
                row["nearby_top_z"] = tops
                for key in tops:
                    rows.setdefault(
                        key,
                        dict(
                            item=session.current[key],
                            votes=last["rays"].get(key, {}),
                            retired=False,
                            supports=item["uid"],
                            refit_only=True,
                        ),
                    )
        if session.offers[item["asset"]].get("mounting") in ("wall", "ceiling"):
            continue
        hosts = list(possible_supports(item, getattr(session, "retired", {})))[:2]
        if hosts:
            row["possible_hosts"] = hosts
            for k in hosts:
                rows.setdefault(k, dict(item=session.retired[k]["item"], votes={}, retired=True))
    for b in last["hard"]:
        if isinstance(b, dict) and b.get("uid") in rows and isinstance(b.get("inspect_pair"), list):
            rows[b["uid"]]["inspect_pair"] = b["inspect_pair"]
    for row in rows.values():
        row["mount"] = session.offers[row["item"]["asset"]].get("mounting", "any")
    return rows


def _views(row):
    v = row["votes"]
    return list(
        dict.fromkeys(
            row.get("confirm_pair", [])
            + row.get("inspect_pair", [])
            + [i for patch in row.get("colour_patches", []) for i in patch["frames"]]
            + v.get("cited_depth_pair", [])
            + v.get("conflict_pair", [])
            + v.get("positive_pair", [])
            + row["item"]["frames"]
        )
    )


def _witness_options(session, rows):
    """Offer actual neighbouring evidence, never synthetic camera permissions."""
    from .scene_items import _bounds, observed_pair

    budget = budget_for(session)
    probes = 0
    for uid, row in list(rows.items()):
        if row["retired"] or row["votes"].get("positive_pair") or row.get("supports"):
            continue
        if probes >= 4 * budget.factor:
            break
        probes += 1
        item = row["item"]
        if row.get("inspect_pair") == []:
            box = _bounds(item)
            possible = observed_pair(session.coverage, box, range(session.scan.n))
            eyes = session.scan.eyes
            nearest = np.linalg.norm(eyes - np.clip(eyes, box[:3], box[3:]), axis=1).min()
            row["near_surface"] = dict(
                any_pair_at_current_pose=bool(possible), closest_box_m=round(float(nearest), 3)
            )
            if possible and len(session.seen | set(possible)) <= budget.photos:
                row["inspect_pair"] = possible
        hints = chroma_witness.suggest(session.scan, item, session.seen)
        if not hints:
            continue
        row["colour_patches"] = hints
        if not item.get("assembly") or "chair" not in template_categories(
            item["asset"], session.catalog
        ):
            continue
        # Only an unambiguous companion already grouped by the model is editable.
        companions = [
            k
            for k, other in session.current.items()
            if k != uid
            and other.get("assembly") == item["assembly"]
            and "desk" in template_categories(other["asset"], session.catalog)
            and np.linalg.norm(np.subtract(item["position"][:2], other["position"][:2])) <= 2
        ]
        if len(companions) == 1:
            k = companions[0]
            row["linked_table"] = k
            rows.setdefault(
                k,
                dict(
                    item=session.current[k],
                    votes=session.saved[-1]["rays"].get(k, {}),
                    retired=False,
                    mount=session.offers[session.current[k]["asset"]].get("mounting", "any"),
                    refit_only=True,
                ),
            )


def _restrict_witnesses(row, frames, eyes):
    row["allowed"] = [i for i in row["allowed"] if i in frames]
    if not set(row.get("inspect_pair", [])) <= set(row["allowed"]):
        row.pop("inspect_pair")
    if not set(row.get("context_pair", [])) <= set(row["allowed"]):
        row.pop("context_pair", None)
    if "colour_patches" in row:
        row["colour_patches"] = [
            h for h in row["colour_patches"] if set(h["frames"]) <= set(row["allowed"])
        ]
    pairs = [
        [i, j]
        for q, i in enumerate(row["allowed"])
        for j in row["allowed"][q + 1 :]
        if np.linalg.norm(eyes[i, :2] - eyes[j, :2]) >= 0.20
    ]
    row["separated_examples"] = pairs[:3]
    return bool(pairs)


def _spec(rows):
    xyz = array(dict(type="number"), 3, 3)
    entry = record(
        dict(
            uid=dict(type="string", enum=list(rows)),
            action=dict(
                type="string", enum=["refit", "hold", "unresolved", "duplicate", "misidentified"]
            ),
            frames=array(dict(type="integer"), 2, 8),
            evidence=dict(type="string", maxLength=480),
            position=xyz,
            size=xyz,
            turn=dict(type="integer", minimum=0, maximum=3),
            survivor=dict(type="string", maxLength=90),
        ),
        ["uid", "action", "frames", "evidence"],
    )
    allowed = {option["name"] for row in rows.values() for option in row.get("mount_alternatives", [])}
    if allowed:
        entry["properties"]["asset"] = dict(type="string", enum=sorted(allowed))
    if any("confirm_fit" in row for row in rows.values()):
        entry["properties"]["use_fit"] = dict(type="boolean")
    entry["properties"]["region_presence"] = dict(
        type="string",
        enum=["present", "absent", "same_instance", "uncertain"],
        description="Required for any retirement. Check existence across the local area independently of placement or the marked surface.",
    )
    return tool(
        "resolve_items",
        "Return independent decisions for listed UIDs only.",
        dict(decisions=array(entry, 1, len(rows))),
        ["decisions"],
    )


def projected_box(scan, i, item):
    """Clip all six faces of an upright placement envelope, retaining partially seen faces."""
    x, y, z = item["position"]
    w, d, h = item["size"]
    if item["turn"] % 2:
        w, d = d, w
    corners = np.array(
        [
            (x + a * w / 2, y + b * d / 2, z + c * h)
            for c in (0, 1)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
    )
    camera = (corners - scan.eyes[i]) @ scan.poses[i, :3, :3]
    faces = [[0, 1, 2, 3], [4, 5, 6, 7]] + [[j, (j + 1) % 4, 4 + (j + 1) % 4, j + 4] for j in range(4)]
    visible = [_bbox(camera[f], scan.K[i], scan.width, scan.height) for f in faces]
    boxes = np.array([b for b in visible if b is not None])
    if not len(boxes):
        return None
    a, b = boxes[:, :2].min(axis=0).tolist()
    c, d = boxes[:, 2:].max(axis=0).tolist()
    uv = [(a + c) // 2, (b + d) // 2]
    return dict(box=[a, b, c, d], center_pixel=uv, observed_xyz=scan.measure(i, [uv])[0])


def mount_alternatives(session, row):
    """Offer a change of mount only if the existing assembly has a real support."""
    item = row["item"]
    x, y, z = item["position"]
    source = session.offers[item["asset"]]
    if row.get("nearby_top_z") and item["asset"] == "warningSignFolding":
        return session.catalog.combined("warningSignTabletop", mounting="tabletop", limit=1)
    if item["asset"] == "warningSignTabletop":
        return session.catalog.combined("warningSignFolding", mounting="floor", limit=1)
    if row["mount"] == "wall" and source.get("family") == "writingBoardWall":
        # The new base and feet must be placed explicitly, including floor elevation.
        return session.catalog.combined("rolling whiteboard", mounting="floor", limit=1)
    if row["mount"] != "floor" or z <= 0.04:
        return []
    category = session.offers[item["asset"]].get("anchor_category")
    if not category or category == "other":
        return []
    for other in session.current.values():
        a, b, c = other["position"]
        w, d, h = other["size"]
        if other["turn"] % 2:
            w, d = d, w
        if (
            other["uid"] == item["uid"]
            or abs(z - c - h) > 0.04
            or abs(x - a) > w / 2
            or abs(y - b) > d / 2
        ):
            continue
        options = session.catalog.combined(
            "tabletop " + category, size=item["size"], mounting="tabletop"
        )
        return [
            o
            for o in options
            if o.get("mounting") == "tabletop"
            and o.get("anchor_category") == category
            and not o.get("error")
            and o.get("name") != item["asset"]
        ][:2]
    return []


def _reserve_pairs(session, rows, limit, *, extra_pair=False):
    """Reserve scarce new RGBs for placements without any usable pair among their shown views."""
    from .scene_items import _bounds, observed_pair

    photos = budget_for(session).photos
    pending = {}
    for uid, row in rows.items():
        votes = row["votes"]
        pair = votes.get("positive_pair", [])
        if (
            not pair
            or votes.get("severe")
            or votes.get("cited_depth_pair")
            or row.get("confirm_pair")
            or row.get("refit_only")
            or not set(pair) <= set(row["allowed"])
        ):
            continue
        # A previously cited regional pair can be inspected again for identity
        # without opening a new camera. A box witness never certifies the template.
        old = set(row["item"]["frames"]) & session.seen
        if observed_pair(session.coverage, _bounds(row["item"]), old):
            continue
        pending[uid] = pair
    frames = []
    extended = False
    while pending:
        available = session.seen | set(frames)
        options = {}
        for uid, pair in pending.items():
            need = set(pair) - available
            if len(set(frames) | set(pair)) > limit:
                continue
            overflow = bool(need) and len(available) + len(need) > photos
            if overflow and not (
                extra_pair
                and not extended
                and len(available) <= photos
                and len(need) <= 2
                and rows[uid].get("retired")
                and uid in session.saved[-1]["protected"]
            ):
                continue
            gain = sum(set(q) <= set(pair) | set(frames) for q in pending.values())
            options[uid] = (overflow, len(need) / gain, -gain, len(set(pair) - set(frames)), uid)
        if not options:
            break
        uid = min(options, key=options.get)
        extended |= options[uid][0]
        pair = pending.pop(uid)
        rows[uid]["priority_pair"] = list(pair)
        frames.extend(i for i in pair if i not in frames)
    return frames


def _complete_assembly(session, rows, frames, limit, history, *, photos=None):
    """Use spare slots once for a one-sided colour observation of a disputed assembly."""
    occupied = session.seen.union(frames)
    if photos is None:
        photos = PHOTOS
    if len(frames) + 2 > limit or len(occupied) + 2 > photos:
        return
    tried = {uid for step in history for uid in step.get("assembly_views", {})}
    for uid, row in rows.items():
        patches = row.get("colour_patches", ())
        hosts = set(row.get("nearby_top_z", ()))
        if row.get("linked_table"):
            hosts.add(row["linked_table"])
        if (
            not hosts
            or not hosts <= rows.keys()
            or uid in tried
            or row["retired"]
            or row["votes"].get("positive_pair")
            or row["votes"].get("cited_depth_pair")
            or len(patches) != 1
            or not set(row["item"]["frames"]) <= set(row["allowed"])
            or not (row.get("linked_table") or mount_alternatives(session, row))
        ):
            continue
        pair = chroma_witness.complementary_pair(session.scan, patches[0], occupied)
        if not pair:
            continue
        try:
            for i in pair:
                session.scan.photo(i)
        except (OSError, ValueError):
            continue
        # Commit both originals to this panel before inspecting either colour image.
        frames.extend(pair)
        row["assembly_views"] = pair
        row["allowed"].extend(pair)
        hints = chroma_witness.suggest(session.scan, row["item"], set(row["allowed"]))
        if len(hints) > len(patches):
            row["colour_patches"] = hints
        return


def request(session, view, note, *, limit=None, extra_pair=False, history=(), skipped=None):
    budget = budget_for(session)
    if limit is None:
        limit = budget.review_photos
    rows = questions(session)
    _witness_options(session, rows)
    for row in rows.values():
        row["allowed"] = [f for f in _views(row) if type(f) is int and 0 <= f < session.scan.n]
    review_views.alternate_context(rows, view, session.seen, photos=budget.photos)
    reserved = _reserve_pairs(session, rows, limit, extra_pair=extra_pair)
    for row in rows.values():
        if row.get("prior_trial"):
            pair = row["confirm_pair"]
            if set(pair) <= session.seen and len(set(reserved).union(pair)) <= limit:
                reserved.extend(i for i in pair if i not in reserved)
    frames, unavailable = review_views.allocate(
        rows,
        session.scan.eyes,
        session.seen,
        reserved,
        limit,
        session.saved[-1],
        history,
        photos=budget.photos,
    )
    if skipped is not None:
        skipped.update(unavailable)
    rows = {k: v for k, v in rows.items() if _restrict_witnesses(v, frames, session.scan.eyes)}
    for row in rows.values():
        if not set(row.get("confirm_pair", [])).issubset(row["allowed"]):
            row.pop("confirm_fit", None)
            row.pop("confirm_pair", None)
            row.pop("prior_trial", None)
    if not rows:
        return None
    _complete_assembly(session, rows, frames, limit, history, photos=budget.photos)
    samples = {i: observations(session.scan, i) for i in frames}
    active = [k for k, r in rows.items() if not r["retired"] and not r["votes"].get("cited_depth_pair")]
    blockers = item_occlusion.explain(view, session.current, active, set(frames)) if active else {}
    witnesses = {}
    for uid, row in rows.items():
        row["verify_presence"] = True
        if uid in blockers:
            row["occlusion"] = blockers[uid]
        witness = object_witness.localize(session.scan, row["item"], row["allowed"], session.current)
        if witness:
            witnesses[uid] = row["witness"] = witness
        row["measured_faces"] = measured_faces(
            row["item"], row["allowed"], samples, session.scan.eyes, session.doc["edges"]
        )
        continuity = face_continuity(
            row["item"],
            row["measured_faces"],
            row["allowed"],
            samples,
            session.scan.eyes,
            session.doc["edges"],
            neighbors=session.current,
        )
        if continuity:
            row["face_continuity"] = continuity
        edges = support_edges(row["item"], session.current, row["measured_faces"], session.scan.eyes)
        if edges and row["mount"] not in ("floor", "wall", "ceiling", "counter-cutout"):
            row["support_edges"] = edges
        row["mount_alternatives"] = mount_alternatives(session, row)
        for offer in row["mount_alternatives"]:
            session.offers[offer["name"]] = offer
    mount_review.probe(session, view, rows, history)
    others = [
        [uid, x["asset"], x["position"], x["size"], x["turn"]]
        for uid, x in session.current.items()
        if uid not in rows
    ]
    guide = GUIDE
    if any("wall_trial" in row for row in rows.values()):
        guide += mount_review.GUIDE
    if any("prior_trial" in row for row in rows.values()):
        guide += (
            "\nCheck prior_trial first. A previous pose was tested in the current room and resolves "
            "the listed conflicts, but needs visual confirmation. Inspect the SAME item, its front "
            "and nearby passage on BOTH confirm_pair images. Select use_fit only if warranted."
        )
    if any(row.get("context_pair") for row in rows.values()):
        guide += (
            "\ncontext_pair shows where the proposed template is visible in the render. "
            "Inspect both photos independently. This does not establish identity or depth agreement."
        )
    if any("face_continuity" in r for r in rows.values()):
        guide += (
            "\nface_continuity traces a plane beyond the proposed footprint, in metres. "
            "shared is the two-view core. single_view is a possible extension in one RGB. "
            "Neither is an object boundary. Check seams, adjacent_candidates and separate "
            "objects before changing the long axis, turn or size."
        )
    media = [
        text(guide),
        text(
            pack(
                dict(
                    targets=rows,
                    context=others,
                    blocking=session.saved[-1]["hard"],
                    measured_trials=session.saved[-1].get("measured_trials", []),
                    prior_error=note,
                    floors=session.doc["floors"],
                )
            )
        ),
    ]
    buffers = {}
    for i in frames:
        pose, buf = session.scan.photo(i)
        buffers[i] = buf
        pose["c2w"] = np.array(pose["c2w"])[:3].round(4).tolist()
        pose["targets"] = {
            k: projected_box(session.scan, i, row["item"])
            for k, row in rows.items()
            if i in row["allowed"]
        }
        media.extend(
            [text("RGB " + pack(pose)), image(buf), text(f"Proposal {i}"), image(view.preview(i))]
        )
    for uid, witness in witnesses.items():
        a, b = witness["frames"]
        media.extend(
            [
                text(
                    f"{uid}: same measured point on RGB {a} (left) and {b} (right). Identify the marked surface."
                ),
                image(object_witness.panel(buffers, witness)),
            ]
        )
    return rows, frames, [dict(role="user", content=media)], [_spec(rows)]


def draft_witnesses(session, items, votes, blocked, protected, media, limit=2):
    """Use the already shown photos. Surface agreement is not a semantic confirmation."""
    out = {}
    targets = involved(blocked) & items.keys()
    ranked = sorted(
        targets,
        key=lambda k: (not votes[k].get("cited_depth_pair"), -votes[k].get("early_pixels", 0), k),
    )
    for key in [*sorted(protected), *ranked][:6]:
        row = protected.get(key) or dict(item=items[key], votes=votes[key])
        frames = [i for i in _views(row) if i in session.seen]
        if len(frames) < 2:
            continue
        evidence = object_witness.localize(session.scan, row["item"], frames, items)
        if not evidence:
            continue
        a, b = evidence["frames"]
        buffers = {i: session.scan.photo(i)[1] for i in (a, b)}
        media.extend(
            [
                text(
                    f"{key}: same measured surface marked on RGB {a} left and {b} right. Check its true identity."
                ),
                image(object_witness.panel(buffers, evidence)),
            ]
        )
        out[key] = evidence
        if len(out) >= limit:
            break
    return out


def _decode(session, rows, entries):
    edit = dict(upsert=[], retired=[], remove=[])
    records = {}
    for r in entries:
        uid = r["uid"]
        row = rows[uid]
        refs = set(r["frames"]) & set(row["allowed"])
        if uid in records or not r["evidence"].strip():
            raise ValueError(f"{uid} needs one decision and a visible observation")
        if row.get("refit_only") and r["action"] not in ("refit", "hold"):
            raise ValueError(f"{uid} is an existing companion. Refit or omit this decision.")
        if len(refs) < 2:
            raise ValueError(f"{uid} needs two listed views")
        # Keep only cited, shown and in-scope cameras. Never manufacture a replacement reference.
        dropped = sorted(set(r["frames"]) - refs)
        r = dict(r, frames=list(dict.fromkeys(i for i in r["frames"] if i in refs)))
        if dropped:
            r["discarded_frames"] = dropped
        if not any(
            np.linalg.norm(session.scan.eyes[i, :2] - session.scan.eyes[j, :2]) >= 0.20
            for i in refs
            for j in refs
        ):
            raise ValueError(f"{uid} use cameras at least 20 cm apart")
        records[uid] = r
        if r["action"] == "hold":
            if r.get("region_presence") not in (None, "present", "uncertain") or set(r) - {
                "uid",
                "action",
                "frames",
                "evidence",
                "region_presence",
                "discarded_frames",
            }:
                raise ValueError(f"{uid} hold preserves the item. Supply observations only.")
            continue
        if (
            row.get("verify_presence")
            or "witness" in row
            or row.get("colour_patches")
            or "region_presence" in r
        ):
            presence = r.get("region_presence")
            if r["action"] == "refit":
                if presence not in (None, "present"):
                    raise ValueError(f"{uid} refit requires an observed physical object")
            else:
                expected = {
                    "misidentified": "absent",
                    "duplicate": "same_instance",
                    "unresolved": "uncertain",
                }
                if not presence or presence != expected[r["action"]]:
                    raise ValueError(
                        f"{uid} verify region_presence across the whole local area. "
                        "Refit a visible item even when the marked patch belongs to its occluder."
                    )
        change = {k: r[k] for k in ("position", "size", "turn", "asset") if k in r}
        if r.get("use_fit"):
            if change or r["action"] != "refit" or "confirm_fit" not in row:
                raise ValueError(f"{uid} use_fit requires its listed trial alone on refit")
            if not set(row["confirm_pair"]).issubset(refs):
                raise ValueError(f"{uid} review both cameras {row['confirm_pair']} for this fit")
            change = deepcopy(row["confirm_fit"])
            r["tested_pose"] = change
        if "asset" in r and r["asset"] not in {o["name"] for o in row.get("mount_alternatives", [])}:
            raise ValueError(f"{uid} use a listed mount alternative for this item")
        if r["action"] == "refit":
            if "survivor" in r and r["survivor"] != uid:
                raise ValueError("A refit has no survivor")
            item = deepcopy(row["item"])
            item.update(change, frames=r["frames"])
            mount = row.get("mount")
            if item["asset"] != row["item"]["asset"]:
                mount = next(
                    opt.get("mounting")
                    for opt in row["mount_alternatives"]
                    if opt["name"] == item["asset"]
                )
            trial = row.get("wall_trial")
            if trial and item["asset"] == trial["asset"]:
                mount_review.verify(trial, r, item)
            if mount == "floor" and not -0.02 <= item["position"][2] <= 0.04:
                if "position" in r and item["position"][2] > 0.04 and not r.get("asset"):
                    row["raised_fit"] = item
                raise ValueError(
                    f"{uid} floor-only asset at z={item['position'][2]}. Check the supporting surface, "
                    "use a verified alternative mount or keep this location pending."
                )
            edit["upsert"].append(item)
        else:
            if change:
                raise ValueError("Only refit changes geometry")
            if r["action"] == "duplicate":
                if r.get("survivor") not in session.current or r["survivor"] == uid:
                    raise ValueError("A duplicate requires a different surviving UID")
            elif "survivor" in r:
                raise ValueError("Use survivor only for a duplicate")
            if not row["retired"]:
                edit["remove"].append(uid)
            edit["retired"].append(dict(uid=uid, reason=r["action"]))
    if any(r.get("survivor") in edit["remove"] for r in records.values()):
        raise ValueError("Cannot remove a survivor")
    return edit, records


def _distinct(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Repeat the decision with unique JSON fields")
    return data


def decisions(session, rows, calls, schema, *, rejected=None):
    if len(calls) != 1 or calls[0]["function"]["name"] != "resolve_items":
        raise ValueError("Send one resolve_items call")
    args = json.loads(calls[0]["function"]["arguments"], object_pairs_hook=_distinct)
    # A blank duplicate reference carries no link on an independent refit.
    # Preserve the raw receipt and validate all real links, including malformed ones.
    if isinstance(args, dict) and isinstance(args.get("decisions"), list):
        for row in args["decisions"]:
            if isinstance(row, dict) and row.get("action") == "refit" and row.get("survivor") == "":
                del row["survivor"]
    invalid = list(errors(args, schema))
    if "printed_frames" in schema["properties"]:
        if invalid:
            raise ValueError(" | ".join(invalid[:8]))
        votes = joint_choices.front_vote(rows, args, session.scan.eyes)
        entries, _ = joint_choices.resolve(rows, votes)
        return _decode(session, rows, entries)
    if invalid:
        if (
            isinstance(args, dict)
            and isinstance(args.get("decisions"), list)
            and any(isinstance(row, dict) and "joint_choice" in row for row in args["decisions"])
        ):
            raise ValueError(" | ".join(invalid[:8]))
        # A bad field is local only when the envelope, owners and all links are unambiguous.
        sequence = schema["properties"]["decisions"]
        if (
            rejected is None
            or not isinstance(args, dict)
            or set(args) != {"decisions"}
            or not isinstance(args["decisions"], list)
            or not sequence["minItems"] <= len(args["decisions"]) <= sequence["maxItems"]
            or not all(
                isinstance(r, dict)
                and isinstance(r.get("uid"), str)
                and r["uid"] in rows
                and ("survivor" not in r or isinstance(r["survivor"], str))
                for r in args["decisions"]
            )
        ):
            raise ValueError(" | ".join(invalid[:8]))
        for r in args["decisions"]:
            uid = r["uid"]
            issues = list(errors(r, sequence["items"], uid))
            if issues:
                rejected[uid] = " | ".join(issues[:4])
    entries, linked = joint_choices.resolve(rows, args["decisions"])
    strict = rejected is None
    if strict and not any(r["action"] == "hold" for r in entries):
        return _decode(session, rows, entries)
    if strict:
        rejected = {}
    # Only separate complete, schema-valid records. A shared assembly or a reference to a
    # survivor ties the records together. Never split those edits across a failed vote.
    counts = Counter(r["uid"] for r in entries)
    groups = {("joint", i): members for i, members in enumerate(linked)}
    for r in entries:
        uid = r["uid"]
        family = rows[uid]["item"].get("assembly") or uid
        groups.setdefault(("assembly", family), set()).add(uid)
        groups.setdefault(("identity", uid), set()).add(uid)
        if r.get("survivor"):
            groups.setdefault(("identity", r["survivor"]), set()).add(uid)
        if uid in rejected:
            continue
        try:
            if counts[uid] > 1:
                raise ValueError(f"{uid} repeated decision")
            _decode(session, rows, [r])
        except ValueError as exc:
            rejected[uid] = str(exc)
    removals = {r["uid"] for r in entries if r.get("action") not in ("refit", "hold")}
    held = {r["uid"] for r in entries if r.get("action") == "hold"}
    for r in entries:
        if r.get("survivor") in removals:
            rejected[r["uid"]] = "Cannot remove a survivor"
    while True:
        size = len(rejected)
        for members in groups.values():
            if members.isdisjoint(rejected) and members.isdisjoint(held):
                continue
            reason = (
                "Linked item on hold. Keep the assembly unchanged."
                if members & held
                else "Retry with the linked decisions"
            )
            for uid in sorted(members - held):
                rejected.setdefault(uid, reason)
        if len(rejected) == size:
            break
    valid = [r for r in entries if r["uid"] not in rejected]
    if not valid or (strict and rejected):
        raise ValueError(" | ".join(dict.fromkeys(rejected.values())))
    return _decode(session, rows, valid)


def refit_issues(active, items, votes, coverage):
    """Do not resolve a contested placement by hiding it or exchanging it for weaker evidence."""
    cells = {p["key"]: p["cells"] for p in coverage["components"]}
    for uid, prior in active.items():
        if uid not in items:
            continue
        current = votes[uid]
        if current["positive_pair"]:
            continue
        if prior.get("cited_depth_pair") and not prior.get("severe"):
            why = "lost independent surface support"
        elif not cells.get(uid + "/items/0") and not current["near_views"]:
            why = "no independent occupied cells or visible near surface"
        else:
            continue
        yield dict(
            check="refit",
            uid=uid,
            reason=why,
            previous_pair=prior.get("cited_depth_pair", []),
            action="Reconsider the prior real views and the occluder. A hidden relocation cannot close this check.",
        )


def _check_progress(previous, edit):
    """Re-citing a bad pose does not change contact, support or first-hit depth."""
    if edit["remove"] or edit["retired"] or not edit["upsert"]:
        return
    updated = set()
    for item in edit["upsert"]:
        uid = item["uid"]
        old = previous["items"].get(uid)
        if old is None or any(old.get(k) != item.get(k) for k in ("asset", "position", "turn", "size")):
            return
        if set(item["frames"]) != set(old["frames"]):
            updated.add(uid)
    for err in previous["hard"]:
        if isinstance(err, dict):
            if err.get("uid") in updated and "inspect_pair" in err and not err.get("no_pair_at_pose"):
                return
        elif isinstance(err, str) and err.partition(" ")[0] in updated and "opened" in err:
            return
    raise ValueError(
        "Unchanged placement and no relevant citation repair. Check the physical blocker. "
        "Give a corrected pose or leave the unresolved identity pending."
    )


def _handoff(session, uid, source, survivor, changed):
    """Test a claimed duplicate against the same sampled first hits, never overall coverage."""
    result = dict(survivor=survivor, supported=False)
    if not _supported(changed.get("rays", {}).get(survivor, {})):
        return result
    prior = next(
        (
            v["measure"]
            for v in reversed(session.saved)
            if v["items"].get(uid) == source["item"] and v["rays"].get(uid) == source["votes"]
        ),
        None,
    )
    current = changed["measure"]
    if prior is None or prior._index is not current._index:
        return result
    if prior._matched_rays is None or current._matched_rays is None:
        return result
    old, new = uid + "/items/0", survivor + "/items/0"
    if old not in prior._keys or new not in current._keys:
        return result
    was = prior._matched_rays == prior._keys.index(old)
    same = was & (current._matched_rays == current._keys.index(new))
    frames = np.unique(session.coverage.frames[same])
    pair = separated_pair(frames, session.scan.eyes, BASELINE)
    total, kept = int(was.sum()), int(same.sum())
    result.update(previous=total, retained=kept, pair=pair, supported=bool(pair and 2 * kept > total))
    return result


def apply_review(session, rows, edit, records, entry):
    previous = session.saved[-1]
    if held := sorted(k for k, vote in records.items() if vote["action"] == "hold"):
        entry["held_items"] = held
        records = {k: vote for k, vote in records.items() if k not in held}
        if not records:
            return
    _check_progress(previous, edit)
    # A confirmed retirement can be re-reviewed without a geometry change. An unconfirmed
    # one must go through edit() to record the reason and recompute the loss check.
    if (
        not edit["upsert"]
        and not edit["remove"]
        and all(
            session.retired[r["uid"]]["confirmed"] and session.retired[r["uid"]]["reason"] == r["reason"]
            for r in edit["retired"]
        )
    ):
        changed = previous
    else:
        refs = {k: rows[k]["votes"] for k, r in records.items() if r["action"] == "refit"}
        if refs and getattr(session, "identity_review", "off") == "repair":
            from .refit_guard import guarded_call

            result = guarded_call(session, edit, refs, entry)
        else:
            result = session.call("edit_items", edit, [], refits=refs)
        entry["version"] = result["version"]
        if result.get("support_review"):
            entry["support_review"] = result["support_review"]
        if result.get("face_refit"):
            entry["face_refit"] = result["face_refit"]
        changed = session.saved[-1]
    # A vote on a live item cannot certify the loss that this same vote just caused.
    checked = sorted(k for k in records if rows[k]["retired"] and k in previous["protected"])
    confirmed = []
    for uid in checked:
        decision = records[uid]
        action = decision["action"]
        if action == "duplicate":
            receipt = _handoff(session, uid, previous["protected"][uid], decision["survivor"], changed)
            entry.setdefault("handoff", {})[uid] = receipt
            if not receipt["supported"]:
                continue
        elif action == "refit":
            if uid not in changed["items"]:
                continue
        elif action != "misidentified" or decision.get("region_presence") != "absent":
            continue
        confirmed.append(uid)
    for uid in confirmed:
        changed["protected"].pop(uid, None)
    if held := sorted(set(checked) - set(confirmed)):
        entry["held_prior"] = held
    entry.update(
        verified_prior=confirmed, remaining=len(changed["hard"]), uncertain=sorted(changed["protected"])
    )


def _failure(entry):
    """Retain independently invalid votes when the rest of a batch also fails.

    The next request recomputes allowed cameras. Refer to that request's
    per-item pairs instead of copying expired image permissions.
    """
    error = entry["error"]
    if not entry.get("deferred"):
        return error
    return dict(
        error=error,
        deferred=entry["deferred"],
        not_applied=sorted(entry.get("decisions", {})),
        next="No edit applied. Repair the listed decisions. Use each target's current allowed and separated_examples. Check physical conflicts before repeating a pose.",
    )


def _same_failure(a, b):
    """A generic no-op from different subsets does not identify the same failure."""
    return (
        bool(a.get("error"))
        and a["base"] == b["base"]
        and a["error"] == b.get("error")
        and a.get("deferred", {}) == b.get("deferred", {})
        and set(a.get("targets", ())) == set(b.get("targets", ()))
        and set(a.get("frames", ())) == set(b.get("frames", ()))
        and not mount_review.changed_proposal(b)
    )


def review(session, complete, attempts, *, extra_pair=False):
    """Use fresh contexts. Never apply truncated responses or silently clear physical blockers."""
    log = []
    note = None
    for i in range(attempts):
        if not session.saved or not questions(session):
            break
        view = session.assess(session.shell, session.current)["view"]
        skipped = {}
        case = request(session, view, note, extra_pair=extra_pair, history=log, skipped=skipped)
        if skipped:
            dump(session.out / f"skipped_review_{i + 1}.json", skipped)
        if not case:
            break
        rows, frames, messages, spec = case
        entry = dict(attempt=i + 1, base=len(session.saved) - 1, targets=list(rows), frames=frames)
        if extra := {k: r["assembly_views"] for k, r in rows.items() if "assembly_views" in r}:
            entry["assembly_views"] = extra
        if skipped:
            entry["skipped"] = skipped
        if traces := {k: r["face_continuity"] for k, r in rows.items() if "face_continuity" in r}:
            entry["face_continuity"] = traces
        if trials := {k: r["wall_trial"] for k, r in rows.items() if "wall_trial" in r}:
            entry["wall_trials"] = trials
        if prior := {k: r["confirm_pair"] for k, r in rows.items() if "prior_trial" in r}:
            entry["prior_fit_pairs"] = prior
        if extra_pair:
            entry["review_budget"] = dict(
                regular=budget_for(session).photos,
                before=len(session.seen),
                after=len(session.seen.union(frames)),
                new=sorted(set(frames) - session.seen),
            )
        if options := joint_choices.attach(session, view, case):
            entry["joint_choices"] = options
            for row in rows.values():
                if "silhouette" in row:
                    entry["silhouette"] = row["silhouette"]
        entry["witnesses"] = {k: v["witness"] for k, v in rows.items() if "witness" in v}
        calls = complete(messages, spec)
        session.seen.update(frames)
        if not calls and getattr(calls, "receipt", {}).get("output_error") not in (
            None,
            "empty",
            "incomplete_batch",
        ):
            raise RuntimeError("Invalid local item response")
        try:
            rejected = entry["deferred"] = {}
            edit, records = decisions(
                session, rows, calls, spec[0]["function"]["parameters"], rejected=rejected
            )
            entry["decisions"] = records
            apply_review(session, rows, edit, records, entry)
            note = rejected or None
            if entry.get("held_prior"):
                note = dict(
                    deferred=rejected,
                    held=entry["held_prior"],
                    handoff=entry.get("handoff", {}),
                    next="Uncertain is pending. A duplicate needs a supported survivor explaining "
                    "the original first hits in multiple views. Check the old location and refit "
                    "the same item if visible. Do not repeat a deferral.",
                )
        except joint_choices.UnconfirmedSupport as exc:
            # The dedicated assembly ballot covers the entire panel. A valid
            # abstention leaves the geometry untouched and needs new evidence.
            entry["pending_support"] = exc.placement
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            entry["error"] = str(exc)[:450]
            note = _failure(entry)
        if proposed := {k: rows[k]["raised_fit"] for k in rejected if "raised_fit" in rows[k]}:
            entry["raised_fits"] = proposed
        if log:
            for uid in rejected:
                if uid in entry.get("wall_trials", {}) and uid in log[-1].get("raised_fits", {}):
                    entry.setdefault("raised_fits", {}).setdefault(uid, log[-1]["raised_fits"][uid])
        log.append(entry)
        dump(session.out / "local_review.json", log)
        if "pending_support" in entry or any(map(eligible, session.saved)):
            break
        if entry.get("held_items") and not rejected and set(entry["held_items"]) == set(rows):
            # The whole panel explicitly abstained. Repeating it cannot change this draft.
            break
        if entry.get("held_prior") and not entry["deferred"] and "version" not in entry:
            # A fully deferred, unchanged review cannot supply more evidence by repeating itself.
            if set(entry["held_prior"]) == set(rows):
                break
        if i and _same_failure(log[-2], entry):
            break
    return log
