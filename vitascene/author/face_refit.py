"""Check one alternative interpretation of the horizontal pivot in a local refit.

The model determines identity and dimensions. A broad, paired measured face at the
submitted centre can instead be the near edge. Never fit a shape or swap a UID.
"""

from collections import defaultdict
from copy import deepcopy

import numpy as np

from . import chroma_witness, joint_geometry, pose_review
from .item_surfaces import bounds, measured_faces, observations
from .object_review import _interior, _masks, _valid
from .revision_guard import review_delta
from .surface_delta import compare_views


def translation(item, faces, eyes):
    """Require an unambiguous, well sampled vertical sheet inside this envelope."""
    lo, hi = bounds(item)
    span = hi - lo
    options = []
    for f in faces:
        if f["axis"] not in ("X", "Y") or f.get("coincident_wall") or f["shared_cells"] < 6:
            continue
        n = "XY".index(f["axis"])
        t = 1 - n
        center = item["position"][n]
        if abs(f["at"] - center) > min(0.08, 0.20 * span[n]):
            continue
        a, b = np.asarray(f["extent"])
        overlap = np.minimum(b, hi) - np.maximum(a, lo)
        if overlap[t] < 0.30 * span[t] or overlap[2] < 0.30 * span[2]:
            continue
        i, j = f["witness"]
        if not {i, j} <= set(item["frames"]) or np.linalg.norm(eyes[i, :2] - eyes[j, :2]) < 0.20:
            continue
        side = np.sign(eyes[i, n] - f["at"])
        if min(side * (eyes[k, n] - f["at"]) for k in (i, j)) <= 0:
            continue
        target = round(float(f["at"] - side * span[n] / 2), 4)
        if abs(target - center) > 0.32:
            continue
        position = list(item["position"])
        position[n] = target
        options.append(dict(face=f, submitted=list(item["position"]), position=position))
    return options[0] if len(options) == 1 else None


def proposals(session, before, refits):
    """Limit the probe to fresh, actually moved refits and their measured companions."""
    samples, groups = {}, defaultdict(dict)
    for uid in sorted(refits):
        item = before["items"].get(uid)
        if not item or item.get("position") == session.current.get(uid, {}).get("position"):
            continue
        kind = session.offers.get(item["asset"], {}).get("mounting")
        frames = sorted(set(item["frames"]))
        if (
            kind in ("wall", "ceiling", "counter-cutout")
            or len(frames) < 2
            or not set(frames) <= session.seen
        ):
            continue
        for i in frames:
            if i not in samples:
                samples[i] = observations(session.scan, i)
        faces = measured_faces(item, frames, samples, session.scan.eyes, session.doc["edges"])
        if fit := translation(item, faces, session.scan.eyes):
            groups[item.get("assembly") or uid][uid] = fit
    votes = before["rays"]
    options = []
    for group in groups.values():
        if all(votes[k]["cited_depth_pair"] and not votes[k]["severe"] for k in group):
            continue
        options.append(group)
    return sorted(options, key=lambda g: -sum(votes[k]["early_pixels"] for k in g))


def _nested(items, moving):
    # A hidden object may get false first-hit credit from the front of a hollow host.
    # Require semantic review when its centre lies inside another envelope.
    boxes = {k: bounds(v) for k, v in items.items()}
    for uid in moving:
        a, b = boxes[uid]
        for key, (p, q) in boxes.items():
            if key == uid:
                continue
            if (np.minimum(b, q) - np.maximum(a, p) > 0).all():
                for u, v, pt in ((a, b, (p + q) * 0.5), (p, q, (a + b) * 0.5)):
                    if (u < pt).all() and (pt < v).all():
                        return [uid, key]


def _colours(before, after, moving, seen):
    """Check newly gained support too. A stationary object can borrow its host's depth."""
    view = after["view"]
    scan = view.scan
    slots = {g["id"]: j for j, g in enumerate(view.scene["objects"])}
    results = {}
    for key, item in after["items"].items():
        pair = after["rays"][key]["cited_depth_pair"]
        hue = chroma_witness._hue(item["color"])
        if hue is None or not pair or not set(pair) <= seen:
            continue
        if key not in moving and before["rays"][key]["cited_depth_pair"]:
            continue
        samples = []
        for i in pair:
            agree = chroma_witness._photo(scan, i, hue)
            other = chroma_witness._photo(scan, i, hue, opposing=True)
            if agree is None or other is None:
                continue
            _, depth, owner = view.render(i)
            valid = _valid(scan, i) & np.isfinite(depth) & (depth > 0)
            inside = _interior(np.where(valid, owner, -1)) & (owner == slots[key])
            _, matched = _masks(scan.z[i], depth, inside)
            samples.append(
                dict(
                    frame=i,
                    total=int(matched.sum()),
                    agree=int((matched & agree).sum()),
                    opposing=int((matched & other).sum()),
                )
            )
        if samples:
            results[key] = samples
    return results


def _scan_delta(before, after, moving, refs, pending):
    d = compare_views(before, after, moving=moving, trace_neighbors=True, trace_reveals=pending)
    frames = d.pop("by_frame")
    outside = [r for r in frames if r["frame"] not in refs]
    return dict(
        reveals=d.get("reveals", {}),
        gained=d["gained"],
        lost=d["lost"],
        new_early=d["new_early"],
        net_matches=d["gained"] - d["lost"],
        net_early=d["after_early"] - d["before_early"],
        outside_matches=sum(r["gained"] - r["lost"] for r in outside),
        outside_early=sum(r["after_early"] - r["before_early"] for r in outside),
        matched_to_blank=d["matched_to_blank"],
        early_to_blank=d["early_to_blank"],
        affected_items=d["affected_items"],
        worst_neighbor_frame=max((r["lost_stationary_item"] for r in frames), default=0),
    )


def _contacts(view, moving):
    """Even a subthreshold new intersection needs review before automatic movement."""
    contacts = defaultdict(float)
    for issue in view.contacts["issues"]:
        pair = tuple(sorted((issue["a"], issue["b"])))
        if any(k.split("/")[0] in moving for k in pair):
            contacts[pair] += issue["volume_l"]
    return contacts


def _reasons(before, after, initial, revised, moving, report, review):
    reasons = review["reasons"].copy()
    for uid, row in report["impact"]["reveals"].items():
        if row["behind_mover"] and not row["unexplained"]:
            reasons.remove(review["exposure_checks"][uid])
    yield from reasons
    for uid, frames in report["colours"].items():
        if len(frames) == 2 and all(r["opposing"] * 2 > r["total"] and not r["agree"] for r in frames):
            yield f"{uid} depth pair shows a different colour"
    widths = dict(pose_review._access(revised["access"]))
    for key, width in pose_review._access(initial["access"]):
        if widths.get(key, -1) < width - 1e-6:
            yield "approach narrowed"
    if joint_geometry._relations(after) - joint_geometry._relations(before):
        yield "new physical relationship issue"
    if pair := _nested(after["items"], moving):
        yield f"verify overlapping volumes {pair}"
    prior = _contacts(before["view"], moving)
    for pair, volume in _contacts(after["view"], moving).items():
        if volume > prior[pair]:
            yield f"deeper contact {pair}"
    if not after["measure"].report["supported_items"]:
        yield "no measured item support"
    for uid in moving:
        a, b = before["rays"][uid], after["rays"][uid]
        if (
            not b["cited_depth_pair"]
            or b["matched_pixels"] <= a["matched_pixels"]
            or b["early_pixels"] > a["early_pixels"]
        ):
            yield f"{uid} lacks an individual cited gain"
    if any(r["key"].split("/")[0] not in moving for r in report["cell_losses"]):
        yield "neighbour lost measured support"
    impact = report["impact"]
    if impact["net_matches"] <= impact["new_early"] or impact["net_early"] > 0:
        yield "insufficient whole-room improvement"
    if impact["outside_matches"] <= 0 or impact["outside_early"] > 0:
        yield "no independent improvement outside citations"
    for uid in impact["affected_items"]:
        if after["rays"][uid]["matched_pixels"] < before["rays"][uid]["matched_pixels"]:
            yield f"{uid} lost first-hit support"
    # A single frame losing enough matched stationary pixels to support a near
    # observation is too large even if that neighbour benefits elsewhere.
    scan = before["view"].scan
    if impact["worst_neighbor_frame"] >= max(32, round(64 * scan.width * scan.height / (480 * 270))):
        yield "neighbour lost a visible patch"


def recover(session, before, refits, assess, retired):
    """At most one assembly, evaluated against the unmodified model proposal."""
    if not before.get("view") or not getattr(session, "scan", None):
        return before, None
    options = proposals(session, before, refits)
    if not options:
        return before, None
    moving = options[0]
    trial = deepcopy(before["items"])
    for uid, fit in moving.items():
        trial[uid]["position"] = fit["position"]
    report = dict(status="held", candidates=moving)
    try:
        after = assess(trial)
    except ValueError as exc:
        report["reasons"] = [str(exc)[:220]]
        return before, report
    refs = {i for uid in moving for i in trial[uid]["frames"]}
    context = (session.offers, getattr(session, "observed", {}), retired)
    initial = pose_review.measured(before, *context)
    revised = pose_review.measured(after, *context)
    review = review_delta(initial, revised)
    report.update(
        votes={k: dict(before=before["rays"][k], after=after["rays"][k]) for k in moving},
        impact=_scan_delta(before["view"], after["view"], list(moving), refs, review["exposure_checks"]),
        colours=_colours(before, after, moving, session.seen),
        cell_losses=after["measure"].lost_item_support(before["measure"]),
        hard=[len(before["hard"]), len(after["hard"])],
    )
    report["reasons"] = list(_reasons(before, after, initial, revised, moving, report, review))
    if report["reasons"]:
        return before, report
    report["status"] = "aligned"
    return after, report
