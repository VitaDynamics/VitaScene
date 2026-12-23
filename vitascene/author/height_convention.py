"""Propose a single draft-wide centre-to-base conversion for the full scene audit."""

import json
from collections import defaultdict
from copy import deepcopy
from math import isclose

import numpy as np

from ..raster import render
from .joint_geometry import _failures, _relations
from .object_review import _valid
from .structure_compile import _flight, _floors


def _footprint(item):
    x, y, _ = item["position"]
    w, d, _ = item["size"]
    if item["turn"] % 2:
        w, d = d, w
    return x - w / 2, y - d / 2, x + w / 2, y + d / 2


def _area(rect, box):
    x, y, r, t = rect
    return max(0, min(r, box[3]) - max(x, box[0])) * max(0, min(t, box[4]) - max(y, box[1]))


def _on_slab(rect, floors, stairs):
    # The compiler's disjoint union preserves interior holes and shared seams.
    # Allow a centimetre of rounding on the perimeter only.
    x, y, r, t = rect
    inner = x + 0.01, y + 0.01, r - 0.01, t - 0.01
    w, d = inner[2] - inner[0], inner[3] - inner[1]
    if w <= 0 or d <= 0 or any(_area(rect, b) > 0 for b in stairs):
        return False
    return isclose(sum(_area(inner, b) for b in floors), w * d, abs_tol=1e-9)


def _stacked(items, rects):
    """Protect both endpoints of an existing supported placement."""
    protected = set()
    for uid, upper in items.items():
        x, y, bottom = upper["position"]
        for other, base in items.items():
            if other == uid:
                continue
            a, b, r, t = rects[other]
            top = base["position"][2] + base["size"][2]
            if a <= x <= r and b <= y <= t and abs(bottom - top) <= 0.04:
                protected.update((uid, other))
    return protected


def propose(items, offers, doc):
    """Return an uncommitted copy and positional diff. The caller must remeasure it."""
    # Only the single-storey draft schema defines an unambiguous z=0 base.
    slabs = doc.get("floors")
    if not slabs or doc.get("levels") or any(len(r) != 4 for r in slabs):
        return items, []
    # Ignore thin floor details, whose half-height is close to placement noise.
    floor = [
        uid
        for uid, item in items.items()
        if offers.get(item["asset"], {}).get("mounting") == "floor" and item["size"][2] >= 0.20
    ]
    centered = [
        uid for uid in floor if abs(items[uid]["position"][2] - items[uid]["size"][2] / 2) <= 0.010001
    ]
    # A few isolated floats in an otherwise bottom-aligned draft are unrelated.
    if len(centered) < 3 or len(centered) * 4 < len(floor) * 3:
        return items, []
    floors = _floors(slabs)
    stairs = [box for s in doc.get("stairs", []) for box in _flight(s["id"], s)["boxes"]]
    rects = {uid: _footprint(item) for uid, item in items.items()}
    protected = _stacked(items, rects)
    eligible = [uid for uid in centered if uid not in protected and _on_slab(rects[uid], floors, stairs)]
    # Repeated instances of a single template or a common offset at one height
    # cannot establish that z tracks half the height across the draft.
    if len({tuple(items[k]["position"][:2]) for k in eligible}) < 3:
        return items, []
    heights = [items[k]["size"][2] for k in eligible]
    if len({items[k]["asset"] for k in eligible}) < 2 or max(heights) - min(heights) < 0.10:
        return items, []
    trial = deepcopy(items)
    changes = []
    for uid in sorted(eligible):
        before = list(items[uid]["position"])
        after = [*before[:2], 0.0]
        trial[uid]["position"] = after
        changes.append(dict(uid=uid, before=before, after=after.copy()))
    return trial, changes


def _summary(state):
    cov = state["measure"].report
    rays = state["rays"].values()
    return dict(
        hard=len(state["hard"]),
        failures=sum(_failures(state).values()),
        template=cov["template"],
        near=cov["near"]["template"],
        supported=cov["supported_items"],
        pairs=sum(bool(x["positive_pair"]) for x in rays),
        cited=sum(bool(x["cited_depth_pair"]) for x in rays),
        matched_pixels=sum(x["matched_pixels"] for x in rays),
        early_pixels=sum(x["early_pixels"] for x in rays),
    )


def _participants(failure):
    """Read the UID or component keys from the existing full-audit signatures."""
    kind, *keys = failure
    if kind in ("full_walk", "low_walk"):
        keys = [r["key"] for r in json.loads(keys[0])["hits"]]
    elif kind == "check":
        row = json.loads(keys[0])
        keys = [row.get("uid") or row.get("key")]
    elif kind == "evidence":
        keys = [keys[0].split(" ", 1)[0]]
    return {k.split("/")[0] for k in keys if k}


def _occluders(parent, trial, uid, moved):
    """Find changed first hits hiding a stationary item or exposing conflicting surfaces."""
    views = [s["view"] for s in (parent, trial)]
    scan = views[0].scan
    evidence = [view.object_evidence for view in views]
    slots = [ev.keys.index(uid + "/items/0") for ev in evidence]
    old, new = [ev.counts[:, j] for ev, j in zip(evidence, slots, strict=True)]
    frames = set()
    for delta in (old[:, 2] - new[:, 2], new[:, 1] - old[:, 1]):
        frames.update(i for i in np.argsort(-delta)[:3] if delta[i] > 0)
    result = set()
    for i in sorted(frames):
        k0, k1 = [
            render(v.full.xyz, v.full.rgba, ev.ids, scan.poses[i], scan.K[i], scan.width, scan.height)[2]
            for v, ev in zip(views, evidence, strict=True)
        ]
        # Include silhouette pixels. Losing a border also invalidates the
        # neighbouring 5x5 evidence even when the centre remains visible.
        changed = _valid(scan, i) & ((k0 == slots[0]) != (k1 == slots[1]))
        for ev, owner in zip(evidence, (k0, k1), strict=True):
            result.update(ev.keys[j].split("/")[0] for j in np.unique(owner[changed]) if j >= 0)
    return result & moved


def _review(parent, trial, moved, before):
    """Never trade a lost observation or a new blocker for a better room total."""
    errors = defaultdict(set)
    reasons = []
    after = _summary(trial)
    for failure in _failures(trial) - _failures(parent):
        reasons.append("new_" + failure[0])
        for uid in _participants(failure) & moved:
            errors[uid].add("new_" + failure[0])
    for kind, key, partner in _relations(trial) - _relations(parent):
        reasons.append("new_relation")
        for component in (key, partner):
            if component and (uid := component.split("/")[0]) in moved:
                errors[uid].add(kind)
    # Feedback only contains a short preview of path violations. Use the actual
    # path audit as well, since furniture geometry is identical at both wall cuts.
    path = trial["view"].path
    for hit in path["inside"] + path["crossings"]:
        uid = hit["key"].split("/")[0]
        if uid in moved:
            errors[uid].add("trajectory")
    if path["short_crossings"] > len(path["crossings"]):
        reasons.append("incomplete_path_audit")

    def cells(state):
        return {r["key"]: r["cells"] for r in state["measure"].report["components"]}

    prior, now = cells(parent), cells(trial)
    for uid, old in parent["rays"].items():
        new = trial["rays"][uid]
        key = uid + "/items/0"
        drops = set()
        if new["severe"] and not old["severe"]:
            drops.add("severe_projection")
        for field in ("positive_pair", "cited_depth_pair"):
            if old[field] and not new[field]:
                drops.add(field)
        gain = new["matched_pixels"] - old["matched_pixels"]
        if gain < 0:
            drops.add("matched_pixels")
        if now[key] < 0.85 * prior[key]:
            drops.add("local_surface")
        if uid in moved:
            if not new["matched_pixels"]:
                drops.add("unverified")
            if new["early_pixels"] - old["early_pixels"] > max(0, gain):
                drops.add("early_depth")
        if drops:
            errors[uid].update(drops)
            if uid not in moved:
                for other in _occluders(parent, trial, uid, moved):
                    errors[other].add("view_change_" + uid)
    for key in ("template", "near", "supported", "pairs", "cited", "matched_pixels"):
        if after[key] < before[key]:
            reasons.append("lost_" + key)
    if after["early_pixels"] > before["early_pixels"]:
        reasons.append("more_early_pixels")
    if after["hard"] >= before["hard"] or after["failures"] >= before["failures"]:
        reasons.append("no_resolved_conflict")
    return dict(
        after=after,
        reasons=sorted(set(reasons)),
        conflicts={k: sorted(v) for k, v in sorted(errors.items())},
        reverted=sorted(errors.keys() & moved),
    )


def guarded(parent, offers, doc, assess):
    """Measure at most three nested subsets, always relative to the original first draft."""
    items, changes = propose(parent["items"], offers, doc)
    audit = dict(status="no_proposal", proposed=changes, changes=[], attempts=[])
    if not changes:
        return parent, audit
    audit.update(status="rejected", before=_summary(parent))
    moved = {row["uid"] for row in changes}
    for _ in range(3):
        trial = assess(items)
        step = _review(parent, trial, moved, audit["before"])
        audit["attempts"].append(step)
        if not step["reasons"] and not step["conflicts"]:
            audit.update(
                status="applied_for_review",
                changes=[row for row in changes if row["uid"] in moved],
            )
            return trial, audit
        if not step["reverted"]:
            break
        moved.difference_update(step["reverted"])
        if len(moved) < 3:
            break
        items = deepcopy(parent["items"])
        for row in changes:
            if row["uid"] in moved:
                items[row["uid"]]["position"] = row["after"].copy()
    return parent, audit
