"""Read-only explanations for an item's projected silhouette hidden by another solid.

An isolated render never counts as object support in the assembled scene. Depth
votes concern the positions of two surfaces, never the identities of the objects.
"""

from collections import defaultdict
from itertools import combinations

import numpy as np

from ..raster import render
from .hybrid_evidence import separated_pair
from .object_review import TOL, _interior

MAX_VIEWS = 6
MIN_GAP = 0.01
BASELINE = 0.20


def _frames(scan, seen, items, uid, xyz):
    """Start with the item's own views. Assembly peers can provide corroboration."""
    item = items[uid]
    cited = seen.intersection(item["frames"])
    pool = set(cited)
    if item.get("assembly"):
        for other in items.values():
            if item["assembly"] == other.get("assembly"):
                pool.update(seen.intersection(other["frames"]))
    lo, hi = xyz.min(axis=(0, 1)), xyz.max(axis=(0, 1))
    center = (lo + hi) / 2
    order = []
    for f in sorted(pool):
        eye = scan.eyes[f]
        if np.linalg.norm(eye - np.clip(eye, lo, hi)) > 4.0:
            continue
        order.append((f not in cited, np.linalg.norm(center - eye), f))
    return [i for _, _, i in sorted(order)[:MAX_VIEWS]]


def _static(scan, i):
    ref = scan.z[i]
    valid = scan.valid[i] & (ref >= 0.25) & (ref <= 4.0)
    if getattr(scan, "dynamic", None) is not None:
        valid &= ~scan.dynamic[i]
    return valid


def _depth(ref, valid, region, front, target, minimum):
    """Exclusive votes on static interiors. Both and missing are separate from neither."""
    valid = region & valid
    y, x = np.nonzero(valid)
    count = len(y)
    if count < max(minimum, 0.20 * int(region.sum())):
        return dict(relation="unknown", measured_pixels=count)
    z = np.stack((front[y, x], target[y, x], ref[y, x]), axis=1)
    a, b = (np.abs(z[:, :2] - z[:, 2:]) <= TOL).T
    votes = a.astype(int) + 2 * b
    sizes = np.bincount(votes, minlength=4)
    winner = int(sizes.argmax())
    relation = (
        ("neither", "occluder", "target", "both")[winner] if sizes[winner] >= 0.60 * count else "mixed"
    )
    # Give one *actual* ray, not the separate medians of three unrelated depths.
    candidates = np.flatnonzero(votes == winner) if relation != "mixed" else np.arange(count)
    median = np.median(z[candidates], axis=0)
    k = candidates[np.abs(z[candidates] - median).sum(1).argmin()]
    return dict(
        relation=relation,
        measured_pixels=count,
        uv=[int(x[k]), int(y[k])],
        z_m=z[k].astype(float).round(3).tolist(),
    )


def _overlaps(scan, i, slot, solo, front, owner, valid, visible):
    """Use the renderer's first opaque hit, not intersecting boxes or a wall's uncut outline."""
    hit = np.isfinite(solo)
    area = int(hit.sum())
    threshold = max(32, round(64 * scan.width * scan.height / (480 * 270)))
    if area < threshold:
        return
    # Normal foreground overlap in one camera does not erase directly visible evidence in another.
    shown = hit & (owner == slot) & valid
    if shown.sum() >= threshold:
        region = _interior(np.where(shown, slot, -1))
        count = int(region.sum())
        if count >= threshold and (abs(front[region] - scan.z[i][region]) <= TOL).sum() >= 0.60 * count:
            visible.append(i)
    hidden = hit & (owner >= 0) & (owner != slot) & (front + MIN_GAP < solo)
    if hidden.sum() < max(threshold, 0.25 * area):
        return
    interior = _interior(np.where(hidden, owner, -1))
    for idx, count in zip(*np.unique(owner[hidden], return_counts=True), strict=True):
        if count < max(threshold, 0.25 * area):
            continue
        mask = hidden & (owner == idx)
        y, x = np.nonzero(mask)
        region = interior & mask
        if region.sum() < 16:
            continue
        gap = np.median(solo[region] - front[region])
        yield (
            int(idx),
            dict(
                frame=i,
                box=[int(x.min()), int(y.min()), int(x.max()), int(y.max())],
                hidden_fraction=round(float(count / area), 3),
                gap_m=round(float(gap), 3),
                **_depth(scan.z[i], valid, region, front, solo, threshold // 2),
            ),
        )


def _representative(scan, groups, rows, cited):
    """Choose one primary blocker. Keep contradictory evidence from another cited direction."""
    ranked = []
    for slot, views in rows.items():
        for pair in [*combinations(views, 2), *((v,) for v in views)]:
            frames = [v["frame"] for v in pair]
            direct = sum(i in cited for i in frames)
            if not any(v["frame"] in cited and v["hidden_fraction"] >= 0.50 for v in pair):
                continue
            if (
                len(pair) == 2
                and np.linalg.norm(scan.eyes[frames[0], :2] - scan.eyes[frames[1], :2]) < BASELINE
            ):
                continue
            score = (
                direct,
                len(pair),
                sum(v["relation"] != "unknown" for v in pair),
                sum(v["hidden_fraction"] for v in pair),
                sum(v["measured_pixels"] for v in pair),
            )
            ranked.append((score, slot, pair))
    if not ranked:
        return None
    _, slot, pair = max(ranked, key=lambda v: v[0])
    votes = {v["relation"] for v in pair}
    relation = pair[0]["relation"] if len(votes) == 1 else "mixed"
    result = dict(
        occluder=groups[slot]["id"],
        role=groups[slot]["role"],
        frames=[v["frame"] for v in pair],
        paired=len(pair) == 2,
        relation=relation,
        views=list(pair),
    )
    opposite = {"occluder": "target", "target": "occluder"}.get(relation)
    contrary = [
        (idx, v)
        for idx, views in rows.items()
        for v in views
        if v["frame"] in cited and v["relation"] == opposite
    ]
    if contrary:
        idx, v = max(contrary, key=lambda p: p[1]["measured_pixels"])
        result["counter_view"] = dict(occluder=groups[idx]["id"], role=groups[idx]["role"], **v)
    return result


def explain(view, items, uids, seen):
    """Return UID -> compact depth evidence on previously opened frames only.

    box = inclusive XYXY bounds of the overlap. gap_m is median target minus
    occluder camera Z over its interior. z_m = [occluder, target, measured] at uv.
    The result never alters a scene, changes frame exposure or grants a citation.
    """
    if not seen or not uids:
        return {}
    scan = view.scan
    opened = {int(i) for i in seen if 0 <= i < scan.n}
    groups = view.scene["objects"]
    indices = {g["id"]: i for i, g in enumerate(groups)}
    queue = defaultdict(list)
    meshes = {}
    rows = defaultdict(lambda: defaultdict(list))
    visible = defaultdict(list)
    for uid in sorted(set(uids) & indices.keys() & items.keys()):
        if not opened.intersection(items[uid]["frames"]):
            continue
        mask = view.mesh[2] == indices[uid]
        if not mask.any():
            continue
        meshes[uid] = tuple(a[mask] for a in view.mesh)
        for i in _frames(scan, opened, items, uid, meshes[uid][0]):
            queue[i].append(uid)
    # One room pass per frame across all targets, in constant image memory.
    for i in sorted(queue):
        _, front, owner = view.render(i)
        valid = _static(scan, i)
        for uid in queue[i]:
            solo = render(*meshes[uid], scan.poses[i], scan.K[i], scan.width, scan.height)[1]
            for idx, entry in _overlaps(scan, i, indices[uid], solo, front, owner, valid, visible[uid]):
                rows[uid][idx].append(entry)
    out = {}
    for uid, data in rows.items():
        row = _representative(scan, groups, data, set(items[uid]["frames"]))
        if row:
            if visible[uid]:
                row["visible_matches"] = (
                    separated_pair(visible[uid], scan.eyes, BASELINE) or visible[uid][:1]
                )
            out[uid] = row
    return out


def registration_gaps(view, registry, votes, evidence, seen):
    """Separate absent projections from foreground occlusion in the original RGB.

    Only revisit a placed object supported elsewhere if every initial view is
    too small for an interior vote. Use the actual mesh and the original camera
    poses. A missing silhouette says nothing about the real object's existence.
    """
    if not registry:
        return {}
    scan = view.scan
    slots = {key: i for i, key in enumerate(evidence.keys)}
    groups = view.scene["objects"]
    indices = {g["id"]: i for i, g in enumerate(groups)}
    out = {}
    for uid, history in registry.items():
        col = slots.get(uid + "/items/0")
        if col is None or uid not in indices or not votes.get(uid, {}).get("positive_pair"):
            continue
        frames = history[0]["frames"]
        if not set(frames) <= seen or not separated_pair(frames, scan.eyes, BASELINE):
            continue
        if any(evidence.counts[i, col, 0] >= evidence.minimum for i in frames):
            continue
        slot = indices[uid]
        mask = view.mesh[2] == slot
        if not mask.any():
            continue
        mesh = tuple(a[mask] for a in view.mesh)
        rows = defaultdict(list)
        projected = []
        for i in frames:
            solo = render(*mesh, scan.poses[i], scan.K[i], scan.width, scan.height)[1]
            if not np.isfinite(solo).any():
                continue
            projected.append(i)
            _, front, owner = view.render(i)
            for idx, entry in _overlaps(scan, i, slot, solo, front, owner, _static(scan, i), []):
                if entry["hidden_fraction"] >= 0.5:
                    rows[idx].append(entry)
        if not projected:
            out[uid] = dict(reason="no_silhouette", frames=list(frames))
        elif (block := _representative(scan, groups, rows, set(frames))) and block["paired"]:
            out[uid] = dict(
                reason="occluded",
                frames=block["frames"],
                occluder=block["occluder"],
                depth_vote=block["relation"],
            )
    return out
