"""Fit measured asset envelopes, then compare discrete shapes at those locations."""

from copy import deepcopy
from itertools import product

import numpy as np

from ..facing import _DIRECTIONS, _separated
from ..floors import support_warnings
from ..geometry import build
from ..interiors import TEMPLATES
from ..raster import render
from .anchors import SurfaceIndex, check_observations
from .audit import Projection
from .object_review import TOL, _span, _valid
from .placement import _utility, _verify, _walls


def _kind(name):
    if name in TEMPLATES:
        return TEMPLATES[name].category
    for kind, stems in (
        ("tv", ("televisionModern", "televisionVintage")),
        ("console", ("cabinetTelevision",)),
        ("bed", ("bedDouble", "bedSingle", "bedBunk")),
        ("fridge", ("kitchenFridge", "refrigerator")),
        ("washer", ("washer", "washingMachine")),
        ("storage", ("bookcaseClosed", "wardrobe")),
        ("sofa", ("paramSofa", "loungeSofa", "loungeDesignSofa")),
        ("desk", ("desk", "paramTable", "table")),
        ("chair", ("chair", "paramChair", "loungeChair")),
    ):
        if name.startswith(stems):
            return kind
    return None


def _anchors(scene, observations):
    """Use authored identities, retaining TV/console and desktop equipment relationships."""
    items, consoles = {}, {}
    for group in scene["objects"]:
        if group["role"] not in ("furniture", "other"):
            continue
        for j, item in enumerate(group["items"]):
            items[f"{group['id']}/items/{j}"] = item
        label = (group["id"] + " " + group["label"]).lower()
        # A conflicting label on a sole plausible TV base must not silently
        # dissolve the pair and allow the screen to move on its own.
        tv_base = (
            bool(observations)
            and len(group["boxes"]) == 1
            and any(_kind(row[0]) == "tv" for row in group["items"])
        )
        for j, box in enumerate(group["boxes"]):
            key = f"{group['id']}/boxes/{j}"
            side = np.subtract(box[3:6], box[:3])
            if (
                (
                    "tv" in label
                    or "television" in label
                    or tv_base
                    or observations.get(key, {}).get("category") == "console"
                )
                and max(side[:2]) >= 0.8
                and 0.15 <= side[2] <= 0.8
            ):
                consoles[key] = box
            if "flight" in group or side[2] < 0.8 or min(side[:2]) < 0.18:
                continue
            if "wardrobe" in label or "closet" in label or "衣柜" in label:
                yield ("storage", [key], [box])
            elif "fridge" in label and len(group["boxes"]) == 1:
                yield ("fridge", [key], [box])

    def related(key, k):
        first, second = observations.get(key), observations.get(k)
        if first and second:
            return first["assembly"] == second["assembly"]
        return key.split("/")[0] == k.split("/")[0]

    claimed = set()
    for key, item in items.items():
        if _kind(item[0]) != "tv":
            continue
        choices = [
            (float(np.linalg.norm(np.subtract(item[1:3], other[1:3]))), k)
            for k, other in items.items()
            if _kind(other[0]) == "console"
            and k not in claimed
            and related(key, k)
            and item[3] >= other[3] + other[6] - 0.03
        ]
        keys = [key]
        if choices and min(choices)[0] <= 1.0:
            keys.append(min(choices)[1])
        elif not choices:
            boxes = [
                k
                for k, box in consoles.items()
                if k not in claimed
                and related(key, k)
                and box[5] <= item[3] + 0.03
                and np.linalg.norm(_bounds(box).mean(0)[:2] - item[1:3]) <= 0.8
            ]
            if len(boxes) == 1:
                keys.extend(boxes)
        claimed.update(keys)
        yield "tv", keys, [items[k] if k in items else consoles[k] for k in keys]

    for kind in (
        "fridge",
        "washer",
        "bed",
        "storage",
        "console",
        "sofa",
        "desk",
        "chair",
        "shelf",
        "appliance",
    ):
        for key, item in items.items():
            if key in claimed or _kind(item[0]) != kind:
                continue
            # A supported accessory must follow the top. Leave these assemblies for joint review.
            if kind == "desk":
                dims = item[4:6][::-1] if item[-1] % 2 else item[4:6]
                if any(
                    abs(other[3] - item[3] - item[6]) < 0.04
                    and np.all(abs(np.subtract(other[1:3], item[1:3])) < np.array(dims) / 2 + 0.05)
                    for other in items.values()
                ):
                    continue
            yield kind, [key], [item]


def _bounds(row):
    if len(row) == 7:
        return np.asarray(row[:6], float).reshape(2, 3)
    _, x, y, z, width, depth, height, turn = row
    if turn % 2:
        width, depth = depth, width
    half = np.array([width, depth, height]) / 2
    mid = np.array([x, y, z + height / 2])
    return np.array([mid - half, mid + half])


def _measured_layouts(view, rows, anchor):
    """Fit a visible plane from RGB evidence even when an older template was far away."""
    if not anchor or len(rows) != 1 or len(rows[0]) != 8:
        return
    row = rows[0]
    lo, hi = np.asarray(anchor["visible_bounds_m"]).reshape(2, 3)
    axis = int(np.argmin((hi - lo)[:2]))
    tangent = 1 - axis
    face = np.array(anchor["center_m"])
    # A broad flat patch estimates one face, not the object's hidden depth.
    if hi[axis] - lo[axis] > 0.24 or hi[tangent] - lo[tangent] < 0.18:
        return
    ids = [r[0] for r in anchor["rectangles"]]
    eye_side = np.sign(np.median(view.scan.eyes[ids, axis]) - face[axis])
    if not eye_side:
        return
    walls = _walls(view.scene)
    for turn in range(4):
        if anchor["category"] in ("fridge", "washer", "storage", "tv", "console", "shelf", "appliance"):
            if _DIRECTIONS[turn, axis] != eye_side:
                continue
        trial = row.copy()
        trial[-1] = turn
        width = 4 + (tangent + turn) % 2
        trial[width] = max(trial[width], round(float(hi[tangent] - lo[tangent]), 4))
        if trial[width] > 1.35 * row[width]:
            continue
        half = np.ptp(_bounds(trial), axis=0) / 2
        center = face[:2].copy()
        center[axis] -= eye_side * half[axis]
        center[tangent] = (lo[tangent] + hi[tangent]) / 2
        if _separated(row[1:3], center, walls, row[3] + row[6] / 2):
            continue
        trial[1:3] = center.round(5).tolist()
        yield [trial], anchor["cells"]


def _media_sites(view, index, rows):
    """A low built-in facing a sofa can host a screen and the cabinet front."""
    tv, cabinet = rows
    if tv[0] in TEMPLATES or cabinet[0] in TEMPLATES:
        return
    if len(cabinet) != 8 or tv[3] <= cabinet[3] + cabinet[6] + 0.15:
        return
    direction = _DIRECTIONS[tv[7]]
    n = int(np.argmax(abs(direction)))
    t = 1 - n
    sign = direction[n]
    walls = _walls(view.scene)
    sofas = [
        item
        for group in view.original["objects"]
        for item in group["items"]
        if _kind(item[0]) == "sofa" and (item[7] - tv[7]) % 4 == 2
    ]
    for group in view.original["objects"]:
        if group["role"] != "furniture":
            continue
        for box in group["boxes"]:
            lo, hi = _bounds(box)
            size = hi - lo
            if not (size[t] >= tv[4] and 0.18 <= size[n] <= 0.7 and 0.15 <= size[2] <= 0.65):
                continue
            center = (lo + hi) / 2
            back = center[n] - sign * size[n] / 2
            if abs(back - tv[1 + n]) > 0.45 or abs(center[t] - tv[t + 1]) > 3.0:
                continue
            if not any(
                abs(sofa[1 + t] - center[t]) <= size[t] / 2
                and 1.2 <= sign * (sofa[1 + n] - back) <= 5.5
                and not _separated(sofa[1:3], center[:2], walls, hi[2] + 0.2)
                for sofa in sofas
            ):
                continue
            front = back + sign * size[n]
            points, _ = index.near([lo, hi + [0, 0, tv[6]]], np.array([0.15, 0.15, 0.12]))
            display = (abs(points[:, n] - back) < 0.12) & (points[:, 2] > hi[2])
            base = (abs(points[:, n] - front) < 0.12) & (points[:, 2] <= hi[2])
            if display.sum() < 15 or base.sum() < 10:
                continue
            # Preserve the authored built-in and place the visible cabinet fascia in front.
            for side in (0, -0.09, 0.09):
                screen, face = tv.copy(), cabinet.copy()
                screen[1 + t] = face[1 + t] = round(float(center[t] + side), 5)
                screen[1 + n] = round(float(back + sign * tv[5] / 2), 5)
                screen[3] = round(float(hi[2] + 0.06), 5)
                face[5] = min(0.05, face[5])
                face[1 + n] = round(float(front + sign * face[5] / 2), 5)
                face[4] = min(float(size[t]), face[4])
                face[7] = tv[7]
                yield [screen, face], int(display.sum() + base.sum())


def _layouts(kind, rows, surfaces, walls, anchor):
    """Rank template-independent boxes on measured faces before fitting actual meshes."""
    first = rows[0]
    box = len(first) == 7
    lo, hi = _bounds(first)
    pivot = (lo[:2] + hi[:2]) / 2
    turn = 0 if box else first[-1]
    # Bounded search keeps an instance in the same local part of the room.
    radius = 0.72 if kind in ("chair", "sofa", "bed", "tv") else 0.36
    offsets = np.arange(-round(radius / 0.09), round(radius / 0.09) + 1) * 0.09
    delta = np.array(list(product(offsets, repeat=2)))
    delta = delta[np.linalg.norm(delta, axis=1) <= radius + 1e-6]
    sizes = [(1.0, 1.0), (0.9, 1.0), (1.0, 0.9), (1.1, 1.0), (1.0, 1.1)]
    if box or len(rows) > 1:
        sizes = sizes[:1]
    choices = []
    for rotate in [0] if box or len(rows) > 1 else [0, 1]:
        for sx, sy in sizes:
            scale = np.array([sx, sy])
            if turn % 2:
                scale = scale[::-1]
            half = (hi[:2] - lo[:2]) * scale / 2
            if rotate:
                half = half[::-1]
            centers = pivot + delta
            if len(walls):
                level = walls[(walls[:, 0, 2] < hi[2] - 0.01) & (walls[:, 1, 2] > lo[2] + 0.01)]
                overlaps = np.minimum(centers[:, None] + half, level[:, 1, :2]) - np.maximum(
                    centers[:, None] - half, level[:, 0, :2]
                )
                centers = centers[~(overlaps > 0.01).all(2).any(1)]
            if anchor:
                p = np.array(anchor["center_m"][:2])
                centers = centers[(abs(centers - p) <= half + 0.12).all(1)]
            if not len(centers):
                continue
            # Count surface voxels only once, even if the camera paused for many frames.
            side = abs(centers[:, None] - surfaces[:, :2]) - half
            edge = np.maximum(side[..., 0], side[..., 1])
            near_side = abs(edge) <= 0.09
            near_top = (edge <= 0.05) & (abs(surfaces[:, 2] - hi[2]) <= 0.10)
            votes = (near_side | near_top).sum(1)
            scores = votes / np.sqrt(np.prod(half)) - 0.3 * np.linalg.norm(centers - pivot, axis=1)
            picked = []
            for j in np.argsort(-scores, kind="stable"):
                if not votes[j]:
                    break
                center = centers[j]
                if any(np.linalg.norm(center - q) < 0.16 for q in picked):
                    continue
                picked.append(center)
                choices.append((scores[j], center, rotate, sx, sy, int(votes[j])))
                if len(picked) == 5:
                    break
    # Retain the authored pose for comparison, including its mirror alternative.
    yield rows, 0
    if kind == "sofa" and first[0].startswith(("paramSofaCorner", "paramSofaChaise")):
        # Test shorter returns without displacing the body across the aisle.
        for scale in (0.75, 0.85):
            trial = first.copy()
            trial[5] = max(1.05, round(first[5] * scale, 5))
            yield [trial], 0
    for _, center, rotate, sx, sy, count in sorted(choices, key=lambda x: -x[0]):
        if _separated(pivot, center, walls, (lo[2] + hi[2]) / 2):
            continue
        dx, dy = center - pivot
        if box:
            b = np.array(first[:6], float).reshape(2, 3)
            b[:, :2] += [dx, dy]
            yield [[*b.ravel().round(5).tolist(), first[-1]]], count
            continue
        for r in [0] if len(rows) > 1 else [rotate, rotate + 2]:
            moved = []
            for row in rows:
                if len(row) == 7:
                    b = _bounds(row)
                    b[:, :2] += [dx, dy]
                    moved.append([*b.ravel().round(5).tolist(), row[-1]])
                    continue
                name, x, y, z, w, d, h, previous = row
                moved.append(
                    [
                        name,
                        round(float(x + dx), 5),
                        round(float(y + dy), 5),
                        z,
                        round(w * sx, 5),
                        round(d * sy, 5),
                        h,
                        (previous + r) % 4,
                    ]
                )
            yield moved, count


def _templates(rows, assets):
    yield rows
    if len(rows[0]) == 7:
        return
    name = rows[0][0]
    if name.startswith(("paramSofaCorner", "paramSofaChaise")):
        other = name.replace("Left", "Right") if "Left" in name else name.replace("Right", "Left")
    elif name in ("kitchenFridge", "kitchenFridgeLarge"):
        other = "kitchenFridge" if name.endswith("Large") else "kitchenFridgeLarge"
        if not (assets / (other + ".glb")).is_file():
            return
    else:
        return
    yield [[other, *rows[0][1:]], *rows[1:]]


def _mesh(rows, assets):
    boxes = [r for r in rows if len(r) == 7]
    items = [r for r in rows if len(r) == 8]
    return build(dict(objects=[dict(id="proposal", role="furniture", boxes=boxes, items=items)]), assets)


def _cameras(scan, counts, maximum=12):
    scores = np.sqrt(counts.astype(float))
    chosen = []
    gap = np.ones(len(scores))
    while scores.any() and len(chosen) < maximum:
        i = int(np.argmax(scores * (0.25 + gap)))
        chosen.append(i)
        gap = np.minimum(gap, np.linalg.norm(scan.eyes - scan.eyes[i], axis=1))
        scores[gap < 0.12] = 0
    return chosen


def _sample(view, keys, frames):
    s, mesh = view.scan, view.full
    excluded = np.array([p["component"] in keys for p in mesh.parts])[mesh.ids]
    others = mesh.xyz[~excluded], mesh.rgba[~excluded], mesh.ids[~excluded]
    step = max(1, s.width // 96)
    for i in frames:
        ref = s.z[i, ::step, ::step]
        valid = _valid(s, i)[::step, ::step]
        camera = s.poses[i], np.diag([1 / step, 1 / step, 1]) @ s.K[i], ref.shape[1], ref.shape[0]
        depth = render(*others, *camera)[1]
        yield camera, valid, depth, ref, _utility(depth, np.where(valid, ref, 0))


def _score(mesh, cameras):
    score = 0.0
    supported = 0
    for camera, valid, bg, ref, utility in cameras:
        z = render(mesh.xyz, mesh.rgba, mesh.groups, *camera)[1]
        exposes = valid & (z < bg)
        error = z[exposes] - ref[exposes]
        matches = abs(error) <= TOL
        supported += int(matches.sum() >= 5)
        # Reward owning the observed first hit as well as improving the underlying scene.
        score += float((_utility(z[exposes], ref[exposes]) - utility[exposes]).sum())
        score += 0.20 * matches.sum() - 0.18 * (error < -0.25).sum()
    return score, supported


def _edit(scene, keys, rows):
    result = deepcopy(scene)
    groups = {g["id"]: g for g in result["objects"]}
    for key, row in zip(keys, rows, strict=True):
        group, field, i = key.split("/")
        groups[group][field][int(i)] = row
    return result


def _blocked(view, keys):
    if any(w["key"] in keys for w in support_warnings(view.scene)):
        return True
    if view.contacts["blockers"] or view.fronts["blockers"] or view.path["blockers"]:
        return True
    return any(c["key"] in keys for c in view.path["crossings"])


def _anchor_issues(scan, tasks, observations):
    """An uncertain member freezes the other fixed parts of its declared assembly."""
    issues = {}
    for kind, keys, _ in tasks:
        for i, key in enumerate(keys):
            receipt = observations.get(key)
            if receipt is None:
                if kind != "chair":
                    issues[key] = "missing_observation"
                continue
            if receipt.get("key") != key or receipt.get("category") != (kind if i == 0 else "console"):
                issues[key] = "identity_mismatch"
    for key, receipt in observations.items():
        if key in issues:
            continue
        if receipt.get("status") != "measured_surface":
            issues[key] = receipt.get("status", "unmeasured")
            continue
        frames = [r[0] for r in receipt["rectangles"]]
        if _span(scan.eyes[frames]) < 0.20:
            issues[key] = "insufficient_baseline"
    uncertain = {observations[k]["assembly"] for k in issues if k in observations}
    for key, receipt in observations.items():
        if receipt["assembly"] in uncertain:
            issues.setdefault(key, "unresolved_assembly")
    return issues


def _lost_anchors(before, after, moving):
    """Protect other instances even when a small object hardly affects the frame score."""
    lost = []
    for key, old in before.items():
        if key in moving or old["status"] != "supported":
            continue
        new = after[key]
        if new["status"] != "supported":
            lost.append(key)
            continue
        # Keep each original witness, even for an object seen in three or more views.
        for previous, current in zip(old["views"], new["views"], strict=True):
            required = max(6, previous["valid_pixels"] * 0.1)
            if current["aligned_pixels"] < required <= previous["aligned_pixels"]:
                lost.append(key)
                break
    return sorted(lost)


def _fit(view, index, keys, rows, kind, visibility, anchors, observations, prior):
    s = view.scan
    lo, hi = _bounds(rows[0])
    pad = np.array([0.78, 0.78, 0.10])
    cloud, counts = index.near([lo, hi], pad)
    cloud = cloud[cloud[:, 2] >= lo[2] + min(0.12, (hi[2] - lo[2]) / 3)]
    info = dict(keys=keys, kind=kind, before=rows, local_cells=len(cloud))
    if len(cloud) < 6:
        return view, dict(info, status="insufficient_surface")
    area = sum(visibility[k][0] for k in keys)
    fit = _cameras(s, np.where(index.fit, area + counts, 0), 8)
    check = _cameras(s, np.where(index.fit, 0, area), 10)
    info.update(fit_frames=fit, check_frames=check)
    if min(len(fit), len(check)) < 2 or min(_span(s.eyes[fit]), _span(s.eyes[check])) < 0.20:
        return view, dict(info, status="insufficient_views")
    cameras = list(_sample(view, keys, fit))
    initial = _score(_mesh(rows, view.assets), cameras)[0]
    options = []
    walls = _walls(view.scene)
    anchor = anchors.get(keys[0])
    layouts = list(_layouts(kind, rows, cloud, walls, anchor))
    layouts.extend(_measured_layouts(view, rows, anchor))
    if kind == "tv" and len(rows) == 2:
        layouts.extend(_media_sites(view, index, rows))
    for proposal, support in layouts:
        if any(
            np.any(
                abs(_bounds(row).mean(0) - anchors[k]["center_m"])
                > np.ptp(_bounds(row), axis=0) / 2 + 0.14
            )
            for k, row in zip(keys, proposal, strict=True)
            if k in anchors
        ):
            continue
        for trial in _templates(proposal, view.assets):
            if trial == rows:
                continue
            try:
                model = _mesh(trial, view.assets)
            except ValueError:
                continue
            score, witnesses = _score(model, cameras)
            if witnesses >= 2 and score > initial + 3:
                options.append((score, support, trial))
    # Rank on search views. Reject trajectory obstructions before the detailed check.
    info["candidates"] = len(options)
    rejected = []
    ranked = sorted(options, key=lambda rec: -rec[0])
    if kind == "sofa":
        # Include in-place alternatives even if distant poses dominate the shortlist.
        local = [r for r in ranked if r[2][0][1:3] == rows[0][1:3]]
        ranked = (
            ranked[:12]
            + [r for r in local if r not in ranked[:12]]
            + [r for r in ranked[12:32] if r not in local]
        )
    for _, support, trial in ranked[:40]:
        if len(rejected) >= 8:
            break
        scene = _edit(view.original, keys, trial)
        new = Projection(s, scene, view.assets, seen=view.seen)
        if _blocked(new, keys):
            continue
        if anchors and any(
            a["status"] != "supported" for a in check_observations(new, anchors).values()
        ):
            continue
        changed, new_scores = _visibility(new)
        regression = new_scores - view.fit_scores
        info["worst_change"] = dict(
            match_loss=round(float(max(0, -regression[:, 0].min())), 5),
            new_early=round(float(max(0, regression[:, 1].max())), 5),
        )
        if regression[:, 0].min() < -0.10 or regression[:, 1].max() > 0.10:
            rejected.append(dict(trial=trial, **info["worst_change"]))
            info["trajectory_rejections"] = rejected
            continue
        joint = area + sum(changed[k][0] for k in keys)
        check = _cameras(s, np.where(index.fit, 0, joint), 14)
        info["check_frames"] = check
        if _span(s.eyes[check]) < 0.20:
            continue
        metrics = _verify(view, keys, new.full, check)
        old, after = metrics["original"], metrics["trial"]
        info.update(proposed=trial, check=metrics, face_voxels=support)
        valid = (
            metrics["improved_views"] >= 2
            and after["aligned"] > old["aligned"] + 0.005
            and after["near"] <= old["near"] + 0.002
            and all(
                after["item_support"][key]["pixels"] >= 160
                and after["item_support"][key]["aligned"]
                >= max(0.16, old["item_support"][key]["aligned"])
                and metrics["supported_views"][key] >= 2
                for key in keys
            )
        )
        if valid and regression[:, 0].mean() >= 0:
            if observations:
                # Only finalists pay for full-resolution checks of unrelated assets.
                # The next trial must also protect anchors recovered by this move.
                checked = check_observations(new, observations)
                lost = _lost_anchors(prior, checked, keys)
                if lost:
                    return view, dict(info, status="anchor_occlusion_veto", occluded_anchors=lost)
                prior.update(checked)
            new.fit_scores = new_scores
            visibility.update(changed)
            return new, dict(info, status="accepted")
        return view, dict(info, status="validation_veto")
    return view, dict(info, status="occlusion_veto" if rejected else "no_feasible_gain")


def _visibility(view):
    s = view.scan
    mesh = view.full
    keys = list(dict.fromkeys(p["component"] for p in mesh.parts))
    ids = {k: i for i, k in enumerate(keys)}
    labels = np.array([ids[p["component"]] for p in mesh.parts], "i4")[mesh.ids]
    counts = np.zeros((s.n, len(keys)), int)
    early = np.zeros_like(counts)
    scores = np.zeros((s.n, 2))
    step = max(1, s.width // 96)
    for i in range(s.n):
        valid = _valid(s, i)[::step, ::step]
        camera = s.poses[i], np.diag([1 / step, 1 / step, 1]) @ s.K[i], valid.shape[1], valid.shape[0]
        _, z, owner = render(mesh.xyz, mesh.rgba, labels, *camera)
        visible = valid & (owner >= 0)
        blocked = visible & (z < s.z[i, ::step, ::step] - 0.25)
        match = visible & (abs(z - s.z[i, ::step, ::step]) <= TOL)
        scores[i] = np.array([match.sum(), blocked.sum()]) / max(1, valid.sum())
        counts[i] = np.bincount(owner[visible], minlength=len(keys))
        early[i] = np.bincount(owner[blocked], minlength=len(keys))
    return {key: (counts[:, j], early[:, j]) for j, key in enumerate(keys)}, scores


def refine_assets(view, observations=None):
    """A version-bound fit. Surface search and reprojection both use the *current* shell."""
    observations = observations or {}
    scan = view.scan
    if scan.n < 6:
        return view, []
    index = SurfaceIndex(scan)
    visibility, view.fit_scores = _visibility(view)
    entries = []
    tasks = list(_anchors(view.original, observations))
    issues = _anchor_issues(scan, tasks, observations) if observations else {}
    prior = check_observations(view, observations) if observations else {}
    # Reconsider only heavily occluding chairs, after their fixed neighbours.
    for kind, keys, rows in tasks:
        early = sum(visibility[k][1] for k in keys)
        if kind == "chair" and early.max() < 0.15 * 96 * 54:
            continue
        unresolved = {k: issues[k] for k in keys if k in issues}
        anchors = {k: observations[k] for k in keys if k in observations and k not in issues}
        if unresolved:
            result = dict(
                keys=keys, kind=kind, before=rows, status="anchor_unresolved", unresolved=unresolved
            )
        else:
            view, result = _fit(view, index, keys, rows, kind, visibility, anchors, observations, prior)
        result["measured_anchors"] = list(anchors)
        entries.append(result)
    return view, entries
