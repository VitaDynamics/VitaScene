"""Read-only furniture layout trials. Never move the author's selected geometry."""

from copy import deepcopy
from itertools import product

import numpy as np

from ..appearance import preview_colors
from ..facing import _separated, facing_items
from ..floors import support_warnings
from ..geometry import Mesh, build
from ..raster import render
from .contacts import audit_contacts
from .freespace import camera_path
from .object_review import TOL, _evidence, _span, _valid
from .relations import _match, _targets


def _walls(scene):
    return np.array(
        [
            b[:6]
            for g in scene["objects"]
            if g["role"] in ("glass", "wall", "door")
            for b in g.get("boxes", ())
        ],
        float,
    ).reshape(-1, 2, 3)


def _eligible(view):
    roles = _evidence(view).roles
    return {
        obj.key: obj
        for obj in facing_items(view.scene, view.assets)
        if roles.get(obj.key.split("/")[0]) in ("furniture", "other")
    }


def _partners(scene, items):
    walls = _walls(scene)
    targets = [t for t in _targets(scene, items) if t.kind in ("desk", "table")]
    for seat in items:
        if seat.kind != "chair":
            continue
        choices = []
        for t in targets:
            match = _match(seat, t, walls)
            if match:
                distance, front = match
                choices.append((distance, t.key, (front - seat.front) % 4))
        choices.sort()
        if choices and (len(choices) == 1 or choices[1][0] - choices[0][0] >= 0.18):
            _, key, turn = choices[0]
            yield key, seat.key, turn


def assemblies(view, rows):
    """Review a linked desk and seat even if the largest single conflict is a sofa."""
    conflicts = {r["key"]: r for r in rows if r["status"] == "conflict"}
    items = list(_eligible(view).values())
    groups = {}
    for table, chair, _ in _partners(view.scene, items):
        if table in conflicts or chair in conflicts:
            groups.setdefault(table, []).append(chair)

    def priority(key):
        return conflicts.get(key, {}).get("conflict_fraction", 0.0)

    results = [[t, *sorted(chairs, key=priority, reverse=True)[:5]] for t, chairs in groups.items()]
    return sorted(results, key=lambda keys: -sum(priority(k) for k in keys))


def _views(evidence, indices):
    area, early, _ = evidence.counts[:, indices].sum(1).T
    valid = area >= evidence.minimum
    chosen = []
    eyes = evidence.scan.eyes
    distance = np.ones(len(area))
    while valid.any() and len(chosen) < 12:
        score = (area + early) ** 0.5 * (0.15 + distance)
        i = int(np.argmax(np.where(valid, score, -1)))
        chosen.append(i)
        distance = np.minimum(distance, np.linalg.norm(eyes - eyes[i], axis=1))
        valid &= distance >= 0.12
    return chosen


def _rays(view, evidence, target, frames, step):
    s = view.scan
    bg = view.full.xyz[~target], view.full.rgba[~target], evidence.ids[~target]
    for i in frames:
        ref = s.z[i, ::step, ::step]
        valid = _valid(s, i)[::step, ::step]
        k = np.diag([1 / step, 1 / step, 1]) @ s.K[i]
        camera = s.poses[i], k, ref.shape[1], ref.shape[0]
        base = render(*bg, *camera)[1]
        yield camera, base, np.where(valid, ref, 0.0), valid


def _utility(z, ref):
    # Prefer a supported surface, penalize blocking observed free space more
    # than leaving a measured surface unexplained. No reward for hiding an item.
    d = z - ref
    return np.clip(1 - abs(d) / 0.32, 0, 1) - 0.60 * np.clip((-d - TOL) / 0.30, 0, 1)


def _anchors(view, keys, anchors, seen):
    points = []
    for a in anchors:
        if a["key"] not in keys or a["frame"] not in seen:
            raise ValueError("Anchor each trial item on an observed RGB frame")
        (point,) = view.scan.measure(a["frame"], [a["uv"]])
        if point is None:
            raise ValueError("Depth invalid at this anchor. Choose an interior pixel.")
        points.append(dict(**a, xyz_m=point))
    return points


def _search(rays, xyz, colors, ids, start, keys, turns, walls, anchors, centered):
    """Quarter turns about the anchor and rigid XY translations in metres."""
    origin = xyz.copy()
    for j in range(len(keys)):
        mask = ids == j
        offset = [*start[j, :2], 0.0]
        for _ in range(int(turns[j] - start[j, 2]) % 4):
            origin[mask] = (origin[mask] - offset)[..., [1, 0, 2]] * [-1, 1, 1] + offset
    pivot = [*start[0, :2], 0.0]
    centers = start[:, :2].copy()
    if centered:
        # Test a centred single seat as well as the authored offset. Never
        # collapse multiple seats into the centre of a table.
        axis = int(np.argmin(abs(centers[1] - centers[0])))
        origin[ids == 1, :, axis] += centers[0, axis] - centers[1, axis]
        centers[1, axis] = centers[0, axis]
    fixed = [(c, b, r, v, _utility(b, r)) for c, b, r, v in rays]
    samples = [(keys.index(p["key"]), np.asarray(p["xyz_m"])) for p in anchors]

    def trial(dx, dy, rotation):
        delta = np.array([dx, dy, 0])
        for j, point in samples:
            lo, hi = bounds[j] + delta
            if np.linalg.norm(np.clip(point, lo, hi) - point) > 0.12:
                return
        if len(walls):
            overlap = np.minimum(walls[:, 1], bounds[:, None, 1] + delta) - np.maximum(
                walls[:, 0], bounds[:, None, 0] + delta
            )
            if (overlap > 0.01).all(2).any():
                return
        candidate = origin + delta
        gain = 0.0
        witnesses = np.zeros(len(keys), int)
        for camera, base, ref, valid, utility in fixed:
            _, depth, owner = render(candidate, colors, ids, *camera)
            visible = (depth < base) & valid
            hits = visible & (abs(depth - ref) <= TOL)
            witnesses += np.bincount(owner[hits], minlength=len(keys)) >= max(3, ref.size // 1000)
            gain += float((_utility(depth, ref) - utility)[visible].sum())
        if (witnesses < 2).any():
            return
        # A small prior breaks near ties in favour of the original position.
        layout = np.column_stack([centers + delta[:2], (turns + rotation) % 4])
        return gain - np.linalg.norm(layout[:, :2] - start[:, :2]) * 0.5, layout

    for rotation in range(4):
        bounds = np.array(
            [[p.min((0, 1)), p.max((0, 1))] for p in (origin[ids == j] for j in range(len(keys)))]
        )
        coarse = [
            t
            for x, y in product(range(-8, 9), repeat=2)
            if x * x + y * y <= 64
            if (t := trial(x / 5, y / 5, rotation)) is not None
        ]
        yield from coarse
        for _, best in sorted(coarse, key=lambda a: -a[0])[:2]:
            dx, dy = best[0, :2] - centers[0]
            for x, y in product(range(-2, 3), repeat=2):
                if (x or y) and (t := trial(dx + x * 0.05, dy + y * 0.05, rotation)) is not None:
                    yield t
        origin = (origin - pivot)[..., [1, 0, 2]] * [-1, 1, 1] + pivot
        centers = (centers - start[0, :2])[:, ::-1] * [-1, 1] + start[0, :2]


def _candidate(view, keys, start, layout, walls):
    scene = deepcopy(view.scene)
    groups = {g["id"]: g for g in scene["objects"]}
    for key, (x, y, r), old in zip(keys, layout, start, strict=True):
        group, _, idx = key.split("/")
        item = groups[group]["items"][int(idx)]
        if _separated(old[:2], np.array([x, y]), walls, item[3] + min(0.5, item[6] * 0.5)):
            return
        item[1], item[2], item[7] = round(float(x), 5), round(float(y), 5), int(r)
    if any(w["key"] in keys for w in support_warnings(scene)):
        return
    mesh = build(scene, view.assets)
    contacts = audit_contacts(mesh, scene["openings"])
    if any(row["blocking"] and (row["a"] in keys or row["b"] in keys) for row in contacts["issues"]):
        return
    parts = [p for p in mesh.parts if p["component"] in keys]
    idx = {p["key"]: i for i, p in enumerate(parts)}
    ids = np.array([idx.get(p["key"], -1) for p in mesh.parts])[mesh.ids]
    keep = ids >= 0
    moved = Mesh(mesh.xyz[keep], mesh.rgba[keep], ids[keep], mesh.groups[keep], parts)
    path = camera_path(moved, view.scan.eyes)
    if path["blockers"] or path["short_crossings"]:
        return
    return mesh


def _verify(view, keys, trial, frames):
    s = view.scan
    totals = np.zeros((2, 3), int)
    per_item = np.zeros((2, len(keys), 2), int)
    meshes = (view.full, trial)
    owners = []
    for mesh in meshes:
        lookup = {key: i for i, key in enumerate(keys)}
        owners.append(np.array([lookup.get(p["component"], -1) for p in mesh.parts])[mesh.ids])
    gains = []
    witnesses = np.zeros((len(frames), len(keys)), bool)
    for i in frames:
        camera = s.poses[i], s.K[i], s.width, s.height
        hits = [render(m.xyz, m.rgba, ids, *camera)[1:] for m, ids in zip(meshes, owners, strict=True)]
        valid = _valid(s, i)
        affected = ((hits[0][1] >= 0) | (hits[1][1] >= 0)) & valid
        change = []
        for j, (z, owner) in enumerate(hits):
            d = z - np.where(valid, s.z[i], 0.0)
            match = abs(d) <= TOL
            totals[j] += [affected.sum(), (affected & match).sum(), (affected & (d < -TOL)).sum()]
            for k in range(len(keys)):
                sample = valid & (owner == k)
                per_item[j, k] += [sample.sum(), (sample & match).sum()]
                if j and sample.sum() >= 32 and (sample & match).sum() >= 0.5 * sample.sum():
                    witnesses[len(gains), k] = True
            change.append(float(_utility(z[affected], s.z[i][affected]).sum()))
        gains.append(change[1] - change[0])

    def stats(j):
        count, aligned, near = totals[j]
        return dict(
            aligned=round(float(aligned / max(1, count)), 4),
            near=round(float(near / max(1, count)), 4),
            item_support={
                k: dict(pixels=int(n), aligned=round(float(m / max(1, n)), 4))
                for k, (n, m) in zip(keys, per_item[j], strict=True)
            },
        )

    return dict(
        pixels=int(totals[0, 0]),
        original=stats(0),
        trial=stats(1),
        supported_views=dict(zip(keys, witnesses.sum(0).tolist(), strict=True)),
        improved_views=sum(g > 0 for g in gains),
    )


def _anchor_hits(view, mesh, anchors):
    """Bounds are only a broad phase. Check actual first-hit ownership and depth."""
    s = view.scan
    hits = []
    for i in sorted({a["frame"] for a in anchors}):
        _, z, owner = render(mesh.xyz, mesh.rgba, mesh.ids, s.poses[i], s.K[i], s.width, s.height)
        for a in anchors:
            if a["frame"] != i:
                continue
            u, v = a["uv"]
            j = owner[v, u]
            if j >= 0 and mesh.parts[j]["component"] == a["key"] and abs(z[v, u] - s.z[i, v, u]) <= TOL:
                hits.append(a)
    return hits


def fit_placement(view, keys, *, anchors=(), seen=(), pictures=None):
    """Fit on a spread of rays and check the chosen trial on unused cameras."""
    evidence = _evidence(view)
    by_key = _eligible(view)
    if not 1 <= len(keys) <= 6 or len(set(keys)) != len(keys) or any(k not in by_key for k in keys):
        raise ValueError("Use distinct existing furniture item keys. Put the anchor first.")
    indices = [evidence.keys.index(k) for k in keys]
    anchors = _anchors(view, keys, anchors, seen)
    frames = _views(evidence, indices)
    result = dict(keys=keys, status="insufficient_views", frames=frames, anchors=anchors)
    if len(frames) < 5 or _span(view.scan.eyes[frames]) < 0.50:
        return result
    anchor_frames = {p["frame"] for p in anchors}
    available = [i for i in frames if i not in anchor_frames]
    check = available[1::3]
    if len(available) >= 2 and _span(view.scan.eyes[check]) < 0.20:
        eyes = view.scan.eyes[available]
        distances = np.linalg.norm(eyes[:, None] - eyes, axis=-1)
        check = [available[j] for j in np.unravel_index(distances.argmax(), distances.shape)]
    fit = [i for i in frames if i not in check]
    fit += sorted(anchor_frames - set(fit))
    if _span(view.scan.eyes[check]) < 0.20:
        return result
    result.update(status="no_clear_candidate", fit_frames=fit, check_frames=check)
    start = np.array([[*by_key[k].data[1:3], by_key[k].data[7]] for k in keys], float)
    turns = start[:, 2].copy()
    for _, seat, turn in _partners(view.scene, [by_key[k] for k in keys]):
        turns[keys.index(seat)] = turn
    target = np.isin(evidence.ids, indices)
    ids = np.zeros(len(evidence.keys), np.int32)
    ids[indices] = np.arange(len(keys))
    rays = list(_rays(view, evidence, target, fit, max(1, view.scan.width // 80)))
    # Never propose shifting a group through a doorway to hide it in another room.
    walls = _walls(view.original)
    can_center = (
        len(keys) == 2 and by_key[keys[0]].kind in ("desk", "table") and by_key[keys[1]].kind == "chair"
    )
    trials = (
        trial
        for center in ([False, True] if can_center else [False])
        for trial in _search(
            rays,
            view.full.xyz[target],
            view.full.rgba[target],
            ids[evidence.ids[target]],
            start,
            keys,
            turns,
            walls,
            anchors,
            center,
        )
    )
    best = None
    # Keep separate shortlists per turn so one infeasible orientation cannot
    # exhaust all trials. Rank only on search views, never on check cameras.
    counts = [0] * 4
    for _, layout in sorted(trials, key=lambda a: -a[0]):
        turn = int(layout[0, 2])
        if counts[turn] >= 24:
            continue
        counts[turn] += 1
        if np.allclose(layout, start):
            continue
        candidate = _candidate(view, keys, start, layout, walls)
        if candidate is None:
            continue
        hits = _anchor_hits(view, candidate, anchors)
        if best is None or len(hits) > len(best[0]):
            best = hits, candidate, layout
        if len(hits) == len(anchors):
            break
    if best is None:
        return result
    hits, candidate, layout = best
    metrics = _verify(view, keys, candidate, check)
    old, new = metrics["original"], metrics["trial"]
    positive = (
        metrics["improved_views"] >= 2 and new["aligned"] > old["aligned"] and new["near"] <= old["near"]
    )
    supported = all(
        v["pixels"] >= evidence.minimum and v["aligned"] >= 0.5 and metrics["supported_views"][k] >= 2
        for k, v in new["item_support"].items()
    )
    confirmed = all(
        _span(view.scan.eyes[[a["frame"] for a in hits if a["key"] == k]]) >= 0.20 for k in keys
    )
    status = "supported_trial" if positive and supported and confirmed else "needs_rgb_review"
    result.update(
        status=status,
        held_out=metrics,
        anchor_hits=len(hits),
        trial=[
            dict(key=k, xy_m=[round(float(x), 4), round(float(y), 4)], turn=int(t))
            for k, (x, y, t) in zip(keys, layout, strict=True)
        ],
    )
    if pictures is not None:
        from PIL import Image

        from .scan import jpeg

        # Reuse only photos already requested. The model can inspect a held-out
        # view and a known anchor without consuming a new RGB slot.
        s = view.scan
        choices = list(dict.fromkeys([*sorted(anchor_frames), *check, *fit]))
        paired = []
        preview = preview_colors(candidate)
        for i in choices:
            if i not in seen or any(np.linalg.norm(s.eyes[i] - s.eyes[j]) < 0.20 for j in paired):
                continue
            rgb, _, _ = render(
                candidate.xyz, preview, candidate.ids, s.poses[i], s.K[i], s.width, s.height
            )
            pictures.extend((s.photo(i)[1], view.preview(i), jpeg(Image.fromarray(rgb))))
            paired.append(i)
            if len(paired) == 2:
                break
        result["paired_frames"] = paired
    return result
