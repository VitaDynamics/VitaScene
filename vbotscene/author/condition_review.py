"""Advisory recheck of a structural draft against independently observed object faces.

Do not fit a cuboid to the inventory envelope. A pixel in a selected object box
may still belong to the background. Only shared, depth-checked surface samples
participate. The reviewed wall must actually cover the rays after opening cuts.
"""

import numpy as np

from ..section import prepare
from .object_witness import _samples, _visible_in
from .observation_coverage import BASELINE, PITCH, TOL
from .photo_inventory import _inside
from .wall_profile import sample


def _common(scan, item):
    patch = item.get("patch")
    if not patch or patch.get("separate_views") or patch.get("cells", 0) < 6:
        return
    pair = patch.get("frames", [])
    if len(pair) != 2 or any(type(f) is not int or f < 0 or f >= scan.n for f in pair):
        return
    i, j = pair
    if np.linalg.norm(scan.eyes[i, :2] - scan.eyes[j, :2]) < BASELINE:
        return
    bounds = np.asarray(patch.get("surface"), float)
    if bounds.shape != (6,) or not np.isfinite(bounds).all() or np.any(bounds[:3] > bounds[3:]):
        return
    if max(bounds[3:5] - bounds[:2]) < 0.20:
        return
    boxes = item.get("boxes", {})
    a, b = (boxes.get(f, boxes.get(str(f))) for f in pair)
    if not a or not b:
        return
    xyz, uv = _samples(scan, i, bounds[:3], bounds[3:])
    idx, other = _visible_in(scan, j, xyz)
    keep = _inside(scan, uv[idx], a) & _inside(scan, other, b)
    for frame, pixels in ((i, uv[idx]), (j, other)):
        keep &= np.linalg.norm(xyz[idx] - scan.eyes[frame], axis=1) <= 4.0
        if getattr(scan, "dynamic", None) is not None:
            keep &= ~scan.dynamic[frame, pixels[:, 1], pixels[:, 0]].astype(bool)
    ids = idx[keep & (xyz[idx, 2] > 0.12)]
    # Keep computation bounded and give a large near-view pixel patch one vote per cell.
    _, unique = np.unique(np.floor(xyz[ids] / PITCH), axis=0, return_index=True)
    if len(unique) >= 6:
        chosen = unique[:: max(1, (len(unique) + 127) // 128)]
        return pair, xyz[ids[chosen]]


def _first_wall(eye, xyz, solids):
    """Return the closest authored wall box and its lead over each observed hit, in metres."""
    delta = xyz - eye
    inv = 1.0 / np.where(np.abs(delta) < 1e-10, 1e-10, delta)
    near = (solids[None, :, :3] - eye) * inv[:, None, :]
    far = (solids[None, :, 3:] - eye) * inv[:, None, :]
    start = np.minimum(near, far).max(axis=2)
    stop = np.maximum(near, far).min(axis=2)
    start[(start <= 0) | (start > stop)] = np.inf
    first = np.argmin(start, axis=1)
    distance = (1 - start[np.arange(len(first)), first]) * np.linalg.norm(delta, axis=1)
    return first, distance


def _above(scan, box, xyz, along):
    # Test only the portion of this opaque fragment above the measured patch.
    # Lack of a return is unknown. A depth-supported through ray is different.
    z = xyz[:, 2].max() + 0.18
    lo = max(box[along] + 0.005, xyz[:, along].min())
    hi = min(box[along + 3] - 0.005, xyz[:, along].max())
    if box[5] - z < 0.20 or hi - lo < 0.16:
        return
    u = 1 - along
    q = np.empty((3, 4, 3))
    q[:, :, u] = (box[u] + box[u + 3]) / 2
    q[:, :, along] = np.linspace(lo, hi, 4)
    q[:, :, 2] = np.linspace(z, min(z + 0.6, box[5] - 0.05), 3)[:, None]
    pts = q.reshape(-1, 3)
    (hits, through), _ = sample(scan, pts, np.full(len(pts), u), np.zeros(len(pts), int), 1)
    return dict(
        z_m=q[[0, -1], 0, 2].round(3).tolist(),
        hits=int(hits.sum()),
        through=int(through.sum()),
        probes=len(pts),
    )


def _wall_questions(scan, pair, xyz, keys, solids, tiers):
    if not len(keys):
        return
    (a, da), (b, db) = (_first_wall(scan.eyes[i], xyz, solids) for i in pair)
    for idx in np.unique(a[a == b]):
        both = (a == idx) & (b == idx)
        key, box = keys[idx], solids[idx]
        blocked = both & (np.minimum(da, db) > TOL)
        match = both & (np.maximum(abs(da), abs(db)) <= TOL)
        along = int(box[4] - box[1] > box[3] - box[0])
        if blocked.sum() >= max(4, 0.20 * len(xyz)):
            measured = dict(
                blocked_cells=int(blocked.sum()),
                median_lead_m=round(float(np.median(np.minimum(da, db)[blocked])), 3),
            )
            kind, rank = "wall_before_patch", 3
            action = (
                "Check this span against both RGBs. Inspect a real opening, glass or misplaced return. "
                "Revise only if supported; visibility does not mean passage."
            )
        elif match.sum() >= max(6, 0.4 * len(xyz)):
            pts = xyz[match]
            if min(np.ptp(pts[:, [along, 2]], axis=0)) < 0.20:
                continue
            upper = _above(scan, box, pts, along)
            if not upper or (not upper["through"] and upper["hits"] >= upper["probes"] / 2):
                continue
            measured = dict(coincident_cells=int(match.sum()), upper=upper)
            kind, rank = "wall_or_object_face", 2 if upper["through"] >= 3 else 0
            action = (
                "Compare object edges, seams and the wall above. Check for a separate host behind. "
                "Unknown upper samples do not disprove a wall."
            )
        else:
            continue
        measured.update(samples=len(xyz), wall_tier=tiers.get(key, "unknown"))
        yield rank, dict(kind=kind, edge=key, measured=measured, next=action)


def _missing_ground(survey, doc):
    xy = getattr(survey, "xy", None)
    if xy is None or not len(xy):
        return np.empty((0, 2)), []
    outside = np.ones(len(xy), bool)
    for slab in doc.get("floors", []):
        lo, hi = np.sort(np.reshape(slab, (2, 2)), axis=0)
        outside &= ((xy < lo - 0.045) | (xy > hi + 0.045)).any(axis=1)
    refs = getattr(survey, "floor_refs", [])
    return xy[outside], [refs[i] for i in np.flatnonzero(outside)] if len(refs) == len(xy) else []


def _floor_question(xyz, outside, refs):
    if not len(outside):
        return
    # Only an independently measured, contiguous 2x2 ground patch near the item.
    a, b = xyz[:, :2].min(0), xyz[:, :2].max(0)
    close = np.flatnonzero(((outside >= a - 0.20) & (outside <= b + 0.20)).all(1))
    cells = {tuple(np.floor(outside[i] / PITCH).astype(int)): i for i in close}
    for (x, y), i in cells.items():
        if all(k in cells for k in ((x + 1, y), (x, y + 1), (x + 1, y + 1))):
            return refs[i] if refs else [], dict(
                kind="ground_outside_slab",
                measured=dict(ground_xy_m=outside[i].round(3).tolist(), patch_side_m=2 * PITCH),
                next="Check the slab edge against this ground patch. Exclude glazing, exterior and a level drop.",
            )


def review(survey, doc, scene, report, *, seen=(), limit=4):
    """Return bounded, non-blocking questions. Neither citations nor geometry are changed."""
    items = (report or {}).get("items", {})
    scan = getattr(survey, "static", None)
    if not items or limit <= 0 or not hasattr(scan, "_world") or not hasattr(scan, "unproject"):
        return {}
    edges = {e["id"] for e in doc.get("edges", []) if e["kind"] in ("wall", "low")}
    tiers = {r["id"]: r["evidence"] for r in scene.get("structure_evidence", {}).get("edges", [])}
    boxes = [
        (g["id"], b[:6])
        for g in prepare(scene)["objects"]
        if g["role"] == "wall" and g["id"] in edges
        for b in g.get("boxes", [])
    ]
    keys, solids = [k for k, _ in boxes], np.array([b for _, b in boxes])
    ground = _missing_ground(survey, doc)
    candidates = []
    for uid, item in items.items():
        common = _common(scan, item)
        if common is None:
            continue
        pair, xyz = common
        for rank, question in _wall_questions(scan, pair, xyz, keys, solids, tiers):
            candidates.append((rank, len(xyz), uid, pair, question))
        if gap := _floor_question(xyz, *ground):
            refs, question = gap
            candidates.append((1, len(xyz), uid, list(dict.fromkeys([*pair, *refs])), question))
    rows = []
    touched = set()
    for rank, _count, uid, frames, q in sorted(candidates, key=lambda r: (-r[0], -r[1], r[2])):
        item = items[uid]
        key = q.get("edge") or tuple(q["measured"]["ground_xy_m"])
        if key in touched:
            continue
        touched.add(key)
        rows.append(
            dict(
                uid=uid,
                guess=item["category"],
                surface_m=item["patch"]["surface"],
                frames=[i for i in frames if i in seen],
                inspect_only=[i for i in frames if i not in seen],
                **q,
            )
        )
        # Weak ambiguities sort last. Keep at most one per draft to save time for placement.
        if rank == 0 or len(rows) >= limit:
            break
    if not rows:
        return {}
    return dict(
        policy="Review leads only. Use inspect_structure for unseen frames; revise_structure locally if "
        "confirmed. Preserve verified openings and routes. Leave ambiguous spans pending and proceed.",
        candidates=rows,
    )
