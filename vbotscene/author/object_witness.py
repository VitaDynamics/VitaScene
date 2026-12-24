"""Link an actual common 3D observation to two local RGB windows.

A first hit inside a proposed envelope can belong to a different object.
The function measures where to look; the semantic reviewer decides what is there.
"""

from io import BytesIO
from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw

from .item_surfaces import bounds
from .scan import jpeg


def _samples(scan, i, lo, hi):
    # Axial depth is only a prefilter. Off-axis points may still be far from the camera.
    y, x = np.nonzero(scan.valid[i, ::4, ::4])
    y, x = 4 * y, 4 * x
    valid = (scan.z[i, y, x] >= 0.25) & (scan.z[i, y, x] <= 4.0)
    x, y = x[valid], y[valid]
    p = scan._world(i, x, y)
    mask = ((p >= lo - 0.06) & (p <= hi + 0.06)).all(axis=1)
    return p[mask], np.c_[x[mask], y[mask]]


def _visible_in(scan, j, p):
    cam = (p - scan.eyes[j]) @ scan.poses[j, :3, :3]
    keep = np.flatnonzero((cam[:, 2] >= 0.25) & (cam[:, 2] <= 4.0))
    uvw = cam[keep] @ scan.K[j].T
    uv = np.rint(uvw[:, :2] / uvw[:, 2:]).astype(int)
    valid = ((uv >= 0) & (uv < [scan.width, scan.height])).all(axis=1)
    keep, uv = keep[valid], uv[valid]
    x, y = uv.T
    good = scan.valid[j, y, x] & (np.abs(scan.z[j, y, x] - cam[keep, 2]) <= 0.075)
    keep, uv = keep[good], uv[good]
    error = np.linalg.norm(scan._world(j, *uv.T) - p[keep], axis=1)
    return keep[error <= 0.09], uv[error <= 0.09]


def localize(scan, item, frames, current):
    """Pick a shared patch by occupied cells, camera separation and image location."""
    lo, hi = bounds(item)
    midpoint = (lo + hi) * 0.5
    cache = {}

    def samples(i):
        if i not in cache:
            cache[i] = _samples(scan, i, lo, hi)
        return cache[i]

    best = None
    for i, j in combinations(dict.fromkeys(frames), 2):
        if np.linalg.norm(scan.eyes[i, :2] - scan.eyes[j, :2]) < 0.20:
            continue
        if len(samples(i)[0]) > len(samples(j)[0]):
            i, j = j, i
        points, uv = samples(i)
        if len(points) < 5:
            continue
        ids, other = _visible_in(scan, j, points)
        if len(ids) < 5:
            continue
        patch = points[ids]
        cells = len(np.unique(np.floor(patch / 0.09), axis=0))
        if cells < 3:
            continue
        measured = scan._world(j, *other.T)
        ranges = np.column_stack(
            (
                np.linalg.norm(patch - scan.eyes[i], axis=1),
                np.linalg.norm(measured - scan.eyes[j], axis=1),
            )
        )
        near = (ranges <= 4.0).all(axis=1) & (patch[:, 2] > 0.12) & (measured[:, 2] > 0.12)
        near_cells = len(np.unique(np.floor(patch[near] / 0.09), axis=0))
        context_only = near_cells < 3
        # Keep the witness close to the proposed object even in a large room.
        norm = (patch - midpoint) / np.maximum(0.15, hi - lo)
        score = np.linalg.norm(norm, axis=1)
        if not context_only:
            score[~near] = np.inf
        winner = int(np.argmin(score))
        xyz = patch[winner]
        peers = []
        for uid, x in current.items():
            if uid == item["uid"]:
                continue
            a, b = bounds(x)
            if ((xyz >= a - 0.06) & (xyz <= b + 0.06)).all():
                peers.append(uid)
        value = dict(
            frames=[i, j],
            pixels=[uv[ids[winner]].tolist(), other[winner].tolist()],
            xyz=xyz.round(4).tolist(),
            shared_cells=cells,
            near_surface_cells=near_cells,
            distance_m=ranges[winner].round(3).tolist(),
            context_only=context_only,
            other_envelopes=sorted(peers),
        )
        rank = (not context_only, near_cells, cells, len(ids))
        if best is None or rank > best[0]:
            best = rank, value
    return best[1] if best else None


def panel(buffers, witness):
    """Two equal-scale source crops with an unobscured centre and context."""
    side = 240
    canvas = Image.new("RGB", (side * 2 + 4, side), (27, 35, 38))
    for col, (i, (x, y)) in enumerate(zip(witness["frames"], witness["pixels"], strict=True)):
        with Image.open(BytesIO(buffers[i])) as src:
            radius = min(52, src.width // 2, src.height // 2)
            left = max(0, min(x - radius, src.width - 2 * radius))
            top = max(0, min(y - radius, src.height - 2 * radius))
            crop = src.crop((left, top, left + 2 * radius, top + 2 * radius))
            scale = side / (2 * radius)
            tile = crop.resize((side, side), Image.Resampling.BICUBIC)
        a, b = round((x - left + 0.5) * scale), round((y - top + 0.5) * scale)
        draw = ImageDraw.Draw(tile)
        for distance, color, width in ((14, "#172e33", 5), (14, "#ffdd27", 3)):
            draw.ellipse(
                (a - distance, b - distance, a + distance, b + distance), outline=color, width=width
            )
        canvas.paste(tile, ((side + 4) * col, 0))
    return jpeg(canvas)


def _near_pairs(coverage, item, seen):
    """Rank independent cameras across the full trajectory before dense reprojection."""
    lo, hi = bounds(item)
    eyes = coverage.scan.eyes
    near = np.linalg.norm(np.clip(eyes, lo - 0.06, hi + 0.06) - eyes, axis=1) <= 4
    options = []
    for i in np.flatnonzero(near).tolist():
        sl = coverage.slices[i]
        xyz = coverage.points[sl]
        ids = np.flatnonzero(((xyz >= lo - 0.06) & (xyz <= hi + 0.06)).all(axis=1))
        xyz = xyz[ids]
        keep = (xyz[:, 2] > 0.12) & (np.linalg.norm(xyz - eyes[i], axis=1) <= 4)
        # Store compact int arrays on long tours. Expand only shortlisted frames into sets.
        cells = np.unique(coverage.ids[sl][ids[keep]])
        if len(cells) >= 3:
            options.append((i, cells))
    # Bound pairwise work on long scans, with spatial diversity for slow moving cameras.
    cameras = []
    for i, cells in sorted(options, key=lambda p: (-len(p[1]), p[0] not in seen)):
        if any(np.linalg.norm(eyes[i, :2] - eyes[j, :2]) < 0.10 for j, _ in cameras):
            continue
        cameras.append((i, set(cells.tolist())))
        if len(cameras) == 16:
            break
    ranked = []
    for (i, a), (j, b) in combinations(cameras, 2):
        if np.linalg.norm(eyes[i, :2] - eyes[j, :2]) < 0.20:
            continue
        shared = len(a & b)
        if shared >= 3:
            ranked.append((-shared, len({i, j} - seen), i, j))
    return [[i, j] for _, _, i, j in sorted(ranked)[:3]]


def trajectory_checks(coverage, items, issues, seen, *, version=0, limit=4):
    """Find hints only. A measured patch in an envelope is not an instance or a valid citation."""
    targets = list(
        dict.fromkeys(
            row["uid"]
            for row in issues
            if isinstance(row, dict)
            and ("inspect_pair" in row or row.get("check") == "projection")
            and not row.get("no_pair_at_pose")
            and row.get("uid") in items
        )
    )
    if not targets or not hasattr(getattr(coverage, "scan", None), "_world"):
        return {}
    start = (version * limit) % len(targets)
    checks = {}
    for uid in (targets[start:] + targets[:start])[:limit]:
        item = items[uid]
        best = None
        for pair in _near_pairs(coverage, item, seen):
            match = localize(coverage.scan, item, pair, items)
            if not match or match["context_only"]:
                continue
            if not best or not match["other_envelopes"]:
                best = match
            if not match["other_envelopes"]:
                break
        if best:
            best["status"] = "overlapping_envelopes" if best["other_envelopes"] else "region_only"
            best["unopened"] = sorted(set(best["frames"]) - seen)
            checks[uid] = best
        else:
            checks[uid] = dict(status="no_close_patch_in_shortlist")
    return checks


def reserve_pair(plan, seen, spare, capacity):
    """Reserve at most one complete local pair *after* conflict and rendered evidence.

    Update hints in this response only. The caller sends the photos before marking them seen.
    """
    checks = plan["local_checks"].values()
    for check in checks:
        need = check.get("unopened")
        if not need or check["status"] != "region_only" or len(need) > spare:
            continue
        after = seen.union(need)
        if len(after.union(plan["frames"])) > capacity:
            continue
        plan["frames"] = [i for i in plan["frames"] if i not in after]
        for entry in checks:
            if "frames" in entry:
                entry["unopened"] = sorted(set(entry["frames"]) - after)
        inspect = plan.get("inspect_only_rendered", {})
        for uid, pair in list(inspect.items()):
            if set(pair) <= after:
                del inspect[uid]
                plan.setdefault("rendered_pairs", {})[uid] = pair
        if not inspect:
            plan.pop("inspect_only_rendered", None)
            plan.pop("instruction", None)
        return need
    return []
