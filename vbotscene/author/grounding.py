"""Disambiguate near RGB-D evidence without turning a proposal into an observation.

The established locator validates requests and issues metric receipts. This policy
checks competing depth layers, proposes other views and can abstain before binding.
Only original calibrated near samples from opened views can become evidence.
"""

from itertools import combinations

import numpy as np

from .observation_coverage import BASELINE, PITCH
from .spatial_evidence import _crop, locate
from .spatial_observations import _MIN_SHARED, PRIMARY_M, _Occupancy


def focus_anchors(obs, frame, seen, *, limit=8, focus=()):
    """Rank explicit requests first and keep prominent nearby unpaired surfaces visible."""
    if not 0 <= frame < obs.scan.n:
        raise ValueError("Invalid camera index")
    area = obs.scan.width * obs.scan.height
    ranks = []
    for aid, rec in obs.records.items():
        view = next((v for v in rec["views"] if v["frame"] == frame), None)
        if not view:
            continue
        paired = frame in obs.pair(aid, seen)
        # A small patch can occupy most of the RGB at arm's length. Do not
        # suppress its only useful observation solely because its mate is missing.
        mass = min(view["cells"], 36) ** 0.5
        prominence = view["pixels"] ** 0.5 * mass / max(0.6, view["distance_m"])
        front = view["distance_m"] <= PRIMARY_M / 2 and view["pixels"] >= 0.035 * area
        ranks.append((aid in focus, view["primary"], front, prominence * (1.4 if paired else 1), aid))
    return [r[-1] for r in sorted(ranks, reverse=True)[: max(0, limit)]]


def related_anchors(obs, anchor_ids, seen, *, limit=4):
    """Return locally adjacent visible faces for review, never merge identities."""
    selected = set(anchor_ids)
    if not selected.issubset(obs.records):
        raise ValueError("Unknown surface ID")
    if not selected or limit <= 0:
        return []
    seen = set(seen)

    def cameras(rec):
        return {v["frame"] for v in rec["views"] if v["primary"] and v["frame"] in seen}

    centers = obs.coverage.centers
    neighbors = {}
    for aid in sorted(selected):
        src = obs.records[aid]
        visible = cameras(src)
        if not visible:
            continue
        points = centers[obs.indices[aid]]
        lo, hi = np.asarray(src["bounds_m"]).reshape(2, 3)
        for other, rec in obs.records.items():
            if other in selected or not visible.intersection(cameras(rec)):
                continue
            a, b = np.asarray(rec["bounds_m"]).reshape(2, 3)
            if np.maximum(a - hi, lo - b).max() > PITCH:
                continue
            # Check the actual occupied cells rather than a loose bounding box.
            q = centers[obs.indices[other]]
            q = q[((q >= lo - PITCH) & (q <= hi + PITCH)).all(axis=1)]
            if not len(q):
                continue
            # Bound the temporary cell-pair array on long continuous surfaces.
            close = 0
            for start in range(0, len(q), 64):
                block = q[start : start + 64]
                delta = block[:, None, :] - points
                close += int(
                    (np.einsum("ijk,ijk->ij", delta, delta).min(axis=1) <= 3.01 * PITCH**2).sum()
                )
            if close >= 2:
                score = (bool(obs.pair(other, seen)), close, other)
                neighbors[other] = max(score, neighbors.get(other, score))
    return [k for _, _, k in sorted(neighbors.values(), reverse=True)[:limit]]


def _raw(scan, bounds):
    """Robust crop depths, including ungridded near returns. Never a metric receipt."""
    observations = []
    for i, (x, y, u, v) in bounds.items():
        z = scan.z[i, y:v, x:u]
        keep = scan.valid[i, y:v, x:u] & np.isfinite(z) & (z > 0)
        yy, xx = np.nonzero(keep)
        if not len(yy):
            continue
        depth = z[yy, xx]
        p20, median, p80 = np.quantile(depth, [0.2, 0.5, 0.8])
        dx = (xx + 0.5) / (u - x) - 0.5
        dy = (yy + 0.5) / (v - y) - 0.5
        # Report an actual, centrally placed sample close to the median layer.
        k = np.argmin(abs(depth - median) / PITCH + dx * dx + dy * dy)
        uv = [int(xx[k] + x), int(yy[k] + y)]
        ray = np.linalg.solve(scan.K[i], [*uv, 1.0])
        xyz = scan.eyes[i] + scan.poses[i, :3, :3] @ ray * depth[k]
        item = dict(
            frame=i,
            valid=len(depth),
            z20_50_80_m=np.round([p20, median, p80], 3).tolist(),
            under_grid=int((depth < 0.25).sum()),
            verified=False,
        )
        if np.linalg.norm(xyz - scan.eyes[i]) <= PRIMARY_M:
            item.update(uv=uv, provisional_point_m=xyz.round(3).tolist())
        observations.append(item)
    return observations


def _candidates(obs, seen, bounds, explicit):
    """Measure raw pixel support and independent co-visible cells separately."""
    grid = obs.coverage
    ranked = []
    for aid in obs.records if bounds else explicit:
        rec = obs.records[aid]
        cells = {}
        medians = {}
        count = 0
        for v in rec["views"]:
            i = v["frame"]
            if not v["primary"] or i not in seen or (bounds and i not in bounds):
                continue
            rows = _crop(grid, obs.sample_indices(aid, i), bounds.get(i))
            if len(rows) < 3:
                continue
            cells[i] = set(grid.ids[rows].tolist())
            medians[i] = round(float(np.median(grid.z[rows])), 3)
            count += len(rows)
        if not cells:
            continue
        shared = set()
        largest = 0
        for i, j in combinations(cells, 2):
            if np.linalg.norm(obs.scan.eyes[i] - obs.scan.eyes[j]) >= BASELINE:
                overlap = cells[i] & cells[j]
                shared.update(overlap)
                largest = max(largest, len(overlap))
        ranked.append(
            (
                dict(
                    id=aid,
                    samples=count,
                    shared=len(shared),
                    best_shared=largest,
                    depth_m=medians,
                    axis=rec["axis"],
                ),
                cells,
            )
        )
    ranked.sort(key=lambda t: (t[0]["shared"], t[0]["samples"]), reverse=True)
    return ranked


def _raw_pair(obs, raw, seen):
    """Find a depth-consistent second photo of a provisional point. No grid votes."""
    s = obs.scan
    options = []
    for item in raw:
        if item["valid"] < 12 or "provisional_point_m" not in item:
            continue
        i = item["frame"]
        point = np.asarray(item["provisional_point_m"])
        delta = point - s.eyes
        distance = np.linalg.norm(delta, axis=1)
        baseline = np.linalg.norm(s.eyes - s.eyes[i], axis=1)
        cam = np.einsum("nji,nj->ni", s.poses[:, :3, :3], delta)
        uvz = np.einsum("nij,nj->ni", s.K, cam)
        valid = (distance <= PRIMARY_M) & (baseline >= BASELINE) & (cam[:, 2] > 0)
        for j in np.flatnonzero(valid).tolist():
            x, y = np.floor(uvz[j, :2] / uvz[j, 2] + 0.5).astype(int)
            if not (0 <= x < s.width and 0 <= y < s.height and s.valid[j, y, x]):
                continue
            error = abs(cam[j, 2] - s.z[j, y, x])
            if error <= min(0.09, 0.04 + 0.015 * cam[j, 2]):
                options.append((j in seen, error, distance[j], i, j, point))
    if not options:
        return []
    centers = obs.coverage.centers
    occ = _Occupancy(np.floor(centers / PITCH).astype(int)) if len(centers) else None
    for *_, i, j, point in sorted(options, key=lambda row: row[:5]):
        if occ is None or not occ.blocked(s.eyes[j], point[None, :])[0]:
            return [i, j]
    return []


def _pair(obs, aid, cells, seen):
    """Prefer a near independent mate that overlaps the actual crop."""
    grid = obs.coverage
    ranked = []
    for i, base in cells.items():
        if len(base) < _MIN_SHARED:
            continue
        for v in obs.records[aid]["views"]:
            j = v["frame"]
            if j == i or not v["primary"] or v["cells"] < _MIN_SHARED:
                continue
            delta = np.linalg.norm(obs.scan.eyes[i] - obs.scan.eyes[j])
            if delta < BASELINE:
                continue
            other = cells.get(j)
            if other is None:
                other = set(grid.ids[obs.sample_indices(aid, j)].tolist())
            overlap = len(base & other)
            if overlap >= max(_MIN_SHARED, 0.15 * min(len(base), len(other))):
                ranked.append((j in seen, overlap * min(1, delta / 0.4), -v["distance_m"], i, j))
    if ranked:
        return list(max(ranked)[-2:])
    return []


def _ambiguity(ranked, raw, explicit):
    """A repeatable background patch cannot overrule substantial closer RGB support."""
    if not ranked:
        return None, []
    rows = [c for c, _ in ranked]
    common = next((c for c in rows if c["id"] in explicit), rows[0])
    samples = max(rows, key=lambda c: c["samples"])
    # Compare axial depth only inside the same camera. Occlusion in one
    # frame alone should not switch an object to its incidental foreground.
    med = {r["frame"]: r["z20_50_80_m"][1] for r in raw if r["valid"] >= 12}
    reason = []
    primary = common
    if med:
        behind = sum(z > med[i] + 2 * PITCH for i, z in common["depth_m"].items() if i in med)
        if behind > len(med) / 2:
            reason.append("behind_crop_depth")
        if samples["id"] != common["id"] and samples["samples"] >= 1.4 * common["samples"]:
            near = sum(
                z + 2 * PITCH < common["depth_m"][i] and z <= med[i] + PITCH
                for i, z in samples["depth_m"].items()
                if i in common["depth_m"] and i in med
            )
            if near > len(med) / 2:
                primary = samples
                reason.append("foreground_vs_shared_cells")
            elif not explicit and samples["samples"] >= 2 * common["samples"]:
                primary = samples
                reason.append("sample_vs_shared_cells")
    if not explicit and len(rows) > 1 and rows[1]["shared"] > 0.70 * rows[0]["shared"]:
        reason.append("competing_patches")
    return primary, reason


def ground(obs, seen, **kwargs):
    """Locate one instance. Candidate IDs and unobserved camera hints are not claims."""
    seen = set(seen)
    row = locate(obs, seen, **kwargs)
    bounds = {i: box for i, *box in kwargs.get("rectangles", ())}
    explicit = list(dict.fromkeys(kwargs.get("anchor_ids", ())))
    raw = _raw(obs.scan, bounds)
    ranked = _candidates(obs, seen, bounds, explicit)
    primary, reasons = _ambiguity(ranked, raw, explicit)
    candidates = [c for c, _ in ranked]
    suggested = []
    frames = []
    if primary:
        aid = primary["id"]
        candidates = [primary] + [c for c in candidates if c["id"] != aid]
        cells = next(m for c, m in ranked if c["id"] == aid)
        pair = _pair(obs, aid, cells, seen)
        frames = pair or obs.pair(aid, seen) or obs.pair(aid)
        # A tight crop on one RGB restricts that view, not every other
        # already delivered view of an explicitly requested physical face.
        if (
            not reasons
            and explicit == [aid]
            and bounds
            and row["status"] != "measured_surface"
            and pair
            and pair[1] in seen
            and pair[1] not in bounds
            and len(bounds) < 6
        ):
            v = next(v for v in obs.records[aid]["views"] if v["frame"] == pair[1])
            expanded = [*kwargs["rectangles"], [pair[1], *v["box"]]]
            row = locate(obs, seen, **{**kwargs, "rectangles": expanded})
            if row["status"] == "measured_surface":
                row["supplemental_frame"] = pair[1]
        if row["status"] == "measured_surface" and "supplemental_frame" not in row:
            # Several independent but tiny overlaps cannot stand in for a pair.
            if (
                max((c["best_shared"] for c in candidates if c["id"] in row["anchor_ids"]), default=0)
                < _MIN_SHARED
            ):
                reasons.append("no_independent_pair")
        if reasons:
            # Keep the original crops for re-query but attach no foreign sampled rays.
            row.update(
                status="ambiguous_surface",
                anchor_ids=[],
                cells=0,
                sample_pixels={},
                rectangles=list(kwargs.get("rectangles", ())),
            )
            row.pop("center_m", None)
            row.pop("visible_bounds_m", None)
        suggested = [aid]
        if reasons:
            suggested.extend(c["id"] for c in candidates[1:3])
        suggested.extend(a for a in related_anchors(obs, [aid], seen) if a not in suggested)
    if row["status"] != "measured_surface" and not reasons:
        reasons.append("weak_shared_surface" if primary else "no_stable_patch")
    if not frames and raw:
        frames = _raw_pair(obs, raw, seen)
        if frames:
            reasons.append("raw_view_hint_only")
    row["grounding"] = dict(
        status=row["status"],
        candidates=candidates[:4],
        reasons=reasons,
        raw_observations=raw,
        suggested_anchor_ids=suggested[:4],
        suggested_frames=frames[:4],
    )
    return row
