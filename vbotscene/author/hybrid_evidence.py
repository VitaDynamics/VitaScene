"""Independent first-hit, trajectory, support and occupancy evidence for furniture."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from ..casework import RUN_PITCH, WALL_MOUNTED, door_count
from ..facing import _DIRECTIONS


def separated_pair(ids, eyes, baseline):
    """Several adjacent video frames count as one view."""
    for i, j in combinations(ids, 2):
        if np.linalg.norm(eyes[i, :2] - eyes[j, :2]) >= baseline:
            return [int(i), int(j)]
    return []


def view_evidence(evidence, items):
    """Render from the measured cameras. No voxel or box-interior hit counts as a surface match."""
    scan = evidence.scan
    out = {}
    minimum = max(32, round(64 * scan.width * scan.height / (480 * 270)))
    for j, key in enumerate(evidence.keys):
        uid = key.split("/")[0]
        if uid not in items or key != uid + "/items/0":
            continue
        obj = items[uid]
        center = np.array(obj["position"], dtype=float)
        center[2] += obj["size"][2] / 2
        dist = np.linalg.norm(scan.eyes - center, axis=1)
        area, early, aligned = evidence.counts[:, j].T
        near = (area >= minimum) & (dist <= 4)
        good = near & (aligned >= area * 0.60)
        bad = near & (early >= area * 0.60)
        cited = set(obj["frames"])

        def rank(mask, scores):
            return sorted(np.flatnonzero(mask).tolist(), key=lambda frame: (-int(scores[frame]), frame))

        positive = rank(good, aligned)
        negative = rank(bad, early)
        verified = separated_pair([i for i in positive if i in cited], scan.eyes, 0.2)
        bad_pair = separated_pair(negative, scan.eyes, 0.5)
        pixels = int(area[near].sum())
        early_fraction = float(early[near].sum()) / max(1, pixels)
        # An isolated disagreement, something behind an occluder, or unknown depth never vetoes an item.
        severe = bool(
            bad_pair and len(negative) >= 3 and early_fraction >= 0.60 and pixels >= evidence.minimum
        )
        out[uid] = dict(
            cited_depth_pair=verified,
            positive_pair=separated_pair(positive, scan.eyes, 0.2),
            conflict_pair=bad_pair,
            near_views=int(near.sum()),
            near_pixels=pixels,
            matched_pixels=int(aligned[near].sum()),
            early_pixels=int(early[near].sum()),
            early_fraction=round(early_fraction, 4),
            severe=severe,
        )
    return out


def mount_candidates(scene, items):
    """Solve a single backing-plane translation across all bays of a wall-mounted run.

    Only short drift beyond the existing installation tolerance is eligible. Each bay
    must independently reach the same plane on the cut wall. Never bridge an aperture.
    """
    walls = [(g["id"], b) for g in scene["objects"] if g["role"] == "wall" for b in g["boxes"]]
    for uid, row in items.items():
        asset = row["asset"]
        if asset not in WALL_MOUNTED:
            continue
        w, d, h = row["size"]
        x, y, z = row["position"]
        front = _DIRECTIONS[row["turn"]]
        u = int(front[1] != 0)
        t = 1 - u
        sign = int(front[u])
        face = u + (3 if sign > 0 else 0)
        pt = (x, y)
        back = pt[u] - sign * d * 0.5
        n = door_count(asset, w) if asset in RUN_PITCH else 1
        gaps = []
        for k in range(n):
            at = pt[t] + w * ((k + 0.5) / n - 0.5)
            matches = [
                ((back - b[face]) * sign, wall, b[face])
                for wall, b in walls
                if b[t] <= at <= b[t + 3]
                and b[2] <= z + h / 2 <= b[5]
                and -0.01 <= (back - b[face]) * sign <= 0.25
            ]
            if not matches:
                break
            gaps.append(min(matches))
        if not gaps or max(g[0] for g in gaps) <= 0.08:
            continue
        max_gap = max(g[0] for g in gaps)
        info = dict(
            uid=uid,
            wall_ids=sorted({g[1] for g in gaps}),
            normal_axis="xy"[u],
            back_m=round(back, 5),
            gap_m=round(max_gap, 5),
            allowed_m=[-0.01, 0.08],
            bays=n,
            backed_bays=len(gaps),
            required_delta_m=round(max_gap - 0.08, 5),
        )
        # Aim 1 mm inside the existing limit. Never infer the side, scale, rotation or support itself.
        shift = max_gap - 0.079
        if (
            len(gaps) == n
            and shift <= 0.05
            and min(g[0] for g in gaps) >= shift
            and max_gap - min(g[0] for g in gaps) <= 0.01
        ):
            pos = list(row["position"])
            pos[u] = round(pos[u] - sign * shift, 6)
            info.update(position=pos, delta_m=round(-sign * shift, 6))
        yield info


def issue_kind(row):
    if isinstance(row, str):
        if "supporting furniture" in row or "floor elevation" in row or "tabletop" in row:
            return "support"
        return "anchor" if "shared view" in row or "shares " in row or "patch" in row else "citation"
    if "mounting" in row or "covered_fraction" in row:
        return "support"
    return row.get("check", "citation")


def feedback(issues, limit=16):
    """A bounded, round-robin view with full per-kind totals and a collision pair summary."""
    groups = defaultdict(list)
    pairs = set()
    for issue in issues:
        kind = issue_kind(issue)
        if kind in ("full", "low") and "examples" in issue:
            for p in issue.get("examples", []):
                if p.get("blocking", True):
                    pairs.add((p.get("a", ""), p.get("source_wall", p.get("b", ""))))
            issue = dict(issue, examples=issue.get("examples", [])[:3])
        groups[kind].append(issue)
    order = list(
        dict.fromkeys(
            [
                "full_walk",
                "low_walk",
                "door",
                "full",
                "low",
                "front",
                "support",
                "projection",
                "loss",
                *groups,
            ]
        )
    )
    visible = []
    for i in range(max(map(len, groups.values()), default=0)):
        for kind in order:
            if len(visible) < limit and len(groups.get(kind, [])) > i:
                visible.append(groups[kind][i])
        if len(visible) == limit:
            break
    return dict(
        blocking=visible,
        blocking_counts=dict(Counter(map(issue_kind, issues))),
        hidden=len(issues) - len(visible),
        collision_pairs=sorted(pairs)[:32],
        collision_pair_count=len(pairs),
    )


def regional_views(scan, rooms, shortlist, limit):
    """Recommend additional room views without replacing the initial anchor coverage.

    Select by nearby viewing direction and visible evidence above the floor. This does not
    assume that a seed itself is occupied. A region behind a wall cannot borrow a through-wall view.
    """
    picked = []
    for r in rooms:
        xy = np.asarray(r["xy"])
        direction = xy - scan.eyes[:, :2]
        norm = np.linalg.norm(direction, axis=1)
        forward = scan.poses[:, :2, 2]
        cos = (direction * forward).sum(1) / np.maximum(norm, 1e-6)
        candidates = np.flatnonzero((norm <= 3.5) & (norm > 0.25) & (cos > 0.55))
        scores = []
        for i in candidates:
            y, x = np.nonzero(scan.valid[i, ::12, ::12])
            if not len(y):
                continue
            y, x = y * 12, x * 12
            z = scan.z[i, y, x]
            pts = scan.eyes[i] + (np.c_[x, y, np.ones(len(y))] @ scan.unproject[i].T) * z[:, None]
            good = (
                (z > 0.25)
                & (z <= 4)
                & (pts[:, 2] > 0.12)
                & (pts[:, 2] < 2.3)
                & (np.linalg.norm(pts[:, :2] - xy, axis=1) < 1.5)
            )
            if good.sum() >= 8:
                scores.append((-int(good.sum()), int(i)))
        if not scores:
            continue
        ranked = sorted(scores)
        best = separated_pair([i for _, i in ranked], scan.eyes, 0.35)
        current = [i for s, i in ranked if i in shortlist and s <= 0.5 * ranked[0][0]]
        if best and not separated_pair(current, scan.eyes, 0.35):
            picked.append((len(current), ranked[0][0], best))
    ordered = list(dict.fromkeys(shortlist))
    result = ordered[:limit]
    for _, _, pair in sorted(picked):
        if len(set(result) | set(pair)) <= limit:
            result.extend(i for i in pair if i not in result)
    return result
