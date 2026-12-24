"""Read-only joint probes on the exact free rectangles of a published floor partition.

Only test cuts within one connected, labelled space. A cut proves a connectivity
change in the plan, never that the gap should contain a physical wall.
"""

from itertools import combinations

import numpy as np

from ..floorplan import _components, _levels, plan_levels
from ..portals import _occupied, wall_runs
from ..section import aperture
from .scene_budget import budget_for

NARROW = 0.18
MAX_GAP = 0.50
MAX_CHECKS = 96
MAX_CANDIDATES = 12
MAX_CELLS = 16384
MAX_TESTS = 192
MAX_RESULTS = 4


def _inside(rect, tiles):
    """The tiles of one space are disjoint. Require coverage of the entire strip."""
    lo = np.maximum(tiles[:, :2], rect[:2])
    hi = np.minimum(tiles[:, 2:], rect[2:])
    area = np.prod(np.maximum(0, hi - lo), axis=1).sum()
    return abs(area - (rect[2] - rect[0]) * (rect[3] - rect[1])) < 1e-9


def _candidates(walls):
    for (ka, a), (kb, b) in combinations(walls, 2):
        if abs(a[2] - b[2]) > 0.05:
            continue
        for u in (0, 1):
            n = 1 - u
            lo, hi = min(a[u + 3], b[u + 3]), max(a[u], b[u])
            if not 1e-6 < hi - lo <= MAX_GAP:
                continue
            # Opposing parallel faces do not define a wall-end seam.
            if all(r[u + 3] - r[u] < r[n + 3] - r[n] for r in (a, b)):
                continue
            start, stop = max(a[n], b[n]), min(a[n + 3], b[n + 3])
            if stop - start < 0.025 - 1e-6:
                continue
            at = (start + stop) / 2
            rect = [0.0] * 4
            rect[u], rect[u + 2] = lo, hi
            rect[n], rect[n + 2] = (start, stop) if stop - start <= 0.16 else (at - 0.08, at + 0.08)
            x, y, r, t = rect
            first, second = (ka, kb) if a[u + 3] <= b[u] else (kb, ka)
            yield dict(
                jamb=first,
                other_jamb=second,
                axis="xy"[u],
                at_m=at,
                span_m=[lo, hi],
                width_m=round(hi - lo, 6),
                xy=[(x + r) / 2, (y + t) / 2],
                barrier_bounds=rect,
                risks=["wide_gap"] if hi - lo > NARROW + 1e-6 else [],
            )


def _probe(space, gaps):
    """Compress the free region once. Re-open unselected strips per subset.

    The compressed grid uses the floorplan's exact boundaries, including doors
    that were already logically closed. Only potentially cut cells need nodes
    of their own. Their bit masks also handle overlapping probes.
    """
    rects = space["rectangles_xy"]
    cuts = [g["barrier_bounds"] for g in gaps]
    x, y = (np.unique([v for r in rects + cuts for v in r[u::2]]) for u in (0, 1))
    if len(x) * len(y) > MAX_CELLS:
        return None
    mask = np.full((len(y) - 1, len(x) - 1), -1, dtype=np.int32)

    def region(r):
        i, j = np.searchsorted(x, r[::2])
        a, b = np.searchsorted(y, r[1::2])
        return np.s_[a:b, i:j]

    for r in rects:
        mask[region(r)] = 0
    for i, r in enumerate(cuts):
        mask[region(r)] |= 1 << i
    nodes, areas, _ = _components(mask == 0, x, y)
    locks = [0] * len(areas) + mask[mask > 0].tolist()
    nodes[mask > 0] = np.arange(len(areas), len(locks))
    graph = [set() for _ in locks]
    for a, b in ((nodes[:, :-1], nodes[:, 1:]), (nodes[:-1], nodes[1:])):
        edge = (a >= 0) & (b >= 0) & (a != b)
        for i, j in zip(a[edge].tolist(), b[edge].tolist(), strict=True):
            graph[i].add(j)
            graph[j].add(i)
    seeds = {}
    for zone in space["zones"]:
        px, py, _ = zone["seed"]
        i, j = np.searchsorted(x, px, "right") - 1, np.searchsorted(y, py, "right") - 1
        if not (0 <= i < nodes.shape[1] and 0 <= j < nodes.shape[0] and mask[j, i] == 0):
            return None
        seeds[zone["id"]] = int(nodes[j, i])

    def split(closed):
        remaining = set(seeds)
        groups = []
        while remaining:
            pending = [seeds[min(remaining)]]
            visited = set(pending)
            for here in pending:
                for other in graph[here] - visited:
                    if not locks[other] & closed:
                        visited.add(other)
                        pending.append(other)
            part = sorted(k for k in remaining if seeds[k] in visited)
            groups.append(part)
            remaining.difference_update(part)
        return groups

    return split if len(split(0)) == 1 else None


def analyze(scene, eyes):
    """Report minimal two- and three-gap splits. Never alter the scene or the official plan."""
    path = np.asarray(eyes if eyes is not None else [], dtype=float).reshape(-1, 3)
    if not np.isfinite(path).all():
        raise ValueError("Invalid camera path")
    warnings = []
    levels = plan_levels(scene, eyes=path, warnings=warnings)
    holes = [aperture(o) for o in scene.get("openings", ())]
    groups = []
    counts = dict(levels=len(levels), candidates=0, tested=0, singles=0, combinations=0)
    results = []
    truncated = False
    for level, slabs in zip(levels, _levels(scene), strict=True):
        spaces = [s for s in level["spaces"] if s["zones"]]
        groups.extend(sorted(zone["id"] for zone in s["zones"]) for s in spaces)
        spaces = [s for s in spaces if len(s["zones"]) > 1]
        if not spaces:
            continue
        z = level["z_m"]
        tolerance = 1e-6 if scene.get("levels") else 0.05
        walls = [
            (f"{key}/boxes/{idx}", box)
            for key, idx, box in wall_runs(scene, z)
            if abs(box[2] - z) <= tolerance
        ]
        if max(b[5] for b in slabs) - min(b[5] for b in slabs) > tolerance:
            # Legacy plans may group close floor elevations. Never propose a seam across a step.
            truncated = True
            continue
        if len(walls) > budget_for().edges or any(
            w["level"] == level["level"] and w["reason"] in ("bounded_grid", "region_display_limit")
            for w in warnings
        ):
            truncated = True
            continue
        seeds = [s["seed"] for s in scene.get("rooms", ()) if abs(s["seed"][2] - z) <= 0.30]
        raw = sorted(_candidates(walls), key=lambda g: g["width_m"])
        truncated |= len(raw) > MAX_CHECKS
        candidates = []
        for g in raw[:MAX_CHECKS]:
            x, y, r, t = g["barrier_bounds"]
            volume = [x - 0.025, y - 0.025, z, r + 0.025, t + 0.025, z + 2.4]
            if not _occupied(volume, holes, path) and not any(
                x <= px <= r and y <= py <= t for px, py, _ in seeds
            ):
                candidates.append(g)
        for space in spaces:
            tiles = np.asarray(space["rectangles_xy"])
            gaps = [g for g in candidates if _inside(g["barrier_bounds"], tiles)]
            counts["candidates"] += len(gaps)
            if not gaps or gaps[0]["width_m"] > NARROW:
                continue
            truncated |= len(gaps) > MAX_CANDIDATES
            gaps = gaps[:MAX_CANDIDATES]
            split = _probe(space, gaps)
            if split is None:
                truncated = True
                continue
            successful = []
            # Smaller subsets first, including wide-only pairs. Their supersets
            # must never be labelled minimal, even if we do not show that split.
            for size in (1, 2, 3):
                for ids in combinations(range(len(gaps)), size):
                    bits = sum(1 << i for i in ids)
                    if any(bits & prev == prev for prev in successful):
                        continue
                    if counts["tested"] >= MAX_TESTS:
                        truncated = True
                        break
                    counts["tested"] += 1
                    parts = split(bits)
                    if len(parts) < 2:
                        continue
                    successful.append(bits)
                    if size == 1:
                        counts["singles"] += 1
                        continue
                    if gaps[ids[0]]["width_m"] > NARROW:
                        continue
                    subset = [gaps[i] for i in ids]
                    flags = {"geometry_only", "possible_open_plan"}
                    flags.update(r for g in subset for r in g["risks"])
                    if len(path) < 2:
                        flags.add("no_trajectory")
                    results.append(
                        dict(
                            level=level["level"],
                            z_m=z,
                            gaps=subset,
                            split_groups=[parts],
                            risks=sorted(flags),
                        )
                    )
    results.sort(key=lambda r: (len(r["gaps"]), sum(g["width_m"] for g in r["gaps"])))
    counts["combinations"] = len(results)
    return dict(
        diagnostic_only=True,
        groups=sorted(groups),
        counts=counts,
        truncated=truncated or len(results) > MAX_RESULTS,
        combinations=results[:MAX_RESULTS],
    )
