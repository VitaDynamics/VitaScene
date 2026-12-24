"""Ground-level clearance on a sampled face. No room, glass or door semantics."""

from itertools import groupby

import numpy as np

from .wall_review import _runs

# This envelope bounds local evidence only. It is not a navigation guarantee.
WIDTH = 0.60
LOW = tuple(i / 100 for i in range(12, 121, 12))
LEVELS = (*LOW, 1.60, 1.90, 2.10, 2.25, 2.40, 2.55, 2.70)


def _supported_sides(group, floor, points):
    """Require measured floor across the face and on both approaches.

    A stable near-face surface between sampled heights vetoes a clearance
    claim. It cannot by itself identify a structural barrier or a wall.
    """
    t = group["ticks"]
    along = (t[1:] + t[:-1]) / 2
    u = group["u"]
    support = np.ones(len(along), bool)
    d = floor[:, 1 - u] - group["face"]
    for start, end in ((-0.36, -0.09), (-0.09, 0.09), (0.09, 0.36)):
        x = np.sort(floor[(d >= start) & (d < end), u])
        support &= np.searchsorted(x, along + 0.09) > np.searchsorted(x, along - 0.09)
    local = (
        (abs(points[:, 1 - u] - group["face"]) <= 0.12)
        & (points[:, 2] >= LOW[0])
        & (points[:, 2] <= LOW[-1])
    )
    occupied = np.histogram(points[local, u], bins=t)[0] > 0
    return support & ~occupied


def measure_columns(group, hit, clear, fore, floor, points):
    """Store all sampled levels before reducing them to independent decisions."""
    low = slice(0, len(LOW))
    # Lowercase h/c retain independent foreground witnesses at the same probe.
    code = np.asarray(list("?HCXFhcX"))[hit.astype(int) + 2 * clear + 4 * fore]
    group["profiles"] = ["".join(row) for row in code]
    group["blocked"] = hit[:, low].any(1)
    group["contradiction"] = (hit[:, low] & clear[:, low]).any(1)
    through = clear[:, low].all(1) & ~group["blocked"] & ~fore[:, low].any(1)
    group["free"] = through & _supported_sides(group, floor, points)
    # A low obstruction alone must not create a full-height wall.
    group["solid"] = group["blocked"] & hit[:, len(LOW) : len(LOW) + 4].any(1)
    group["upper"] = hit[:, len(LOW) + 1 :].sum(1) >= 2
    group["fore"] = fore[:, low].sum(1) >= 2


def decide(group, a, b, walks):
    """Apply the width threshold after clipping the run to its supported extent."""
    t = group["ticks"]
    lo, hi = np.maximum(t[:-1], a), np.minimum(t[1:], b)
    inside = hi - lo >= 1e-5
    wide = np.zeros(len(lo), bool)
    for i, j in _runs(group["free"] & inside):
        if hi[j - 1] - lo[i] >= WIDTH - 1e-6:
            wide[i:j] = True
    crossing = np.zeros(len(lo), bool)
    for _, x in walks:
        crossing |= (lo - 0.18 <= x) & (x <= hi + 0.18)
    conflict = group["contradiction"] | (group["blocked"] & crossing)
    status = np.select([conflict, group["blocked"], wide], ["conflict", "blocked", "clear"], "unknown")
    group["free"] = wide
    result = []
    for label, chunk in groupby(np.flatnonzero(inside), key=status.__getitem__):
        ids = list(chunk)
        result.append(
            dict(
                span=[round(float(lo[ids[0]]), 4), round(float(hi[ids[-1]]), 4)],
                status=str(label),
                columns=[group["profiles"][i] for i in ids],
            )
        )
    return result


def passage_summary(graph, limit=24):
    """Compact opening context. Detailed per-column evidence stays in the graph."""
    rows = []
    for run in graph.get("runs", ()):
        for band in run.get("passage", ()):
            status = band["status"]
            lo, hi = band["span"]
            cols = band["columns"]
            profile = cols[len(cols) // 2]
            # Prioritize the ambiguity hidden by an any-height through label.
            if status == "conflict":
                priority = 0
            elif status == "blocked" and "C" in profile.upper():
                priority = 1
            elif status == "clear":
                priority = 2
            elif status == "unknown" and "C" in profile.upper() and hi - lo >= 0.36:
                priority = 3
            else:
                continue
            rows.append((priority, lo - hi, [run["id"], lo, hi, status, profile]))
    if not rows:
        return {}
    # Short conflict and clearance lists must survive a large number of ledges.
    selected, rest = [], []
    for _, chunk in groupby(sorted(rows), key=lambda item: item[0]):
        ranked = list(chunk)
        selected.extend(ranked[:2])
        rest.extend(ranked[2:])
    return dict(
        rule="Sampled clearance at the face requires 0.60 m width, all lower rays through up to "
        "1.20 m and floor across both sides. Check glass, steps and the full route separately. "
        "Blocked can be an object. Keep conflict with a walk unresolved. Never infer a door from rays.",
        heights_m=list(LEVELS),
        legend="[run,world start,end,status,middle column bottom-up]. H hit C through F foreground "
        "? unknown h/c also foreground X conflicting rays. Selected spans only.",
        rows=[row for _, _, row in (selected + rest)[:limit]],
    )
