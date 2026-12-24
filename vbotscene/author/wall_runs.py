"""Wall-run observations for balanced authoring. All distances are in room metres.

A measured face is a prompt for classification, never a wall by itself.
A suggested corner is a transaction: both arms succeed together or neither moves.
"""

from itertools import combinations

import numpy as np

from .wall_review import _axis, _boxes
from .wallgraph import _occupied

# Short corner joins can reach across a small cap. Longer offsets need a
# measured continuation or a parent junction, and are not inferred here.
MAX_RETURN = 0.22
EPS = 1e-6


def _overlap(a, b, i):
    return min(a[i + 3], b[i + 3]) - max(a[i], b[i])


def continuation_end(boxes, key, end, target):
    """A sampled gap ends on a grid. Stop at the actual opposite face when present."""
    a = boxes[key]
    u = end % 3
    n = 1 - u
    sign = -1 if end < 3 else 1
    opposite = u if sign == 1 else u + 3
    stops = [
        b[opposite]
        for k, b in boxes.items()
        if k != key
        and _axis(b) == u
        and all(abs(a[i] - b[i]) <= EPS for i in (n, n + 3, 2, 5))
        and sign * (b[opposite] - a[end]) > EPS
        and abs(b[opposite] - target) <= 0.09
    ]
    return min(stops, key=lambda x: sign * x, default=target)


def overlaps_run(boxes, edit, others):
    """Reject duplicated volume on the same axis, including two ends filling one gap."""
    u = _axis(boxes[edit["wall"]])
    extension = edit["extension"]
    solids = [(k, b) for k, b in boxes.items() if k != edit["wall"]]
    solids.extend((e["wall"], e["extension"]) for e in others)
    return any(
        _axis(boxes[key]) == u and all(_overlap(extension, b, i) > EPS for i in range(3))
        for key, b in solids
    )


def _edges(b):
    return [round(b[i], 4) for i in (0, 1, 3, 4)]


def _near_face(p, b):
    """Match the actual span, not just its container group."""
    u = int(p["axis"] == "y")
    n = 1 - u
    if u != _axis(b):
        return False
    z0, z1 = p.get("z_range_m", [b[2], b[5]])
    return (
        b[n] - 0.135 <= p["start"][n] <= b[n + 3] + 0.135
        and min(z1, b[5]) - max(z0, b[2]) > 0.05
        and min(p["end"][u], b[u + 3]) - max(p["start"][u], b[u]) > 0.01
    )


def exclusions(walls, planes, labels):
    """Never repair a pane or furniture face. Resolve mixed groups conservatively."""
    disabled = set()
    for pid, r in labels.items():
        if r["kind"] not in ("glass", "cabinet", "door_leaf", "other"):
            continue
        for group in r.get("groups", ()):
            keys = [k for k in walls if k.split("/")[0] == group]
            matched = [k for k in keys if pid in planes and _near_face(planes[pid], walls[k])]
            disabled.update(matched or keys)
    return disabled


def _wall_face(key, b, planes, labels):
    for pid, r in labels.items():
        if (
            r["kind"] == "wall"
            and pid in planes
            and key.split("/")[0] in r.get("groups", ())
            and r.get("frames")
            and _near_face(planes[pid], b)
        ):
            return True
    return False


def _grounded(b, slabs):
    """Local floor near a footprint, including split levels and wall thickness."""
    floors = [
        s[5] for s in slabs if min(_overlap(b, s, k) for k in (0, 1)) >= -0.16 and s[5] <= b[2] + 0.12
    ]
    return max(floors) if floors else None


def _islands(graph):
    remaining = set(graph)
    sizes = []
    while remaining:
        pending = [remaining.pop()]
        size = 0
        while pending:
            k = pending.pop()
            size += 1
            near = graph[k] & remaining
            remaining -= near
            pending.extend(near)
        sizes.append(size)
    return sorted(sizes, reverse=True)


def _return(a, b):
    """Offer a butt joint, not a point contact. A ends at the near face of B,
    B covers the width of A. Accept a T if one wall already spans the other.
    """
    u = _axis(a)
    n = 1 - u
    result = []
    for key, box, other, axis, limit in ((0, a, b, u, False), (1, b, a, n, True)):
        gap = -_overlap(box, other, axis)
        if gap > MAX_RETURN + EPS:
            return None
        if gap <= -0.02 + EPS:
            continue
        hi = box[axis + 3] <= other[axis] + 0.02 + EPS
        end = axis + 3 if hi else axis
        target = other[axis if hi else axis + 3]
        if limit:
            # Overlap at least a 25 mm strip of the cap without extending
            # around an unobserved outer corner.
            target += (1 if hi else -1) * min(0.025, other[axis + 3] - other[axis])
        move = (target - box[end]) * (1 if hi else -1)
        if move > MAX_RETURN + EPS:
            return None
        if move > EPS:
            result.append((key, end, target))
    if not result:
        return None
    test = [a[:6], b[:6]]
    for which, end, to in result:
        test[which][end] = to
    spans = [_overlap(*test, j) for j in (0, 1)]
    if min(spans) < -EPS or max(spans) < 0.02 - EPS:
        return None
    return result


def corner_edits(walls, planes, labels, slabs):
    """Collinear and perpendicular relations beyond the older one-axis seam search."""
    eligible = {}
    for key, b in walls.items():
        u = _axis(b)
        floor = _grounded(b, slabs)
        if (
            floor is not None
            and b[2] - floor <= 0.10
            and b[5] - floor >= 1.55
            and b[u + 3] - b[u] >= 0.28
            and 0.035 <= b[4 - u] - b[1 - u] <= 0.32
        ):
            eligible[key] = (b, floor)
    for (key, (a, z)), (other, (b, t)) in combinations(eligible.items(), 2):
        if abs(z - t) > 0.08 or _overlap(a, b, 2) < 1.4:
            continue
        u = _axis(a)
        n = 1 - u
        gaps = [-_overlap(a, b, j) for j in (0, 1)]
        if max(gaps) > MAX_RETURN + EPS or (max(gaps) <= EPS and min(gaps) < -EPS):
            continue
        # Ordinary one-ended seams are considered once by wallgraph.
        if min(gaps) <= -0.02 and max(gaps) <= 0.08 + EPS:
            continue
        if max(gaps) > 0.08 + EPS and not all(
            _wall_face(k, w, planes, labels) for k, w in ((key, a), (other, b))
        ):
            continue
        if _axis(b) == u:
            if max(abs(a[j] - b[j]) for j in (n, n + 3)) > 0.02 or gaps[u] <= EPS:
                continue
            end = u + 3 if a[u + 3] < b[u] else u
            yield [(key, end, b[u if end > 2 else u + 3], other)]
            continue
        options = []
        for first, second, keys in [(a, b, (key, other)), (b, a, (other, key))]:
            trial = _return(first, second)
            if trial:
                edits = [(keys[i], end, to, keys[1 - i]) for i, end, to in trial]
                options.append((sum(abs(walls[k][j] - to) for k, j, to, _ in edits), edits))
        if options:
            for _, edits in sorted(options):
                yield edits


def describe(scene, walls, graph):
    """Use uncut solids. A window or door frame cannot create fake fragments."""
    slabs = [b for _, b in _boxes(scene, {"floor"})]
    raised = []
    parallel = []
    for key, b in walls.items():
        z = _grounded(b, slabs)
        if z is None or b[2] - z <= 0.15 or b[5] - b[2] < 0.45:
            continue
        # Retain intentional lintels, windows and walls supported by another run.
        if any(
            abs(walls[k][5] - b[2]) < 0.02 and min(_overlap(walls[k], b, j) for j in (0, 1)) > 0.01
            for k in walls
            if k != key
        ):
            continue
        u = _axis(b)
        if any(
            int(o["axis"] == "y") == u
            and b[1 - u] - 0.08 <= o["center"][1 - u] <= b[4 - u] + 0.08
            and b[u] - o["width"] * 0.5 <= o["center"][u] <= b[u + 3] + o["width"] * 0.5
            and o["center"][2] + o["height"] >= b[2] - 0.08
            for o in scene.get("openings", ())
        ):
            continue
        raised.append(dict(key=key, xy=_edges(b), bottom=b[2], floor=z))
    for (ka, a), (kb, b) in combinations(walls.items(), 2):
        u = _axis(a)
        n = 1 - u
        if _axis(b) != u or _overlap(a, b, 2) < 0.65 or _overlap(a, b, u) < 0.55:
            continue
        offset = abs((a[n] + a[n + 3] - b[n] - b[n + 3]) / 2)
        if 0.025 <= offset <= 0.42 and _overlap(a, b, n) < 0.02:
            parallel.append(
                dict(
                    keys=[ka, kb],
                    axis="xy"[u],
                    offset=round(offset, 3),
                    shared_m=round(_overlap(a, b, u), 3),
                )
            )
    return dict(
        components=_islands(graph),
        raised=raised,
        parallel=sorted(parallel, key=lambda p: -p["shared_m"]),
    )


def preview(planes, eyes):
    """Compact candidate joins BEFORE the first draft. Never emit geometry here."""
    rows = []
    conflicts = []
    for a, b in combinations(planes.values(), 2):
        ua, ub = (int(p["axis"] == "y") for p in (a, b))
        if min(a["z_range_m"][1], b["z_range_m"][1]) - max(a["z_range_m"][0], b["z_range_m"][0]) < 0.65:
            continue
        if ua == ub:
            overlap = min(a["end"][ua], b["end"][ua]) - max(a["start"][ua], b["start"][ua])
            offset = abs(a["start"][1 - ua] - b["start"][1 - ua])
            if overlap >= 0.55 and offset <= 0.42:
                conflicts.append([a["id"], b["id"], round(offset, 3), round(overlap, 2)])
            continue
        xy = [0.0, 0.0]
        xy[ub] = a["start"][ub]
        xy[ua] = b["start"][ua]
        lengths = []
        for p, u in ((a, ua), (b, ub)):
            lengths.append(max(p["start"][u] - xy[u], xy[u] - p["end"][u], 0))
        if max(lengths) > 0.32:
            continue
        if all(
            min(abs(p[t][u] - xy[u]) for t in ("start", "end")) > 0.35 for p, u in ((a, ua), (b, ub))
        ):
            continue
        if _occupied([xy[0] - 0.07, xy[1] - 0.07, 0, xy[0] + 0.07, xy[1] + 0.07, 2.2], [], eyes):
            continue
        if any(
            any(
                op["start_m"] - 0.05 <= xy[u] - p["start"][u] <= op["end_m"] + 0.05
                for op in p.get("openings", [])
            )
            for p, u in ((a, ua), (b, ub))
        ):
            continue
        rows.append([a["id"], b["id"], xy, [round(d, 3) for d in lengths]])
    return dict(
        corners=sorted(rows, key=lambda a: sum(a[-1]))[:14],
        parallel=sorted(conflicts, key=lambda a: -a[-1])[:6],
        guide="Potential perpendicular faces [IDs,XY,distances beyond measured spans]. "
        "Check RGB, height and clear rays first. Parallel [IDs,offset,overlap] "
        "may be opposite faces, cabinets or duplicate scans. Never copy every plane as a wall.",
    )


def occlusion(original, package):
    """Project only newly occupied volume, then compare against actual old first hits.

    A prior foreground surface hides an addition. A depth miss supplies no
    support, but valid geometry behind a newly visible wall vetoes the edit.
    """
    from ..geometry import box_triangles
    from ..raster import render

    scan = original.scan
    xyz = np.concatenate([box_triangles(r["extension"]) for r in package])
    rgba = np.full((len(xyz), 4), 255, dtype="u1")
    ids = np.zeros(len(xyz), dtype="i4")
    for i in range(scan.n):
        _, z, _ = render(xyz, rgba, ids, scan.poses[i], scan.K[i], scan.width, scan.height)
        if not np.isfinite(z).any():
            continue
        ref = scan.z[i]
        early = scan.valid[i] & (z > 0) & (z < ref - 0.135)
        if not early.any():
            continue
        _, old, _ = original.render(i)
        bad = early & (old >= ref - 0.135)
        if bad.any():
            y, x = np.nonzero(bad)
            return dict(
                frame=i, pixels=len(x), bbox=[int(x.min()), int(y.min()), int(x.max()), int(y.max())]
            )
    return None
