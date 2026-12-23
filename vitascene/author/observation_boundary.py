"""Read-only metric footprint review. A sensor limit is never a wall or a portal.

The caller supplies calibrated cameras and independently measured horizontal
cells. The review never edits the authored slab, visibility or occupancy map.
"""

from collections import deque
from itertools import groupby, pairwise

import numpy as np

from ..floors import PITCH, _contains
from ..portals import crossings
from ..section import aperture
from .wall_guard import shell
from .wall_review import _axis, _stable, _votes
from .wallgraph import _connections

EPS = 1e-6
HEIGHTS = np.array([0.30, 0.62, 0.94, 1.26, 1.58, 1.90, 2.22])


def outline(slabs):
    """Outer edges of the exact rectangle union, including disconnected islands."""
    if not slabs:
        return
    axes = [np.unique([b[j] for b in slabs for j in (i, i + 3)]) for i in (0, 1)]
    full = np.zeros(tuple(len(a) + 1 for a in axes), bool)
    for b in slabs:
        (x, X), (y, Y) = [np.searchsorted(a, [b[i], b[i + 3]]) + 1 for i, a in enumerate(axes)]
        full[x:X, y:Y] = True
    # Only the exterior can touch an outside edge. Courtyards and stair holes
    # require their own inspection and must not inherit this policy.
    outside = np.zeros_like(full)
    outside[0, 0] = True
    queue = deque([(0, 0)])
    while queue:
        x, y = queue.popleft()
        for i, j in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= i < len(full) and 0 <= j < full.shape[1] and not full[i, j] and not outside[i, j]:
                outside[i, j] = True
                queue.append((i, j))
    for u in (0, 1):
        n = 1 - u
        for sign in (-1, 1):
            boundary = full & np.roll(outside, -sign, axis=n)
            for row in np.flatnonzero(boundary.any(axis=u)):
                at = float(axes[n][row - (sign < 0)])
                line = np.take(boundary, row, axis=n)
                ends = np.flatnonzero(line[1:] != line[:-1])
                for i, j in ends.reshape(-1, 2):
                    yield u, at, sign, float(axes[u][i]), float(axes[u][j])


def _cut(edge, walls, holes):
    """Return spans with explicit geometry. Do not merge a jamb with a declared door."""
    u, at, sign, a, b = edge
    n = 1 - u
    covers = []
    for key, w in walls.items():
        gap = max(w[n] - at, at - w[n + 3], 0)
        if gap > 0.20 + EPS or (gap > EPS and _axis(w) != u):
            continue
        covers.append((w[u], w[u + 3], 1 if gap <= PITCH + EPS else 2, gap, key))
    for idx, op in enumerate(holes):
        if op["axis"] != "xy"[u]:
            continue
        r = aperture(op)
        if r[n] - PITCH <= at <= r[n + 3] + PITCH:
            covers.append((r[u], r[u + 3], 0, 0, f"openings/{idx}"))
    ends = sorted({a, b, *[x for r in covers for x in r[:2] if a < x < b]})
    for lo, hi in pairwise(ends):
        mid = (lo + hi) / 2
        best = min((r[2:] for r in covers if r[0] <= mid <= r[1]), default=(3, 0, None))
        rank, gap, ref = best
        yield dict(
            axis="xy"[u],
            at_m=at,
            span_m=[lo, hi],
            outward=sign,
            kind=("opening", "wall", "offset", None)[rank],
            wall=ref,
            offset_m=gap,
        )


def connected_floor(xy, slabs):
    """Four-neighbour support continuity only. It says nothing about walkability."""
    inside = np.zeros(len(xy), dtype=bool)
    for slab in slabs:
        inside |= _contains(xy, slab)
    linked = inside.copy()
    ij = np.rint((xy - xy.min(0)) / PITCH).astype(int) if len(xy) else []
    index = {tuple(p): k for k, p in enumerate(ij)}
    queue = deque(np.flatnonzero(inside))
    while queue:
        x, y = ij[queue.popleft()]
        for p in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            k = index.get(p)
            if k is not None and not linked[k]:
                linked[k] = True
                queue.append(k)
    return inside, linked


def _columns(edges, z):
    points = []
    normals = []
    for e in edges:
        u = int(e["axis"] == "y")
        a, b = e["span_m"]
        split = np.linspace(a, b, max(1, int(np.ceil((b - a) / PITCH))) + 1)
        grid = np.empty((len(split) - 1, len(HEIGHTS), 3))
        grid[:, :, u] = (split[1:] + split[:-1])[:, None] / 2
        grid[:, :, 1 - u] = e["at_m"]
        grid[:, :, 2] = z + HEIGHTS
        e["_split"] = split
        points.append(grid)
        normals.extend([1 - u] * (len(split) - 1) * len(HEIGHTS))
    if not points:
        return np.empty((0, len(HEIGHTS), 3)), np.empty(0, dtype=int)
    return np.concatenate(points), np.asarray(normals)


def _rays(scan, points, normals):
    xyz = points.reshape(-1, 3)
    air, hit = _votes(scan, xyz, normals, np.zeros(len(xyz)))
    # Cap Euclidean range too. A grazing ray can have a small camera Z.
    for j, eye in enumerate(scan.eyes):
        too_far = np.square(xyz - eye).sum(1) > 4**2
        air[j, too_far] = False
        hit[j, too_far] = False
    counts = air.sum(0) + hit.sum(0)

    def consensus(votes):
        return (_stable(votes, scan.eyes) & (votes.sum(0) >= 0.7 * counts)).reshape(len(points), -1)

    return (
        consensus(hit),
        consensus(air),
        hit.reshape(scan.n, len(points), -1),
        air.reshape(scan.n, len(points), -1),
    )


def _kind(h, f, crossed, inner, beyond, external, blocked):
    """Only an observed inner fringe can support a cutoff hypothesis."""
    if crossed:
        return "crossing"
    if beyond:
        return "floor_beyond"
    if f.sum() >= 2:
        return "through"
    if f.any():
        return "unknown"
    levels = HEIGHTS[h]
    if (
        len(levels) >= 3
        and levels[0] <= 0.94
        and levels[-1] >= 1.58
        and levels[-1] - levels[0] >= 0.94 - EPS
    ):
        return "candidate"
    if inner and not external and not h.any() and not blocked:
        return "limit"
    return "unknown"


def _views(scan, scores):
    refs = []
    for i in np.argsort(-scores, kind="stable"):
        if not scores[i] or len(refs) == 3:
            break
        if all(np.linalg.norm(scan.eyes[j] - scan.eyes[i]) >= 0.25 for j in refs):
            refs.append(int(i))
    return refs


def _inspect(e, z, scan, votes, offset, xy, inside, linked, witnesses):
    split = e.pop("_split")
    u = int(e["axis"] == "y")
    at = e["at_m"]
    along = xy[:, u]
    outward = (xy[:, 1 - u] - at) * e["outward"]
    steps = [c for c in crossings(scan.eyes, u, at, *e["span_m"]) if z + 0.05 < c["eye_z_m"] < z + 2.4]
    hit, free, hits, through = votes
    labels = []
    windows = []
    for j, (a, b) in enumerate(pairwise(split), offset):
        c = (a + b) / 2
        # A short tangent window reduces sensitivity to grid origin.
        band = abs(along - c) <= 0.135 + EPS
        inner = band & inside & (outward >= -0.27) & (outward <= 0)
        outer = band & ~inside & (outward > 0) & (outward <= 0.45)
        beyond = outer & linked & (outward >= 0.18)
        observed = inner.sum() >= 3 and np.any(inner & (outward >= -0.135))
        continues = beyond.sum() >= 3 and np.any(outer & linked & (outward < 0.135))
        track = [k for k in steps if a - EPS <= k["along_m"] <= b + EPS]
        # Seeing only a foreground obstruction is not evidence of a sensor limit.
        blocked = (
            _occluded(scan, u, at, c, z) if not e["kind"] and observed and not outer.any() else False
        )
        labels.append(
            e["kind"] or _kind(hit[j], free[j], track, observed, continues, outer.any(), blocked)
        )
        windows.append((inner, outer & linked, track))
    idx = 0
    for kind, run in groupby(labels):
        stop = idx + len(list(run))
        a, b = map(float, (split[idx], split[stop]))
        support, ext, track = zip(*windows[idx:stop], strict=True)
        support, ext = np.logical_or.reduce(support), np.logical_or.reduce(ext)
        sl = slice(offset + idx, offset + stop)
        scores = (through if kind == "through" else hits)[:, sl, :].sum((1, 2))
        if kind in ("floor_beyond", "limit"):
            ids = np.flatnonzero(ext if kind == "floor_beyond" else support)
            scores = np.bincount([j for k in ids for j in witnesses[k]], minlength=scan.n)
        frames = _views(scan, scores)
        if any(track):
            frames = next(t["frames"] for window in track for t in window)
        if (kind == "candidate" and b - a < 0.36 - EPS) or (kind == "limit" and b - a < 0.27 - EPS):
            kind = "unknown"
        yield dict(
            e,
            kind=kind,
            span_m=[a, b],
            frames=frames,
            inside=int(support.sum()),
            outside=int(ext.sum()),
            hit=int(hit[sl].sum()),
            free=int(free[sl].sum()),
        )
        idx = stop


def _occluded(scan, u, at, c, z):
    """Veto a cutoff if the edge at ankle or torso height has a stable foreground."""
    pts = (
        np.array([[c, at, z + 0.25], [c, at, z + 1.0]])
        if u == 0
        else np.array([[at, c, z + 0.25], [at, c, z + 1.0]])
    )
    rays = pts[None] - scan.eyes[:, None]
    cam = rays @ scan.poses[:, :3, :3]
    uv = cam @ scan.K.transpose(0, 2, 1)
    depth = cam[:, :, 2]
    pixels = np.rint(uv[:, :, :2] / np.maximum(depth[:, :, None], 0.2)).astype(int)
    x, y = pixels.transpose(2, 0, 1)
    ok = (
        (depth > 0.25)
        & (np.square(rays).sum(2) <= 16)
        & (x >= 0)
        & (x < scan.width)
        & (y >= 0)
        & (y < scan.height)
    )
    i, j = np.nonzero(ok)
    px = i, y[i, j], x[i, j]
    blocked = np.zeros_like(ok)
    blocked[i, j] = scan.valid[px] & (scan.z[px] < depth[i, j] - 0.135)
    return bool(_stable(blocked, scan.eyes).any())


def review(scene, scan, slabs, ground):
    """Inspect one slab union. Caller supplies observations at this level only."""
    if not slabs:
        return []
    z = float(slabs[0][5])
    if any(abs(b[5] - z) > EPS for b in slabs):
        raise ValueError("Inspect one floor elevation at a time")
    walls = {k: b for k, b in shell(scene).items() if b[2] <= z + 0.15 and b[5] >= z + 1.6}
    holes = [
        o
        for o in scene.get("openings", ())
        if z + 0.2 < o["center"][2] + o["height"] and o["center"][2] < z + 2.35
    ]
    edges = [e for side in outline(slabs) for e in _cut(side, walls, holes)]
    xy, witnesses = ground
    inside, linked = connected_floor(xy, slabs)
    pts, normals = _columns(edges, z)
    votes = _rays(scan, pts, normals) if len(pts) else None
    rows = []
    offset = 0
    for e in edges:
        count = len(e["_split"]) - 1
        rows.extend(_inspect(e, z, scan, votes, offset, xy, inside, linked, witnesses))
        offset += count
    for r in rows:
        r["length_m"] = r["span_m"][1] - r["span_m"][0]
    return rows


def detached(scene, scan, slabs, xy):
    """Presentation candidates only. Preserve everything in first person and exports."""
    walls = shell(scene)
    if not slabs:
        return []
    z = slabs[0][5]
    inside, linked = connected_floor(xy, slabs)
    result = []

    def gap(a, b):
        return float(np.hypot(*(max(a[i] - b[i + 3], b[i] - a[i + 3], 0) for i in (0, 1))))

    fixtures = [aperture(o) for o in scene.get("openings", ())]
    for g in scene["objects"]:
        if g["role"] in ("floor", "wall", "ceiling"):
            continue
        fixtures.extend(x[:6] for x in g.get("boxes", ()))
        for item in g.get("items", ()):
            x, y, base, w, d, h, turn = item[1:8]
            if turn % 2:
                w, d = d, w
            fixtures.append([x - w / 2, y - d / 2, base, x + w / 2, y + d / 2, base + h])
    for key, neighbors in _connections(walls).items():
        b = walls[key]
        if neighbors or abs(b[2] - z) > 0.15 or b[5] - z < 1.6:
            continue
        distance = min(gap(b, f) for f in slabs)
        if distance <= 0.50:
            continue
        if any(gap(b, r) <= 0.15 and r[2] < b[5] and r[5] > b[2] for r in fixtures):
            continue
        if any(
            abs(r["seed"][2] - z) < 0.25 and gap(b, r["seed"] * 2) < 0.5 for r in scene.get("rooms", ())
        ):
            continue

        def separation(pts, b=b):
            return np.linalg.norm(np.maximum(b[:2] - pts[:, :2], pts[:, :2] - b[3:5]).clip(0), axis=1)

        eyes = scan.eyes[(scan.eyes[:, 2] > z) & (scan.eyes[:, 2] < b[5])]
        if not len(eyes) or separation(eyes).min() <= 0.5:
            continue
        close = separation(xy) <= 1.2
        connected = int((close & linked & ~inside).sum())
        action = "review_floor" if connected or separation(eyes).min() <= 2.0 else "collapse"
        result.append(dict(key=key, action=action, floor_gap_m=distance, connected=connected))
    return result
