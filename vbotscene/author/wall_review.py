"""Independent, read-only checks of the submitted walls in calibrated scan space.

Evidence is local. A short free interval can matter even on a well supported wall.
Missing depth, foreground objects and grazing views never vote for free space.
All distances are metres, all spans are absolute along the named world axis.
"""

from collections import defaultdict

import numpy as np

from ..floorplan import _levels, _partition
from ..section import aperture
from .shell import shell_warnings


def _boxes(scene, roles):
    for group in scene["objects"]:
        if group["role"] in roles:
            for j, box in enumerate(group.get("boxes", ())):
                yield f"{group['id']}/boxes/{j}", box[:6]


def _axis(b):
    return int(b[4] - b[1] > b[3] - b[0])


def _grid(b, pieces):
    """Sample the uncut centre plane but evaluate air only inside compiled solids."""
    u = _axis(b)
    n = 1 - u
    edges = np.linspace(b[u], b[u + 3], min(160, int(np.ceil((b[u + 3] - b[u]) / 0.09))) + 1)
    upper = min(b[5], b[2] + 2.4)
    h = np.linspace(b[2], upper, max(1, int(np.ceil((upper - b[2]) / 0.18))) + 1)
    points = np.empty((len(edges) - 1, len(h) - 1, 3))
    points[:, :, u] = ((edges[:-1] + edges[1:]) / 2)[:, None]
    points[:, :, n] = (b[n] + b[n + 3]) / 2
    points[:, :, 2] = (h[:-1] + h[1:]) / 2
    solid = np.zeros(points.shape[:2], bool)
    for piece in pieces:
        solid |= ((points >= piece[:3]) & (points <= piece[3:6])).all(axis=-1)
    return edges, points, solid


def _votes(s, points, normal, half):
    """Project all sampled walls together. Depth is camera Z, not ray length."""
    through = np.zeros((s.n, len(points)), bool)
    surface = np.zeros_like(through)
    rows = np.arange(len(points))
    for i, eye in enumerate(s.eyes):
        offset = points - eye
        cam = offset @ s.poses[i, :3, :3]
        dist = abs(offset[rows, normal])
        ok = (cam[:, 2] > 0.2) & (dist > half) & (dist > 0.40 * np.linalg.norm(offset, axis=1))
        j = np.flatnonzero(ok)
        uv = np.rint((cam[j] @ s.K[i].T)[:, :2] / cam[j, 2:3]).astype(int)
        keep = (uv >= 2).all(1) & (uv < [s.width - 2, s.height - 2]).all(1)
        x, y = uv[keep].T
        j = j[keep]
        ref = s.z[i, y, x]
        valid = s.valid[i, y, x] & (ref >= 0.25) & (ref <= 6)
        centre = cam[j, 2]
        near = centre * (1 - half[j] / dist[j])
        through[i, j] = valid & (ref - centre > np.maximum(0.25, 0.10 * ref))
        surface[i, j] = valid & (abs(ref - near) <= 0.135)
    return through, surface


def _stable(mask, eyes):
    """Three observations with at least 50 cm camera separation on one axis."""
    diverse = np.zeros(mask.shape[1], bool)
    for axis in eyes.T:
        lo = np.where(mask, axis[:, None], np.inf).min(0)
        hi = np.where(mask, axis[:, None], -np.inf).max(0)
        diverse |= hi - lo >= 0.50
    return diverse & (mask.sum(0) >= 3)


def _frames(scan, first, other, seen):
    """Strongest local contradiction, then a witness preferably from another side."""
    if not first.any():
        return []
    a = int(first.argmax())
    score = (other if other.any() else first).astype(float)
    score[a] = 0
    if not score.any():
        score = first.astype(float)
        score[a] = 0
    if not score.any():
        return [a]
    score *= 1 + np.minimum(1, np.linalg.norm(scan.eyes - scan.eyes[a], axis=1))
    score *= [1 if i in seen else 1.2 for i in range(scan.n)]
    frames = [a, int(score.argmax())]
    # Preserve local evidence when no additional photos can be opened.
    # A previously seen view must support the same issue to be a fallback.
    if not set(frames).intersection(seen):
        available = [i for i in sorted(seen) if first[i] > 0]
        if available:
            frames.append(int(max(available, key=lambda i: first[i])))
    return frames


def _runs(mask):
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return bounds.reshape(-1, 2)


def _span(edges, start, end):
    return edges[[start, end]].round(3).tolist()


def _inspect(view, seen, walls, issues):
    if not walls:
        return []
    pieces = defaultdict(list)
    for key, piece in _boxes(view.scene, {"wall"}):
        pieces[view.wall_sources.get(key, key)].append(piece)
    grids = [_grid(b, pieces[key]) for key, b in walls.items()]
    sizes = [solid.size for _, _, solid in grids]
    normals = [1 - _axis(b) for b in walls.values()]
    half = [(b[n + 3] - b[n]) / 2 for b, n in zip(walls.values(), normals, strict=True)]
    points = np.concatenate([p.reshape(-1, 3) for _, p, _ in grids])
    s = view.scan
    free, hit = _votes(s, points, np.repeat(normals, sizes), np.repeat(half, sizes))
    evidence = getattr(view, "object_evidence", None)
    ids = {key: j for j, key in enumerate(evidence.keys)} if evidence is not None else {}
    records, offset = [], 0
    for (key, b), (edges, _, solid) in zip(walls.items(), grids, strict=True):
        sl = slice(offset, offset + solid.size)
        offset += solid.size
        a, h = free[:, sl], hit[:, sl]
        total = a.sum(0) + h.sum(0)
        air = solid & (_stable(a, s.eyes) & (a.sum(0) >= 0.7 * total)).reshape(solid.shape)
        supported = solid & (_stable(h, s.eyes) & (h.sum(0) >= 0.7 * total)).reshape(solid.shape)
        axis = "xy"[_axis(b)]
        row = dict(
            key=key,
            axis=axis,
            span_m=_span(edges, 0, -1),
            neighbors=view.network["adjacency"].get(key, []),
            candidates=[],
            solid=int(solid.sum()),
            supported=int(supported.sum()),
            free=int(air.sum()),
            unknown=int((solid & ~air & ~supported).sum()),
            conflicts=[],
        )
        records.append(row)
        # At least ~0.5 m in height, not a stray near-floor ray.
        clear = (air.sum(1) >= 3) & (air.sum(1) >= 2 * supported.sum(1))
        for left, right in _runs(clear):
            width = edges[right] - edges[left]
            if width < 0.24:
                continue
            region = air.copy()
            region[:left] = region[right:] = False
            votes = a[:, region.ravel()].sum(1)
            frames = _frames(s, votes, h[:, region.ravel()].sum(1), seen)
            span = _span(edges, left, right)
            end = left == 0 or right == len(clear)
            reason = "Rays pass through wall end" if end else "Rays pass through wall interior"
            reason += ", verify extent, glass or doorway"
            # An exposed end can obscure an adjoining doorway even on a long wall.
            risk = min(92, 70 + 8 * int(end) + int(10 * width + 20 * region.sum() / region.size))
            row["conflicts"].append(dict(span_m=span, frames=frames, views=int((votes > 0).sum())))
            issues.append(dict(key=key, reason=reason, risk=risk, axis=axis, span_m=span, frames=frames))
        if key not in ids:
            continue
        # The closest wall can dominate an image even when its centre is too
        # near for the above grid. Include first hits, including side faces.
        j = ids[key]
        summary = evidence.summary(j)
        row["first_hit"] = summary
        area, early, aligned = evidence.counts[:, j].T
        bad = (area >= evidence.minimum) & (early >= 0.6 * area)
        peak = float(early[bad].max(initial=0)) / (s.height * s.width)
        if bad.sum() < 3 or summary["baseline_m"] < 0.35 or peak < 0.05:
            continue
        possible_leaf = 0.5 <= edges[-1] - edges[0] <= 1.25 and b[5] - b[2] >= 1.7
        reason = (
            "Mixed short panel, check possible door leaf from both sides"
            if possible_leaf and summary["support_views"]
            else "Wall occludes measured free space, check placement and openings"
        )
        frames = _frames(s, early * bad, aligned * (aligned >= 0.6 * area), seen)
        issues.append(
            dict(
                key=key,
                reason=reason,
                risk=min(97, 68 + int(peak * 90)),
                frames=frames,
                peak_image_fraction=round(peak, 3),
            )
        )
    return records


def _structure(view, walls, issues):
    """Use the exporter's closed-door partition, then link regions by usable portals."""
    scene = view.original
    network = view.network
    for cross in shell_warnings(scene, view.scan.eyes)["wall_crossings"]:
        issues.append(
            dict(
                key=cross["wall"],
                reason="Camera crosses solid wall, verify doorway",
                frames=cross["frames"],
                risk=100,
            )
        )
    for joint in network["joints"]:
        if joint.get("splits_plan"):
            issues.append(
                dict(
                    key=joint["wall"],
                    reason=f"Small gap to {joint['neighbor']} merges rooms",
                    frames=[],
                    risk=60,
                )
            )
    links, regions = [], []
    approaches = {a["index"]: a for a in network["approaches"]}
    for i, floors in enumerate(_levels(scene), 1):
        level = _partition(scene, floors, i, [], [], eyes=view.scan.eyes)
        spaces = level["spaces"]
        regions.extend(s["id"] for s in spaces)
        for op in level["openings"]:
            j = op["index"]
            if j not in approaches:
                continue
            a = approaches[j]
            n = int(op["axis"] == "x")
            box = op["bounds"]
            sides = []
            for side in (0, 1):
                point = [(box[k] + box[k + 2]) / 2 for k in (0, 1)]
                point[n] = box[n + 2 * side] + (0.06 if side else -0.06)
                x, y = point
                sides.append(
                    next(
                        (
                            sp["id"]
                            for sp in spaces
                            for left, bottom, right, top in sp["rectangles_xy"]
                            if left <= x <= right and bottom <= y <= top
                        ),
                        None,
                    )
                )
            links.append(dict(opening=j, sides=sides, hosted=op["hosted"], blocked=a["blocking"]))
            if a["blocking"]:
                for key in a["source_walls"]:
                    if key in walls:
                        issues.append(
                            dict(
                                key=key,
                                reason=f"Wall restricts opening {j}, verify jambs",
                                frames=[],
                                risk=85,
                            )
                        )
    return dict(
        regions=regions, portals=links, approaches=network["approaches"], joints=network["joints"]
    )


def _omissions(scene, records, candidates, issues):
    """Test actual uncovered intervals, allowing for wall splits and non-wall surfaces."""
    records = {row["key"]: row for row in records}
    solids = list(_boxes(scene, {"wall", "door", "other", "furniture"}))
    solids.extend((None, aperture(op)) for op in scene.get("openings", ()))
    for candidate in candidates:
        u = int(candidate["axis"] == "y")
        n = 1 - u
        k = candidate["id"]
        lo, hi = sorted((candidate["start"][u], candidate["end"][u]))
        centre = candidate["start"][n]
        edges = np.linspace(lo, hi, min(500, int(np.ceil((hi - lo) / 0.09))) + 1)
        along = (edges[:-1] + edges[1:]) / 2
        explained = np.zeros(len(along), bool)
        for gap in candidate.get("openings", ()):
            explained |= (lo + gap["start_m"] <= along) & (along <= lo + gap["end_m"])
        for key, b in solids:
            if b[5] - b[2] < 1.15 or not b[n] - 0.18 <= centre <= b[n + 3] + 0.18:
                continue
            match = (b[u] <= along) & (along <= b[u + 3])
            explained |= match
            if key in records and _axis(b) == u and match.any():
                records[key]["candidates"].append(k)
        frames = list(dict.fromkeys(map(int, candidate["reference_frames"])))
        heights = candidate["height_support"]
        if len(frames) < 2 or sum((h or 0) >= 0.25 for h in heights) < 3:
            continue
        for a, b in _runs(~explained):
            if edges[b] - edges[a] >= 0.85:
                issues.append(
                    dict(
                        key=k,
                        reason="Unexplained upright surface, check cabinet, glass or wall",
                        axis=candidate["axis"],
                        span_m=_span(edges, a, b),
                        frames=frames[:2],
                        risk=55,
                    )
                )


def review_walls(view, candidates, *, seen=()):
    """Rank local checks without editing geometry or treating candidates as required walls."""
    walls = dict(_boxes(view.original, {"wall"}))
    issues = []
    records = _inspect(view, set(seen), walls, issues)
    structure = _structure(view, walls, issues)
    _omissions(view.original, records, candidates, issues)
    issues.sort(key=lambda x: -x["risk"])
    summary = dict(
        walls=len(records),
        regions=len(structure["regions"]),
        issues=len(issues),
        priority=sum(i["risk"] >= 70 for i in issues),
        unexplained=sum(i["key"] not in walls for i in issues),
    )
    return dict(summary=summary, walls=records, structure=structure, issues=issues)


def brief_review(report):
    """Keep one actionable example per component in the model's initial feedback."""
    top = {}
    for issue in report["issues"]:
        if issue["frames"]:
            top.setdefault(issue["key"], issue)
    for issue in report["issues"]:
        top.setdefault(issue["key"], issue)
    return dict(summary=report["summary"], issues=list(top.values())[:4])
