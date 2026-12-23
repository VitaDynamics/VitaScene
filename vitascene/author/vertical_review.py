"""Read-only checks on wall sections. Never infer opaque geometry from a depth return."""

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .structure_compile import _edge
from .structure_survey import _crossings

# Clearance starts well above the floor. Also look above the nominal drawing height
# in gaps, where a suspended member may be the only measured part of a boundary.
_Z = np.arange(25, 326, 10) / 100
_HIT, _CLEAR, _FORE, _VERTICAL, _FLAT, _LIGHT, _DARK = (1, 2, 4, 8, 16, 32, 64)
_BASELINE = 0.50
_OPTIONS = {
    "upper_surface": ["lintel", "glass", "opening", "ceiling", "furniture", "unknown"],
    "upper_clear": ["low", "glass", "opening", "wall", "furniture", "unknown"],
    "opening_check": ["glass", "opening", "wall", "screen", "furniture", "unknown"],
    "unassigned_surface": ["wall", "glass", "screen", "furniture", "unknown"],
}


@dataclass(frozen=True)
class _Strip:
    u: int
    at: float
    face: float
    ends: tuple
    origin: str
    edge: str | None = None
    top: float = 0


def _extensions(guides):
    """Probe a guide's continuation to the nearest transverse return, even across free space."""
    tall = [p for p in guides.values() if p["z"][1] >= 1.6]
    for p in tall:
        u = int(p["axis"] == "y")
        at = p["a"][1 - u]
        for side, sign in (("a", -1), ("b", 1)):
            t = p[side][u]
            stops = [
                sign * (q["a"][u] - t)
                for q in tall
                if p["axis"] != q["axis"]
                and q["a"][1 - u] - 0.25 <= at <= q["b"][1 - u] + 0.25
                and sign * (q["a"][u] - t) >= 0.45
            ]
            if stops and min(stops) <= 6:
                yield u, at, p["observed_face"], sorted([t, t + sign * min(stops)]), "return"


def _uncovered(span, covered):
    a, b = span
    for x, y in sorted(covered, key=lambda p: p[0]):
        if a < x:
            yield a, min(b, x)
        a = max(a, y)
        if a >= b:
            return
    yield a, b


def _strips(doc, graph):
    blocked = []
    for data in doc.get("edges", []) + [dict(r, kind="wall") for r in doc.get("lintels", [])]:
        edge = _edge(data["id"], data, doc.get("height", 2.7))
        if edge.kind in ("open", "unknown", "limit") and not data.get("transferred_to"):
            continue
        # Reuse the depth tolerance on the near face. A slightly displaced scan
        # of a recessed pane or the far face is not a second missing boundary.
        blocked.append((edge.u, edge.at, edge.half + 0.135, edge.ends))
        if edge.kind != "wall" or "bottom" in data:
            continue
        holes = [sorted(h["span"]) for h in data.get("holes", ())]
        for a, b in _uncovered(edge.ends, holes):
            if b - a >= 0.45:
                yield _Strip(edge.u, edge.at, edge.at, (a, b), "solid", edge.key, edge.height)

    # A graph run cannot resurrect a host, wall opening, screen or existing lintel.
    rows = []
    for p in graph.get("runs", []):
        u = int(p["axis"] == "y")
        at = p["a"][1 - u]
        rows.append((u, at, p.get("observed_face", at), sorted([p["a"][u], p["b"][u]]), "run"))
    for u, at, face, span, origin in [*rows, *_extensions(graph.get("guides", {}))]:
        cover = [ends for axis, t, tol, ends in blocked if axis == u and abs(at - t) <= tol]
        for a, b in _uncovered(span, cover):
            if b - a >= 0.45:
                yield _Strip(u, at, face, (a, b), origin)
                blocked.append((u, at, 0.075, (a, b)))


def _grid(strip):
    a, b = strip.ends
    ticks = np.linspace(a, b, int(np.ceil((b - a) / 0.10)) + 1)
    pts = np.full((len(ticks) - 1, len(_Z), 3), float(strip.face))
    pts[:, :, strip.u] = ((ticks[1:] + ticks[:-1]) / 2)[:, None]
    pts[:, :, 2] = _Z
    return ticks, pts.reshape(-1, 3)


def _observe(scan, pts, normals):
    """One vote per view/cell using a static five-pixel cross. No invalid-depth votes."""
    state = np.zeros((len(scan.eyes), len(pts)), np.uint8)
    rays = scan.poses[:, :3, :3] @ np.linalg.inv(scan.K)
    for i, eye in enumerate(scan.eyes):
        delta = pts - eye
        r = np.linalg.norm(delta, axis=1)
        idx = np.flatnonzero((r <= 4.5) & (abs(delta[np.arange(len(pts)), normals]) >= 0.35 * r))
        cam = delta[idx] @ scan.poses[i, :3, :3]
        take = cam[:, 2] > 0.2
        cam, idx = cam[take], idx[take]
        uv = np.rint((cam @ scan.K[i].T)[:, :2] / cam[:, 2:]).astype(int)
        inside = (uv >= 2).all(1) & (uv < [scan.width - 2, scan.height - 2]).all(1)
        j = idx[inside]
        if not len(j):
            continue
        x = uv[inside, :1] + [0, 2, -2, 0, 0]
        y = uv[inside, 1:] + [0, 0, 0, 2, -2]
        depth = scan.z[i, y, x]
        valid = scan.valid[i, y, x] & (depth >= 0.25) & (depth <= 6)
        if getattr(scan, "dynamic", None) is not None:
            valid &= ~scan.dynamic[i, y, x].astype(bool)
        expected = cam[inside, 2:3]
        diff = depth - expected
        for flag, mask in (
            (_HIT, abs(diff) <= 0.135),
            (_CLEAR, diff > np.maximum(0.35, 0.10 * expected)),
            (_FORE, diff < -0.25),
        ):
            good = mask & valid
            state[i, j[good[:, 0] & (good.sum(1) >= 4)]] = flag
        h = (state[i, j] == _HIT) & valid.all(1)
        if not h.any():
            continue
        # An isolated ceiling hit above a through-ray is not evidence of a vertical member.
        xp, yp, d, j = x[h], y[h], depth[h], j[h]
        world = (np.stack([xp, yp, np.ones_like(xp)], axis=2) @ rays[i].T) * d[:, :, None]
        tangents = world[:, 1::2] - world[:, 2::2]
        n = np.cross(tangents[:, 0], tangents[:, 1])
        scale = np.linalg.norm(n, axis=1)
        usable = (scale > 1e-8) & (np.linalg.norm(tangents, axis=2).max(1) < 0.18)
        state[i, j[usable & (abs(n[:, 2]) >= 0.85 * scale)]] |= _FLAT
        state[i, j[usable & (abs(n[np.arange(len(j)), normals[j]]) >= 0.85 * scale)]] |= _VERTICAL
        # High-contrast repeated bands on a measured face can warrant a photo check
        # even when the depth predictor returned a smooth plane across glazing.
        if hasattr(scan, "photos") and (path := scan.photos / f"{i:04d}.jpg").is_file():
            with Image.open(path) as im:
                gray = np.asarray(im.convert("L"))
            lum = np.median(gray[yp, xp], axis=1)
            state[i, j[lum >= 205]] |= _LIGHT
            state[i, j[lum <= 130]] |= _DARK
    return state


def _paired(scan, state, flag):
    """Require the same cell and label from physically separated camera sites."""
    views, cell = np.nonzero(state & flag)
    mask = np.zeros(state.shape[1], bool)
    for axis in (0, 1):
        lo = np.full(len(mask), np.inf)
        hi = -lo
        value = scan.eyes[views, axis]
        np.minimum.at(lo, cell, value)
        np.maximum.at(hi, cell, value)
        mask |= hi - lo >= _BASELINE
    return mask.reshape(-1, len(_Z))


def _regions(mask, bridge=2):
    good = np.flatnonzero(mask)
    for run in np.split(good, 1 + np.flatnonzero(np.diff(good) > bridge + 1)):
        if len(run) >= 4 and len(run) * 2 >= run[-1] - run[0] + 1:
            yield int(run[0]), int(run[-1] + 1)


def _tests(strip, paired):
    hit, clear, fore, vertical, _, light, dark = paired
    # A contradictory cell is neither a safe opening nor a reliable surface.
    hit, clear = hit & ~clear, clear & ~hit
    if strip.edge:
        clear = clear & (_Z < strip.top)
        hit = hit & (_Z < strip.top)
    lower = _Z < 1.8
    high = _Z >= 2.05
    # Mid-height clearance alone also occurs above a low divider. Look for
    # through-rays below waist height before treating a whole column as open.
    free = ((clear & lower).sum(1) >= 3) & ((clear & (_Z < 1.0)).sum(1) >= 2)
    below = (hit & lower).sum(1) >= 2
    upper = hit & high
    for a, b in _regions(free & upper.any(1)):
        h = upper[a:b]
        if (h & vertical[a:b]).any(1).sum() >= 2:
            yield "upper_surface", a, b, h, _HIT, "high_hits_above_clearance"
    if not strip.edge:
        if strip.origin == "run":
            stable = below & (hit & (_Z >= 1.8)).any(1) & (clear.sum(1) < 3) & (hit & vertical).any(1)
            for a, b in _regions(stable):
                yield "unassigned_surface", a, b, hit[a:b], _HIT, "unmodelled_returns"
        return
    top = clear & (_Z >= 1.8)
    # Cabinets can hide part of the lower surface. Extend the *question* along
    # contiguous upper clearance but require actual lower hits within the span.
    low_occluded = (fore & lower).sum(1) >= 3
    for a, b in _regions((top.sum(1) >= 2) & (below | low_occluded) & ~free):
        if (below[a:b] & (top[a:b].sum(1) >= 2)).sum() >= 3:
            yield "upper_clear", a, b, top[a:b], _CLEAR, "clearance_above_returns"
    for a, b in _regions(free & ~upper.any(1)):
        yield "opening_check", a, b, clear[a:b], _CLEAR, "through_solid"
    bright = light & hit & (_Z >= 0.85)
    dim = dark & hit & (_Z >= 0.85)
    for a, b in _regions(bright.sum(1) >= 4, bridge=3):
        if (dim[a:b].sum(1) >= 3).sum() >= 2:
            yield "opening_check", a, b, bright[a:b], _LIGHT, "repeated_rgb_contrast"


def _views(scan, pts, state, patch, flag, context):
    target = patch.ravel()
    seen = (state[:, target] & flag) != 0
    ids = np.flatnonzero(seen.sum(1) >= 2)
    if len(ids) < 2:
        return []
    # Deliver an actual witness pair for this diagnosis, not just context frames.
    rows = seen[ids].astype(np.float32)
    common = rows @ rows.T
    sites = scan.eyes[ids, :2]
    independent = np.linalg.norm(sites[:, None] - sites[None, :], axis=2) >= _BASELINE
    score = common * independent
    if score.max() < 2:
        return []
    if context:
        # Prefer views that also show the other half of the apparent conflict.
        support, other = context
        overlap = ((state[:, support.ravel()][ids] & other) != 0).astype(np.float32)
        both = overlap @ overlap.T
        if (score[both >= 2] >= 2).any():
            score[both < 2] = 0
            score *= 1 + both / both.max()
    selected = list(np.unravel_index(score.argmax(), score.shape))
    views = []
    for i in ids[selected]:
        xy = pts[target][seen[i]] - scan.eyes[i]
        cam = xy @ scan.poses[i, :3, :3]
        uv = (cam @ scan.K[i].T)[:, :2] / cam[:, 2:]
        a, b = np.maximum(0, uv.min(0) - 8).astype(int)
        c, d = np.minimum([scan.width - 1, scan.height - 1], uv.max(0) + 8).astype(int)
        views.append(
            dict(
                frame=int(i),
                box=[int(a), int(b), int(c), int(d)],
                hit=int(np.count_nonzero(state[i] & _HIT)),
                through=int(np.count_nonzero(state[i] & _CLEAR)),
            )
        )
    return views


def _question(scan, strip, ticks, pts, state, paired, test):
    kind, a, b, patch, flag, trigger = test
    region = slice(a * len(_Z), b * len(_Z))
    h, c, f, v, flat, light, dark = [p[a:b] for p in paired]
    conflicted = h & c
    h, c = h & ~c, c & ~h
    context = {
        "upper_surface": (c & (_Z < 1.8), _CLEAR),
        "upper_clear": (h & (_Z < 1.8), _HIT),
        "repeated_rgb_contrast": (dark & h & (_Z >= 0.85), _DARK),
    }
    views = _views(
        scan, pts[region], state[:, region], patch, flag, context.get(kind, context.get(trigger))
    )
    if not views:
        return
    z = _Z[patch.any(0)]
    axis = "xy"[strip.u]
    span = ticks[[a, b]].round(3).tolist()
    evidence = dict(
        columns=b - a,
        sample_count=int(patch.sum()),
        hit=int(h.sum()),
        through=int(c.sum()),
        conflict=int(conflicted.sum()),
        foreground=int(f.sum()),
        vertical=int((v & h).sum()),
        horizontal=int((flat & h).sum()),
        below_hit=int(h[:, _Z < 1.8].sum()),
        below_clear=int(c[:, _Z < 1.8].sum()),
        above_hit=int(h[:, _Z >= 1.8].sum()),
        above_clear=int(c[:, _Z >= 1.8].sum()),
    )
    if trigger == "repeated_rgb_contrast":
        evidence.update(light=int((light & h).sum()), dark=int((dark & h).sum()))
    return dict(
        kind=kind,
        trigger=trigger,
        edge_id=strip.edge,
        origin=strip.origin,
        axis=axis,
        at=strip.at,
        face=strip.face,
        span=span,
        context_span=list(strip.ends),
        z=[float(z[0]), float(z[-1])],
        evidence=evidence,
        options=_OPTIONS[kind].copy(),
        walks=_crossings(scan, axis, strip.at, *span),
        views=views,
        frames=[v["frame"] for v in views],
        solid_views=sum(v["hit"] >= 3 for v in views),
        clear_views=sum(v["through"] >= 3 for v in views),
        probe=dict(upper=_Z[h.any(0) & (_Z >= 1.8)].tolist()),
    )


def vertical_review(survey, doc, graph):
    """Rank independent local RGB questions, leaving all decisions and wall geometry untouched."""
    scan = survey.static
    strips = list(_strips(doc, graph))
    counts = dict(strips=len(strips), solid=sum(bool(r.edge) for r in strips), candidates=0)
    if not strips:
        return dict(questions=[], all_questions=[], counts=counts)
    grids = [_grid(r) for r in strips]
    xyz = np.concatenate([pts for _, pts in grids])
    normals = np.repeat([1 - r.u for r in strips], [len(pts) for _, pts in grids])
    state = _observe(scan, xyz, normals)
    pairs = [
        _paired(scan, state, flag) for flag in (_HIT, _CLEAR, _FORE, _VERTICAL, _FLAT, _LIGHT, _DARK)
    ]
    questions = []
    offset = 0
    for strip, (ticks, pts) in zip(strips, grids, strict=True):
        n = len(ticks) - 1
        paired = [x[offset : offset + n] for x in pairs]
        votes = state[:, offset * len(_Z) : (offset + n) * len(_Z)]
        offset += n
        for test in _tests(strip, paired):
            q = _question(scan, strip, ticks, pts, votes, paired, test)
            if q:
                questions.append(q)
    # Rank contiguous physical coverage ahead of the raw number of vertical
    # samples. Otherwise a broad lintel loses to short, floor-height patches.
    questions.sort(
        key=lambda q: (q["origin"] == "run", -q["evidence"]["columns"], -q["evidence"]["sample_count"])
    )
    first = {}
    for q in questions:
        first.setdefault(q["trigger"], q)
    ordered = list(first.values()) + [q for q in questions if first[q["trigger"]] is not q]
    for j, q in enumerate(ordered, 1):
        q["id"] = f"V{j:03d}"
    counts["candidates"] = len(ordered)
    # Unassigned surfaces also have a separate plan review. Keep the strongest
    # such case, and spend remaining slots on distinct vertical contradictions.
    offered = [q for q in ordered if q["kind"] != "unassigned_surface" or first[q["trigger"]] is q]
    return dict(questions=offered[:5], all_questions=ordered, counts=counts)
