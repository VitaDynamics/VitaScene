"""Evidence-backed local plan alternatives for a conflicting ground-level placement.

Only the existing exterior slab outline can seed a proposal. Inferred support
under an occluder is recorded separately from floor directly seen in RGB-D.
These candidates still require whole-house *and* furnished-scene checks.
"""

from copy import deepcopy
from math import ceil, floor

import numpy as np

from ..floors import PITCH
from .observation_boundary import EPS, outline
from .scene_budget import budget_for
from .structure_compile import _edge, _flight, _floors
from .structure_floor import _cells, _column, _route_hits
from .structure_local import compile_reviewed
from .vertical_review import _CLEAR, _HIT, _VERTICAL, _Z, _observe, _paired


def _rect(u, lo, hi, a, b):
    v, w = sorted((a, b))
    return [round(float(x), 6) for x in ([v, lo, w, hi] if u else [lo, v, hi, w])]


def _enters(rect, bounds):
    # A virtual edge has zero width and still blocks expansion, except along the rim.
    return all(rect[i] < bounds[i + 2] - EPS and rect[i + 2] > bounds[i] + EPS for i in (0, 1))


def _footprint(item):
    x, y, _ = item["position"]
    w, d = item["size"][:2]
    if item["turn"] % 2:
        w, d = d, w
    return [x - w / 2, y - d / 2, x + w / 2, y + d / 2]


def _supported_side(doc, slabs, patch, u):
    """Require a full-width rim. A previous occlusion inference cannot seed another."""
    for side in (-1, 1):
        t = patch[u if side < 0 else u + 2]
        rim = _rect(u, min(t, t + side * PITCH), max(t, t + side * PITCH), patch[1 - u], patch[3 - u])
        if any(_enters(rim, _footprint(p)) for p in doc.get("support_witnesses", {}).values()):
            continue
        if any(
            all(b[i] <= rim[i] + EPS and b[i + 3] >= rim[i + 2] - EPS for i in (0, 1)) for b in slabs
        ):
            return True
    return False


def _lower_level(survey, doc, patch):
    """A stair flight or stable returns under the slab can indicate a real drop."""
    for r in doc.get("stairs", ()):
        if any(_enters(patch, b[:2] + b[3:5]) for b in _flight(r["id"], r)["boxes"]):
            return True
    points = np.asarray(getattr(survey, "points", [])).reshape(-1, 3)
    below = points[
        (points[:, 2] < -2 * PITCH)
        & (points[:, :2] >= patch[:2]).all(1)
        & (points[:, :2] <= patch[2:]).all(1)
    ]
    return len(np.unique(np.floor(below[:, :2] / PITCH), axis=0)) >= 4


def _seam(cells, u, at, sign, lo, hi):
    """Every column must be continuous from inside the original slab to the new area."""
    cols = range(ceil(lo / PITCH - 0.5 - EPS), floor(hi / PITCH - 0.5 + EPS) + 1)
    rows = [_column(cells, [], u, at, sign, i) for i in cols]
    depth = min(map(len, rows), default=0)
    if len(rows) < 3 or depth < 2:
        return None
    reach = min(r[depth - 1][0] for r in rows)
    refs = sorted({k for row in rows for _, pair in row[:depth] for k in pair})
    return reach, dict(floor_columns=len(cols), floor_rows=depth, floor_frames=refs)


def _tail(host, lo, hi):
    """Trim a free end only. Never cut a hole or its jamb or remove a whole host."""
    a, b = host.ends
    if abs(hi - b) <= PITCH and lo - a >= 0.35:
        new = lo
        side = 1
    elif abs(lo - a) <= PITCH and b - hi >= 0.35:
        new = hi
        side = 0
    else:
        return None
    for hole in host.data.get("holes", ()):
        if side and max(hole["span"]) > new - 0.05 or not side and min(hole["span"]) < new + 0.05:
            return None
    end = "a" if host.data["a"][host.u] == host.ends[side] else "b"
    return end, round(float(new), 6)


def _witness_pair(scan, mask, minimum, baseline, candidates):
    """Return cameras that support the same samples. Disjoint returns do not form a pair."""
    ids = np.asarray(
        [
            i
            for i in sorted(set(candidates))
            if 0 <= i < len(mask) and np.count_nonzero(mask[i]) >= minimum
        ],
        dtype=int,
    )
    if len(ids) < 2:
        return []
    eyes = scan.eyes[ids, :2]
    votes = mask[ids].reshape(len(ids), -1).astype(np.int32)
    scores = votes @ votes.T
    scores[np.linalg.norm(eyes[:, None] - eyes, axis=2) < baseline] = 0
    if scores.max() < minimum:
        return []
    return ids[list(np.unravel_index(scores.argmax(), scores.shape))].tolist()


def _profile(scan, item, u, sign, lo, hi, front, host):
    """Check the visible upright face and the separate band above the object."""
    n = 1 - u
    count = max(3, ceil((hi - lo) / PITCH))
    along = lo + (np.arange(count) + 0.5) * (hi - lo) / count
    height = item["position"][2] + item["size"][2]
    xyz = np.empty((count, len(_Z), 3))
    xyz[:, :, u] = along[:, None]
    xyz[:, :, n] = front
    xyz[:, :, 2] = _Z
    if host:
        xyz[:, _Z > height, n] = host.at
    points = xyz.reshape(-1, 3)
    state = _observe(scan, points, np.full(len(points), n))
    state[sign * (scan.eyes[:, n] - front) >= 0] = 0
    body = _Z <= height - 0.10
    upper = (_Z >= height + 0.10) & (_Z <= (host.height if host else height))
    hit, through, vertical = (_paired(scan, state, k) for k in (_HIT, _CLEAR, _VERTICAL))
    mask = hit & ~through & body
    seen = mask.sum(1) >= max(3, 0.60 * body.sum())
    contact = mask[:, :2].any(1)
    upright = (mask & vertical).sum(1) >= 2
    clear = (through & ~hit)[:, upper].sum(1) >= 2
    strong = (hit & ~through)[:, upper].sum(1) >= 2
    valid = int(np.sum(seen & contact & upright))
    views = state.reshape(len(state), count, -1)
    near = ((views & _HIT) > 0) & mask
    pair = _witness_pair(scan, near, max(6, 0.30 * count * body.sum()), 0.20, item.get("frames", ()))
    high = ((views & _CLEAR) > 0) & through & ~hit & upper
    clear_pair = _witness_pair(scan, high, 2, 0.50, range(len(state)))
    evidence = dict(
        face_columns=count,
        upright_contact_columns=valid,
        cited_pair=pair,
        clear_above_pair=clear_pair,
        clear_above_columns=int(clear.sum()),
        solid_above_columns=int(strong.sum()),
    )
    confirmed = bool(pair and valid >= 0.70 * count)
    contradicted = bool(confirmed and clear_pair and clear.sum() >= 0.65 * count and not strong.any())
    return confirmed, contradicted, evidence


def _at_seam(survey, doc, item, slabs, cells, edge, low, high):
    u, at, sign, start, stop = edge
    n = 1 - u
    lo, hi = max(start, low[u]), min(stop, high[u])
    front, back = (low[n], high[n]) if sign > 0 else (high[n], low[n])
    distance = sign * (back - at)
    gap = sign * (front - at)
    if hi - lo < 0.25 or hi - lo > 2.4 or not 0.05 <= distance <= 1.1 or gap > 0.25:
        return
    seam = _seam(cells, u, at, sign, lo, hi)
    if not seam:
        return
    reach, info = seam
    measured = min(distance, reach)
    patch = _rect(u, lo, hi, at, back)
    if _route_hits(survey.static.eyes, patch) or _lower_level(survey, doc, patch):
        return
    if any(_enters(patch, b[:2] + b[3:5]) for b in slabs):
        return
    host = None
    trim = None
    for e in doc["edges"]:
        p = _edge(e["id"], e, doc.get("height", 2.7))
        virtual = e["kind"] in ("open", "limit", "unknown")
        half = 0 if virtual else p.half
        bounds = _rect(p.u, *p.ends, p.at - half, p.at + half)
        on_seam = (
            p.u == u and abs(p.at - at) <= half + EPS and min(hi, p.ends[1]) - max(lo, p.ends[0]) > EPS
        )
        cross_joint = (
            not virtual
            and p.u == n
            and lo - EPS <= p.at <= hi + EPS
            and p.ends[0] - EPS <= at <= p.ends[1] + EPS
        )
        if cross_joint:
            return
        if not on_seam and not _enters(patch, bounds):
            continue
        if host or not on_seam or p.kind != "wall":
            return
        trim = _tail(p, lo, hi)
        if not trim:
            return
        host = p
    inferred = distance > measured + EPS
    if inferred and gap > measured + EPS:
        return
    if host or inferred:
        visible, open_above, profile = _profile(survey.static, item, u, sign, lo, hi, front, host)
        info.update(profile)
        if host and not open_above:
            return
        if inferred and not visible:
            return
    updated = deepcopy(doc)
    if host:
        end, t = trim
        change = next(e for e in updated["edges"] if e["id"] == host.key)
        change[end][u] = t
        change.pop("start_node" if end == "a" else "end_node", None)
        change.pop("plane", None)
        change.pop("run", None)
        info.update(wall=host.key, endpoint=end, trim_to=t)
    # For a hidden base require a second adjoining slab along its side.
    adjacent = _supported_side(doc, slabs, patch, u)
    info.update(
        patch=patch,
        measured_m=round(float(measured), 5),
        inferred_under_item_m=round(float(distance - measured), 5),
        side_slab=bool(adjacent),
    )
    candidate = deepcopy(updated)
    candidate["floors"].append(patch)
    eligible = not inferred or adjacent
    yield dict(
        kind="trim_end_floor" if host else "floor_support",
        doc=candidate,
        evidence=info,
        automatic=bool(eligible),
    )
    if host:
        yield dict(
            kind="trim_end",
            doc=updated,
            evidence={**info, "patch": None, "inferred_under_item_m": 0.0},
            automatic=True,
        )


def support_options(survey, doc, item):
    """Return independent, compilable plans. The caller must evaluate before applying one."""
    z = item["position"][2]
    if abs(z) > 0.04 or len(doc.get("floors", ())) >= budget_for(survey).floors:
        return []
    bounds = _footprint(item)
    low, high = bounds[:2], bounds[2:]
    slabs = _floors(doc["floors"])
    if all(
        any(b[0] <= i <= b[3] and b[1] <= j <= b[4] for b in slabs)
        for i in (low[0], high[0])
        for j in (low[1], high[1])
    ):
        return []
    cells = _cells(survey, slabs)
    out = []
    for edge in outline(slabs):
        for proposal in _at_seam(survey, doc, item, slabs, cells, edge, low, high):
            try:
                compile_reviewed(proposal["doc"])
            except ValueError:
                continue
            out.append(proposal)
    return out
