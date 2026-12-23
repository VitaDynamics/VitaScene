"""Compile a single-storey boundary draft to VitaScene's editable, *uncut* layout.

One physical edge owns one wall group. All spans are absolute coordinates.
The shared prepare() stage partitions intersecting solids and generates frames
once for the contact audit, the full mesh and its cutaway. Plan extraction uses
the same uncut hosts. Never infer a wall from a floor edge or a room seed.
"""

import math
import re
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from ..floors import _rectangles
from ..joinery import EPS, _overlap, _without
from ..section import _frame, aperture
from ..stairs import flight_boxes
from .hosted import resolve_glazing
from .protocol import validate_openings, validate_scene

_VOID = {"open", "limit", "unknown"}
_END_GAP = 0.04  # Match small drafting errors, not arbitrary breaks in support.
_WALL = "#DBDCD7"
_BASE = "#A39585"


def _metric(v, label, lo=-10000, hi=10000):
    if type(v) not in (int, float) or not lo <= v <= hi:
        raise ValueError(f"{label} needs a finite number in [{lo}, {hi}] metres")
    return round(float(v), 6)


def _coord(v, label, size=2):
    if not isinstance(v, (list, tuple)) or len(v) != size:
        raise ValueError(f"{label} needs {size} metric coordinates")
    return [_metric(a, label) for a in v]


def _records(seq, name, maximum):
    if not isinstance(seq, list) or len(seq) > maximum:
        raise ValueError(f"{name} must be an array of up to {maximum} entries")
    return seq


def _named(seq, name):
    keys = set()
    for i, row in enumerate(_records(seq, name, 256)):
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError(f"{name}[{i}].id must use letters, digits, '_' or '-'")
        if key in keys:
            raise ValueError(f"{name}[{i}].id duplicates {key}. Give each a unique ID")
        keys.add(key)
        yield key, row


def _tiles(rects):
    """Disjoint exact union on the coordinate grid, preserving interior voids."""
    x, y = [np.unique([v for r in rects for v in r[axis::2]]) for axis in (0, 1)]
    mask = np.zeros((len(x) - 1, len(y) - 1), bool)
    for left, b, r, t in rects:
        i, j = np.searchsorted(x, [left, r])
        k, m = np.searchsorted(y, [b, t])
        mask[i:j, k:m] = True
    yield from _rectangles(mask, x, y)


def _floors(seq):
    rects = []
    for i, r in enumerate(_records(seq, "floors", 128)):
        a, b, c, d = _coord(r, f"floors[{i}]", 4)
        if abs(a - c) < EPS or abs(b - d) < EPS:
            raise ValueError(f"floors[{i}] needs nonzero [xmin,ymin,xmax,ymax]")
        rects.append((min(a, c), min(b, d), max(a, c), max(b, d)))
    if not rects:
        raise ValueError("floors needs at least one supported [xmin,ymin,xmax,ymax]")
    return [[a, b, -0.12, c, d, 0.0, _BASE] for a, b, c, d in _tiles(rects)]


@dataclass
class _Edge:
    key: str
    data: dict
    kind: str
    u: int
    at: float
    half: float
    height: float
    ends: list

    def box(self, lo, hi, z, top, paint=_WALL):
        a, b = round(self.at - self.half, 6), round(self.at + self.half, 6)
        return [a, lo, z, b, hi, top, paint] if self.u else [lo, a, z, hi, b, top, paint]


def _edge(key, row, height):
    kind = row.get("kind")
    if kind not in ("wall", "glass", "screen", "low", "passage", "open", "limit", "unknown"):
        raise ValueError(
            f"{key}.kind must describe a wall, glass, screen, low, passage, open, limit or unknown"
        )
    a, b = (_coord(row.get(i), key + "." + i) for i in ("a", "b"))
    dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
    u = int(dy > dx)
    if max(dx, dy) < 0.02 or (kind not in _VOID and min(dx, dy) > min(0.12, 0.2 * max(dx, dy)) + EPS):
        raise ValueError(
            f"{key} needs distinct X or Y aligned endpoints. Split a real dogleg at its corner"
        )
    if row.get("holes") and kind not in ("wall", "glass", "low"):
        raise ValueError(f"{key} cannot host holes on {kind}. Use wall with the actual opening spans")
    h = 1.05 if kind == "low" else height
    top = _metric(row.get("height", h), key + ".height", 0.45 if kind == "screen" else 0.05, 30)
    half = _metric(row.get("thickness", 0.12), key + ".thickness", 0.02, 2) / 2
    return _Edge(key, row, kind, u, (a[1 - u] + b[1 - u]) / 2, half, top, sorted([a[u], b[u]]))


def _end(p, q):
    # A near terminal can meet either face of the cross-wall. A through
    # intersection has no terminal to move, and is split by native joinery.
    i = min((0, 1), key=lambda i: abs(p.ends[i] - q.at))
    if abs(p.ends[i] - q.at) <= q.half + _END_GAP + EPS:
        return i
    return None


def _join(physical, voids):
    """Resolve tiny endpoint seams together, independent of input ordering."""
    candidates = {}
    overlaps = []

    def propose(p, i, t, priority):
        a, b = sorted((p.ends[i], t))
        if any(
            v.u == p.u
            and abs(v.at - p.at) < p.half + EPS
            and min(b, v.ends[1]) - max(a, v.ends[0]) > EPS
            for v in voids
        ):
            return
        # A stated seam between contiguous parallel runs outranks a corner.
        tag = (p.key, i)
        score = (priority, abs(p.ends[i] - t), round(t, 6))
        candidates[tag] = min(candidates.get(tag, score), score)

    for p, q in combinations(physical, 2):
        if p.u == q.u:
            if abs(p.at - q.at) >= p.half + q.half - EPS:
                continue
            if p.ends[0] > q.ends[0]:
                p, q = q, p
            gap = q.ends[0] - p.ends[1]
            if gap < -0.09 - EPS or q.ends[1] <= p.ends[1]:
                overlaps.append(f"{p.key} overlaps parallel {q.key}")
                continue
            if gap <= _END_GAP + EPS and abs(p.at - q.at) <= 0.04 + EPS:
                middle = (p.ends[1] + q.ends[0]) / 2
                propose(p, 1, middle, 0)
                propose(q, 0, middle, 0)
            continue
        if any(
            r.ends[0] - s.half - _END_GAP - EPS > s.at or r.ends[1] + s.half + _END_GAP + EPS < s.at
            for r, s in ((p, q), (q, p))
        ):
            continue
        i, j = _end(p, q), _end(q, p)
        if i is j is None:
            continue

        # At L corners run the longer solid to the outside. At T nodes clip
        # the stem to the near face of the through run. The latter may be glass.
        def priority(r):
            return (r.kind == "wall", r.kind != "screen", r.ends[1] - r.ends[0], r.key)

        through = i is None or (j is not None and priority(p) > priority(q))
        if i is not None:
            propose(p, i, q.at + (2 * i - 1) * q.half * (1 if through else -1), 1)
        if j is not None:
            propose(q, j, p.at + (2 * j - 1) * p.half * (-1 if through else 1), 1)
    if overlaps:
        more = f" (+{len(overlaps) - 12} more)" if len(overlaps) > 12 else ""
        raise ValueError(
            " | ".join(overlaps[:12]) + more + ". Use one host with holes or separate layers"
        )
    for p in physical:
        new = [candidates.get((p.key, i), (0, 0, x))[2] for i, x in enumerate(p.ends)]
        if new[1] - new[0] >= 0.02 - EPS:
            p.ends = new


def edge_diagnostics(doc):
    """Collect independent drafting errors without compiling or admitting an invalid draft."""
    edges = []
    issues = []
    for row in doc["edges"]:
        if not all(k in row for k in ("a", "b", "kind")):
            continue
        try:
            edge = _edge(row["id"], row, doc.get("height", 2.7))
        except ValueError as exc:
            issues.append(str(exc))
            continue
        if edge.kind not in _VOID:
            edges.append(edge)
    try:
        _join(edges, [])
    except ValueError as exc:
        issues.append(str(exc))
    return issues[:12]


def _frames(p, hole):
    ids = hole.get("frames") or p.data.get("frames")
    if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError(f"{p.key} glass requires frames with at least one observed frame ID")
    return list(dict.fromkeys(ids))[:6]


@dataclass
class _Hole:
    kind: str
    lo: float
    hi: float
    bottom: float
    top: float
    data: dict

    def rect(self):
        return [self.lo, self.bottom, 0, self.hi, self.top, 1]


def _hole(p, h, label, *, joined=True):
    if not isinstance(h, dict) or h.get("kind") not in ("door", "passage", "window", "glass", "glazing"):
        raise ValueError(f"{label}.kind must be door, passage, window or glass")
    lo, hi = sorted(_coord(h.get("span"), label + ".span"))
    a, b = p.ends if joined else (lo, hi)
    if lo < a - 0.09 - EPS or hi > b + 0.09 + EPS or min(b, hi) - max(a, lo) < 0.02:
        raise ValueError(
            f"{label}.span must be an absolute {'xy'[p.u].upper()} interval inside [{a:g},{b:g}]"
        )
    kind = h["kind"]
    if kind == "glass":
        kind = "glazing"
    base = _metric(h.get("sill", 0.85 if kind == "window" else 0), label + ".sill", 0, p.height)
    if kind in ("door", "passage") and base > 0:
        raise ValueError(f"{label}.sill must be zero for a walkable {kind}")
    default = p.height if kind == "glazing" else min(2.1, p.height)
    top = _metric(h.get("top", default), label + ".top", 0, p.height + 0.04)
    if min(top, p.height) - base < 0.02:
        raise ValueError(f"{label}.top must exceed sill {base:g} m and fit height {p.height:g} m")
    return _Hole(kind, max(a, lo), min(b, hi), base, min(p.height, top), h)


def _glass_joints(p, physical):
    """At an X joint retain a post on the crossing, without touching explicit holes."""
    for q in physical:
        if q.u != p.u and q.ends[0] + EPS < p.at < q.ends[1] - EPS:
            yield [q.at - q.half, 0, 0, q.at + q.half, min(q.height, p.height), 1]


def _holes(p):
    raw = _records(p.data.get("holes", []), p.key + ".holes", 64)
    if p.kind == "passage":
        raw = [dict(kind="passage", span=p.ends, top=p.data.get("top", min(p.height, 2.1)))]
    holes = [_hole(p, h, f"{p.key}.holes[{i}]") for i, h in enumerate(raw)]
    for (i, a), (j, b) in combinations(enumerate(holes), 2):
        if min(a.hi, b.hi) > max(a.lo, b.lo) + EPS and min(a.top, b.top) > max(a.bottom, b.bottom) + EPS:
            raise ValueError(
                f"{p.key}.holes[{i}] and [{j}] overlap. Use disjoint horizontal or vertical spans"
            )
    return holes


def _walkways(p, holes):
    for h in holes:
        if h.kind in ("door", "passage"):
            xy = [(h.lo + h.hi) / 2, p.at]
            if p.u:
                xy.reverse()
            yield dict(
                wall=p.key,
                box=0,
                kind=h.kind,
                axis="xy"[p.u],
                center=xy + [0.0],
                depth=2 * p.half,
                width=h.hi - h.lo,
                height=h.top,
            )


def _panes(p, holes, physical, frames):
    # Rebates of door surrounds can extend into a neighbouring glass host,
    # even at a T junction. Reserve the full frame without narrowing the door.
    trims = []
    u, n = p.u, 1 - p.u
    for foot, _, head in frames:
        if foot[n] < p.at + p.half - EPS and head[n + 3] > p.at - p.half + EPS:
            trims.append([foot[u], foot[2], 0, head[u + 3], head[5], 1])
    if p.kind == "glass":
        # Glass surrounds the door(s) only where an entire glazed edge was requested.
        avoid = trims + [h.rect() for h in holes if h.kind != "door"] + list(_glass_joints(p, physical))
        outside = _without([p.ends[0], 0, 0, p.ends[1], p.height, 1], avoid)
        holes.extend(_Hole("glazing", a, c, b, d, {}) for a, b, _, c, d, _ in outside)
    for h in holes:
        if h.kind in ("door", "passage"):
            continue
        panels = [b for b in _without(h.rect(), trims) if min(b[3] - b[0], b[4] - b[1]) >= 0.02 - EPS]
        if h.data and not panels:
            raise ValueError(
                f"{p.key} pane at {h.lo:g}..{h.hi:g} is entirely inside a door frame. Allow trim clearance"
            )
        cue = h.data.get("cue", p.data.get("cue", "framed_view"))
        if cue not in ("frame_sill", "mullions", "track_handle", "framed_view"):
            raise ValueError(f"{p.key} needs cue frame_sill, mullions, track_handle or framed_view")
        if p.ends[1] - p.ends[0] <= 2 * p.half + EPS:
            raise ValueError(f"{p.key} glazing needs an edge longer than its thickness")
        for left, z, _, r, t, _ in panels:
            yield dict(
                wall=p.key,
                box=0,
                kind=h.kind,
                along=(left + r) / 2 - p.ends[0],
                sill=z,
                width=r - left,
                height=t - z,
                evidence=_frames(p, h.data),
                cue=cue,
            )


def _screen(p):
    a, b = p.ends
    count = min(96, max(2, math.ceil((b - a) / 0.17) + 1))
    width = min(0.045, (b - a) / (2 * count))
    for pos in np.linspace(a, b - width, count):
        yield p.box(float(pos), float(pos + width), 0.43, p.height, "#8E7667")


def _group(key, role, boxes):
    return dict(id=key, role=role, label=key, boxes=boxes, items=[])


def _flight(key, row):
    flight = dict(
        start=_coord(row.get("start"), key + ".start", 3),
        end=_coord(row.get("end"), key + ".end", 3),
        width=_metric(row.get("width"), key + ".width", 0.02, 30),
        steps=row.get("steps"),
        color="#B6A593",
    )
    try:
        boxes = flight_boxes(flight)
    except ValueError as exc:
        raise ValueError(f"{key} stair: {exc}") from exc
    return dict(_group(key, "other", boxes), flight=flight)


def opening_clearance(op):
    """Clear volume plus any casing outside it. Window sashes sit inside their cut."""
    cut = aperture(op)
    if op["kind"] == "door":
        return [cut, *_frame(cut, int(op["axis"] == "y"), None)]
    return [cut]


def _profile_clear(p, lo, hi, bottom, top, deep):
    """Protect the jambs and head in elevation, including any deep return or cap."""
    # Keep the previous 6 cm reserve for the door casing (up to 5.5 cm).
    pad = max(0.06, min(p.half, 0.10) if deep else 0.0)
    # During proposal the nominal endpoints may not yet reach a corner pane.
    # The compiler validates all opening extents once the wall ends are joined.
    holes = (_hole(p, h, p.key, joined=False) for h in p.data.get("holes", []))
    return all(
        min(hi, h.hi) <= max(lo, h.lo) - pad + EPS
        or min(top, h.top) <= max(bottom, h.bottom) - pad + EPS
        for h in holes
    )


def _profile_host(p, profile, openings):
    """Keep the opposite wall face or form a backed recess with two solid returns.

    This optional profile is produced by the furnished-room solver. It is not
    an aperture. Never reinterpret a door or a pane as a cabinet recess.
    """
    if p.kind != "wall" or not isinstance(profile, dict):
        raise ValueError("A recess needs an opaque wall")
    side = profile.get("side")
    if type(side) is not int or side not in (-1, 1):
        raise ValueError("Specify the supported side of the wall")
    depth = _metric(profile.get("depth"), "recess.depth", 0.001, 0.65)
    top = _metric(profile.get("top"), "recess.top", 0.15, p.height + EPS)
    bottom = _metric(profile.get("bottom", 0), "recess.bottom", 0, top - 0.02)
    lo, hi = _coord(profile.get("span"), "recess.span")
    a, b = p.ends
    lo, hi = max(lo, a), min(b, hi)
    face = p.half - depth
    deep = face < -p.half + 0.04 - EPS
    if hi - lo < 0.12 or not _profile_clear(p, lo, hi, bottom, top, deep):
        raise ValueError("Recess needs a solid span away from openings and trim")
    pieces = []

    def add(x, y, bottom, height, near, far):
        if y - x <= EPS or height - bottom <= EPS:
            return
        box = p.box(x, y, bottom, height)
        box[1 - p.u], box[4 - p.u] = sorted([round(p.at + side * v, 6) for v in (near, far)])
        pieces.append(box)

    # Keep a single full-depth host for a window wider than the furniture, or
    # a passage beneath it. Only the band at furniture height is set back.
    hosted = [op for op in openings if op.get("wall") == p.key]
    left, right = lo, hi
    for op in hosted:
        cut = aperture(op)
        if min(hi, cut[p.u + 3]) > max(lo, cut[p.u]) + EPS:
            left = min(left, max(a, cut[p.u]))
            right = max(right, min(b, cut[p.u + 3]))
    for x, y in [(a, left), (right, b)]:
        add(x, y, 0, p.height, -p.half, p.half)
    for x, y in [(left, lo), (hi, right)]:
        add(x, y, bottom, top, -p.half, p.half)
    add(left, right, 0, bottom, -p.half, p.half)
    if not deep:
        add(lo, hi, bottom, top, -p.half, face)
    else:
        jamb = min(p.half, 0.10)
        if min(lo - a, b - hi) < jamb - EPS:
            raise ValueError("Cannot terminate a deep recess at a free wall end")
        back = face - 2 * p.half
        add(lo - jamb, hi + jamb, bottom, top, back, face)
        add(lo - jamb, hi + jamb, max(0, bottom - jamb), bottom, back, -p.half)
        for x, y in [(lo - jamb, lo), (hi, hi + jamb)]:
            add(x, y, bottom, top, face, -p.half)
        # The top closes the recess. A cap behind the wall is not a floor.
        add(lo - jamb, hi + jamb, top, min(p.height, top + jamb), back, -p.half)
    add(left, right, top, p.height, -p.half, p.half)
    # Emit the bay, piers and intact host under a single stable ID.
    for op in hosted:
        box = aperture(op)
        match = next(
            (
                i
                for i, part in enumerate(pieces)
                if all(part[k] <= box[k] + EPS and part[k + 3] >= box[k + 3] - EPS for k in range(3))
            ),
            None,
        )
        if match is None:
            raise ValueError("Profile would split the opening host")
        op["box"] = match
    return pieces


def _corner_returns(physical, objects):
    """At a profiled elbow, retain only the original wall over the other backing.

    Two independent cuts otherwise leave an air gap where the stem was clipped
    against the old face. Each return is a subset of one removed shallow strip.
    Never extend the opposite face, a free tip or an opening.
    """
    by_key = {e.key: e for e in physical}
    groups = {g["id"]: g["boxes"] for g in objects if g["role"] == "wall"}
    for p in physical:
        spec = p.data.get("recess", {})
        if not spec.get("joint") or spec["depth"] > p.half:
            continue
        n = 1 - p.u
        side = spec["side"]
        face = p.at + side * p.half
        back = face - side * spec["depth"]
        lo, hi = spec["span"]
        for key in spec["joint"]:
            q = by_key.get(key)
            if q is None or q.u != n or p.key not in q.data.get("recess", {}).get("joint", []):
                continue
            if abs(q.ends[0 if side > 0 else 1] - face) > EPS:
                continue
            for box in list(groups[q.key]):
                if abs(box[n if side > 0 else n + 3] - face) > EPS:
                    continue
                x0 = max(lo, p.ends[0], box[p.u])
                x1 = min(hi, p.ends[1], box[p.u + 3])
                z0 = max(spec["bottom"], box[2])
                z1 = min(spec["top"], box[5])
                if x1 - x0 <= EPS or z1 - z0 <= EPS:
                    continue
                pier = p.box(x0, x1, z0, z1)
                pier[n], pier[n + 3] = sorted((round(face, 6), round(back, 6)))
                if any(_overlap(pier, b) for b in groups[p.key]):
                    raise ValueError("Ambiguous corner return")
                groups[p.key].append(pier)


def compile_draft(doc):
    """Build the editable structure. Return fresh geometry, never alter source coordinates."""
    if not isinstance(doc, dict):
        raise ValueError("Supply a structure draft with height, floors, edges and rooms")
    height = _metric(doc.get("height", 2.7), "height", 0.45, 30)
    floors = _floors(doc.get("floors"))
    rooms = []
    for key, r in _named(doc.get("rooms", []), "rooms"):
        label = r.get("label", key)
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"{key}.label must name the region")
        rooms.append(dict(id=key, label=label, seed=_coord(r.get("xy"), key + ".xy") + [0.0]))
    physical, voids, errors = [], [], []
    for key, row in _named(doc.get("edges", []), "edges"):
        if key == "__floor" or key.startswith("__screen_"):
            raise ValueError(f"{key} is a reserved ID. Use a unique short edge name")
        try:
            p = _edge(key, row, height)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        (voids if p.kind in _VOID else physical).append(p)
    _join(physical, voids)
    objects = [_group("__floor", "floor", floors)]
    scene = dict(title="Structure", objects=objects, rooms=rooms, openings=[], glazing=[])
    cuts = {}
    for p in physical:
        top = 0.43 if p.kind == "screen" else p.height
        objects.append(_group(p.key, "wall", [p.box(*p.ends, 0.0, top)]))
        try:
            cuts[p.key] = _holes(p)
            scene["openings"].extend(_walkways(p, cuts[p.key]))
        except ValueError as exc:
            errors.append(str(exc))
    frames = [
        _frame(aperture(op), int(op["axis"] == "y"), None)
        for op in scene["openings"]
        if op["kind"] == "door"
    ]
    occupied = [b for g in objects if g["role"] == "wall" for b in g["boxes"]]
    occupied.extend(bar for frame in frames for bar in frame)
    for p in physical:
        if p.key not in cuts:
            continue
        try:
            scene["glazing"].extend(_panes(p, cuts[p.key], physical, frames))
        except ValueError as exc:
            errors.append(str(exc))
        if p.kind == "screen":
            bars = [part for b in _screen(p) for part in _without(b, occupied)]
            if not bars:
                raise ValueError(f"{p.key} screen coincides with another wall. Check its endpoints")
            objects.append(_group("__screen_" + p.key, "other", bars))
            occupied.extend(bars)
    used = {g["id"] for g in objects} | {p.key for p in voids}
    for key, row in _named(doc.get("stairs", []), "stairs"):
        if key in used or key.startswith("__screen_"):
            raise ValueError(f"{key} conflicts with structure. Name each stair flight separately")
        try:
            objects.append(_flight(key, row))
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError("\n".join(errors))
    panes = resolve_glazing(scene, scene["glazing"])
    scene["openings"].extend(panes)
    rehosted = False
    for p in physical:
        if "recess" in p.data:
            group = next(g for g in objects if g["id"] == p.key)
            group["boxes"] = _profile_host(p, p.data["recess"], scene["openings"])
            for pane, op in zip(scene["glazing"], panes, strict=True):
                if pane["wall"] == p.key:
                    slot = op["box"]
                    box = group["boxes"][slot]
                    if box[p.u + 3] - box[p.u] <= 2 * p.half + EPS:
                        raise ValueError("Profile would change pane axis")
                    pane.update(
                        box=slot,
                        along=op["center"][p.u] - box[p.u],
                        sill=max(0.0, op["center"][2] - box[2]),
                    )
                    rehosted = True
    _corner_returns(physical, objects)
    if rehosted:
        # Export re-resolves box-relative coordinates and requires exact equality.
        # A subtraction followed by addition can otherwise move a sill by one ulp.
        resolved = resolve_glazing(scene, scene["glazing"])
        for old, new in zip(panes, resolved, strict=True):
            if any(abs(x - y) > EPS for x, y in zip(aperture(old), aperture(new), strict=True)):
                raise ValueError("Profile would move the opening")
        scene["openings"][-len(panes) :] = resolved
    # This private record is filled by the measured stair stage, never supplied as tool geometry.
    for key, row in _named(doc.get("measured_stairs", []), "measured_stairs"):
        areas = [
            r for r in doc.get("reserve", []) if r["id"] == key and r.get("kind") == "turning_stair"
        ]
        if (
            len(areas) != 1
            or any(g["id"] == key for g in objects)
            or key in used
            or not row.get("upper_unresolved")
        ):
            raise ValueError(f"{key} needs its own identified stair reservation")
        refs = set(row["rgb"])
        if (
            len(refs) < 2
            or not refs.issubset(areas[0]["frames"])
            or not refs.issubset(row["run"]["frames"])
        ):
            raise ValueError(f"{key} needs the reviewed cameras")
        objects.append(dict(_group(key, "other", []), measured_steps=row["run"]))
    if doc.get("points"):
        from .structure_points import compile_points

        compile_points(doc, scene, height)
    from .structure_evidence import attach

    attach(doc, scene)
    validate_openings(scene)
    validate_scene(scene, {})
    return scene
