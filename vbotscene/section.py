"""Compile apertures before making a floor-relative architectural section."""

import math
import re
from copy import deepcopy

import numpy as np

from .joinery import _subtract, _without, join_solids
from .stairs import box_flights

DEFAULT_HEIGHT = 1.20


def _boxes(scene, role):
    return [b for g in scene["objects"] if g["role"] == role for b in g.get("boxes", [])]


def _gap(a, b):
    return math.hypot(*(max(a[i] - b[i + 3], b[i] - a[i + 3], 0) for i in range(2)))


def _floor_lookup(floors):
    """Use the same cut datum when assigning a junction and cutting its walls."""
    levels = [b[5] for b in floors]
    fallback = float(np.median(levels)) if levels else 0.0

    def floor_at(b):
        near = [f for f in floors if _gap(f, b) < 0.26]
        if not near:
            return fallback
        return min(near, key=lambda f: (_gap(f, b), abs(f[5] - b[2])))[5]

    return floor_at


def aperture(rec):
    """An opening's width follows its tangent. Its center lies on the sill."""
    axis = rec["axis"]
    kind = rec["kind"]
    if axis not in ("x", "y") or kind not in ("door", "passage", "window", "glazing"):
        raise ValueError("Invalid opening kind or tangent")
    x, y, z = rec["center"]
    w, h, d = rec["width"], rec["height"], rec["depth"]
    if min(w, h, d) <= 0 or not np.all(np.isfinite([x, y, z, w, h, d])):
        raise ValueError("Invalid opening dimensions")
    a, b = (w, d) if axis == "x" else (d, w)
    return [x - a / 2, y - b / 2, z, x + a / 2, y + b / 2, z + h]


def _frame(b, tangent, paint):
    # Trim sits outside the clear width and above the authored head height.
    i = tangent
    j = 1 - i
    t = min(0.055, 0.06 * (b[i + 3] - b[i]))
    left, right, top = (b[:6] + [paint] for _ in range(3))
    left[i + 3] = b[i]
    left[i] -= t
    right[i] = b[i + 3]
    right[i + 3] += t
    top[i] -= t
    top[i + 3] += t
    top[2] = b[5]
    top[5] += t
    for bar in (left, right, top):
        bar[j] -= 0.01
        bar[j + 3] += 0.01
    return [left, right, top]


def _glazed(b, tangent, paint):
    """Fit a four-sided sash and pane inside the exact authored opening."""
    i, j = tangent, 1 - tangent
    t = min(0.045, 0.12 * (b[i + 3] - b[i]), 0.12 * (b[5] - b[2]))
    center = (b[j] + b[j + 3]) / 2
    half = min(0.035, (b[j + 3] - b[j]) / 2)
    pane = b.copy()
    pane[j], pane[j + 3] = center - half, center + half
    bars = []
    for k in (i, 2):
        start, end = pane + [paint], pane + [paint]
        start[k + 3] = pane[k] + t
        end[k] = pane[k + 3] - t
        bars.extend((start, end))
        pane[k], pane[k + 3] = start[k + 3], end[k]
    # The thinnest horizontal axis is the pane normal, even for a narrow light.
    half = min(0.004, half, (pane[i + 3] - pane[i]) / 4)
    pane[j], pane[j + 3] = center - half, center + half
    return bars, pane + ["#9EDAE8"]


def bay_cut(cut, tangent, rear):
    """Relocate just the sash. The structural cut and the curtain remain in the host."""
    j = 1 - tangent
    if not np.isfinite(rear) or not 0.12 <= abs(rear - (cut[j] + cut[j + 3]) / 2) <= 1.30:
        raise ValueError("Invalid bay window setback")
    shifted = cut.copy()
    half = (cut[j + 3] - cut[j]) / 2
    shifted[j], shifted[j + 3] = rear - half, rear + half
    return shifted


def _sill_parts(box, cut):
    """Split a stacked wall below a window without adding or removing any solid."""
    if box[5] > cut[2] + 1e-6:
        return [box]
    under = box.copy()
    for k in (0, 1):
        under[k] = max(box[k], cut[k])
        under[k + 3] = min(box[k + 3], cut[k + 3])
        if under[k + 3] <= under[k] + 1e-6:
            return [box]
    return [*_subtract(box, under), under]


def _curtains(rec, b, tangent):
    """Place the track and its hanging leaves along the authored tangent."""
    style = rec.get("curtain", "none")
    if style == "none":
        return []
    side = rec.get("curtain_side", "negative")
    fabric = rec.get("curtain_color", "#D6CABB")
    if rec["kind"] not in ("window", "glazing") or style not in ("left", "right", "pair", "closed"):
        raise ValueError("Curtains require a window or glazing and a supported style")
    if side not in ("negative", "positive"):
        raise ValueError("Expected positive or negative curtain side")
    if not isinstance(fabric, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", fabric):
        raise ValueError("Curtain color must be #RRGGBB")
    i, j = tangent, 1 - tangent
    low, high = b[i], b[i + 3]
    width, height = high - low, b[5] - b[2]
    offset = b[j + 3] + 0.05 if side == "positive" else b[j] - 0.05
    rod = b.copy()
    rod[j], rod[j + 3] = offset - 0.018, offset + 0.018
    rod[2] = rod[5] - min(0.035, height * 0.08)
    leaves = [rod + ["#645C55"]]
    span = min(width * 0.20, 0.55)
    limits = {
        "left": [(low, low + span)],
        "right": [(high - span, high)],
        "pair": [(low, low + span), (high - span, high)],
        "closed": [(low, high)],
    }
    for start, end in limits[style]:
        panel = b.copy()
        panel[i], panel[i + 3] = start, end
        panel[j], panel[j + 3] = offset - 0.03, offset + 0.03
        panel[2] += min(0.025, 0.025 * height)
        panel[5] = rod[2]
        leaves.append(panel + [fabric])
    return leaves


def _append(scene, role, label, boxes, opening_indices=None):
    if not boxes:
        return
    key = role
    ids = {g["id"] for g in scene["objects"]}
    while key in ids:
        key += "_"
    scene["objects"].append(
        dict(id=key, role=role, label=label, boxes=boxes, items=[], compiled_from="openings")
    )
    if opening_indices is not None:
        scene["objects"][-1]["opening_indices"] = opening_indices


def _is_panel(b, floor, lintels, declared):
    # Distinguish a floor-standing leaf from glass above a sill and from a wall pier.
    size = sorted([b[3] - b[0], b[4] - b[1]])
    if not (
        abs(b[2] - floor) <= 0.14
        and 1.55 <= b[5] - b[2] <= 2.6
        and size[0] <= 0.20
        and 0.48 <= size[1] <= 1.72
    ):
        return False
    if declared:
        return True
    axis = int(b[4] - b[1] > b[3] - b[0])
    return size[0] <= 0.095 and any(
        abs(lintel[2] - b[5]) < 0.07
        and _gap(lintel, b) < 0.04
        and abs(b[axis] - lintel[axis]) < 0.1
        and abs(b[axis + 3] - lintel[axis + 3]) < 0.1
        for lintel in lintels
    )


def _legacy_frames(walls, panels, floor_at):
    """Recover bounded portals from actual jambs and lintels in box-only plans."""
    result = []
    for box in walls:
        lintel = box[:6]
        i = int(lintel[4] - lintel[1] > lintel[3] - lintel[0])
        j = 1 - i
        depth = lintel[j + 3] - lintel[j]
        width = lintel[i + 3] - lintel[i]
        if not (0.065 <= depth <= 0.30 and 0.53 <= width <= 1.85):
            continue
        floor = floor_at(lintel)
        if not 1.6 <= lintel[2] - floor <= 2.5:
            continue
        # A frame rebate may leave the supporting beam split above the two
        # posts. Reunite its collinear pieces for inference only.
        for side in (i, i + 3):
            opposite = i + 3 if side == i else i
            for adjacent in walls:
                if all(adjacent[k] == lintel[k] for k in (j, j + 3, 2, 5)):
                    if abs(adjacent[opposite] - lintel[side]) < 1e-6:
                        lintel[side] = adjacent[side]
        if lintel[i + 3] - lintel[i] > 1.85:
            continue
        span = lintel[:6]
        span[5] = span[2]
        span[2] = floor
        if any(_gap(span, b) < 0.05 for b in panels):
            continue
        sides = [False, False]
        clear = True
        for b in walls:
            if b[2] >= span[5] - 0.04 or b[5] < floor + 0.10:
                continue
            if min(span[j + 3], b[j + 3]) - max(span[j], b[j]) < depth * 0.26:
                continue
            if min(span[i + 3], b[i + 3]) - max(span[i], b[i]) > 0.04:
                clear = False
                break
            if b[2] < floor + 0.2 and b[5] > floor + 1.45:
                sides[0] |= abs(b[i + 3] - span[i]) < 0.05
                sides[1] |= abs(b[i] - span[i + 3]) < 0.05
        if clear and all(sides) and not any(_gap(span, s) < 0.02 for s, _ in result):
            result.append((span, i))
    return result


def align_leaves(scene):
    """Project a detached leaf onto compatible facing jambs, leaving an open swing alone."""
    walls = _boxes(scene, "wall")
    floors = _boxes(scene, "floor")
    changes = []
    for g in scene["objects"]:
        if g["role"] != "door":
            continue
        for index, b in enumerate(g.get("boxes", [])):
            levels = [f[5] for f in floors if _gap(b, f) < 0.35]
            if not levels or not _is_panel(b, min(levels, key=lambda q: abs(q - b[2])), [], True):
                continue
            i = int(b[4] - b[1] > b[3] - b[0])
            j = 1 - i
            center = (b[j] + b[j + 3]) / 2
            left = []
            right = []
            for w in walls:
                if w[2] > b[2] + 0.16 or w[5] < b[5] - 0.2 or w[j + 3] - w[j] > 0.32:
                    continue
                if abs(w[i + 3] - b[i]) <= 0.14:
                    left.append(w)
                if abs(w[i] - b[i + 3]) <= 0.14:
                    right.append(w)
            choices = []
            for left_jamb in left:
                for right_jamb in right:
                    if (
                        abs(left_jamb[j] - right_jamb[j]) > 0.04
                        or abs(left_jamb[j + 3] - right_jamb[j + 3]) > 0.04
                    ):
                        continue
                    y = (left_jamb[j] + right_jamb[j] + left_jamb[j + 3] + right_jamb[j + 3]) / 4
                    if (
                        0.015 < abs(y - center) <= 0.25
                        and left_jamb[i + 3] <= b[i] + 0.01
                        and right_jamb[i] >= b[i + 3] - 0.01
                    ):
                        choices.append(y - center)
            if choices:
                dy = min(choices, key=abs)
                b[j] += dy
                b[j + 3] += dy
                changes.append(
                    dict(component=f"{g['id']}/boxes/{index}", axis="xy"[j], translation_m=round(dy, 5))
                )
    return changes


def prepare(scene, *, wall_sources=None, join_report=None):
    """Compile explicit openings once for both camera projection and the cutaway."""
    out = deepcopy(scene)
    out["objects"] = [g for g in out["objects"] if g.get("compiled_from") != "openings"]
    ids = [g["id"] for g in out["objects"]]
    if len(ids) != len(set(ids)) or any("/" in x or not x for x in ids):
        raise ValueError("Expected unique group IDs without slashes")
    walls = {g["id"]: g for g in out["objects"] if g["role"] == "wall"}
    compiled = any(g.get("compiled_from") == "openings" for g in scene["objects"])
    fragments = {key: [[box] for box in g.get("boxes", [])] for key, g in walls.items()}
    trims, glass, curtains, fold_axes = [], [], [], {}
    trim_sources, glass_sources, curtain_sources = [], [], []
    openings = out.get("openings", [])
    cuts = [aperture(op) for op in openings]
    for index, (r, cut) in enumerate(zip(openings, cuts, strict=True)):
        if "wall" in r and (not isinstance(r["wall"], str) or r["wall"] not in walls):
            raise ValueError("Opening wall must name an existing wall group")
        hosts = [walls[r["wall"]]] if "wall" in r else walls.values()
        # Keep original box indices stable even when several apertures split one wall.
        for g in () if compiled else hosts:
            spans = fragments[g["id"]]
            indices = [r["box"]] if "box" in r else range(len(spans))
            for j in indices:
                if type(j) is not int or not 0 <= j < len(spans):
                    raise ValueError("Invalid host box on the uncut wall")
                pieces = [piece for b in spans[j] for piece in _subtract(b, cut)]
                if r["kind"] in ("window", "glazing"):
                    pieces = [piece for b in pieces for piece in _sill_parts(b, cut)]
                spans[j] = pieces
        tangent = int(r["axis"] == "y")
        for k, b in enumerate(_curtains(r, cut, tangent)):
            if k:
                fold_axes[str(len(curtains))] = tangent
            curtains.append(b)
            curtain_sources.append(index)
        if r["kind"] == "door":
            bars = _frame(cut, tangent, r.get("color", "#835D45"))
            trims.extend(bars)
            trim_sources.extend([index] * len(bars))
        elif r["kind"] in ("window", "glazing"):
            sash = cut
            if "bay_profile" in r:
                owner = next((g for g in out["objects"] if g["id"] == r["bay_profile"]), None)
                profile = (owner or {}).get("fixed_profile", {})
                window = profile.get("window", {})
                if (
                    profile.get("profile") != "bay_window"
                    or window.get("wall") != r.get("wall")
                    or window.get("cut") != cut
                    or window.get("position") != "recessed"
                ):
                    raise ValueError("Bay window lost its measured host")
                sash = bay_cut(cut, tangent, window["pane_at"])
            bars, pane = _glazed(sash, tangent, r.get("color", "#465663"))
            trims.extend(bars)
            trim_sources.extend([index] * len(bars))
            glass.append(pane)
            glass_sources.append(index)
    join_solids(
        out["objects"],
        openings,
        cuts,
        fragments,
        trims,
        trim_sources,
        join_report,
        _floor_lookup(_boxes(out, "floor")),
    )
    for key, spans in fragments.items():
        walls[key]["boxes"] = [box for pieces in spans for box in pieces]
        if wall_sources is not None:
            original = (i for i, pieces in enumerate(spans) for _ in pieces)
            for j, i in enumerate(original):
                wall_sources[f"{key}/boxes/{j}"] = f"{key}/boxes/{i}"
    _append(out, "trim", "Opening frames", trims, trim_sources)
    _append(out, "glass", "Glazed panels", glass, glass_sources)
    if curtains:
        _append(out, "curtain", "Curtain tracks and panels", curtains, curtain_sources)
        out["objects"][-1]["fold_axes"] = fold_axes
    return out


def section(scene, height=DEFAULT_HEIGHT, *, infer_portals=True):
    """Return a display scene, source material aliases and a JSON audit."""
    if not 0.1 <= height <= 3.0:
        raise ValueError("Invalid section height")
    floors = _boxes(scene, "floor")
    walls = _boxes(scene, "wall")
    if not floors:
        raise ValueError("No floor evidence or authored floor. Supply a floor or a calibrated scan.")
    floor_at = _floor_lookup(floors)

    openings = scene.get("openings", [])
    explicit = [aperture(rec) for rec in openings]
    sills = [
        (r.get("wall"), c)
        for r, c in zip(openings, explicit, strict=True)
        if r["kind"] in ("window", "glazing")
    ]
    support_count = 0
    out = deepcopy(scene)
    aliases = {}
    panels = []
    omitted = 0
    # Keep tread heights together. Cutting only the upper boxes can reverse a flight.
    treads = {
        (key.split("/")[0], index) for key, _, _, indices in box_flights(scene) for index in indices
    }
    for g in out["objects"]:
        for field in ["boxes", "items", "cylinders"]:
            if field == "cylinders" and field not in g:
                continue
            kept = []
            for j, element in enumerate(g.get(field, [])):
                # A mezzanine may be closer to a lower storey's ceiling than its
                # own floor. Never use the nearest slab to classify a known lid.
                if g["role"] == "ceiling":
                    omitted += 1
                    continue
                if field == "cylinders":
                    x, y, z, r, h, _ = element
                    base = floor_at([x - r, y - r, z, x + r, y + r, z + h])
                    point = g.get("structural_point")
                    if z >= base + (height if point else 1.35):
                        omitted += 1
                        continue
                    if point:
                        element[4] = min(h, base + height - z)
                elif field == "items":
                    _, x, y, z, w, d, h, t = element
                    if t % 2:
                        w, d = d, w
                    base = floor_at([x - w / 2, y - d / 2, z, x + w / 2, y + d / 2, z + h])
                    if z >= base + 1.35:
                        omitted += 1
                        continue
                else:
                    b = element
                    base = floor_at(b)
                    if g["role"] == "void":
                        continue
                    # Explicit mode trusts the authored leaf, including unusual widths and heights.
                    is_leaf = g["role"] == "door"
                    if infer_portals and g["role"] in ("wall", "door"):
                        is_leaf = _is_panel(b, base, walls, is_leaf)
                    if (g["id"], j) in treads:
                        pass
                    elif is_leaf:
                        panels.append(b[:])
                    elif (
                        g["role"] in ("wall", "door")
                        or g.get("structural_point")
                        or (g["role"] == "other" and (b[2] >= base + height or b[5] - b[2] > 1.55))
                    ):
                        top = base + height
                        if (
                            g["role"] == "wall"
                            and b[5] > top
                            and any(
                                wall in (None, g["id"])
                                and b[5] <= c[2] + 1e-6
                                and all(
                                    c[k] - 1e-6 <= b[k] and b[k + 3] <= c[k + 3] + 1e-6 for k in (0, 1)
                                )
                                for wall, c in sills
                            )
                        ):
                            top = b[5]
                            support_count += 1
                        if b[2] >= top - 1e-6:
                            omitted += 1
                            continue
                        b[5] = min(b[5], top)
                    elif g["role"] not in ("floor", "trim", "glass", "curtain") and b[2] >= base + 1.35:
                        omitted += 1
                        continue
                aliases[f"{g['id']}/{field}/{len(kept)}"] = f"{g['id']}/{field}/{j}"
                kept.append(element)
            g[field] = kept
    trims = []
    inferred = []
    if infer_portals:
        # Old snapshots can contain the joined casing but no opening records.
        # It supplies the jambs of the clear span and must not be drawn twice.
        existing = _boxes(scene, "trim")
        solids = walls + _boxes(scene, "door")
        for b, i in _legacy_frames(solids, panels, floor_at):
            if not any(_gap(e, b) < 0.05 for e in explicit):
                inferred.append(b)
                if not any(_gap(e, b) < 1e-6 for e in existing):
                    for t in _frame(b, i, "#856550"):
                        trims.extend(_without(t, [*_boxes(out, "wall"), *trims]))
        _append(out, "trim", "Inferred door surrounds", trims)
    return (
        out,
        aliases,
        dict(
            height_m=height,
            sill_support_boxes=support_count,
            curtained_openings=sum(o.get("curtain", "none") != "none" for o in openings),
            intact_panels=len(panels),
            archived_panels=panels,
            inferred_portals=inferred,
            explicit_openings=len(explicit),
            door_frames=sum(o["kind"] == "door" for o in openings) + len(inferred),
            window_frames=sum(o["kind"] == "window" for o in openings),
            glazing_frames=sum(o["kind"] == "glazing" for o in openings),
            omitted_overhead=omitted,
            preserved_treads=len(treads),
        ),
    )
