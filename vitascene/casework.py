"""Metric media, storage and water stations. Bottom centre is the pivot, the front faces -Y."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Template:
    size: tuple[float, float, float]
    category: str
    mounting: str
    features: str


# Door count and shelf count are discrete. A measured width changes the spacing,
# never the visible topology. Dimensions are search priors in local metres.
_WARDROBES = {
    "wardrobeHingedNarrow": ((0.60, 0.45, 1.90), 1, "narrow shallow"),
    "wardrobeHingedDouble": ((0.90, 0.55, 2.00), 2, "compact"),
    "wardrobeHingedTriple": ((1.35, 0.58, 2.10), 3, "medium"),
    "wardrobeHingedWide": ((1.80, 0.60, 2.20), 4, "wide"),
    "wardrobeHingedWall": ((2.70, 0.60, 2.40), 6, "wide fitted"),
    "wardrobeSlidingCompact": ((1.50, 0.62, 2.05), 2, "compact overlapping"),
    "wardrobeSlidingTriple": ((2.40, 0.65, 2.35), 3, "wide overlapping"),
}
_RACKS = {
    "bookcaseRackSlim3": ((0.40, 0.25, 0.78), 3, "slim narrow"),
    "bookcaseRackLow3": ((0.90, 0.30, 0.80), 3, "low wide"),
    "bookcaseRackUtility4": ((0.60, 0.35, 1.20), 4, "utility"),
    "bookcaseRackTall5": ((0.80, 0.35, 1.80), 5, "tall"),
    "bookcaseRackWide5": ((1.20, 0.45, 1.80), 5, "wide tall"),
}

TEMPLATES = {
    "kitchenCabinetBaseRun": Template(
        (2.4, 0.60, 0.88),
        "storage",
        "floor",
        "continuous modular kitchen base cabinet doors, recessed plinth and countertop",
    ),
    "kitchenCabinetUpperRun": Template(
        (1.8, 0.34, 0.72),
        "storage",
        "wall",
        "continuous modular kitchen upper wall cabinet doors, bottom rail and low pulls",
    ),
    "cabinetSideboardRun": Template(
        (1.6, 0.42, 0.84),
        "storage",
        "floor",
        "low sideboard cabinet, top drawers and doors on legs",
    ),
    "televisionWallMounted": Template(
        (1.40, 0.065, 0.80), "tv", "wall", "thin flat screen, rear bracket, clear lower edge"
    ),
    "televisionPedestal": Template(
        (1.24, 0.27, 0.79), "tv", "tabletop", "flat screen, central neck and wide pedestal base"
    ),
    "cabinetTelevisionFloating": Template(
        (2.1, 0.34, 0.26), "console", "wall", "floating media console with three flush drawers"
    ),
    "cabinetTelevisionFloor": Template(
        (2.0, 0.42, 0.46), "console", "floor", "low media console, drawers over a recessed plinth"
    ),
    "cabinetTelevisionOpen": Template(
        (1.8, 0.40, 0.52), "console", "floor", "open centre shelves and side doors on four raised legs"
    ),
    "wardrobeFullHeightSliding": Template(
        (2.2, 0.64, 2.55), "storage", "floor", "full height closet with two overlapping sliding doors"
    ),
    "wardrobeFullHeightHinged": Template(
        (1.85, 0.58, 2.55),
        "storage",
        "floor",
        "full height closet, four hinged doors and upper cupboards",
    ),
    "cabinetEntryLouvered": Template(
        (1.1, 0.32, 1.06), "storage", "floor", "shallow entry shoe cabinet with two louvered doors"
    ),
    "deskFloating": Template(
        (1.35, 0.55, 0.14),
        "desk",
        "wall",
        "floating writing desk with two slim drawers and open knee space",
    ),
    **{
        name: Template(size, "storage", "floor", f"{cue} closet, {count} doors, recessed base")
        for name, (size, count, cue) in _WARDROBES.items()
    },
    **{
        name: Template(size, "shelf", "floor", f"{cue} open rack, {count} wood shelves, metal posts")
        for name, (size, count, cue) in _RACKS.items()
    },
    "waterDispenserTopLoad": Template(
        (0.32, 0.34, 1.31), "appliance", "floor", "water cooler, exposed top bottle, twin taps and tray"
    ),
    "waterDispenserBottomLoad": Template(
        (0.35, 0.38, 1.06), "appliance", "floor", "water cooler, lower door, twin taps and recessed tray"
    ),
}
WALL_MOUNTED = frozenset(k for k, spec in TEMPLATES.items() if spec.mounting == "wall")
TABLETOP_TVS = frozenset({"televisionModern", "televisionVintage", "televisionPedestal"})
RUN_PITCH = {"kitchenCabinetBaseRun": 0.55, "kitchenCabinetUpperRun": 0.45, "cabinetSideboardRun": 0.48}


def door_count(name, width):
    """Match a run to the measured local width. Bound topology for malformed inputs."""
    return max(1, min(32, int(width / RUN_PITCH[name] + 0.5)))


def _run(p, name, w, d, h):
    """Continuous case and cap. Each bay has a separate front and metric pull."""
    upper = name == "kitchenCabinetUpperRun"
    dining = name == "cabinetSideboardRun"
    n = door_count(name, w)
    bay = w / n
    base = min(0.14, 0.18 * h) if dining else 0 if upper else min(0.11, 0.14 * h)
    cap = min(0.028 if dining else 0.04, h * 0.08) if not upper else 0
    front = min(0.035, d * 0.10)
    thickness = min(0.022, d * 0.07)
    reveal = min(0.004, 0.012 * bay, 0.01 * h)
    # +Y is the back face and stays flush with the support at every width.
    bottom, top = base, h - cap
    p.box(
        "wood",
        (0, (front + thickness) / 2, (top + bottom) / 2),
        (w, d - front - thickness, top - bottom),
        0.004,
    )
    if cap:
        p.box("wood" if dining else "plastic", (0, 0, h - cap / 2), (w, d, cap), 0.004)
    if dining:
        # Broad sideboards have an extra pair of feet under the centre.
        for x in [-0.43, 0, 0.43] if w > 1.85 else [-0.43, 0.43]:
            for y in (-0.33, 0.36):
                leg = min(0.045, w * 0.08, d * 0.18)
                p.box("metalDark", (x * w, y * d, base / 2), (leg, leg, base), 0.003)
    elif not upper:
        p.box("metalDark", (0, 0.07 * d, base / 2), (w * 0.98, d * 0.82, base), 0.003)
    else:
        p.box(
            "metalDark", (0, -d / 2 + front + thickness / 2, 0.018 * h), (w, thickness, 0.036 * h), 0.002
        )
        bottom += 0.036 * h
    drawer_z = top - 0.26 * (top - bottom) if dining else top
    for i in range(n):
        x = (i + 0.5 - n / 2) * bay
        for lo, hi in [(bottom, drawer_z), (drawer_z, top)]:
            if hi <= lo:
                continue
            p.box(
                "plastic",
                (x, -d / 2 + front + thickness / 2, (lo + hi) / 2),
                (bay - reveal, thickness, hi - lo - reveal),
                0.003,
            )
            grip = min(0.018, 0.08 * (hi - lo))
            level = (lo + hi) / 2 if lo == drawer_z else lo + (0.13 if upper else 0.87) * (hi - lo)
            p.box(
                "metalMedium", (x, -d / 2 + front / 2, level), (min(0.18, 0.4 * bay), front, grip), 0.003
            )


def _screen(p, w, d, h, wall):
    # Reserve the back of the measured depth for the rail or the stand.
    bottom = 0 if wall else 0.105 * h
    depth = d * (0.65 if wall else 0.23)
    y = -d / 2 if wall else -0.21 * d
    height = h - bottom
    z = bottom + height / 2
    edge = min(0.014, 0.025 * height, 0.02 * w)
    bezel = "metalDark" if wall else "metalBezel"
    p.box(bezel, (0, y + 0.54 * depth, z), (w, 0.92 * depth, height), edge * 0.45)
    p.box("display", (0, y + 0.04 * depth, z), (w - 2 * edge, 0.08 * depth, height - 2 * edge), 0.002)
    if wall:
        p.box("metalMedium", (0, 0.325 * d, z), (0.42 * w, 0.35 * d, 0.23 * h))
    else:
        p.box("metalDark", (0, 0, 0.014 * h), (0.36 * w, d, 0.028 * h))
        p.box("metalMedium", (0, 0.0, 0.0665 * h), (0.085 * w, 0.20 * d, 0.077 * h))


def _drawers(p, w, d, h, n, base=0.0):
    if base:
        p.box("metalDark", (0, 0, base / 2), (w * 0.93, d * 0.84, base))
    z = (h + base) / 2
    p.box("wood", (0, d * 0.04, z), (w, d * 0.92, h - base))
    for i in range(n):
        x = (i + 0.5 - n / 2) * w / n
        p.box("plastic", (x, -0.46 * d, z), (0.985 * w / n, 0.08 * d, 0.89 * (h - base)), 0.004)


def _shelves(p, w, d, h):
    for side in (-1, 1):
        for y in (-0.38, 0.38):
            p.box("metalDark", (0.415 * side * w, y * d, 0.12 * h), (0.026 * w, 0.1 * d, 0.24 * h))
        p.box("wood", (0.345 * side * w, 0, 0.62 * h), (0.31 * w, d, 0.64 * h))
        p.box("plastic", (0.345 * side * w, -0.51 * d, 0.62 * h), (0.295 * w, 0.02 * d, 0.60 * h))
    for z in (0.27, 0.97):
        p.box("wood", (0, 0, z * h), (w, d, 0.06 * h))
    p.box("wood", (0, 0, 0.62 * h), (0.38 * w, d * 0.94, 0.045 * h))
    p.box("metalDark", (0, 0.48 * d, 0.62 * h), (0.38 * w, d * 0.04, 0.64 * h))


def _wardrobe(p, w, d, h, sliding):
    p.box("wood", (0, 0.065 * d, h / 2), (w, d * 0.87, h))
    for side in (-1, 1):
        if sliding:
            front = (-0.41 if side == -1 else -0.465) * d
            p.box("plastic", (side * 0.242 * w, front, h / 2), (0.51 * w, 0.048 * d, 0.977 * h))
            for x in (-0.249, 0.249):
                p.box(
                    "metalMedium",
                    (side * 0.242 * w + x * w, front - 0.029 * d, h / 2),
                    (0.01 * w, 0.01 * d, 0.97 * h),
                )
        else:
            for offset in (-1, 1):
                x = (0.25 * side + offset * 0.125) * w
                for z, height in ((0.412, 0.775), (0.897, 0.18)):
                    p.box("plastic", (x, -0.403 * d, z * h), (0.245 * w, 0.066 * d, height * h))
                p.box(
                    "metalDark",
                    ((0.25 * side + 0.027 * offset) * w, -0.468 * d, 0.43 * h),
                    (0.009 * w, 0.064 * d, 0.21 * h),
                    0.003,
                )


def _entry(p, w, d, h):
    p.box("wood", (0, 0.065 * d, h / 2), (w, d * 0.87, h))
    for side in (-1, 1):
        x = side * 0.249 * w
        p.box("metalMedium", (x, -0.395 * d, h / 2), (0.482 * w, 0.05 * d, 0.91 * h))
        for i in range(10):
            p.box("wood", (x, -0.46 * d, (0.093 + 0.09 * i) * h), (0.48 * w, 0.08 * d, 0.076 * h), 0.004)


def _panel_wardrobe(p, w, d, h, count, sliding):
    plinth = min(0.075, 0.05 * h)
    p.box("metalDark", (0, 0, plinth / 2), (0.95 * w, 0.83 * d, plinth))
    z, height = (h + plinth) / 2, h - plinth
    p.box("wood", (0, 0.055 * d, z), (w, 0.89 * d, height))
    pitch = w / count
    for i in range(count):
        x = (i + 0.5 - count / 2) * pitch
        if sliding:
            # Two tracks. An overlapping centre door slides in front of its neighbours.
            y = -(0.415 + 0.052 * (i % 2)) * d
            panel = 1.025 * pitch
            x *= 1 - 0.025 / (count - 1)
            p.box("plastic", (x, y, z), (panel, 0.044 * d, 0.982 * height), 0.004)
            for side in (-1, 1):
                edge = x + side * (panel / 2 - 0.012 * pitch)
                p.box(
                    "metalMedium", (edge, y - 0.0275 * d, z), (0.023 * pitch, 0.011 * d, 0.98 * height)
                )
        else:
            p.box("plastic", (x, -0.418 * d, z), (0.99 * pitch, 0.056 * d, 0.988 * height), 0.004)
            pull = x + (1 if i % 2 == 0 else -1) * 0.405 * pitch
            p.box("metalDark", (pull, -0.473 * d, 0.46 * h), (0.034 * pitch, 0.054 * d, 0.14 * h), 0.003)


def _open_rack(p, w, d, h, count):
    # No back panel. Keep the sightline between shelves open in both LODs.
    post = min(0.03, 0.06 * w, 0.1 * d)
    board = min(0.028, 0.08 * h / count)
    for x in (-(w - post) / 2, (w - post) / 2):
        for y in (-(d - post) / 2, (d - post) / 2):
            p.box("metalDark", (x, y, h / 2), (post, post, h), 0.004)
    for z in np.linspace(min(0.09, 0.09 * h), h - board / 2, count):
        p.box("wood", (0, 0, z), (w - 2 * post, d, board), 0.004)


def _dispenser(p, w, d, h, top_load):
    body = 0.70 * h if top_load else h
    p.box("plasticDark", (0, 0, 0.02 * body), (0.96 * w, 0.94 * d, 0.04 * body))
    p.box("plastic", (0, 0, 0.29 * body), (w, d, 0.50 * body), 0.018)
    if not top_load:
        p.box("plasticDark", (0, -0.51 * d, 0.30 * body), (0.88 * w, 0.02 * d, 0.45 * body))
    # Recessed filling bay between the lower cabinet and the button panel.
    p.box("plasticDark", (0, 0.20 * d, 0.70 * body), (w, 0.60 * d, 0.32 * body))
    p.box("plastic", (0, 0, 0.93 * body), (w, d, 0.14 * body), 0.015)
    p.box("metal", (0, -0.30 * d, 0.55 * body), (0.84 * w, 0.39 * d, 0.02 * body))
    for x in (-0.21 * w, 0.21 * w):
        p.disk("metal", (x, -0.30 * d, 0.827 * body), 0.043 * w, 0.066 * body)
        p.box("plasticDark", (x, -0.51 * d, 0.93 * body), (0.25 * w, 0.02 * d, 0.055 * body))
    if top_load:
        r = min(w, d) * 0.45
        for z, radius, height in ((0.72, 0.42, 0.04), (0.755, 0.8, 0.03), (0.885, 1, 0.23)):
            p.disk("accent", (0, 0, z * h), radius * r, height * h)


def casework(name, w, d, h, *, steps=1):
    # Reuse the equipment builder and material slots for both detail levels.
    from .equipment import _Parts

    p = _Parts(steps)
    if name in RUN_PITCH:
        _run(p, name, w, d, h)
    elif name in _WARDROBES:
        _panel_wardrobe(p, w, d, h, _WARDROBES[name][1], "Sliding" in name)
    elif name in _RACKS:
        _open_rack(p, w, d, h, _RACKS[name][1])
    elif name in ("waterDispenserTopLoad", "waterDispenserBottomLoad"):
        _dispenser(p, w, d, h, name == "waterDispenserTopLoad")
    elif name in ("televisionWallMounted", "televisionPedestal"):
        _screen(p, w, d, h, name in WALL_MOUNTED)
    elif name == "cabinetTelevisionOpen":
        _shelves(p, w, d, h)
    elif name in ("cabinetTelevisionFloor", "cabinetTelevisionFloating"):
        _drawers(p, w, d, h, 3, base=0 if name in WALL_MOUNTED else h * 0.15)
    elif name.startswith("wardrobeFullHeight"):
        _wardrobe(p, w, d, h, name.endswith("Sliding"))
    elif name == "cabinetEntryLouvered":
        _entry(p, w, d, h)
    elif name == "deskFloating":
        _drawers(p, w, d, h, 2)
    else:
        raise ValueError(f"Unknown casework template {name}")
    return p.finish(np.array([w, d, h]))


def mount_warnings(scene):
    """Check the mounting point on the *cut* shell. These are geometry hints, not structural ratings."""
    from .facing import _DIRECTIONS

    items = [
        (f"{group['id']}/items/{i}", row)
        for group in scene["objects"]
        for i, row in enumerate(group.get("items", ()))
    ]
    mounts = [(key, row) for key, row in items if row[0] in WALL_MOUNTED or row[0] in TABLETOP_TVS]
    if not mounts:
        return []
    # A TV may be attached to a separate authored media panel instead of the wall itself.
    panels = [
        b
        for group in scene["objects"]
        if group["role"] in ("wall", "furniture", "other")
        for b in group.get("boxes", ())
    ]
    tops = [
        b
        for group in scene["objects"]
        if group["role"] in ("furniture", "other")
        for b in group.get("boxes", ())
    ]
    for _, (name, x, y, z, w, d, h, turn) in items:
        if not name.startswith(
            ("cabinet", "table", "paramTable", "desk", "sideTable", "bookcase", "kitchenCabinet")
        ):
            continue
        if turn % 2:
            w, d = d, w
        tops.append([x - w / 2, y - d / 2, z, x + w / 2, y + d / 2, z + h])
    warnings = []
    for key, (name, x, y, z, w, d, h, turn) in mounts:
        if name in WALL_MOUNTED:
            dx, dy = _DIRECTIONS[turn]
            axis = int(dy != 0)
            side = 1 - axis
            point = [x - dx * d / 2, y - dy * d / 2, z + h / 2]
            sign = (dx, dy)[axis]
            face = axis + 3 if sign > 0 else axis
            # A long upper run can lose a support to a new window at either end.
            bays = door_count(name, w) if name in RUN_PITCH else 1
            center = point[side]
            for i in range(bays):
                point[side] = center + w * ((i + 0.5) / bays - 0.5)
                supported = any(
                    b[side] <= point[side] <= b[side + 3]
                    and b[2] <= point[2] <= b[5]
                    and -0.01 <= (point[axis] - b[face]) * sign <= 0.08
                    for b in panels
                )
                if not supported:
                    break
            expected = (
                "back centre near solid wall or panel"
                if bays == 1
                else "each bay backed by solid wall or panel"
            )
        else:
            point = [x, y, z]
            supported = any(
                b[0] <= x <= b[3] and b[1] <= y <= b[4] and abs(z - b[5]) <= 0.025 for b in tops
            )
            expected = (
                "Check the base against the tabletop or console. If there is a gap, "
                "compare televisionWallMounted against the side view and wall support."
            )
        if not supported:
            warnings.append(
                dict(
                    key=key,
                    asset=name,
                    mounting="wall" if name in WALL_MOUNTED else "tabletop",
                    check=expected,
                    point_m=[round(float(v), 4) for v in point],
                )
            )
    return warnings
