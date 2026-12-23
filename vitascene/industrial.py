"""Measured equipment shells. A door, a grille and the machine behind it have different visibility."""

from math import atan2, cos, hypot, pi, sin

import numpy as np

from .office import _casters, _rail

# Case finishes use the paintable coating slot. Hardware and dark windows remain separate.
SPECS = {
    "labChamberUpright": (
        (1.35, 1.10, 2.0),
        "appliance",
        "floor",
        "fixed upright test cabinet, controller at -Y. For a projecting leaf search open test chamber",
    ),
    "labChamberUprightOpen": (
        (1.35, 2.15, 2.0),
        "appliance",
        "floor",
        "fixed upright test cabinet, open at -Y. Left door at 90 degrees. Depth includes leaf (0.78 x width)",
    ),
    "labChamberUprightMobile": (
        (1.35, 1.10, 2.0),
        "appliance",
        "floor",
        "upright equipment cabinet on casters with closed observation door and controls at -Y",
    ),
    "labChamberUprightOpenMobile": (
        (1.35, 2.15, 2.0),
        "appliance",
        "floor",
        "upright cabinet on casters, open at -Y. Left door at 90 degrees. Include leaf (0.78 x width) in depth",
    ),
    "labChamberChest": (
        (1.55, 0.85, 1.12),
        "appliance",
        "floor",
        "wheeled low test chamber, sloped lid, side control housing and round ports at -Y. Include casters in height",
    ),
    "equipmentMeshPanel": (
        (1.25, 0.18, 1.08),
        "other",
        "floor",
        "separate floor-resting wire grid, open cells, -Y front. Give full footprint depth including lean towards +Y",
    ),
}

LIMITS = {
    "labChamberUpright": ((0.55, 0.42, 0.95), (3.2, 2.8, 3.2)),
    "labChamberUprightOpen": ((0.65, 0.98, 1.10), (3.2, 4.8, 3.2)),
    "labChamberChest": ((0.65, 0.40, 0.55), (3.2, 1.9, 1.85)),
    "equipmentMeshPanel": ((0.30, 0.02, 0.30), (3.0, 0.60, 2.6)),
}

LIMITS["labChamberUprightMobile"] = LIMITS["labChamberUpright"]
LIMITS["labChamberUprightOpenMobile"] = LIMITS["labChamberUprightOpen"]

ALIASES = {
    "labChamberUpright": (
        "环境试验箱",
        "环境舱",
        "试验舱",
        "高低温箱",
        "恒温恒湿箱",
        "试验机柜",
        "工业机柜",
        "设备机柜",
        "environmental test chamber",
        "environmental chamber",
        "climate chamber",
        "climatic chamber",
        "temperature chamber",
        "thermal chamber",
        "test cabinet",
        "industrial cabinet",
        "industrial machine",
        "machine enclosure",
        "testing machine",
        "industrial tester",
        "lab testing machine",
        "equipment cabinet",
    ),
    "labChamberUprightOpen": (
        "开门试验箱",
        "敞门试验舱",
        "开门环境舱",
        "open chamber",
        "open test chamber",
        "open door test chamber",
        "open equipment cabinet",
    ),
    "labChamberUprightMobile": (
        "带轮立式设备柜",
        "带轮立式试验箱",
        "wheeled upright cabinet",
        "tall equipment cabinet on casters",
    ),
    "labChamberUprightOpenMobile": (
        "带轮开门试验箱",
        "带轮敞门环境舱",
        "open chamber on casters",
        "open wheeled equipment cabinet",
    ),
    "labChamberChest": (
        "盐雾箱",
        "盐雾试验箱",
        "盐雾试验机",
        "带轮卧式试验箱",
        "带轮卧式机柜",
        "斜盖试验箱",
        "卧式试验箱",
        "salt spray chamber",
        "salt fog chamber",
        "salt spray test chamber",
        "corrosion test chamber",
        "top loading test chamber",
        "sloped lid test chamber",
        "test chest",
        "wheeled test chest",
        "mobile test chest",
    ),
    "equipmentMeshPanel": (
        "金属网板",
        "防护网板",
        "钢丝网片",
        "网格护板",
        "金属网片",
        "金属网隔断",
        "wire mesh panel",
        "wire grid panel",
        "metal mesh panel",
        "mesh guard",
        "steel mesh screen",
        "machine guard panel",
        "mesh partition",
    ),
}


def specialists(phrase, matches, size):
    """Identify state after matching the purpose. A wheel is not evidence of a sloped lid."""
    words = set(phrase.split())
    if words & {"chair", "sofa", "sports", "pet", "shelf", "basket", "fan"}:
        return matches - ALIASES.keys()
    if (
        "equipmentMeshPanel" in matches
        or phrase in {"wire mesh", "网板", "网格板"}
        or words & {"mesh", "grid"}
        and words & {"panel", "partition", "grille", "guard"}
    ):
        return {"equipmentMeshPanel"}
    chamber = (
        phrase in {"chamber", "测试箱", "带轮机柜"}
        or "试验箱" in phrase
        or (
            "chamber" in words
            and words
            & {
                "test",
                "testing",
                "lab",
                "laboratory",
                "climatic",
                "humidity",
                "industrial",
                "environment",
            }
        )
    )
    if not (matches & ALIASES.keys() or chamber):
        return matches
    fixed = (
        words & {"stationary", "fixed"}
        or any(
            f"{prefix} {kind}" in phrase
            for prefix in ("without", "non", "no")
            for kind in ("wheels", "casters", "castors", "wheeled")
        )
        or any(q in phrase for q in ("无轮", "不带轮", "固定式"))
    )
    rolls = words & {"wheeled", "mobile", "rolling", "casters", "castors", "wheels"} or any(
        q in phrase for q in ("带轮", "脚轮", "移动式")
    )
    mobile = bool(rolls and not fixed)
    opened = "open" in words or any(q in phrase for q in ("开门", "敞门", "门打开"))
    upright = words & {"upright", "tall", "vertical"} or "立式" in phrase
    if "labChamberChest" in matches:
        if fixed or opened or upright:
            # No fixed-foot or open-lid chest is available. A swinging cabinet
            # door or a second support style would change the measured shape.
            return set()
        return {"labChamberChest"}
    if mobile and not (opened or upright):
        # With ambiguous language, use local (pre-turn) proportions to choose the shell.
        # The alternatives have incompatible size limits; an explicit form always wins.
        if words & {"low", "horizontal"} or "卧式" in phrase:
            return {"labChamberChest"}
        if (
            size is not None
            and len(size) == 3
            and size[2] <= min(LIMITS["labChamberChest"][1][2], size[0])
        ):
            return {"labChamberChest"}
    name = "labChamberUpright" + ("Open" if opened else "") + ("Mobile" if mobile else "")
    return {name}


LEAF = 0.78


def _upright(p, w, d, h, opened, mobile):
    """Full-depth base and narrow control column below a recessed working volume."""
    hinge = -0.29 * w
    top = 0.95 * h
    low = 0.35 * h
    t = min(0.052, 0.045 * w, 0.08 * d)
    front = -d / 2 + (LEAF * w if opened else 1.5 * t)
    depth = d / 2 - front
    center = (d / 2 + front) / 2
    feet = min(0.115, 0.07 * h, 0.19 * depth) if mobile else min(0.075, 0.055 * h)
    if mobile:
        _casters(p, 0.4 * w, 0.37 * depth, feet, center_y=center)
    else:
        for x in (-0.4 * w, 0.4 * w):
            for y in (front + 0.13 * depth, front + 0.87 * depth):
                _rail(p, "rubber", (x, y, feet / 2), (0.08 * w, 0.11 * depth, feet))
    p.box("plastic", (0, center, (feet + low) / 2), (w, depth, low - feet), 0.012)
    p.box("plastic", (0, center, (top + h) / 2), (w, depth, h - top), 0.009)
    for a, b in [(-0.5, -0.29), (0.43, 0.5)]:
        p.box("plastic", ((a + b) * w / 2, center, (low + top) / 2), ((b - a) * w, depth, top - low))
    _rail(
        p,
        "metalMedium",
        (0.07 * w, d / 2 - 0.08 * depth, (top + low) / 2),
        (0.72 * w, 0.16 * depth, top - low),
    )
    if opened:
        _rail(
            p,
            "metalMedium",
            (0.07 * w, front + 0.45 * depth, 0.625 * h),
            (0.72 * w, 0.74 * depth, 0.012 * h),
        )
        _rail(
            p, "metal", (0.07 * w, front + 0.08 * depth, 0.626 * h), (0.72 * w, 0.014 * depth, 0.021 * h)
        )
    # Grille slats and controls sit on the front, without filling the air beneath the door.
    for k in range(5):
        _rail(
            p,
            "metalDark",
            (-0.25 * w, front - 0.055 * t, (0.145 + 0.029 * k) * h),
            (0.28 * w, 0.11 * t, 0.011 * h),
        )
    p.box("metalDark", (-0.397 * w, front - 0.09 * t, 0.75 * h), (0.145 * w, 0.18 * t, 0.16 * h), 0.002)
    _rail(p, "display", (-0.397 * w, front - 0.20 * t, 0.77 * h), (0.114 * w, 0.04 * t, 0.088 * h))
    for x in (-0.43, -0.39, -0.35):
        p.disk(
            "metalMedium",
            (x * w, front - 0.23 * t, 0.695 * h),
            0.011 * w,
            0.12 * t,
            pitch=pi / 2,
            sides=12,
        )
    for z in (0.39, 0.9):
        _rail(p, "metalDark", (hinge, front - 0.35 * t, z * h), (0.8 * t, 0.7 * t, 0.052 * h))

    # Same door in both states. An open vision port must still see the actual scene beyond it.
    def panel(slot, u, v, z, span, width, rise):
        if opened:
            _rail(p, slot, (hinge + v, front - u, z), (width, span, rise))
        else:
            _rail(p, slot, (hinge + u, front + v, z), (span, width, rise))

    mid = LEAF * w / 2
    for z in (0.439, 0.867):
        panel("plastic", mid, -0.55 * t, z * h, LEAF * w, t, 0.196 * h)
    for u in (0.094, 0.686):
        panel("plastic", u * w, -0.55 * t, 0.653 * h, 0.188 * w, t, 0.232 * h)
    for z in (0.55, 0.756):
        panel("rubber", mid, -0.55 * t, z * h, 0.404 * w, 0.90 * t, 0.026 * h)
    for u in (0.204, 0.576):
        panel("rubber", u * w, -0.55 * t, 0.653 * h, 0.032 * w, 0.9 * t, 0.18 * h)
    if not opened:
        panel("display", mid, -0.55 * t, 0.653 * h, 0.34 * w, 0.18 * t, 0.18 * h)
    panel("metalDark", 0.70 * w, -1.275 * t, 0.65 * h, 0.036 * w, 0.45 * t, 0.175 * h)


def _hood(p, profile, left, right):
    """Closed convex lid with planar slopes, extruded between its two end faces."""
    a, b = [np.c_[np.full(len(profile), x), profile] for x in (left, right)]
    sides = np.stack((a, np.roll(a, -1, axis=0), np.roll(b, -1, axis=0), b), axis=1)
    idx = np.array([[0, i, i + 1] for i in range(1, len(profile) - 1)])
    triangles = sides[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 3)
    p.add("plastic", np.concatenate((triangles, a[idx[:, ::-1]], b[idx])), (0, 0, 0))


def _chest(p, w, d, h):
    wheel = min(0.12, 0.12 * h, 0.19 * d)
    _casters(p, 0.42 * w, 0.36 * d, wheel)
    foot = 0.026 * h
    base = wheel + foot
    _rail(p, "metalMedium", (0, 0, wheel + foot / 2), (0.99 * w, 0.95 * d, foot))
    p.box(
        "plastic",
        (-0.085 * w, 0.02 * d, (base + 0.72 * h) / 2),
        (0.83 * w, 0.96 * d, 0.72 * h - base),
        0.012,
    )
    p.box("plastic", (0.42 * w, 0.11 * d, (base + 0.56 * h) / 2), (0.16 * w, 0.74 * d, 0.56 * h - base))
    _rail(p, "display", (0.42 * w, -0.27 * d, 0.46 * h), (0.11 * w, 0.02 * d, 0.088 * h))
    for z in (0.26, 0.30, 0.34):
        _rail(p, "metalDark", (0.42 * w, -0.265 * d, z * h), (0.093 * w, 0.01 * d, 0.012 * h))
    for x in (-0.238, 0.065):
        r = min(0.065 * h, 0.047 * w)
        p.disk("metalDark", (x * w, -0.47 * d, 0.345 * h), r, 0.020 * d, pitch=pi / 2, sides=20)
        p.disk("display", (x * w, -0.481 * d, 0.345 * h), 0.78 * r, 0.006 * d, pitch=pi / 2, sides=20)
    _rail(p, "rubber", (-0.085 * w, 0.008 * d, 0.729 * h), (0.83 * w, 0.984 * d, 0.018 * h))
    front = (-0.484 * d, 0.768 * h)
    ridge = (0.026 * d, h)
    _hood(
        p,
        [
            (-0.484 * d, 0.738 * h),
            (0.5 * d, 0.738 * h),
            (0.5 * d, 0.80 * h),
            (0.24 * d, h),
            ridge,
            front,
        ],
        -0.5 * w,
        0.33 * w,
    )
    angle = atan2(ridge[1] - front[1], ridge[0] - front[0])
    length = hypot(ridge[1] - front[1], ridge[0] - front[0])
    for mat, size, off in [("metalMedium", 0.45, 0.005), ("display", 0.39, 0.012)]:
        y = 0.5 * (front[0] + ridge[0]) - off * sin(angle)
        z = 0.5 * (front[1] + ridge[1]) + off * cos(angle)
        _rail(p, mat, (-0.085 * w, y, z), (size * w, (size - 0.06) * length, 0.009), angle)
    _rail(p, "metalDark", (-0.085 * w, -0.492 * d, 0.742 * h), (0.19 * w, 0.016 * d, 0.035 * h))


def _mesh(p, w, d, h):
    """A single leaning guard with real through-holes between the welded wires."""
    t = min(0.033, 0.72 * d, 0.055 * w, 0.055 * h)
    angle = -atan2(d - t, h - t)
    length = hypot(h - t, d - t) + t

    def bar(slot, x, y, z, size, rounded=False):
        center = (x, y * cos(angle) - z * sin(angle), y * sin(angle) + z * cos(angle))
        if rounded:
            p.box(slot, center, size, t * 0.13, pitch=angle)
        else:
            _rail(p, slot, center, size, angle)

    for side in (-1, 1):
        bar("plastic", side * (w - t) / 2, 0, 0, (t, t, length), True)
        bar("plastic", 0, 0, side * (length - t) / 2, (w - 2 * t, t, t))
    bar("plastic", 0, 0, 0, (w - 2 * t, t, 1.4 * t))
    wire = min(0.0045, 0.20 * t)
    across = min(56, max(5, round((w - 2 * t) / 0.036)))
    rows = min(28, max(3, round((length / 2 - 1.7 * t) / 0.036)))
    for x in np.linspace(-w / 2 + t, w / 2 - t, across + 1)[1:-1]:
        bar("metalMedium", x, wire / 2, 0, (wire, wire, length - 2 * t))
    for side in (-1, 1):
        for z in np.linspace(0.7 * t, length / 2 - t, rows + 1)[1:-1]:
            bar("metalMedium", 0, -wire / 2, side * z, (w - 2 * t, wire, wire))


BUILDERS = {
    "labChamberUpright": lambda p, w, d, h: _upright(p, w, d, h, False, False),
    "labChamberUprightOpen": lambda p, w, d, h: _upright(p, w, d, h, True, False),
    "labChamberUprightMobile": lambda p, w, d, h: _upright(p, w, d, h, False, True),
    "labChamberUprightOpenMobile": lambda p, w, d, h: _upright(p, w, d, h, True, True),
    "labChamberChest": _chest,
    "equipmentMeshPanel": _mesh,
}
