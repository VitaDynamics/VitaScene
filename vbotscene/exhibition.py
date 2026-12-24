"""Measured display and service fixtures, with the visitor face at local -Y."""

from math import atan2, cos, hypot, pi, sin

import numpy as np

from . import industrial
from .office import _casters, _rail

SPECS = {
    "sportsNetEnclosure": (
        (2.4, 2.4, 2.4),
        "other",
        "floor",
        "sports booth with adjustable padded frame, net on both sides and rear, clear entrance at -Y",
    ),
    "exhibitFrameOpen": (
        (3.0, 2.0, 2.5),
        "other",
        "floor",
        "open exhibition booth with four corner posts and a header at -Y, no infill or threshold",
    ),
    "exhibitPillar": (
        (0.30, 0.30, 2.1),
        "other",
        "floor",
        "non-structural display post with weighted foot and inset at -Y, height >= 1.5x widest foot axis",
    ),
    "serviceCounterDraped": (
        (1.8, 0.65, 0.90),
        "other",
        "floor",
        "reception table with pleated fabric skirt at -Y and sides, open staff side at +Y",
    ),
    "workbenchTopRack": (
        (1.5, 0.32, 0.85),
        "shelf",
        "tabletop",
        "upper rack supported on an existing worktop, clear lower work area and -Y access",
    ),
    "warningSignFolding": (
        (0.32, 0.40, 0.65),
        "other",
        "floor",
        "folding A-frame safety sign, grip and two hinged panels, warning mark at -Y",
    ),
    "warningSignTabletop": (
        (0.24, 0.26, 0.35),
        "other",
        "tabletop",
        "folding counter sign, four rubber pads on a real top, warning mark at -Y",
    ),
    "whiteboardMobile": (
        (1.25, 0.55, 1.78),
        "other",
        "floor",
        "mobile writing board with twin upright posts and wheeled T-feet, writing surface and tray at -Y",
    ),
    "artistEasel": (
        (0.68, 0.64, 1.65),
        "other",
        "floor",
        "open three-legged artist easel with canvas ledge at -Y, no board or artwork included",
    ),
    "equipmentStand": (
        (0.42, 0.38, 0.85),
        "other",
        "floor",
        "weighted single-post stand, -Y front, flat full-size top at z=height, equipment is separate",
    ),
    **industrial.SPECS,
}

# Limits describe what each mesh can represent, in pre-turn metres. Never rescale
# a measurement silently to force it into a template.
LIMITS = {
    "sportsNetEnclosure": ((1.0, 0.8, 1.6), (8.0, 10.0, 5.0)),
    "exhibitFrameOpen": ((1.0, 0.45, 1.8), (8.0, 8.0, 5.0)),
    "exhibitPillar": ((0.08, 0.08, 0.65), (1.0, 1.0, 5.0)),
    "serviceCounterDraped": ((0.6, 0.25, 0.55), (6.0, 1.6, 1.45)),
    "workbenchTopRack": ((0.35, 0.12, 0.24), (5.0, 0.8, 1.8)),
    "warningSignFolding": ((0.18, 0.16, 0.32), (0.9, 1.0, 1.4)),
    "warningSignTabletop": ((0.10, 0.10, 0.12), (0.55, 0.65, 0.75)),
    "whiteboardMobile": ((0.48, 0.25, 0.85), (3.0, 1.2, 2.5)),
    "artistEasel": ((0.3, 0.23, 0.6), (1.5, 1.3, 2.5)),
    "equipmentStand": ((0.15, 0.15, 0.25), (1.1, 1.1, 1.85)),
    **industrial.LIMITS,
}

ALIASES = {
    "sportsNetEnclosure": (
        "运动围栏",
        "围网",
        "网式围栏",
        "运动网笼",
        "网笼展位",
        "网式展位",
        "网状围栏",
        "sports cage",
        "sports net",
        "netted booth",
        "net enclosure",
        "net cage",
        "batting cage",
        "netted enclosure",
    ),
    "exhibitFrameOpen": (
        "展位框架",
        "开放展位",
        "展台框架",
        "展位骨架",
        "booth frame",
        "exhibition booth",
        "open booth",
        "exhibit frame",
        "open stall",
    ),
    "exhibitPillar": (
        "展架立柱",
        "独立展柱",
        "展位立柱",
        "展示立柱",
        "展台立柱",
        "display pillar",
        "display post",
        "exhibition post",
        "exhibit column",
        "booth post",
        "freestanding post",
    ),
    "serviceCounterDraped": (
        "布裙台",
        "布裙桌",
        "布裙服务台",
        "接待台",
        "接待桌",
        "服务台",
        "draped counter",
        "skirted table",
        "draped table",
        "reception desk",
        "reception counter",
        "service counter",
        "service desk",
        "registration table",
    ),
    "workbenchTopRack": (
        "桌面架",
        "桌上架",
        "桌上置物架",
        "桌面置物架",
        "桌上层架",
        "工作台上层架",
        "桌面书架",
        "桌上书架",
        "tabletop rack",
        "desktop shelf",
        "desk hutch",
        "workbench upper rack",
        "workbench top rack",
        "tabletop shelf",
        "desk shelf",
        "shelf on desk",
    ),
    "warningSignFolding": (
        "折叠警示牌",
        "警示牌",
        "小心地滑",
        "折叠指示牌",
        "wet floor sign",
        "folding safety sign",
        "warning sign",
        "a frame sign",
        "caution sign",
    ),
    "warningSignTabletop": (
        "台面提示牌",
        "桌上折牌",
        "折叠桌牌",
        "countertop placard",
        "folding counter sign",
        "tabletop safety placard",
        "tabletop warning sign",
        "台面警示牌",
    ),
    "whiteboardMobile": (
        "移动白板",
        "带轮白板",
        "落地白板",
        "立式白板",
        "白板架",
        "移动写字板",
        "落地写字板",
        "mobile whiteboard",
        "freestanding whiteboard",
        "standing whiteboard",
        "rolling whiteboard",
        "whiteboard on wheels",
        "whiteboard stand",
        "mobile writing board",
        "mobile dry erase board",
    ),
    "artistEasel": (
        "立式画架",
        "三脚画架",
        "落地画架",
        "木画架",
        "artist easel",
        "painting easel",
        "tripod easel",
    ),
    "equipmentStand": (
        "设备支架",
        "设备台架",
        "仪器支架",
        "仪器台架",
        "器材支架",
        "音箱支架",
        "设备托架",
        "device stand",
        "equipment stand",
        "equipment pedestal",
        "instrument stand",
        "speaker stand",
        "projector stand",
        "equipment support stand",
    ),
    **industrial.ALIASES,
}

# A bare board query can also be satisfied by a wall-mounted catalogue model.
BOARD_QUERIES = ("whiteboard", "white board", "dry erase board", "writing board", "白板", "写字板")

# A one-word lookup is a request for options. Never match these inside a
# different purpose, e.g. "kitchen counter", "phone booth" or "pet cage".
STANDALONE = {
    **dict.fromkeys(ALIASES["warningSignTabletop"], "warningSignTabletop"),
    **dict.fromkeys(("cage", "enclosure", "net", "围栏", "网笼"), "sportsNetEnclosure"),
    **dict.fromkeys(("booth", "stall", "展位", "摊位"), "exhibitFrameOpen"),
    **dict.fromkeys(("pillar", "stanchion", "展柱", "立柱"), "exhibitPillar"),
    **dict.fromkeys(("counter", "reception", "柜台"), "serviceCounterDraped"),
    **dict.fromkeys(("sign", "warning", "caution", "指示牌"), "warningSignFolding"),
    **dict.fromkeys(BOARD_QUERIES, "whiteboardMobile"),
    **dict.fromkeys(("画架", "easel"), "artistEasel"),
    **dict.fromkeys(("stand", "pedestal"), "equipmentStand"),
}


class PartialExtent(ValueError):
    """A single axis below the supported range, with no valid XY swap."""

    def __init__(self, name, error):
        self.asset = name
        super().__init__(error)


def validate(name, size):
    low, high = LIMITS[name]
    extent = np.asarray(size, float)
    if extent.shape != (3,) or not ((extent >= low) & (extent <= high)).all():
        error = f"{name} local [width, depth, height] must be within {low} to {high} m"
        if extent.shape == (3,):
            swapped = extent[[1, 0, 2]]
            if ((swapped >= low) & (swapped <= high)).all():
                error += f". If measured in world XYZ, verify turn 1 or 3 and retry {swapped.tolist()}"
            elif (extent > 0).all() and (extent <= high).all() and (extent < low).sum() == 1:
                raise PartialExtent(name, error)
        raise ValueError(error)
    if name == "exhibitPillar" and extent[2] < 1.5 * max(extent[:2]):
        raise ValueError("Display post height must be at least 1.5 times its largest base dimension")
    if (
        name in {"labChamberUprightOpen", "labChamberUprightOpenMobile"}
        and extent[1] < industrial.LEAF * extent[0] + 0.40
    ):
        raise ValueError(
            "Open cabinet depth must include the leaf (0.78 x width) and at least 0.40 m of body"
        )
    if name == "equipmentMeshPanel" and extent[1] > 0.5 * extent[2]:
        raise ValueError("Check the mesh panel's local depth including lean, at most half the height")


def _whiteboard(p, w, d, h):
    s = min(0.035, w * 0.045, h * 0.026, d * 0.10)
    wheel = min(0.075, h * 0.05, d * 0.17)
    x, bottom = (w - s) / 2, h * 0.25
    _casters(p, x, d / 2 - wheel * 0.55, wheel)
    for a in (-x, x):
        p.box("metalMedium", (a, 0, wheel + s / 2), (s, d, s))
        low = wheel + s
        _rail(p, "metal", (a, 0, (h + low) / 2), (s, s, h - low))
    for z in (bottom, h - s / 2):
        _rail(p, "metal", (0, 0, z), (w - 2 * s, s, s))
    low, high = bottom + s / 2, h - s
    p.box("plastic", (0, 0, (high + low) / 2), (w - 2 * s, 0.56 * s, high - low), s * 0.08)
    tray = min(0.11, d * 0.34)
    _rail(p, "metalDark", (0, -(s + tray) / 2, bottom), (0.86 * w, tray, 0.35 * s))
    _rail(p, "metalDark", (0, -tray - s * 0.4, bottom + s * 0.35), (0.86 * w, 0.2 * s, 0.35 * s))


def _easel(p, w, d, h):
    s = min(0.045, w * 0.07, d * 0.08, h * 0.04)
    y0, y1 = -0.4 * d, 0.02 * d
    low, high = 0.5 * s, h - 1.5 * s

    def leg(x, y, top_x):
        dx, dy, dz = top_x - x, y1 - y, high - low
        p.box(
            "wood",
            ((x + top_x) / 2, (y + y1) / 2, (low + high) / 2),
            (s, s, hypot(dx, dy, dz)),
            0.003,
            pitch=-atan2(dy, hypot(dx, dz)),
            spin=-atan2(dx, dz),
        )
        _rail(p, "rubber", (x, y, low / 2), (s, s, low))

    for side in (-1, 1):
        leg(side * (w - s) / 2, y0, side * 0.11 * w)
    leg(0, (d - s) / 2, 0)
    _rail(p, "metalMedium", (0, y1, high), (0.43 * w, 1.18 * s, 1.45 * s))
    # Leave the space above the ledge open unless the author places artwork.
    for t, width in ((0.36, 0.92 * w), (0.82, 0.50 * w)):
        y = y0 + t * (y1 - y0)
        z = low + t * (high - low)
        _rail(p, "wood", (0, y - s, z), (width, s, s))
        if t < 0.5:
            p.box("wood", (0, y - 2.5 * s, z), (width, 2 * s, 0.52 * s), 0.003)
        else:
            p.disk("metalDark", (0, y - 1.7 * s, z), 0.46 * s, 0.5 * s, pitch=pi / 2, sides=12)


def _equipment_stand(p, w, d, h):
    t = min(0.035, h * 0.065, min(w, d) * 0.1)
    leg = min(0.15, min(w, d) * 0.30)
    _rail(p, "rubber", (0, 0, 0.25 * t), (0.9 * w, 0.9 * d, 0.5 * t))
    p.box("plastic", (0, 0, t), (w, d, t), t * 0.24)
    p.box("plastic", (0, 0, h / 2), (leg, leg, h - 3 * t), leg * 0.09)
    _rail(p, "metalDark", (0, -0.51 * leg, h * 0.60), (0.38 * leg, 0.04 * leg, 0.18 * h))
    _rail(p, "metalMedium", (0, 0, h - 1.25 * t), (0.7 * w, 0.7 * d, 0.5 * t))
    # Pad and device remain separate objects with a shared contact plane.
    _rail(p, "plastic", (0, 0, h - t / 2), (w, d, t))


def _net(p, axis, offset, span, height, tube):
    """Use individual dark cords so open areas stay transparent to depth tests."""
    thickness = min(0.009, tube / 7)
    for vertical, length in ((True, span), (False, height)):
        divisions = min(24, max(5, round(length / 0.12)))
        for t in np.arange(1, divisions) / divisions:
            xyz = [0, 0, height / 2]
            size = [thickness] * 3
            xyz[1 - axis] = offset
            if vertical:
                xyz[axis] = (t - 0.5) * span
                size[2] = height - tube
            else:
                xyz[1 - axis] -= np.sign(offset) * thickness
                xyz[2] = height * t
                size[axis] = span
            _rail(p, "rubber", xyz, size)


def _frame(p, w, d, h, *, net):
    s = min(0.085, w * 0.06, d * 0.09, h * 0.035)
    x, y = (w - s) / 2, (d - s) / 2
    for a in (-x, x):
        for b in (-y, y):
            p.box("plastic", (a, b, h / 2), (s, s, h - 2 * s), s / 5)
            _rail(p, "rubber", (a, b, s / 2), (s, s, s))
        for z in [s / 2, h - s / 2] if net else [h - s / 2]:
            _rail(p, "plastic", (a, 0, z), (s, d - 2 * s, s))
        if net:
            _net(p, 1, a, 2 * y, h, s)
    for b in (-y, y):
        _rail(p, "plastic", (0, b, h - s / 2), (w, s, s))
    if net:
        _rail(p, "plastic", (0, y, s / 2), (w - 2 * s, s, s))
        _net(p, 0, y, 2 * x, h, s)
    else:
        _rail(p, "metalDark", (0, -y, h - 1.75 * s), (w - 2 * s, s * 0.64, s * 1.5))


def _pillar(p, w, d, h):
    foot = min(0.06, h * 0.045)
    p.box("rubber", (0, 0, foot / 2), (w, d, foot))
    p.box("plastic", (0, 0, h / 2), (0.86 * w, 0.86 * d, h - 2 * foot))
    p.box("metalDark", (0, 0, h - foot / 2), (0.90 * w, 0.90 * d, foot))
    _rail(p, "metalMedium", (0, -0.435 * d, h / 2), (0.09 * w, 0.02 * d, 0.83 * h))


def _counter(p, w, d, h):
    top = min(0.04, 0.05 * h)
    p.box("plastic", (0, 0, h - top / 2), (w, d, top))
    for a in np.linspace(-0.42 * w, 0.42 * w, max(2, int(np.ceil(w / 1.6)) + 1)):
        for b in (-0.35 * d, 0.35 * d):
            _rail(p, "metalDark", (a, b, (h - top) / 2), (top, top, h - top))
    # A continuous pleated fabric return on the three public sides. The back
    # stays open so the counter reads correctly from the staff side as well.
    x, y = 0.48 * w, 0.47 * d
    pleat = min(0.025, d * 0.05)
    path, inside = [], []
    for start, end, inward in [
        ((-x, y), (-x, -y), (pleat, 0)),
        ((-x, -y), (x, -y), (0, pleat)),
        ((x, -y), (x, y), (-pleat, 0)),
    ]:
        folds = min(50, max(2, round(np.linalg.norm(np.subtract(end, start)) / 0.10)))
        points = np.linspace(start, end, 2 * folds + 1)
        points[1::2] += inward
        path.extend(points[:-1])
        inside.extend(points[:-1] + np.asarray(inward) * (0.002 / pleat))
        if start[1] == -y:
            inside[-2 * folds] = [np.sign(start[0]) * (x - 0.002), -y + 0.002]
    path.append((x, y))
    inside.append((x - 0.002, y))
    bottom = np.column_stack((path, np.full(len(path), 0.025 * h)))
    upper = bottom + [0, 0, h - top - 0.025 * h]
    # Give the fabric a thin closed cross section. A pair of coincident faces
    # flickers in viewers and contributes no volume to the contact test.
    inner = np.column_stack((inside, bottom[:, 2]))
    rings = np.stack([bottom, upper, inner + (upper - bottom), inner], axis=1)
    a, b = rings[:-1], rings[1:]
    panels = np.stack([a, b, np.roll(b, -1, axis=1), np.roll(a, -1, axis=1)], axis=2)
    faces = np.concatenate([panels.reshape(-1, 4, 3), rings[:1], rings[-1:, ::-1]])
    triangles = faces[:, [[0, 1, 2], [0, 2, 3]]]
    p.add("fabric", triangles.reshape(-1, 3, 3), (0, 0, 0))


def _rack(p, w, d, h):
    s = min(0.035, 0.10 * d, 0.06 * h)
    for x in np.linspace(-(w - s) / 2, (w - s) / 2, int(np.ceil(w / 1.6)) + 1):
        for y in (-0.39 * d, 0.39 * d):
            _rail(p, "metalDark", (x, y, (h - s) / 2), (s, s, h - s))
    for z in np.linspace(h - s / 2, 0.53 * h, max(1, round(h / 0.45))):
        p.box("wood", (0, 0, z), (w, d, s), s * 0.15)
    _rail(p, "metalMedium", (0, (d - s) / 2, h - 1.5 * s), (w, s, s))


def _sign(p, w, d, h):
    thickness = min(0.025, d * 0.08, h * 0.04)
    run, rise = d / 2 - thickness, h - 2 * thickness
    angle, length = atan2(run, rise), hypot(run, rise)
    for side in (-1, 1):
        pitch = side * angle

        def center(t, offset=0, side=side):
            return (
                0,
                side * ((1 - t) * run + offset * cos(angle)),
                thickness + t * rise + offset * sin(angle),
            )

        for x in (-0.41 * w, 0.41 * w):
            _, y, z = center(0.5)
            _rail(p, "plastic", (x, y, z), (0.16 * w, thickness, length), pitch)
            _rail(p, "rubber", (x, side * run, thickness / 2), (0.18 * w, thickness, thickness))
        _rail(p, "plastic", center(0.50), (0.66 * w, thickness, 0.68 * length), pitch)
        if side == -1:
            for t, scale in ((0.59, 0.23), (0.35, 0.075)):
                _rail(
                    p,
                    "rubber",
                    center(t, thickness * 0.55),
                    (0.11 * w, thickness * 0.14, length * scale),
                    pitch,
                )
    p.box("metalDark", (0, 0, h - thickness), (w, thickness * 2, thickness * 2))


_BUILDERS = {
    "sportsNetEnclosure": lambda *args: _frame(*args, net=True),
    "exhibitFrameOpen": lambda *args: _frame(*args, net=False),
    "exhibitPillar": _pillar,
    "serviceCounterDraped": _counter,
    "workbenchTopRack": _rack,
    "warningSignFolding": _sign,
    "warningSignTabletop": _sign,
    "whiteboardMobile": _whiteboard,
    "artistEasel": _easel,
    "equipmentStand": _equipment_stand,
    **industrial.BUILDERS,
}


def exhibition(name, w, d, h, *, steps=1):
    from .equipment import _Parts

    validate(name, (w, d, h))
    p = _Parts(steps)
    _BUILDERS[name](p, w, d, h)
    for slot, xyz, color in p.finish(np.array([w, d, h])):
        if name in ("warningSignFolding", "warningSignTabletop") and slot == "plastic":
            color[:3] = (246, 190, 38)
        if name == "equipmentStand" and slot == "plastic":
            color[:3] = (54, 57, 62)
        yield slot, xyz, color
