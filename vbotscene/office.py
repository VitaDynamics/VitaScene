"""Freestanding workspace assets in metres. Turn zero presents the usable face to -Y."""

from math import atan2, cos, hypot, pi, sin, tau

import numpy as np

SPECS = {
    "officeWorkstationPair": (
        (1.40, 1.42, 0.75),
        "desk",
        "floor",
        "two opposing desk tops, central cable tray and open square tube frames, no accessories",
    ),
    "officeChairMesh": (
        (0.66, 0.66, 1.15),
        "chair",
        "floor",
        "swivel task chair, mesh back, headrest, armrests and five spoke caster base",
    ),
    "officePedestal": (
        (0.40, 0.50, 0.59),
        "storage",
        "floor",
        "mobile underdesk cabinet with two shallow drawers and one deep file drawer",
    ),
    "officeCopier": (
        (0.62, 0.68, 1.15),
        "appliance",
        "floor",
        "multifunction printer with document feeder, recessed output tray and paper drawers",
    ),
    "towerAirConditioner": (
        (0.43, 0.43, 1.82),
        "appliance",
        "floor",
        "tall cylindrical air conditioner, narrow vertical outlet with louvers and round base",
    ),
    "officeUtilityCart": (
        (0.50, 0.80, 0.87),
        "other",
        "floor",
        "flat platform trolley with four wheels and upright rear push handle",
    ),
    "officeQuadrupedParked": (
        (0.34, 0.70, 0.31),
        "other",
        "floor",
        "parked quadruped with four folded legs, raised head and front sensor visor",
    ),
}

ALIASES = {
    "officeWorkstationPair": (
        "双面工位",
        "对坐工位",
        "面对面办公桌",
        "双人对坐办公桌",
        "面对面工位",
        "双面办公桌",
        "paired workstation",
        "double sided workstation",
        "back to back desks",
        "facing desks",
    ),
    "officeChairMesh": (
        "网背办公椅",
        "网布椅",
        "网椅",
        "转椅",
        "办公椅",
        "办公转椅",
        "人体工学椅",
        "电脑椅",
        "office chair",
        "mesh office chair",
        "mesh chair",
        "swivel chair",
        "task chair",
        "ergonomic chair",
    ),
    "officePedestal": (
        "桌下柜",
        "桌下抽屉柜",
        "活动柜",
        "办公抽屉柜",
        "三抽活动柜",
        "移动文件柜",
        "桌下活动柜",
        "mobile pedestal",
        "office pedestal",
        "rolling pedestal",
        "underdesk pedestal",
        "under desk cabinet",
        "under desk drawer",
        "under desk drawers",
        "rolling file cabinet",
    ),
    "officeCopier": (
        "复印机",
        "打印机",
        "复合机",
        "打印复印一体机",
        "落地打印机",
        "photocopier",
        "copier",
        "printer",
        "multifunction printer",
    ),
    "towerAirConditioner": (
        "柜式空调",
        "立式空调",
        "空调柜机",
        "圆柱空调",
        "落地空调",
        "tower ac",
        "tower air conditioner",
        "floor standing air conditioner",
    ),
    "officeUtilityCart": (
        "平板手推车",
        "平板推车",
        "手推车",
        "搬运车",
        "平台车",
        "平板小车",
        "platform trolley",
        "flatbed cart",
        "platform cart",
        "push cart",
    ),
    "officeQuadrupedParked": (
        "机器狗",
        "四足机器人",
        "机械狗",
        "四足机器狗",
        "四足机械狗",
        "robot dog",
        "quadruped robot",
        "parked quadruped",
    ),
}


def _rail(p, material, center, size, pitch=0):
    """Thin straight rails and trim only need twelve triangles at either detail level."""
    from .geometry import box_triangles

    half = np.asarray(size) / 2
    p.add(material, box_triangles([*-half, *half]), center, pitch=pitch)


def _casters(p, x, y, height, *, center_y=0.0):
    r = 0.41 * height
    for i in (-x, x):
        for j in (center_y - y, center_y + y):
            p.disk("rubber", (i, j, r), r, r, spin=pi / 2, sides=12)
            _rail(p, "metalMedium", (i, j, height - r / 2), (0.68 * r, r, r))


def _workstation(p, w, d, h):
    # One measured facing pair. Monitors, chairs and drawer units require separate observations.
    slab = min(0.028, 0.06 * h)
    leg = min(0.045, 0.05 * w, 0.05 * d, 0.08 * h)
    tray = min(0.07, 0.08 * d)
    span = (d - tray) / 2
    rise = h - slab
    _rail(p, "metalDark", (0, 0, rise - 0.25 * leg), (w - 2 * leg, tray + leg, 0.5 * leg))
    for side in (-1, 1):
        y = side * (tray + span) / 2
        p.box("plastic", (0, y, h - slab / 2), (w, span, slab), 0.004)
        _rail(p, "metal", (0, y, rise - leg / 2), (w - 3 * leg, leg, leg))
        for x in (leg - w / 2, w / 2 - leg):
            _rail(p, "metal", (x, y, rise - leg / 2), (leg, span - 2 * leg, leg))
            for end in (-1, 1):
                pos = y + end * (span - 3 * leg) / 2
                _rail(p, "metal", (x, pos, (rise - leg) / 2), (leg, leg, rise - leg))


def _chair(p, w, d, h):
    from .forms import _round_shape

    seat = min(0.47, 0.46 * h)
    r = min(0.04 * w, 0.04 * d, 0.06 * seat)
    # Five splayed spokes share a piston. The caster wheels roll along the desk approach.
    hub = 2 * r + 0.025 * seat
    spoke = _round_shape(0.44 * w, 0.064 * w, 0.070 * seat, 0.009, p.steps)
    for i in range(5):
        a = i * tau / 5 - pi / 2
        c, s = cos(a), sin(a)
        arm = (spoke + [0.22 * w, 0, 0]) @ [[c, s, 0], [-s, c, 0], [0, 0, 1]]
        arm[..., 1] *= d / w
        p.add("metal", arm, (0, 0, hub))
        p.disk("rubber", (0.418 * c * w, 0.418 * s * d, r), r, 1.28 * r, spin=pi / 2, sides=12)
    p.disk("metalDark", (0, 0, (hub + 0.43 * seat) / 2), 0.059 * w, 0.43 * seat - hub, sides=12)
    p.disk("metal", (0, 0, 0.625 * seat), 0.036 * w, 0.39 * seat, sides=12)
    p.box("plasticDark", (0, -0.035 * d, 0.855 * seat), (0.75 * w, 0.68 * d, 0.09 * seat), 0.022)
    p.box("fabric", (0, -0.044 * d, 0.95 * seat), (0.78 * w, 0.73 * d, 0.10 * seat), 0.032)
    for x in (-0.442 * w, 0.442 * w):
        _rail(p, "plasticDark", (0.89 * x, 0, 0.85 * seat), (0.15 * w, 0.09 * d, 0.06 * seat))
        _rail(p, "plasticDark", (x, 0, 1.125 * seat), (0.04 * w, 0.072 * d, 0.50 * seat))
        p.box("rubber", (x, -0.05 * d, 1.4 * seat), (0.092 * w, 0.35 * d, 0.065 * seat), 0.012)

    # A tilted open frame carries individual fabric strips and a separate headrest.
    rise, run = h - seat, 0.135 * d
    slope = -atan2(run, rise)
    length = hypot(run, rise)

    def point(x, t):
        return (x * w, 0.30 * d + t * run, seat + t * rise)

    for x in (-0.346, 0.346):
        p.box("plasticDark", point(x, 0.368), (0.050 * w, 0.059 * d, 0.91 * length), pitch=slope)
    for z in (0.12, 0.79):
        p.box("plasticDark", point(0, z), (0.67 * w, 0.05 * d, 0.055 * length), pitch=slope)
    for i in range(18):
        _rail(p, "fabric", point(0, 0.17 + 0.034 * i), (0.65 * w, 0.013 * d, 0.026 * length), slope)
    _rail(p, "metalDark", point(0, 0.855), (0.11 * w, 0.038 * d, 0.11 * length), slope)
    p.box("fabric", point(0, 0.94), (0.46 * w, 0.115 * d, 0.12 * length), 0.028)


def _pedestal(p, w, d, h):
    base = min(0.045, 0.08 * h, 0.12 * min(w, d))
    _casters(p, 0.40 * w, 0.40 * d, base)
    p.box("plastic", (0, 0, 0.98 * h), (w, d, 0.04 * h), 0.006)
    body = 0.96 * h - base
    p.box("plastic", (0, 0.02 * d, base + body / 2), (w, 0.96 * d, body), 0.005)
    for lo, hi in ((0, 0.46), (0.46, 0.73), (0.73, 1)):
        z = base + (lo + hi) * body / 2
        p.box("plastic", (0, -0.48 * d, z), (0.974 * w, 0.04 * d, (hi - lo - 0.01) * body), 0.004)
        _rail(
            p,
            "metalDark",
            (0, -0.507 * d, base + (hi - 0.049) * body),
            (0.37 * w, 0.014 * d, 0.022 * body),
        )
    p.disk(
        "metalMedium", (-0.365 * w, -0.504 * d, 0.89 * h), 0.024 * w, 0.008 * d, pitch=pi / 2, sides=12
    )


def _copier(p, w, d, h):
    base = min(0.036 * h, 0.10 * min(w, d))
    _casters(p, 0.42 * w, 0.40 * d, base)
    case = 0.63 * h - base
    p.box("plastic", (0, 0.035 * d, base + case / 2), (w, 0.93 * d, case), 0.016)
    for lo, hi in ((0, 0.33), (0.33, 0.51), (0.51, 0.69), (0.69, 1)):
        z = base + case * (lo + hi) / 2
        p.box("plastic", (0, -0.465 * d, z), (0.982 * w, 0.07 * d, case * (hi - lo - 0.012)), 0.006)
        if 0 < lo < 0.69:
            _rail(
                p, "metalMedium", (0, -0.504 * d, z + 0.026 * case), (0.39 * w, 0.008 * d, 0.028 * case)
            )
    # The output bay is open at the front, with a side support and dark rear wall.
    p.box("metalDark", (0, 0.295 * d, 0.72 * h), (w, 0.41 * d, 0.18 * h))
    p.box("plastic", (0.39 * w, -0.19 * d, 0.72 * h), (0.22 * w, 0.56 * d, 0.18 * h))
    _rail(p, "rubber", (-0.11 * w, -0.19 * d, 0.637 * h), (0.76 * w, 0.56 * d, 0.014 * h))
    p.box("plastic", (0, 0.016 * d, 0.855 * h), (w, 0.968 * d, 0.09 * h), 0.013)
    p.box("metalDark", (0.23 * w, -0.511 * d, 0.855 * h), (0.43 * w, 0.086 * d, 0.079 * h))
    p.box("display", (0.23 * w, -0.56 * d, 0.855 * h), (0.34 * w, 0.012 * d, 0.058 * h), 0.002)
    p.box("plastic", (-0.305 * w, 0.034 * d, 0.95 * h), (0.35 * w, 0.82 * d, 0.10 * h), 0.031)
    p.box("metalDark", (0.13 * w, 0.055 * d, 0.94 * h), (0.56 * w, 0.67 * d, 0.022 * h), pitch=0.07)


def _tower(p, w, d, h):
    p.disk("plastic", (0, 0, 0.012 * h), w / 2, 0.024 * h, ry=d / 2)
    p.disk("plastic", (0, 0, 0.507 * h), 0.455 * w, 0.966 * h, ry=0.455 * d)
    p.disk("metalMedium", (0, 0, 0.995 * h), 0.447 * w, 0.01 * h, ry=0.447 * d)
    p.box("metalDark", (0, -0.431 * d, 0.645 * h), (0.39 * w, 0.074 * d, 0.59 * h), 0.012)
    for i in range(15):
        _rail(p, "metal", (0, -0.474 * d, (0.375 + 0.0385 * i) * h), (0.35 * w, 0.026 * d, 0.006 * h))
    p.disk("display", (0, -0.455 * d, 0.292 * h), 0.102 * w, 0.045 * d, pitch=pi / 2, sides=16)


def _cart(p, w, d, h):
    base = min(0.13 * h, 0.20 * min(w, d))
    _casters(p, 0.38 * w, 0.38 * d, base)
    p.box("plasticDark", (0, 0, base + 0.023 * h), (w, d, 0.046 * h), 0.015)
    p.box("rubber", (0, 0, base + 0.051 * h), (0.97 * w, 0.97 * d, 0.01 * h), 0.004)
    # The pushing side is +Y, leaving the -Y end clear for loading.
    bottom = base + 0.056 * h
    r = min(0.016, 0.025 * min(w, d, h))
    for x in (-0.368 * w, 0.368 * w):
        p.disk("metal", (x, 0.43 * d, (bottom + h - r) / 2), r, h - r - bottom, sides=12)
    p.disk("rubber", (0, 0.43 * d, h - r), r, 0.79 * w, spin=pi / 2, sides=12)
    _rail(p, "plasticDark", (0, 0.43 * d, 0.60 * h), (0.736 * w, r, 0.11 * h))


def _quadruped(p, w, d, h):
    # Static crouch only. The four feet, elbows and raised sensor head differ from a vacuum.
    p.box("plasticDark", (0, 0.015 * d, 0.40 * h), (0.60 * w, 0.72 * d, 0.40 * h), 0.052)
    p.box("plastic", (0, 0.041 * d, 0.60 * h), (0.54 * w, 0.59 * d, 0.14 * h), 0.015)
    for side in (-1, 1):
        x = 0.38 * w * side
        for end in (-1, 1):
            knee = end * 0.41 * d
            run, rise = end * 0.18 * d, 0.31 * h
            p.box(
                "plastic",
                (x, knee - run / 2, 0.33 * h),
                (0.205 * w, 0.21 * h, hypot(run, rise) + 0.13 * h),
                0.034,
                pitch=atan2(run, rise),
            )
            p.disk("metalMedium", (x, knee - run, 0.485 * h), 0.108 * h, 0.24 * w, spin=pi / 2, sides=12)
            p.box(
                "rubber",
                (x, knee - run / 2, 0.08 * h),
                (0.145 * w, abs(run) + 0.12 * h, 0.16 * h),
                0.022,
            )
    p.disk("metalDark", (0, -0.276 * d, 0.70 * h), 0.118 * w, 0.26 * h, sides=12)
    p.box("plastic", (0, -0.35 * d, 0.86 * h), (0.57 * w, 0.245 * d, 0.28 * h), 0.038)
    p.box("display", (0, -0.475 * d, 0.86 * h), (0.47 * w, 0.038 * d, 0.205 * h), 0.017)
    for x in (-0.116 * w, 0.116 * w):
        p.disk("accent", (x, -0.495 * d, 0.86 * h), 0.029 * w, 0.01 * d, pitch=pi / 2, sides=12)


_BUILDERS = {
    "officeWorkstationPair": _workstation,
    "officeChairMesh": _chair,
    "officePedestal": _pedestal,
    "officeCopier": _copier,
    "towerAirConditioner": _tower,
    "officeUtilityCart": _cart,
    "officeQuadrupedParked": _quadruped,
}


def office(name, w, d, h, *, steps=1):
    from .equipment import _Parts

    if min(w, d, h) <= 0 or not np.isfinite([w, d, h]).all():
        raise ValueError("Use positive width, depth and height in metres")
    p = _Parts(steps)
    _BUILDERS[name](p, w, d, h)
    for finish, xyz, color in p.finish(np.array([w, d, h])):
        if finish == "fabric":
            color[:3] = (58, 66, 74)
        yield finish, xyz, color
