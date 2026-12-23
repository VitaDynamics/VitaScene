"""Freestanding household assets, in metres. The local front is -Y and the pivot is on the floor."""

from math import atan2, hypot, pi

import numpy as np

SPECS = {
    "suitcaseRolling": (
        (0.42, 0.27, 0.72),
        "storage",
        "floor",
        "upright rolling suitcase, ribbed hard shell, telescopic handle and four wheels",
    ),
    "clothesRackDouble": (
        (1.18, 0.45, 1.40),
        "other",
        "floor",
        "open garment stand with two parallel clothes rails at different heights and low shoe bars",
    ),
    "dryingRackWinged": (
        (1.65, 0.56, 1.05),
        "other",
        "floor",
        "folding laundry airer with crossed legs, horizontal drying bars and two raised wings",
    ),
    "ironingBoard": (
        (1.32, 0.38, 0.88),
        "other",
        "floor",
        "ironing board with a tapered padded nose, folding crossed legs and an open iron rest",
    ),
    "laundryBasket": (
        (0.52, 0.37, 0.46),
        "storage",
        "floor",
        "open flared laundry hamper with ventilated sides and grip slots",
    ),
    "stepLadderFolding": (
        (0.48, 0.65, 1.16),
        "other",
        "floor",
        "folding household stepladder with three treads, handrail and rear braces",
    ),
    "dehumidifierPortable": (
        (0.34, 0.25, 0.55),
        "appliance",
        "floor",
        "portable dehumidifier with vent louvers, top outlet and water tank with level indicator",
    ),
    "towerFan": (
        (0.28, 0.28, 1.02),
        "appliance",
        "floor",
        "slender upright tower fan with a long vertical grille on a round base",
    ),
    "glazedDisplayCabinet": (
        (1.20, 0.42, 1.84),
        "storage",
        "floor",
        "wood display cabinet with two glazed doors, visible interior shelves and lower drawers",
    ),
}

ALIASES = {
    "suitcaseRolling": (
        "拉杆箱",
        "行李箱",
        "旅行箱",
        "登机箱",
        "suitcase",
        "luggage",
        "rolling luggage",
        "trolley case",
    ),
    "clothesRackDouble": (
        "双杆晾衣架",
        "落地挂衣架",
        "双杆衣架",
        "高低晾衣架",
        "双层晾衣架",
        "落地衣架",
        "garment rack",
        "cloth rack",
        "hanger stand",
        "double clothes rack",
        "double rail rack",
        "clothes rail",
    ),
    "dryingRackWinged": (
        "翼型晾衣架",
        "折叠晾衣架",
        "晾晒架",
        "drying rack",
        "folding drying frame",
        "clothes airer",
        "winged laundry rack",
    ),
    "ironingBoard": ("熨衣板", "烫衣板", "熨烫台", "熨烫板", "ironing board", "ironing table"),
    "laundryBasket": (
        "脏衣篮",
        "洗衣篮",
        "脏衣篓",
        "洗衣篓",
        "脏衣筐",
        "laundry basket",
        "laundry hamper",
    ),
    "stepLadderFolding": (
        "家用梯",
        "折叠梯",
        "人字梯",
        "三步梯",
        "梯凳",
        "木梯",
        "step ladder",
        "stepladder",
        "wooden ladder",
        "folding ladder",
    ),
    "dehumidifierPortable": ("除湿机", "抽湿机", "除湿器", "dehumidifier", "portable dehumidifier"),
    "towerFan": ("塔扇", "塔式风扇", "立式塔扇", "tower fan", "column fan", "tower blower"),
    "glazedDisplayCabinet": (
        "展示柜",
        "玻璃展示柜",
        "玻璃门柜",
        "玻璃柜",
        "玻璃书柜",
        "酒柜",
        "display cabinet",
        "display case",
        "glass cabinet",
        "glass door bookcase",
        "vitrine",
    ),
}


def _tube(p, finish, start, end, radius):
    """Fit a tube between metric endpoints. Tilts follow the current, possibly resized, frame."""
    a, b = np.array(start), np.array(end)
    x, y, z = b - a
    p.disk(
        finish,
        (a + b) / 2,
        radius,
        hypot(x, y, z),
        pitch=atan2(-y, hypot(x, z)),
        spin=atan2(-x, z),
        sides=8,
    )


def _strip(p, finish, center, size):
    """Use straight strips for small details where a bevel would dominate the face budget."""
    from .geometry import box_triangles

    half = np.array(size) / 2
    p.add(finish, box_triangles([*(-half), *half]), center)


def _wheels(p, w, d, radius):
    for sign in (-1, 1):
        x = sign * 0.37 * w
        for y in (-0.34 * d, 0.34 * d):
            p.disk("rubber", (x, y, radius), radius, 0.88 * radius, spin=pi / 2, sides=12)
            p.disk(
                "metal",
                (x + sign * 0.45 * radius, y, radius),
                0.46 * radius,
                0.1 * radius,
                spin=pi / 2,
                sides=8,
            )
            _strip(p, "metalDark", (x, y, 1.95 * radius), (0.78 * radius, radius, 1.08 * radius))


def _suitcase(p, w, d, h):
    wheel = min(0.038 * h, 0.095 * d, 0.075 * w)
    _wheels(p, w, d, wheel)
    bottom, top = 2.35 * wheel, 0.83 * h
    mid, height = (bottom + top) / 2, top - bottom
    for sign in (-1, 1):
        p.box("plastic", (0, sign * 0.249 * d, mid), (0.95 * w, 0.46 * d, height), 0.042)
        for x in np.linspace(-0.31 * w, 0.31 * w, 5):
            p.box("plastic", (x, sign * 0.481 * d, mid), (0.044 * w, 0.04 * d, 0.83 * height))
    p.box("rubber", (0, 0, mid), (0.946 * w, 0.048 * d, height * 0.992), 0.006)
    p.box("metal", (0, -0.506 * d, mid + 0.26 * height), (0.22 * w, 0.022 * d, 0.05 * height))
    # Rear telescoping grip and separate side handle. Both have clear finger space.
    for sign in (-1, 1):
        x = sign * 0.145 * w
        p.box("metal", (x, 0.29 * d, 0.90 * h), (0.044 * w, 0.064 * d, 0.18 * h))
        p.box("rubber", (0.505 * w, 0, mid + sign * 0.124 * height), (0.09 * w, 0.11 * d, 0.04 * height))
    p.box("rubber", (0, 0.29 * d, 0.98 * h), (0.386 * w, 0.126 * d, 0.04 * h))
    p.box("rubber", (0.542 * w, 0, mid), (0.044 * w, 0.086 * d, 0.27 * height))


def _clothes_rack(p, w, d, h):
    r = min(0.011, 0.022 * d, 0.013 * w)
    for x in (-0.47 * w, 0.47 * w):
        p.box("plasticDark", (x, 0, 2 * r), (3.2 * r, d, 2.6 * r))
        for y in (-0.44 * d, 0.44 * d):
            p.box("rubber", (x, y, r / 2), (3.5 * r, 0.085 * d, r))
        _tube(p, "plasticDark", (x, -0.32 * d, 0.62 * h), (x, 0.32 * d, 0.62 * h), 0.63 * r)
    for y, z in ((-0.32 * d, 0.78 * h), (0.32 * d, h - r)):
        for x in (-0.47 * w, 0.47 * w):
            _tube(p, "plasticDark", (x, y, 2 * r), (x, y, z), r)
            p.disk("metalMedium", (x, y, 0.40 * h), 1.2 * r, 3.0 * r, sides=8)
        _tube(p, "plasticDark", (-w / 2, y, z), (w / 2, y, z), r)
    for y in (-0.19 * d, 0.19 * d):
        _tube(p, "plasticDark", (-0.47 * w, y, 2 * r), (0.47 * w, y, 2 * r), 0.8 * r)


def _crossed_legs(p, span, depth, height, r):
    """Two folding frames nest inside each other. A through pin joins them on each side."""
    for sign in (-1, 1):
        half = depth / 2 - (2.2 * r if sign < 0 else 0)
        x = sign * span / 2
        for y in (-half, half):
            _tube(p, "metal", (x, y, r), (-x, y, height), r)
        _tube(p, "metal", (x, -half, r), (x, half, r), r)
        for side in (-1, 1):
            _tube(p, "rubber", (x, side * (half - 2 * r), r), (x, side * (half + 2 * r), r), 1.35 * r)
        p.disk(
            "accent",
            (0, sign * (depth / 2 - r), (height + r) / 2),
            1.8 * r,
            5 * r,
            pitch=pi / 2,
            sides=12,
        )


def _drying_rack(p, w, d, h):
    r = min(0.009, d * 0.019, w * 0.008)
    z = 0.79 * h
    _crossed_legs(p, w * 0.46, d * 0.91, z, r)
    # A shallow centre deck plus two independent tilted wings. No opaque top.
    sections = [(-0.5, h), (-0.23, z), (0.23, z), (0.5, h)]
    for (x0, z0), (x1, z1) in zip(sections[:-1], sections[1:], strict=True):
        for y in np.linspace(-0.46 * d, 0.46 * d, 7):
            edge = abs(y) > 0.45 * d
            _tube(
                p,
                "plastic" if edge else "metal",
                (x0 * w, y, z0),
                (x1 * w, y, z1),
                r if edge else 0.42 * r,
            )
    for x, level in sections:
        _tube(p, "plastic", (x * w, -0.46 * d, level), (x * w, 0.46 * d, level), r)
        if level == z:
            for y in (-0.46 * d, 0.46 * d):
                p.box("accent", (x * w, y, level), (5 * r, 3 * r, 3 * r))


def _ironing_board(p, w, d, h):
    _crossed_legs(p, w * 0.57, d * 0.78, 0.962 * h, min(0.014, 0.033 * d))
    for y in (-0.34 * d, 0, 0.34 * d):
        _tube(p, "metal", (0.32 * w, y, 0.956 * h), (0.50 * w, y, 0.956 * h), 0.014 * d)
    _tube(p, "metal", (0.50 * w, -0.34 * d, 0.956 * h), (0.50 * w, 0.34 * d, 0.956 * h), 0.019 * d)
    # The cover tapers towards a small semicircular nose at the left, away from the rest.
    a = np.linspace(-pi / 2, pi / 2, 5 * p.steps + 1)
    x = np.r_[0.34 + 0.036 * np.cos(a), -0.20, -0.406 - 0.094 * np.cos(a), -0.20]
    y = np.r_[0.50 * np.sin(a), 0.50, -0.26 * np.sin(a), -0.50]
    lower = np.column_stack((w * x, d * y, np.full_like(x, 0.95 * h)))
    piping = lower + [0, 0, 0.012 * h]
    shoulder = lower + [0, 0, 0.037 * h]
    upper = lower * [0.985, 0.955, 1] + [0, 0, 0.05 * h]
    for mat, lo, hi in (
        ("metalMedium", lower, piping),
        ("fabric", piping, shoulder),
        ("fabric", shoulder, upper),
    ):
        nxt = np.roll(lo, -1, axis=0)
        p.add(mat, np.stack((lo, nxt, hi), axis=1), (0, 0, 0))
        p.add(mat, np.stack((hi, nxt, np.roll(hi, -1, axis=0)), axis=1), (0, 0, 0))
    for mat, face in (("metalMedium", lower[::-1]), ("fabric", upper)):
        centre = np.broadcast_to([0, 0, face[0, 2]], face.shape)
        p.add(mat, np.stack((face, np.roll(face, -1, axis=0), centre), axis=1), (0, 0, 0))


def _basket(p, w, d, h):
    p.box("plastic", (0, 0, 0.03 * h), (0.8 * w, 0.8 * d, 0.06 * h), 0.016)
    r = min(w, d) * 0.020
    # The basket flares linearly. Leave open slots below both short-end grips.
    for s in (-1, 1):
        for z in (0.19, 0.39, 0.59, 0.79):
            half = 0.39 + z * 0.09
            # Use straight lattice strips and reserve rounded edges for the rim and handles.
            _strip(p, "plastic", (0, s * half * d, z * h), (2 * half * w, 2.5 * r, h * 0.064))
            _strip(p, "plastic", (s * half * w, 0, z * h), (2.5 * r, 2 * half * d, h * 0.060))
        p.box("plastic", (0, s * 0.477 * d, 0.97 * h), (0.954 * w, 2.5 * r, h * 0.064))
        p.box("plastic", (s * 0.477 * w, 0, 0.97 * h), (2.5 * r, 0.954 * d, h * 0.064))
        p.box("rubber", (s * 0.477 * w, 0, 0.97 * h), (3.2 * r, 0.46 * d, h * 0.073))
        for t in np.linspace(-1, 1, 9):
            _tube(
                p,
                "plastic",
                (t * 0.39 * w, s * 0.39 * d, 0.04 * h),
                (t * 0.477 * w, s * 0.477 * d, 0.97 * h),
                r,
            )
        for t in (-0.65, -0.32, 0, 0.32, 0.65):
            z = 0.97 if abs(t) > 0.5 else 0.79
            half = 0.39 + z * 0.09
            _tube(
                p,
                "plastic",
                (s * 0.39 * w, t * 0.39 * d, 0.04 * h),
                (s * half * w, t * half * d, z * h),
                r,
            )


def _ladder(p, w, d, h):
    for x in (-0.45 * w, 0.45 * w):
        for s in (-1, 1):
            p.box("rubber", (x, s * 0.45 * d, 0.021 * h), (0.10 * w, 0.10 * d, 0.042 * h))
            rise, run = (0.96 * h, 0.60 * d) if s < 0 else (0.64 * h, -0.50 * d)
            p.box(
                "wood",
                (x, s * 0.45 * d + run / 2, 0.02 * h + rise / 2),
                (0.084 * w, 0.067 * d, hypot(run, rise)),
                pitch=-atan2(run, rise),
            )
        p.disk("metalMedium", (x, -0.05 * d, 0.66 * h), 0.04 * d, 0.10 * w, spin=pi / 2, sides=12)
    p.box("wood", (0, 0.15 * d, 0.973 * h), (0.98 * w, 0.068 * d, 0.054 * h))
    p.box("wood", (0, 0.317 * d, 0.19 * h), (0.89 * w, 0.04 * d, 0.04 * h))
    for i in range(1, 4):
        y, z = (-0.45 + 0.125 * i) * d, (0.02 + 0.20 * i) * h
        tread = (0.34 if i == 3 else 0.18) * d
        p.box("wood", (0, y, z), (0.83 * w, tread, 0.033 * h))
        for offset in (-0.25, 0.25):
            p.box("rubber", (0, y + offset * tread, z + 0.017 * h), (0.75 * w, 0.095 * tread, 0.004 * h))


def _dehumidifier(p, w, d, h):
    wheel = min(0.024 * h, 0.057 * d)
    _wheels(p, w, d, wheel)
    base = 2.2 * wheel
    p.box("metalDark", (0, 0, base + 0.17 * h), (0.92 * w, 0.92 * d, 0.34 * h))
    p.box("plastic", (0, 0, base + 0.15 * h), (w, d, 0.31 * h), 0.032)
    p.box("plastic", (0, 0, base + 0.63 * h), (w, d, 0.62 * h), 0.034)
    p.box("display", (0, -0.50 * d, base + 0.14 * h), (0.056 * w, 0.026 * d, 0.19 * h))
    p.box("accent", (0, -0.514 * d, base + 0.10 * h), (0.027 * w, 0.01 * d, 0.087 * h))
    p.box("metalDark", (0, -0.50 * d, base + 0.64 * h), (0.81 * w, 0.026 * d, 0.39 * h))
    for z in np.linspace(0.47, 0.81, 8):
        p.box("plastic", (0, -0.523 * d, base + z * h), (0.785 * w, 0.047 * d, 0.018 * h), pitch=-0.25)
    p.box("metalDark", (0, 0.14 * d, base + 0.94 * h), (0.78 * w, 0.39 * d, 0.016 * h))
    for y in np.linspace(-0.01, 0.29, 4):
        p.box("metalMedium", (0, y * d, base + 0.95 * h), (0.73 * w, 0.046 * d, 0.012 * h))
    p.box("display", (0, -0.24 * d, base + 0.94 * h), (0.53 * w, 0.16 * d, 0.017 * h))


def _tower_fan(p, w, d, h):
    p.disk("rubber", (0, 0, 0.006 * h), w / 2, 0.012 * h, ry=d / 2)
    p.disk("plastic", (0, 0, 0.023 * h), 0.49 * w, 0.026 * h, ry=0.49 * d)
    p.disk("metalDark", (0, 0, 0.05 * h), 0.18 * w, 0.04 * h, ry=0.18 * d)
    p.disk("plastic", (0, 0, 0.53 * h), 0.31 * w, 0.93 * h, ry=0.29 * d)
    p.box("metalDark", (0, -0.25 * d, 0.51 * h), (0.36 * w, 0.14 * d, 0.77 * h), 0.018)
    for x in np.linspace(-0.14, 0.14, 7):
        p.box("metalMedium", (x * w, -0.328 * d, 0.51 * h), (0.014 * w, 0.038 * d, 0.727 * h))
    p.box("display", (0, -0.265 * d, 0.934 * h), (0.335 * w, 0.106 * d, 0.067 * h), 0.014)
    p.box("accent", (0, -0.32 * d, 0.934 * h), (0.104 * w, 0.014 * d, 0.004 * h))
    p.disk("display", (0, 0, 0.995 * h), 0.215 * w, 0.01 * h, ry=0.20 * d)
    for x in (-0.11, 0, 0.11):
        p.disk("metal", (x * w, 0, h), 0.024 * w, 0.002 * h, sides=12)


def _cabinet(p, w, d, h):
    p.box("wood", (0, 0.045 * d, 0.031 * h), (0.935 * w, 0.83 * d, 0.062 * h))
    p.box("wood", (0, 0.056 * d, 0.176 * h), (w, 0.888 * d, 0.23 * h))
    p.box("wood", (0, 0.481 * d, 0.637 * h), (0.955 * w, 0.036 * d, 0.694 * h))
    p.box("wood", (0, 0.028 * d, 0.991 * h), (w, 0.944 * d, 0.018 * h))
    for height in (0.46, 0.635, 0.81):
        p.box("wood", (0, 0.05 * d, height * h), (0.955 * w, 0.83 * d, 0.014 * h), 0.003)
        _strip(p, "metalMedium", (0, -0.375 * d, height * h), (0.954 * w, 0.026 * d, 0.013 * h))
    for s in (-1, 1):
        p.box("wood", (s * 0.487 * w, 0.056 * d, 0.636 * h), (0.024 * w, 0.886 * d, 0.696 * h))
        for height in (0.12, 0.232):
            p.box("wood", (s * 0.247 * w, -0.418 * d, height * h), (0.49 * w, 0.068 * d, 0.108 * h))
            p.box(
                "metalMedium", (s * 0.247 * w, -0.472 * d, height * h), (0.135 * w, 0.056 * d, 0.012 * h)
            )
        for x in (0.022, 0.472):
            p.box("wood", (s * x * w, -0.42 * d, 0.635 * h), (0.038 * w, 0.072 * d, 0.69 * h))
        for z in (0.304, 0.966):
            p.box("wood", (s * 0.247 * w, -0.42 * d, z * h), (0.414 * w, 0.066 * d, 0.028 * h))
        p.box("metalMedium", (s * 0.022 * w, -0.474 * d, 0.55 * h), (0.011 * w, 0.052 * d, 0.085 * h))


_BUILDERS = {
    "suitcaseRolling": _suitcase,
    "clothesRackDouble": _clothes_rack,
    "dryingRackWinged": _drying_rack,
    "ironingBoard": _ironing_board,
    "laundryBasket": _basket,
    "stepLadderFolding": _ladder,
    "dehumidifierPortable": _dehumidifier,
    "towerFan": _tower_fan,
    "glazedDisplayCabinet": _cabinet,
}


def household(name, w, d, h, *, steps=1):
    """Yield the same finish groups for preview and export, including protected transparent glass."""
    from .equipment import _Parts

    if min(w, d, h) <= 0 or not np.isfinite([w, d, h]).all():
        raise ValueError("Use positive width, depth and height in metres")
    p = _Parts(steps)
    _BUILDERS[name](p, w, d, h)
    for mat, xyz, rgba in p.finish(np.array([w, d, h])):
        if name == "suitcaseRolling" and mat == "plastic":
            rgba[:3] = (38, 139, 174)
        yield mat, xyz, rgba
    if name == "glazedDisplayCabinet":
        # Double-sided panes with a single sheet each, so transparent faces do not composite twice.
        corners = np.array(
            [[0.04, -0.42, 0.317], [0.454, -0.42, 0.317], [0.454, -0.42, 0.953], [0.04, -0.42, 0.953]]
        ) * [w, d, h]
        right = corners[[[0, 1, 2], [0, 2, 3]]]
        panes = np.concatenate([right, right[:, ::-1] * [-1, 1, 1]])
        yield "glass", panes, np.array([155, 199, 208, 78], dtype="u1")
