"""Freestanding parametric assets. Local -Y is the visible or operating face."""

from collections import defaultdict
from math import atan2, cos, hypot, pi, sin, tau

import numpy as np

from .forms import _round_shape, cylinder

_COLORS = {
    "wood": (142, 94, 63),
    "fabric": (186, 194, 173),
    "metal": (196, 203, 205),
    "metalMedium": (103, 122, 129),
    "metalDark": (52, 63, 71),
    "metalBezel": (52, 63, 71),
    "plastic": (228, 231, 222),
    "plasticDark": (69, 87, 94),
    "rubber": (42, 45, 48),
    "display": (20, 34, 43),
    "accent": (56, 177, 173),
}


def _pitch(angle):
    """Row-vector rotation about X. A positive quarter turn puts a disk facing -Y."""
    c, s = cos(angle), sin(angle)
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


class _Parts:
    def __init__(self, steps):
        self.steps = steps
        self.parts = defaultdict(list)

    def add(self, finish, xyz, center, pitch=0, spin=0):
        if pitch:
            xyz = xyz @ _pitch(pitch)
        if spin:
            c, s = cos(spin), sin(spin)
            xyz = xyz @ [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        self.parts[finish].append(xyz + center)

    def box(self, finish, center, size, bevel=0.008, *, pitch=0, spin=0):
        self.add(finish, _round_shape(*size, bevel, self.steps), center, pitch, spin)

    def disk(self, finish, center, radius, height, *, ry=None, pitch=0, spin=0, sides=24):
        xyz = cylinder(
            [0, 0, -height / 2, radius, height, None],
            sides=sides if self.steps == 1 else 3 * sides,
            steps=self.steps,
        )
        if ry is not None:
            xyz[..., 1] *= ry / radius
        self.add(finish, xyz, center, pitch, spin)

    def finish(self, size):
        # Match the authored envelope exactly, including tilted consoles and backrests.
        grouped = {k: np.concatenate(parts) for k, parts in self.parts.items()}
        lo = np.min([xyz.min((0, 1)) for xyz in grouped.values()], axis=0)
        hi = np.max([xyz.max((0, 1)) for xyz in grouped.values()], axis=0)
        pivot = lo + (hi - lo) * [0.5, 0.5, 0]
        for mat, xyz in grouped.items():
            local = (xyz - pivot) * (size / (hi - lo))
            yield mat, local, np.array([*_COLORS[mat], 255], dtype="u1")


def _chair(p, w, d, h):
    seat = min(0.54 * h, 0.48)
    leg = min(0.04, w * 0.085, d * 0.085, seat * 0.11)
    p.box("wood", (0, -0.06 * d, 0.84 * seat), (w, 0.87 * d, 0.1 * seat))
    p.box("fabric", (0, -0.065 * d, 0.945 * seat), (0.97 * w, 0.85 * d, 0.11 * seat), 0.024)
    for x in (-0.41 * w, 0.41 * w):
        for y in (-0.39 * d, 0.32 * d):
            p.box("wood", (x, y, 0.41 * seat), (leg, leg, 0.82 * seat), 0.004)
    # A short rake and separated rails preserve the view through the back.
    rise, run = h - 0.84 * seat, 0.11 * d
    slope = -atan2(run, rise)
    for x in (-0.41 * w, 0.41 * w):
        p.box("wood", (x, 0.405 * d, h - rise / 2), (leg, leg, hypot(run, rise)), pitch=slope)
    for t in (0.59, 0.88):
        center = (0, 0.35 * d + t * run, h - (1 - t) * rise)
        p.box("wood", center, (0.88 * w, leg, 0.19 * rise), 0.012, pitch=slope)


def _rim(r, thickness, sides):
    """Closed annulus. The fan guard must not occlude its blades."""
    a = np.arange(sides) * (tau / sides)
    rings = np.array(
        [
            np.column_stack((radius * np.cos(a), radius * np.sin(a), np.full(sides, z)))
            for radius, z in (
                (r, -thickness),
                (r, thickness),
                (r - thickness, thickness),
                (r - thickness, -thickness),
            )
        ]
    )
    next_ring = np.roll(rings, -1, axis=0)
    quads = np.stack(
        (rings, np.roll(rings, -1, axis=1), np.roll(next_ring, -1, axis=1), next_ring), axis=2
    )
    return quads.reshape(-1, 4, 3)[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 3)


def _fan(p, w, d, h):
    r = min(w / 2, 0.39 * h)
    center = h - r
    pole = min(w * 0.05, d * 0.06)
    p.disk("plastic", (0, 0, 0.04 * d), 0.42 * w, 0.08 * d, ry=d / 2)
    p.disk("plasticDark", (0, 0, center * 0.26), pole, center * 0.52, sides=12)
    p.disk("metal", (0, 0, center * 0.75), pole * 0.68, center * 0.50, sides=12)
    p.disk("plastic", (0, 0, center), 0.28 * r, 0.40 * d, pitch=pi / 2)
    # Five swept blades sit behind four guard bars and a raised centre cap.
    for a in np.arange(5) * (tau / 5):
        pos = (0.5 * r * cos(a), -0.20 * d, center + 0.5 * r * sin(a))
        p.disk(
            "plasticDark", pos, 0.42 * r, 0.03 * d, ry=0.21 * r, pitch=pi / 2, spin=a + 0.37, sides=12
        )
    p.add("metalMedium", _rim(r, 0.05 * r, 32 if p.steps == 1 else 96), (0, -0.22 * d, center), pi / 2)
    for a in np.arange(4) * (pi / 4):
        p.box("metal", (0, -0.24 * d, center), (1.98 * r, 0.018 * d, 0.025 * r), spin=a)
    p.disk("plastic", (0, -0.25 * d, center), 0.22 * r, 0.11 * d, pitch=pi / 2)
    p.disk("accent", (0, -0.31 * d, center), 0.08 * r, 0.024 * d, pitch=pi / 2, sides=12)


def _vacuum(p, w, d, h):
    # The bumper, body and lid share a footprint but have separate finishes.
    for mat, scale, bottom, top in [
        ("rubber", 0.91, 0, 0.18),
        ("plasticDark", 1, 0.18, 0.55),
        ("plastic", 0.99, 0.55, 0.76),
    ]:
        p.disk(mat, (0, 0, (bottom + top) * h / 2), scale * w / 2, (top - bottom) * h, ry=scale * d / 2)
    p.box("display", (0, -0.48 * d, 0.36 * h), (0.29 * w, 0.06 * d, 0.24 * h))
    for mat, z, height in (("accent", 0.81, 0.10), ("plastic", 0.93, 0.14)):
        p.disk(mat, (0, 0.17 * d, z * h), 0.115 * w, height * h, ry=0.115 * d)
    p.disk("accent", (0, -0.22 * d, 0.78 * h), 0.041 * w, 0.04 * h, sides=12)


def _service(p, w, d, h):
    p.disk("rubber", (0, 0, 0.05 * h), 0.45 * w, 0.1 * h, ry=0.45 * d)
    p.disk("plastic", (0, 0, 0.16 * h), 0.50 * w, 0.14 * h, ry=0.50 * d)
    p.box("plastic", (0, 0.29 * d, 0.51 * h), (0.46 * w, 0.21 * d, 0.66 * h), 0.04)
    for z in (0.25, 0.44, 0.63):
        p.box("metalDark", (0, -0.04 * d, z * h), (0.94 * w, 0.69 * d, 0.036 * h), 0.014)
    p.box("plastic", (0, 0.13 * d, 0.90 * h), (0.94 * w, 0.47 * d, 0.20 * h), 0.065)
    p.box("display", (0, -0.115 * d, 0.90 * h), (0.81 * w, 0.09 * d, 0.155 * h), 0.025)
    for x in (-0.16 * w, 0.16 * w):
        p.box("accent", (x, -0.16 * d, 0.91 * h), (0.05 * w, 0.02 * d, 0.047 * h))


def _treadmill(p, w, d, h):
    deck = min(0.13 * h, 0.19)
    p.box("metalDark", (0, 0, 0.40 * deck), (w, d, 0.80 * deck), 0.036)
    p.box("rubber", (0, -0.06 * d, 0.88 * deck), (0.75 * w, 0.84 * d, 0.16 * deck), 0.02)
    p.box("plasticDark", (0, 0.42 * d, deck), (0.98 * w, 0.16 * d, 0.54 * deck), 0.04)
    rise, run = 0.68 * h, 0.13 * d
    for x in (-0.43 * w, 0.43 * w):
        p.box("metalMedium", (x, -0.06 * d, 0.9 * deck), (0.1 * w, 0.85 * d, 0.2 * deck))
        p.box(
            "metal",
            (x, 0.36 * d, 0.45 * h),
            (0.082 * w, 0.057 * d, hypot(rise, run)),
            pitch=atan2(run, rise),
        )
        p.box("rubber", (x, 0.19 * d, 0.77 * h), (0.095 * w, 0.28 * d, 0.05 * h), 0.021)
    # The belt extends towards -Y. Tilt the display up towards the runner.
    p.box("metalDark", (0, 0.30 * d, 0.77 * h), (w, 0.08 * d, 0.067 * h))
    center = np.array([0, 0.32 * d, 0.885 * h])
    pitch = -0.58
    p.box("plasticDark", center, (0.84 * w, 0.06 * d, 0.27 * h), 0.035, pitch=pitch)
    for mat, width, z, height in (("display", 0.61, 0.022, 0.15), ("accent", 0.18, -0.083, 0.023)):
        pos = center + [0, -0.031 * d, z * h] @ _pitch(pitch)
        p.box(mat, pos, (width * w, 0.01 * d, height * h), pitch=pitch)


_BUILDERS = {
    "paramChairDining": _chair,
    "paramStandingFan": _fan,
    "paramRobotVacuum": _vacuum,
    "paramServiceRobot": _service,
    "paramTreadmill": _treadmill,
}


def equipment(name, w, d, h, *, steps=1):
    if min(w, d, h) <= 0 or not np.isfinite([w, d, h]).all():
        raise ValueError("Use positive width, depth and height in metres")
    p = _Parts(steps)
    _BUILDERS[name](p, w, d, h)
    return p.finish(np.array([w, d, h]))
