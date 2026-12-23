"""Metric furniture families and circular primitives for both preview and export."""

import math
from functools import lru_cache

import numpy as np

from .interiors import TEMPLATES, furniture

SOFAS = {
    f"paramSofa{kind}{count}": (kind, count)
    for kind in ["Straight", "ChaiseLeft", "ChaiseRight", "CornerLeft", "CornerRight"]
    for count in (range(2, 5) if kind == "Straight" else range(3, 5))
}
SOFAS.update({f"paramSofaOpenArm{n}": ("OpenArm", n) for n in range(2, 5)})
SOFAS["paramSofaStraight1"] = ("Straight", 1)
SOFAS.update({f"paramSofaArmless{n}": ("Armless", n) for n in range(1, 4)})
TABLES = {"paramTableLegs": (1.5, 0.85, 0.75), "paramTableRound": (1.2, 1.2, 0.75)}
EQUIPMENT = {
    "paramChairDining": (0.47, 0.52, 0.86),
    "paramStandingFan": (0.46, 0.40, 1.22),
    "paramRobotVacuum": (0.35, 0.35, 0.10),
    "paramServiceRobot": (0.44, 0.50, 1.12),
    "paramTreadmill": (0.78, 1.78, 1.36),
}
PARAMETRIC = frozenset(SOFAS) | TABLES.keys() | EQUIPMENT.keys() | TEMPLATES.keys()


def nominal_sizes(*, include_tables=False, include_equipment=False, include_casework=False):
    sizes = {
        name: [round(0.66 * seats, 2), 0.78, 0.76]
        if kind == "Armless"
        else [round(0.72 * seats + 0.16, 2), 0.9 if kind in ("Straight", "OpenArm") else 1.72, 0.84]
        for name, (kind, seats) in SOFAS.items()
    }
    if include_tables:
        sizes.update({name: list(size) for name, size in TABLES.items()})
    if include_equipment:
        sizes.update({name: list(size) for name, size in EQUIPMENT.items()})
    if include_casework:
        sizes.update({name: list(spec.size) for name, spec in TEMPLATES.items()})
    return sizes


def cylinder(b, *, sides=32, steps=1):
    """A vertical solid with a rounded rim. The bottom centre fixes its pose."""
    x, y, z, r, h, _ = b
    if min(r, h) <= 0 or not np.isfinite([x, y, z, r, h]).all():
        raise ValueError("Expected a positive cylinder radius and height")
    bevel = min(0.008, 0.05 * r, 0.15 * h)
    theta = np.arange(sides) * (math.tau / sides)
    unit = np.stack((np.cos(theta), np.sin(theta)), axis=-1)

    def ring(radius, height):
        return np.column_stack([unit * radius, np.full(len(unit), height)])

    profile = [(r - bevel, 0)]
    for i in range(1, steps):
        angle = i * math.pi / (2 * steps)
        profile.append((r - bevel + bevel * math.sin(angle), bevel * (1 - math.cos(angle))))
    profile.append((r, bevel))
    rings = [ring(radius, z0) for radius, z0 in profile]
    rings.extend(ring(radius, h - z0) for radius, z0 in reversed(profile))

    def shift(v):
        return np.roll(v, -1, axis=0)

    faces = []
    for lower, upper in zip(rings[:-1], rings[1:], strict=True):
        faces.append(np.stack([lower, shift(lower), shift(upper)], axis=1))
        faces.append(np.stack([lower, shift(upper), upper], axis=1))
    faces.append(np.stack([ring(0, 0), shift(rings[0]), rings[0]], axis=1))
    faces.append(np.stack([ring(0, h), rings[-1], shift(rings[-1])], axis=1))
    return np.concatenate(faces) + [x, y, z]


@lru_cache(maxsize=192)
def _round_shape(w, d, h, bevel, steps=1):
    """Round the edges of a box by projecting its boundary onto an inner box plus a ball."""
    half = np.array([w, d, h]) / 2
    radius = min(bevel, 0.88 * half.min())
    if radius <= 0:
        raise ValueError("A cushion dimension is not positive")
    inside = half - radius
    edge = np.linspace(inside, half, steps + 1)
    grid = np.vstack([-edge[::-1], edge])
    faces = []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for side in [-1, 1]:
            p = np.zeros((len(grid), len(grid), 3))
            p[:, :, i] = side * half[i]
            p[:, :, j] = grid[:, j, None]
            p[:, :, k] = grid[:, k]
            base = np.clip(p, -inside, inside)
            delta = p - base
            p = base + delta * (radius / np.linalg.norm(delta, axis=2, keepdims=True))
            q = np.stack([p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]], axis=2).reshape(-1, 4, 3)
            t = q[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 3)
            faces.append(t if side > 0 else t[:, ::-1])
    return np.concatenate(faces)


def sofa(name, w, d, h, *, steps=1):
    """Rebuild rails, armrests, back, cushions and feet in metres inside an exact local envelope."""
    kind, count = SOFAS[name]
    straight = kind in ("Straight", "OpenArm", "Armless")
    if not (0.40 <= h <= 1.65 and 0.30 <= w / count <= 1.65 and 0.45 <= d <= 4.5):
        raise ValueError(f"{name}: check envelope in metres and number of seats")
    if not straight and d < 1.05:
        raise ValueError(f"{name}: give total depth including the extension or choose Straight")
    # Front is -Y. Left and right are as seen from the front, before quarter turns.
    end = 0 if kind.endswith("Left") else count - 1
    arm = 0 if kind == "Armless" else min(0.15, 0.14 * h, 0.08 * w)
    depth = d if straight else min(d * 0.70, max(0.65, min(1.13 * h, 1.12)))
    back = min(0.25 * depth, 0.21 * h)
    unit = (w - 2 * arm) / count
    seat = min(0.50, h * 0.49)
    foot = min(0.11, h * 0.115)
    top = d / 2
    shell = []
    fabric = []
    wood = []

    def pad(target, x0, x1, y0, y1, z0, z1, r):
        target.append(
            _round_shape(x1 - x0, y1 - y0, z1 - z0, r, steps)
            + [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]
        )

    for j in range(count):
        ext = not straight and j == end
        front = top - (d if ext else depth)
        x = -w / 2 + arm + j * unit
        gap = min(0.008, 0.015 * unit)
        # Seat divisions follow seat count, with distinct front and rear supports.
        pad(shell, x, x + unit, front + 0.015, top, foot, seat * 0.66, 0.023)
        pad(fabric, x + gap, x + unit - gap, front, top - back + 0.008, seat * 0.66, seat, 0.045)
        pad(fabric, x + gap, x + unit - gap, top - back, top, seat * 0.66, h, 0.047)
        # A single seat needs both ends, including two pairs of feet.
        for left in (True, False):
            if j != (0 if left else count - 1):
                continue
            margin = -w / 2 if left else w / 2 - arm
            if kind == "OpenArm":
                # An open timber frame leaves air between the hand rail and seat.
                front = top - depth
                thick = min(0.065, 0.08 * h, arm)
                rail = 0.75 * h - thick
                pad(shell, margin, margin + arm, front, top, rail, rail + thick, 0.012)
                pad(shell, margin, margin + arm, front, top, foot, seat * 0.66, 0.012)
                for y in (front + 0.04 * depth, top - 0.04 * depth - thick):
                    pad(shell, margin, margin + arm, y, y + thick, seat * 0.66, rail, 0.008)
            elif ext and kind.startswith("Corner"):
                pad(fabric, margin, margin + arm, front, top - depth + 0.01, foot, h, 0.04)
                pad(shell, margin, margin + arm, top - depth + 0.01, top, foot, 0.73 * h, 0.03)
            elif arm:
                pad(shell, margin, margin + arm, top - depth, top, foot, 0.73 * h, 0.032)
            cx = x + 0.06 if left else x + unit - 0.06
            for cy in (front + 0.08, top - 0.08):
                pad(wood, cx - 0.033, cx + 0.033, cy - 0.033, cy + 0.033, 0, foot, 0.006)
    for material, parts, color in [
        ("upholstery", fabric, [177, 166, 151]),
        ("frame", shell, [132, 88, 55] if kind == "OpenArm" else [143, 132, 122]),
        ("legs", wood, [90, 65, 50]),
    ]:
        yield material, np.concatenate(parts), np.array([*color, 255], dtype="u1")


def table(name, w, d, h, *, steps=1):
    """Rebuild a thin tabletop and supports. The volume below the top stays traversable."""
    if not np.isfinite([w, d, h]).all() or min(w, d) < 0.20 or h < 0.15:
        raise ValueError("Use a table at least 0.20 m wide and deep, 0.15 m tall")
    thick = min(0.06, 0.07 * h, 0.09 * min(w, d))
    clear = h - thick
    if name == "paramTableLegs":
        top = _round_shape(w, d, thick, 0.008, steps) + [0, 0, h - thick / 2]
        side = min(0.085, 0.09 * min(w, d), 0.105 * h)
        leg = _round_shape(side, side, clear, 0.005, steps)
        support = np.concatenate(
            [
                leg + [x, y, clear / 2]
                for x in (w / 2 - side) * np.array([-1, 1])
                for y in (d / 2 - side) * np.array([-1, 1])
            ]
        )
    elif name == "paramTableRound":

        def disk(width, depth, z, height):
            v = cylinder([0, 0, z, width / 2, height, None], sides=32 if steps == 1 else 96, steps=steps)
            v[:, :, 1] *= depth / width
            return v

        top = disk(w, d, clear, thick)
        base_h = min(0.04, 0.08 * h)
        stem = min(0.18, 0.18 * min(w, d))
        support = np.concatenate(
            [disk(0.5 * w, 0.5 * d, 0, base_h), disk(stem, stem, base_h, clear - base_h)]
        )
    else:
        raise ValueError(f"Unknown table {name}")
    yield "top", top, np.array([179, 138, 96, 255], dtype="u1")
    yield "legs", support, np.array([108, 77, 55, 255], dtype="u1")


def furniture_item(name, w, d, h, *, steps=1):
    if name in TEMPLATES:
        return furniture(name, w, d, h, steps=steps)
    if name in EQUIPMENT:
        from .equipment import equipment

        return equipment(name, w, d, h, steps=steps)
    maker = sofa if name in SOFAS else table
    return maker(name, w, d, h, steps=steps)
