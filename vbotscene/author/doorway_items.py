"""Read-only furniture clearance samples, separate from the wall and contact gates.

A width is a projected span at one height on one side of a cut. It cannot prove
that a route is feasible, that a door swings freely, or that an item is wrong.
"""

import numpy as np

from ..portals import EPS
from ..section import aperture
from .contacts import _bodies
from .doorways import APPROACH, _widest

HEIGHTS = (0.22, 0.39, 0.45, 0.58, 0.67)  # metres above the sill


def _section(triangles, z, tangent):
    """Intersect triangles with a horizontal plane, orient each segment by winding."""
    high = triangles[:, :, 2] > z
    rows, edges = np.nonzero(high != np.roll(high, -1, axis=1))
    a = triangles[rows, edges]
    b = triangles[rows, (edges + 1) % 3]
    t = (z - a[:, 2]) / (b[:, 2] - a[:, 2])
    xy = (a + t[:, None] * (b - a))[:, [tangent, 1 - tangent]]
    # Every intersecting triangle contributes exactly one edge in each direction.
    falling = high[rows, edges]
    return list(zip(xy[falling], xy[~falling], strict=True))


def _project(segments, low, high):
    """Project clipped contour segments, also counting solids spanning the band."""
    mid = (low + high) / 2
    crossings = []
    for (x, y), (u, v) in segments:
        if max(y, v) < low or min(y, v) > high:
            continue
        if y != v:
            slope = (u - x) / (v - y)
            if min(y, v) <= mid < max(y, v):
                crossings.append((x + (mid - y) * slope, 1 if v > y else -1))
            x += (min(max(y, low), high) - y) * slope
            u += (min(max(v, low), high) - v) * slope
        yield min(x, u), max(x, u)
    # A cabinet can straddle both faces without a front or back inside the band.
    # Only infer interior spans from balanced crossings, never from its envelope.
    if sum(sign for _, sign in crossings) == 0:
        level = 0
        previous = 0
        for x, sign in sorted(crossings):
            if level:
                yield previous, x
            previous = x
            level += sign


def _sample(bodies, z, cut, tangent, bands):
    n = 1 - tangent
    start, end = cut[tangent], cut[tangent + 3]
    spans = {side: [] for side in bands}
    for body in bodies:
        lo, hi = body.bounds
        if not lo[2] <= z < hi[2] or lo[tangent] >= end or hi[tangent] <= start:
            continue
        segments = None
        for side, (low, high) in bands.items():
            if min(hi[n], high) <= max(lo[n], low) + EPS:
                continue
            if body.triangles is None:
                intervals = [(lo[tangent], hi[tangent])]
            else:
                if segments is None:
                    segments = _section(body.triangles, z, tangent)
                intervals = _project(segments, low, high)
            for a, b in intervals:
                left, right = max(start, a), min(end, b)
                if right > left + EPS:
                    spans[side].append((left, right, body.key))
    return dict(
        sides_m={s: round(float(_widest(start, end, p)), 6) for s, p in spans.items()},
        components={s: sorted({key for _, _, key in p}) for s, p in spans.items() if p},
    )


def _inspect(index, op, bodies):
    cut = aperture(op)
    tangent = int(op["axis"] == "y")
    lo, hi = cut[1 - tangent], cut[4 - tangent]
    bands = dict(negative=(lo - APPROACH, lo), through=(lo, hi), positive=(hi, hi + APPROACH))
    candidates = [b for b in bodies if b.opening != index]
    samples = [
        dict(height_m=h, **_sample(candidates, cut[2] + h, cut, tangent, bands))
        for h in HEIGHTS
        if cut[2] + h < cut[5]
    ]
    components = sorted({k for p in samples for keys in p["components"].values() for k in keys})
    sides = {s: min(p["sides_m"][s] for p in samples) for s in bands} if samples else {}
    clear = min(sides.values(), default=None)
    width = float(op["width"])
    # Reuse the wall review's loss threshold only to queue a local evidence check.
    review = clear is None or clear <= EPS or width - clear > max(0.10, 0.20 * width) + EPS
    hint = None
    if not samples:
        hint = "No sampled height fits. Verify the opening and sill."
    elif components and op["kind"] == "door":
        hint = "Check jambs, leaf state and item depth across views. Keep identity pending."
    elif components:
        hint = "Check route against trajectory and RGB. Wide passages can have occupied edges."
    return dict(
        index=index,
        wall=op.get("wall"),
        kind=op["kind"],
        leaf=op.get("leaf"),
        width_m=width,
        clear_width_m=clear,
        sides_m=sides,
        components=components,
        samples=samples,
        review=review,
        hint=hint,
    )


def review_hints(report):
    """Advisory only. Keep doors separate from wide openings and show a few at a time."""

    def priority(row):
        clear = row["clear_width_m"]
        return -1.0 if clear is None else clear

    result = []
    for kind in ("doors", "passages"):
        flagged = [row for row in report[kind] if row["review"]]
        for row in sorted(flagged, key=priority)[:2]:
            result.append(
                dict(
                    wall=row["wall"],
                    kind=row["kind"],
                    opening=row["index"],
                    width_m=row["width_m"],
                    clear_m=row["clear_width_m"],
                    nearby=row["components"][:4],
                    inspect=row["hint"],
                )
            )
    return result


def inspect_approaches(mesh, openings):
    """Return advisory door and passage rows for a full-height mesh, preserving opening indices.

    Only furniture is measured. Structural walls, trim, glass, the opening's own
    leaf and windows are outside this check. No scene geometry or gate is changed.
    """
    doors, passages = [], []
    bodies = [b for b in _bodies(mesh, ()) if b.role == "furniture"] if mesh.parts else []
    for index, op in enumerate(openings):
        if op["kind"] in ("door", "passage"):
            rows = doors if op["kind"] == "door" else passages
            rows.append(_inspect(index, op, bodies))
    door_reviews = sum(row["review"] for row in doors)
    passage_reviews = sum(row["review"] for row in passages)
    return dict(
        doors=doors,
        passages=passages,
        door_reviews=door_reviews,
        passage_reviews=passage_reviews,
        review_count=door_reviews + passage_reviews,
    )
