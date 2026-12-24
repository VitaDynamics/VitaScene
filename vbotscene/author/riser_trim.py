"""Fit the measured sides of an unbuilt stair against existing opaque walls.

Only the ends of a witnessed front can move, and only inwards on that line.
Every proposed tread remains inside the original measured quadrilateral.
"""

from copy import deepcopy

import numpy as np

from ..measured_steps import solid
from ..section import aperture

# Half-percent increments. Both sides share the 20% limit at each front.
_FRACTIONS = np.arange(41) / 200
_CLEARANCE = 0.005


def _gap(cell, box):
    """Signed separating-axis gap of convex tread footprints and one solid wall."""
    edges = np.roll(cell, -1, axis=-2) - cell
    normals = np.stack((-edges[..., 1], edges[..., 0]), axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    xy = np.broadcast_to(np.eye(2), (*cell.shape[:-2], 2, 2))
    axes = np.concatenate([normals, xy], axis=-2)
    center = (box[3:5] + box[:2]) / 2
    half = (box[3:5] - box[:2]) / 2
    radius = abs(axes) @ half
    t = (cell - center) @ axes.swapaxes(-1, -2)
    return (np.maximum(t.min(-2), -t.max(-2)) - radius).max(-1)


def _walls(scene):
    """Yield an ID for trimmable hosts and None for protected or ambiguous volumes."""
    protected = {o["wall"] for key in ("openings", "glazing") for o in scene.get(key, ())}
    for op in scene.get("openings", ()):
        yield None, np.array(aperture(op), float)
    for obj in scene["objects"]:
        if obj["role"] != "wall":
            continue
        boxes = obj.get("boxes", ())
        plain = (
            len(boxes) == 1
            and obj["id"] not in protected
            and not obj.get("items")
            and not obj.get("cylinders")
        )
        for b in boxes:
            yield obj["id"] if plain else None, np.asarray(b[:6], float)


def _required(cell, box):
    """For each cut on the next front, find the least cut required on this one."""
    # The central 60% of a front never moves. An obstruction must be separable
    # by one rail alone. Moving the opposite rail cannot remove it.
    for side in (0, 1):
        points = cell if side == 0 else cell[::-1]
        start, end = points[:2], points[3:1:-1]
        trials = start[:, None] + _FRACTIONS[None, :, None] * (end - start)[:, None]
        smallest = np.vstack((trials[:, -1], points[2:]))
        if _gap(smallest, box) < _CLEARANCE - 1e-9:
            continue
        cells = np.broadcast_to(points, (len(_FRACTIONS), len(_FRACTIONS), 4, 2)).copy()
        cells[:, :, 0] = trials[0, :, None]
        cells[:, :, 1] = trials[1, None, :]
        clear = _gap(cells, box) >= _CLEARANCE - 1e-9
        # Require all greater reductions to stay clear too. This preserves a
        # monotone feasible region even at a numerical separation threshold.
        safe = np.logical_and.accumulate(clear[::-1], axis=0)[::-1]
        return side, (~safe).sum(axis=0)
    return None


def _shortest(widths, requirements):
    """Minimize total squared metres removed, with a shared cut per adjacent pair."""
    n = len(_FRACTIONS)
    ia, ib = np.indices((n, n))
    cost = np.where(ia + ib < n, _FRACTIONS[ia] ** 2 + _FRACTIONS[ib] ** 2, np.inf)
    accumulated = [cost * widths[0] ** 2]
    for width, (a, b) in zip(widths[1:], requirements, strict=True):
        # For a given pair on this front, all compatible previous pairs are a
        # suffix rectangle. Avoid a full product of all four endpoint choices.
        suffix = np.minimum.accumulate(accumulated[-1][::-1, ::-1], axis=0)
        suffix = np.minimum.accumulate(suffix, axis=1)[::-1, ::-1]
        best = np.pad(suffix, ((0, 1), (0, 1)), constant_values=np.inf)
        accumulated.append(cost * width**2 + best[a[:, None], b[None, :]])
    if not np.isfinite(accumulated[-1]).any():
        return None
    i = j = 0
    path = []
    for k in reversed(range(len(widths))):
        window = accumulated[k][i:, j:]
        u, v = np.unravel_index(np.argmin(window), window.shape)
        path.append([i + u, j + v])
        if k:
            a, b = requirements[k - 1]
            i, j = a[i + u], b[j + v]
    return _FRACTIONS[path[::-1]]


def trim(run, scene, floor=0.0):
    """Return an audited copy, unchanged if clear. Reject unsupported geometry."""
    result = deepcopy(run)
    if result.get("floor", floor) != floor:
        return None
    result["floor"] = floor
    group = dict(role="other", measured_steps=result)
    try:
        solid(group)
    except ValueError:
        return None
    rows = result["fronts"]
    a, b = (np.array([r[k] for r in rows], float) for k in ("a", "b"))
    cells = np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1)
    heights = np.array([r["z"] for r in rows[:-1]])
    constraints = np.zeros((len(cells), 2, len(_FRACTIONS)), int)
    hosts = set()
    for host, box in _walls(scene):
        if box[5] <= floor:
            continue
        nearby = (heights > box[2]) & (cells.min(1) < box[3:5]).all(1) & (cells.max(1) > box[:2]).all(1)
        for i in np.flatnonzero(nearby):
            if _gap(cells[i], box) >= -1e-9:
                continue
            if host is None or box[2] > floor or box[5] < heights[i]:
                return None
            option = _required(cells[i], box)
            if option is None:
                return None
            side, need = option
            hosts.add(host)
            constraints[i, side] = np.maximum(constraints[i, side], need)
    reductions = []
    if hosts:
        widths = np.linalg.norm(b - a, axis=1)
        cuts = _shortest(widths, constraints)
        if cuts is None:
            return None
        for i in np.flatnonzero(cuts.sum(1)):
            ra, rb = cuts[i]
            reductions.append(
                dict(
                    index=int(i),
                    a=rows[i]["a"],
                    b=rows[i]["b"],
                    a_fraction=float(ra),
                    b_fraction=float(rb),
                    a_m=round(float(ra * widths[i]), 6),
                    b_m=round(float(rb * widths[i]), 6),
                )
            )
            rows[i]["a"] = (a[i] + ra * (b[i] - a[i])).tolist()
            rows[i]["b"] = (b[i] + rb * (a[i] - b[i])).tolist()
        try:
            solid(group)
        except ValueError:
            return None
    return dict(run=result, reductions=reductions, hosts=sorted(hosts))
