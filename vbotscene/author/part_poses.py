"""Pose hypotheses from independently marked visible parts, never approvals.

Each touch selects a local depth layer. Touches in different photographs need
not denote the same point. All sizes are local and positions are bottom centres.
"""

from itertools import zip_longest

import numpy as np

from .item_preflight import _size_problem
from .library import strain
from .observation_coverage import _glass


def _sizes(offer, observation, previous):
    nominal = np.asarray(offer.get("nominal_size", offer["size"]), float)
    name = offer["name"]
    seen = set()
    for spec in (observation.get("size"), previous.get("size"), offer["size"], nominal):
        if spec is None:
            continue
        dims = np.asarray(spec, float)
        if dims.shape != (3,) or not np.isfinite(dims).all() or min(dims) <= 0:
            continue
        if not offer.get("parametric") and strain(nominal, dims) > 1.55:
            # Keep proportions if the visible part is much thinner than the whole.
            dims = nominal * np.median(dims / nominal)
        size = tuple(dims.round(4).tolist())
        if size in seen or min(size) <= 0:
            continue
        if any(
            np.any(op(size, offer[k]))
            for k, op in (("min_size", np.less), ("max_size", np.greater))
            if k in offer
        ):
            continue
        if not _size_problem({name: nominal}, name, list(size)):
            seen.add(size)
            yield size


def _mounts(observation, offer, supports):
    wanted, allowed = observation["mounting"], offer.get("mounting", "any")
    if allowed == "tabletop":
        allowed = "surface"
    if allowed == "any":
        allowed = wanted
    if wanted != "unknown" and allowed != wanted:
        return []
    if allowed == "wall":
        return [None]
    levels = [0.0] if allowed in ("floor", "unknown") else []
    if allowed in ("surface", "unknown"):
        levels += sorted({float(z) for z in supports if np.isfinite(z) and z > 0})
    return levels


def _patch(scan, view, panes):
    f = view["frame"]
    if type(f) is not int or not 0 <= f < len(scan.poses):
        return
    rect = np.asarray(view["box"], float).reshape(2, 2)
    touch = np.asarray(view["touch"], float)
    if not (
        np.all(rect[0] < rect[1])
        and np.all(rect >= 0)
        and np.all(rect <= 1000)
        and np.all(touch >= rect[0])
        and np.all(touch <= rect[1])
    ):
        return
    scale = np.array([scan.width, scan.height]) / 1000
    lo, hi = rect * scale
    q = touch * scale
    # Retain the centre pixel even for a one-pixel-wide edge.
    step = max(1, int(np.sqrt(np.prod(hi - lo) / 2400)))
    axes = [
        np.unique(np.r_[np.arange(max(0, int(left) - 4), min(n, int(r) + 5), step), min(n - 1, int(c))])
        for left, r, c, n in zip(lo, hi, q, (scan.width, scan.height), strict=True)
    ]
    x, y = np.meshgrid(*axes)
    z = scan.z[f, y, x]
    valid = scan.valid[f, y, x] & (z >= 0.25) & (z <= 4)
    if getattr(scan, "dynamic", None) is not None:
        valid &= ~scan.dynamic[f, y, x]
    x, y = x[valid], y[valid]
    eye = scan.eyes[f]
    rays = np.c_[x, y, np.ones(len(x))] @ (scan.poses[f, :3, :3] @ np.linalg.inv(scan.K[f])).T
    xyz = eye + rays * z[valid, None]
    uv = np.c_[x, y] + 0.5
    ok = (xyz[:, 2] > 0.025) & (np.linalg.norm(xyz - eye, axis=1) <= 4)
    ok &= ~_glass(eye, xyz, panes)
    inside = ((uv >= lo) & (uv < hi)).all(1)
    radius = np.clip((hi - lo) * 0.12, 2.5, 12)
    near = np.max(abs(uv - q) / radius, axis=1)
    at = np.flatnonzero(ok & inside & (near <= 1))
    if len(at) < 2:
        return
    local = xyz[at[np.argsort(near[at], kind="stable")[:15]]]
    pivot = np.median(local, 0)
    local = local[np.linalg.norm(local - pivot, axis=1) < 0.13]
    if len(local) < 2:
        return
    pivot = np.median(local, 0)
    spread = np.ptp(local, axis=0)
    # At a thin edge two coordinates may be equally flat. Prefer the
    # normal facing this camera rather than the incidental axis order.
    axis = int(np.argmax(np.where(spread <= spread.min() + 0.004, abs(eye - pivot), -1)))
    mask = np.abs(xyz[:, axis] - pivot[axis]) <= 0.045
    # A sheet continuing far outside the semantic window is often shared
    # background. It gives no distinct face to position the item against.
    outer = ok & ~inside
    if not view["clipped"] and outer.sum() >= 12 and mask[outer].mean() > 0.85:
        return
    patch = xyz[ok & inside & mask]
    if len(patch) < 2:
        return
    low, high = np.quantile(patch, [0.05, 0.95], axis=0)
    return pivot, low, high, axis


def _poses(view, patch, eye, size, turn, level, direction):
    p, lo, hi, axis = patch
    extent = np.array(size)
    if turn % 2:
        extent[:2] = extent[1::-1]
    part = view["part"]
    clipped = view["clipped"]
    center = (lo + hi) / 2
    height = extent[2]
    if level is not None:
        if not level - 0.10 <= p[2] <= level + height + 0.10:
            return
        bottoms = [level]
    else:
        bottoms = [center[2] - height / 2, hi[2] - height, lo[2]]
        if part == "top":
            bottoms.insert(0, p[2] - height)
    # An observed face fixes a normal coordinate but not the hidden centre.
    # Tangential bounds of a partial view may be either edge or neither.
    normal = [axis] if axis != 2 and part != "top" else []
    if direction in ("-X", "+X", "-Y", "+Y") and part in ("front", "side"):
        front = int(direction[-1] == "Y")
        normal.append(front if part == "front" else 1 - front)
    paths = []
    for n in dict.fromkeys(normal):
        side = np.sign(eye[n] - p[n])
        if not side:
            continue
        a = center.copy()
        a[n] = p[n] - side * extent[n] / 2
        t = 1 - n
        paths.append((a, "face"))
        if clipped or hi[t] - lo[t] < extent[t] * 0.8:
            for edge in (lo[t] + extent[t] / 2, hi[t] - extent[t] / 2):
                b = a.copy()
                b[t] = edge
                paths.append((b, "edge"))
    paths.extend([(center, "patch"), (p, "touch")])
    for xy, basis in paths:
        for z in bottoms:
            if z < 0:
                continue
            yield dict(
                position=[round(float(a), 4) for a in (*xy[:2], z)],
                size=list(size),
                turn=turn,
                basis=f"rgb{view['frame']}/{part}/{basis}",
            )


def proposals(scan, observation, offer, *, previous=None, supports=(), openings=()):
    """Interleave distinct hypotheses from multiple views, mounts, sizes and turns."""
    previous = previous or {}
    levels = _mounts(observation, offer, supports)
    if not levels:
        return []
    panes = [
        op for op in openings if op["kind"] in ("window", "glazing") or op.get("leaf") == "closed_glass"
    ]
    sizes = list(_sizes(offer, observation, previous))
    directions = offer.get("directions_by_turn") or [None] * 4
    patches = [(v, _patch(scan, v, panes)) for v in observation["views"]]
    turns = sorted(range(4), key=lambda t: t != previous.get("turn"))
    streams = [
        _poses(v, patch, scan.eyes[v["frame"]], size, turn, level, directions[turn])
        for level in levels
        for size in sizes
        for turn in turns
        for v, patch in patches
        if patch is not None
    ]
    out = {}
    for group in zip_longest(*streams):
        for row in group:
            if row:
                out.setdefault((*row["position"], *row["size"], row["turn"]), row)
                if len(out) >= 160:
                    return list(out.values())
    return list(out.values())
