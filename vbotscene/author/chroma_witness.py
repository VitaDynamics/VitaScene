"""Read-only colour hints for a local item whose position lacks paired support.

Call only for disputed placements, after checking the full-scene projection votes.
The extent of a measured patch is neither a placement nor the object's size.
"""

import colorsys
import re
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from PIL import Image

from .item_surfaces import bounds
from .observation_coverage import BASELINE, PITCH, TOL

_VIEWS = 10
_POINTS = 2048
_NEAR = 4.0
_RADIUS = 1.5
_NEIGHBOURS = tuple(product((-1, 0, 1), repeat=3))


def _hue(color):
    if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        return None
    rgb = bytes.fromhex(color[1:])
    h, s, _ = colorsys.rgb_to_hsv(*rgb)
    return round(255 * h) if s >= 0.55 and max(rgb) - min(rgb) >= 64 else None


def _frames(scan, refs, seen, center):
    # Rank by pose without opening a photo. Prefer the given views and nearby cameras.
    ranked = []
    for i in sorted(seen):
        delta = center - scan.eyes[i]
        distance = np.linalg.norm(delta)
        along = float(delta @ scan.poses[i, :3, 2])
        if distance > _NEAR + _RADIUS or along < -_RADIUS:
            continue
        ranked.append((i not in refs, distance - along / max(distance, 0.1), i))
    return [i for _, _, i in sorted(ranked)[:_VIEWS]]


def _world(scan, i, uv):
    x, y = uv.T
    rays = scan.poses[i, :3, :3] @ np.linalg.inv(scan.K[i])
    return scan.eyes[i] + np.c_[uv, np.ones(len(x))] @ rays.T * scan.z[i, y, x, None]


def _static(scan, i):
    valid = scan.valid[i] & (scan.z[i] >= 0.25) & (scan.z[i] <= _NEAR)
    if getattr(scan, "dynamic", None) is not None:
        valid &= ~scan.dynamic[i]
    return valid


def complementary_pair(scan, patch, excluded):
    """Choose two nearby unseen cameras using poses and first-hit depth only.

    The patch can be clipped at the image edge. Require a measured surface in
    its neighbourhood, not a visible centre or a match to the disputed pose.
    """
    lo, hi = np.asarray(patch["extent_m"])
    candidates = _frames(scan, set(), set(range(scan.n)) - excluded, (lo + hi) / 2)
    step = max(1, scan.width // 96)
    viable = []
    for i in candidates:
        y, x = np.nonzero(_static(scan, i)[::step, ::step])
        xyz = _world(scan, i, np.c_[x, y] * step)
        close = ((lo - TOL <= xyz) & (xyz <= hi + TOL)).all(axis=1)
        close &= np.linalg.norm(xyz - scan.eyes[i], axis=1) <= _NEAR
        if close.sum() < 5 or not (scan.photos / f"{i:04d}.jpg").is_file():
            continue
        for j in viable:
            if np.linalg.norm(scan.eyes[i, :2] - scan.eyes[j, :2]) >= BASELINE:
                return [j, i]
        viable.append(i)
    return []


def _supported(scan, refs, lo, hi):
    """Cheap, conservative replica of the original cited-view cell test."""
    cells = {}
    step = max(1, scan.width // 96)
    for i in sorted(refs):
        y, x = np.nonzero(_static(scan, i)[::step, ::step])
        xyz = _world(scan, i, np.c_[x, y] * step)
        keep = ((lo - TOL <= xyz) & (xyz <= hi + TOL)).all(axis=1) & (xyz[:, 2] > 0.12)
        keep &= np.linalg.norm(xyz - scan.eyes[i], axis=1) <= _NEAR
        row = set(map(tuple, np.floor(xyz[keep] / PITCH)))
        if len(row) < 3:
            continue
        for j, other in cells.items():
            if np.linalg.norm(scan.eyes[i, :2] - scan.eyes[j, :2]) >= BASELINE and len(row & other) >= 3:
                return True
        cells[i] = row
    return False


def _photo(scan, i, hue, *, opposing=False, silhouette=False):
    """Read only original, registered JPEGs. Keep pixels with local surface support."""
    path = scan.photos / f"{i:04d}.jpg"
    try:
        if path.stat().st_size > 4 * 1024 * 1024:
            return None
        with Image.open(path, formats=["JPEG"]) as im:
            if im.format != "JPEG" or im.size != (scan.width, scan.height) or im.getexif():
                return None
            h, s, v = np.asarray(im.convert("RGB").convert("HSV")).transpose(2, 0, 1)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    hue_diff = abs(h.astype("i2") - hue)
    gap = np.minimum(hue_diff, 255 - hue_diff)
    mark = (gap >= 42) if opposing else (gap <= 14)
    mark &= (s >= 102) & (v >= 48) & (s.astype("u2") * v >= 36 * 255)
    if silhouette:
        # RGB contours can survive invalid depth at a discontinuity. They
        # must never vote for a depth match or enter the occupancy map.
        if getattr(scan, "dynamic", None) is not None:
            mark &= ~scan.dynamic[i]
        return mark
    mark &= _static(scan, i)
    # Thin contours, JPEG speckles, or an isolated pixel across a depth step do not count.
    z = scan.z[i]
    count = np.zeros(mark.shape, "u1")
    for axis in (0, 1):
        a = np.swapaxes(mark, 0, axis)
        depth = np.swapaxes(z, 0, axis)
        neighbours = np.swapaxes(count, 0, axis)
        ok = (a[1:] & a[:-1]) & (abs(depth[1:] - depth[:-1]) <= PITCH / 2)
        neighbours[1:] += ok
        neighbours[:-1] += ok
    return mark & (count >= 2)


def _sample(scan, i, mask, center):
    y, x = np.nonzero(mask)
    step = max(1, (len(y) + _POINTS - 1) // _POINTS)
    uv = np.c_[x[::step], y[::step]]
    xyz = _world(scan, i, uv)
    delta = xyz - center
    good = (xyz[:, 2] > 0.12) & (np.linalg.norm(delta, axis=1) <= _RADIUS)
    good &= np.linalg.norm(xyz - scan.eyes[i], axis=1) <= _NEAR
    return xyz[good], uv[good]


@dataclass(frozen=True)
class _Matches:
    cells: dict
    src: np.ndarray
    dst: np.ndarray
    uv: np.ndarray
    projected: np.ndarray


def _overlap(scan, i, j, rows):
    """A world point must project to a second coloured *first hit* at the right range."""
    xyz, uv, _ = rows[i]
    cam = (xyz - scan.eyes[j]) @ scan.poses[j, :3, :3]
    ids = np.flatnonzero((cam[:, 2] >= 0.25) & (np.linalg.norm(cam, axis=1) <= _NEAR))
    pixel = cam[ids] @ scan.K[j].T
    xy = np.rint(pixel[:, :2] / pixel[:, 2:]).astype(int)
    good = ((xy >= 0) & (xy < [scan.width, scan.height])).all(axis=1)
    ids, xy = ids[good], xy[good]
    x, y = xy.T
    good = rows[j][2][y, x] & (abs(scan.z[j, y, x] - cam[ids, 2]) <= 0.075)
    ids, xy = ids[good], xy[good]
    other = _world(scan, j, xy)
    good = np.linalg.norm(xyz[ids] - other, axis=1) <= PITCH
    good &= (other[:, 2] > 0.12) & (np.linalg.norm(other - scan.eyes[j], axis=1) <= _NEAR)
    if good.sum() < 5:
        return None
    ids, xy, other = ids[good], xy[good], other[good]
    keys = np.floor((xyz[ids] + other) / (2 * PITCH)).astype(int)
    index = {}
    for k, cell in enumerate(keys.tolist()):
        index.setdefault(tuple(cell), []).append(k)
    return _Matches(index, xyz[ids], other, uv[ids], xy)


def _clusters(cells):
    pending = set(cells)
    if len(pending) > _POINTS:
        return
    while pending:
        group = {pending.pop()}
        queue = list(group)
        for x, y, z in queue:
            for a, b, c in _NEIGHBOURS:
                other = (x + a, y + b, z + c)
                if other in pending:
                    pending.remove(other)
                    group.add(other)
                    queue.append(other)
        if len(group) >= 3:
            yield group


def _witness(pair, groups, component):
    shared, forward, reverse = groups
    cells = sorted(component & shared)
    if len(cells) < 3:
        return None
    a = [i for c in cells for i in forward.cells[c]]
    b = [i for c in cells for i in reverse.cells[c]]
    if min(len(a), len(b)) < 5:
        return None
    left = np.vstack((forward.src[a], reverse.dst[b]))
    right = np.vstack((forward.dst[a], reverse.src[b]))
    pixels = [
        np.vstack((forward.uv[a], reverse.projected[b])),
        np.vstack((forward.projected[a], reverse.uv[b])),
    ]
    boxes = [np.r_[p.min(axis=0), p.max(axis=0)].tolist() for p in pixels]
    if any(min(x1 - x0, y1 - y0) < 2 for x0, y0, x1, y1 in boxes):
        return None
    points = np.vstack((left, right))
    middle = np.median(points, axis=0)
    pick = np.argmin(np.linalg.norm((left + right) / 2 - middle, axis=1))
    return dict(
        frames=list(pair),
        bboxes=boxes,
        shared_cells=len(cells),
        extent_m=np.quantile(points, [0.05, 0.95], axis=0).round(4).tolist(),
        samples=[
            dict(frame=i, uv=p[pick].tolist(), xyz=q[pick].round(4).tolist())
            for i, p, q in zip(pair, pixels, (left, right), strict=True)
        ],
    )


def suggest(scan, item, seen):
    """Return up to two independent patch witnesses. Never propose an identity or pose.

    Pass survey.static, one item and already-opened frame indices. Callers with
    projection results should skip positive pairs or attach them to the item.
    Boxes are inclusive native RGB pixel coordinates. Extents are 5th–95th
    percentiles of static surface samples in the two listed frames.
    """
    hue = _hue(item.get("color"))
    if hue is None or item.get("positive_pair") or item.get("cited_depth_pair"):
        return []
    if scan.width * scan.height > 2_100_000 or max(scan.width, scan.height) > 2048:
        return []
    if not getattr(scan, "undistorted", False) and any(
        np.any(getattr(scan, attr, None)) for attr in ("distortion", "dist_coeffs", "distCoeffs")
    ):
        return []
    refs = set(item.get("frames", ()))
    opened = {i for i in seen if type(i) is int and 0 <= i < scan.n}
    if not 2 <= len(refs) <= _VIEWS or any(type(f) is not int for f in refs) or not refs <= opened:
        return []
    lo, hi = bounds(item)
    if np.max(hi[:2] - lo[:2]) > _RADIUS or np.any(hi - lo > 2 * _RADIUS):
        return []
    if not np.all(hi > lo) or _supported(scan, refs, lo, hi):
        return []
    center = (lo + hi) / 2
    frames = _frames(scan, refs, opened, center)
    pairs = {
        (i, j): float(np.linalg.norm(scan.eyes[i, :2] - scan.eyes[j, :2]))
        for i, j in combinations(frames, 2)
    }
    pairs = {k: v for k, v in pairs.items() if v >= BASELINE}
    rows = {}
    for i in sorted({f for pair in pairs for f in pair}):
        mask = _photo(scan, i, hue)
        if mask is not None and mask.any():
            xyz, uv = _sample(scan, i, mask, center)
            if len(xyz) >= 5:
                rows[i] = xyz, uv, mask
    groups = {}
    occupied = set()
    for i, j in pairs:
        if i not in rows or j not in rows:
            continue
        a, b = _overlap(scan, i, j, rows), _overlap(scan, j, i, rows)
        if a and b:
            shared = a.cells.keys() & b.cells.keys()
            if len(shared) >= 3:
                occupied.update(shared)
                if len(occupied) > _POINTS:
                    return []
                groups[i, j] = shared, a, b
    choices = []
    for component in _clusters(occupied):
        for pair in sorted(groups, key=lambda p: (-len(component & groups[p][0]), -pairs[p], p)):
            result = _witness(pair, groups[pair], component)
            if result:
                result.update(
                    baseline_m=round(pairs[pair], 4),
                    hint="Shared colour patch only. Inspect both frames for identity, support and scale.",
                )
                choices.append(result)
                break
    return sorted(choices, key=lambda x: (-x["shared_cells"], x["frames"], x["bboxes"]))[:2]
