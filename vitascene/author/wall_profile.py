"""Near-view visibility on the height/length grid of a proposed wall face."""

import numpy as np

from .planes import HEIGHTS
from .wall_review import _runs

LEVELS = (*HEIGHTS, 1.85, 2.10, 2.20, 2.30)


def sample(scan, xyz, normal, owners, count):
    """One majority vote per 25 cm camera neighbourhood. Foreground and distant rays abstain."""
    shape = (len(xyz),)
    views = np.zeros((count, scan.n), np.int32)
    counts = [np.zeros(shape, dtype=np.int32) for _ in range(2)]
    lo = [np.full((len(xyz), 2), np.inf) for _ in range(2)]
    hi = [-v for v in lo]
    _, cells = np.unique(np.floor(scan.eyes[:, :2] / 0.25), axis=0, return_inverse=True)
    cells = cells.ravel()
    order = cells.argsort(kind="stable")
    # Keep memory proportional to the profile size, not frames x profile.
    for ids in np.split(order, 1 + np.flatnonzero(np.diff(cells[order]))):
        ballot = np.zeros(shape, np.int32)
        bounds = np.full((2, len(xyz), 2), np.inf)
        upper = -bounds
        for i in ids:
            eye = scan.eyes[i]
            delta = xyz - eye
            distance = np.linalg.norm(delta, axis=1)
            cam = delta @ scan.poses[i, :3, :3]
            facing = abs(delta[np.arange(len(xyz)), normal]) > 0.4 * distance
            j = np.flatnonzero((distance <= 4.0) & (cam[:, 2] > 0.20) & facing)
            if not len(j):
                continue
            uv = np.rint((cam[j] @ scan.K[i].T)[:, :2] / cam[j, 2:]).astype(int)
            inside = (uv >= 2).all(1) & (uv < [scan.width - 2, scan.height - 2]).all(1)
            j = j[inside]
            x, y = uv[inside].T
            depth = scan.z[i, y, x]
            valid = scan.valid[i, y, x] & (depth >= 0.25) & (depth <= 6)
            if getattr(scan, "dynamic", None) is not None:
                valid &= ~scan.dynamic[i, y, x].astype(bool)
            diff = depth - cam[j, 2]
            for k, mask in enumerate((abs(diff) <= 0.135, diff > np.maximum(0.25, depth * 0.10))):
                idx = j[valid & mask]
                views[:, i] += np.bincount(owners[idx], minlength=count)
                ballot[idx] += 1 if k == 0 else -1
                bounds[k, idx] = np.minimum(bounds[k, idx], eye[:2])
                upper[k, idx] = np.maximum(upper[k, idx], eye[:2])
        for k, mask in enumerate((ballot > 0, ballot < 0)):
            counts[k][mask] += 1
            lo[k][mask] = np.minimum(lo[k][mask], bounds[k, mask])
            hi[k][mask] = np.maximum(hi[k][mask], upper[k, mask])
    total = counts[0] + counts[1]
    return tuple(
        (c >= 3) & (c >= 0.7 * total) & ((b - a).max(1) >= 0.50)
        for c, a, b in zip(counts, lo, hi, strict=True)
    ), views


def _bands(points, run, edge, pitch):
    """Stable point columns supplement sparse camera witnesses, never override through rays."""
    result = np.zeros(len(edge) - 1, bool)
    upper = result.copy()
    if points is None or not len(points):
        return result, upper
    axis, d, _, a, b = run
    u = int(axis == "y")
    # Stay on the observed layer. A neighbouring shelf must not bridge the other wall.
    v = points[(abs(points[:, 1 - u] - d) <= 0.84 * pitch) & (points[:, u] >= a) & (points[:, u] < b)]
    if len(v):
        low = np.histogram(v[(v[:, 2] >= 0.18) & (v[:, 2] < 1.18), u], edge)[0]
        high = np.histogram(v[(v[:, 2] >= 1.55) & (v[:, 2] <= 2.40), u], edge)[0]
        upper = high >= 3
        result = (low >= 2) & upper
    return result, upper


def profiles(scan, runs, points=None):
    """Return measured intervals, never interpreting an absent sample as clearance."""
    if not runs:
        return {}
    grids, edges, axes = [], {}, []
    for key, (axis, at, _, a, b) in runs.items():
        u = int(axis == "y")
        size = max(1, int(np.ceil((b - a) / scan.pitch - 1e-7)))
        edge = edges[key] = np.linspace(a, b, size + 1)
        xyz = np.full((size, len(LEVELS), 3), float(at))
        xyz[:, :, 2] = LEVELS
        xyz[:, :, u] = ((edge[1:] + edge[:-1]) / 2)[:, None]
        grids.append(xyz.reshape(-1, 3))
        axes.extend([1 - u] * len(grids[-1]))
    owners = np.repeat(np.arange(len(grids)), [len(g) for g in grids])
    (hit, clear), views = sample(scan, np.concatenate(grids), np.asarray(axes), owners, len(grids))
    hit, clear = hit.reshape(-1, len(LEVELS)), clear.reshape(-1, len(LEVELS))
    result = {}
    offset = 0
    for (key, edge), scores in zip(edges.items(), views, strict=True):
        n = len(edge) - 1

        def spans(mask, edge=edge):
            return [edge[pair].round(4).tolist() for pair in _runs(mask)]

        h, f = hit[offset : offset + n], clear[offset : offset + n]
        offset += n
        # Full-height claims require lower and upper witnesses over each section.
        near = h[:, :3].any(1) & h[:, 3:5].any(1)
        stable, upper = _bands(points, runs[key], edge, scan.pitch)
        strong = near | stable
        frames = []
        for i in np.argsort(-scores, kind="stable"):
            if scores[i] < 3 or len(frames) >= 6:
                break
            if all(np.linalg.norm(scan.eyes[i, :2] - scan.eyes[j, :2]) >= 0.3 for j in frames):
                frames.append(int(i))
        result[key] = dict(
            frames=frames,
            near=spans(near),
            upper=spans(upper),
            spatial=spans(stable),
            support_spans_m=[spans(col) for col in h[:, :5].T],
            clear_spans_m=spans(f.any(1)),
            strong=spans(strong & ~f.any(1)),
            hit=h.sum(0).tolist(),
            clear=f.sum(0).tolist(),
            columns=n,
        )
    return result
