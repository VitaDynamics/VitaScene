"""Local measurements for structural review. No geometry is created from ray votes."""

import numpy as np

from ..floors import PITCH


def ground_support(survey, rect, shape):
    """Reuse the calibrated horizontal cells, independently of wall incidence tests.

    Each cell already has three near views, a 50 cm baseline and a horizontal
    normal. Bound the display mask by the existing floor grid. Its set bits
    indicate *some* measured surface in a tile, never whole-tile clearance.
    """
    points = getattr(survey, "xy", None)
    if points is None or not len(points):
        return {}
    x, y, a, b = rect
    keep = (points[:, 0] >= x) & (points[:, 0] < a) & (points[:, 1] >= y) & (points[:, 1] < b)
    local = points[keep]
    if not len(local):
        return dict(ground_cells=0, ground_fraction=0.0)
    # Clip cells straddling rectangle boundaries. Do not extrapolate support
    # from one cell to other parts of the slab or to a different storey.
    overlap = np.minimum(local + PITCH / 2, [a, b]) - np.maximum(local - PITCH / 2, [x, y])
    area = float(overlap.prod(axis=1).sum())
    nx, ny = shape[1], shape[0]
    ij = ((local - [x, y]) * [nx / (a - x), ny / (b - y)]).astype(int)
    mask = np.zeros(shape, dtype=bool)
    mask[ij[:, 1].clip(0, ny - 1), ij[:, 0].clip(0, nx - 1)] = True
    return dict(
        ground_cells=len(local),
        ground_fraction=round(min(1.0, area / ((a - x) * (b - y))), 4),
        ground_tiles=dict(
            shape_yx=[ny, nx],
            positive_rows=["".join("1" if t else "0" for t in row) for row in mask],
        ),
    )


def witness_frames(scan, xyz):
    """Return up to two separated views actually seeing through the flagged patch."""
    # Reproject at most 48 probes per patch. Sampling for evidence already
    # enforced three camera neighbourhoods. Here we only pick images to show.
    pts = xyz[:: max(1, (len(xyz) + 47) // 48)]
    delta = pts[None] - scan.eyes[:, None]
    cam = np.einsum("nij,njk->nik", delta, scan.poses[:, :3, :3])
    i, j = np.nonzero((cam[:, :, 2] > 0.20) & (np.linalg.norm(delta, axis=2) <= 4.0))
    rays = cam[i, j]
    uv = np.einsum("nij,nj->ni", scan.K[i], rays)
    x, y = np.rint(uv[:, :2] / uv[:, 2:]).astype(int).T
    ok = (x >= 2) & (x < scan.width - 2) & (y >= 2) & (y < scan.height - 2)
    i, j, x, y = i[ok], j[ok], x[ok], y[ok]
    z = scan.z[i, y, x]
    keep = scan.valid[i, y, x] & (z >= 0.25) & (z <= 6) & (z - cam[i, j, 2] > np.maximum(0.25, z * 0.1))
    if getattr(scan, "dynamic", None) is not None:
        keep &= ~scan.dynamic[i, y, x].astype(bool)
    count = np.bincount(i[keep], minlength=scan.n)
    rank = np.argsort(-count, kind="stable")
    rank = rank[count[rank] > 0]
    if not len(rank):
        return []
    # The strongest single view may lie halfway between the only separated
    # witnesses. Consider both trajectory extrema as well as the best images.
    eyes = scan.eyes[rank, :2]
    pool = np.unique(np.r_[rank[:16], rank[eyes.argmin(0)], rank[eyes.argmax(0)]])
    pairs = []
    for k, i in enumerate(pool):
        for j in pool[:k]:
            if np.linalg.norm(scan.eyes[i, :2] - scan.eyes[j, :2]) >= 0.50:
                pairs.append((min(count[i], count[j]), count[i] + count[j], -int(j), -int(i)))
    if pairs:
        _, _, j, i = max(pairs)
        return [-j, -i]
    return [int(rank[0])]


def patches(scan, points, clear, axis):
    """Extract local 2x2 or larger patches. Coordinates are sampled rays, not opening dimensions."""
    windows = clear[1:, 1:] & clear[:-1, 1:] & clear[1:, :-1] & clear[:-1, :-1]
    # Compute connected components on the small set of adjacent windows only.
    pending = set(zip(*np.nonzero(windows), strict=True))
    groups = []
    while pending:
        stack = [pending.pop()]
        cells = set()
        while stack:
            y, x = stack.pop()
            cells.update(((y, x), (y + 1, x), (y, x + 1), (y + 1, x + 1)))
            for key in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if key in pending:
                    pending.remove(key)
                    stack.append(key)
        groups.append(sorted(cells))
    result = []
    for cells in sorted(groups, key=lambda g: (-len(g), g[0]))[:3]:
        y, x = np.array(cells).T
        xyz = points[y, x]
        lo, hi = xyz.min(0), xyz.max(0)
        result.append(
            dict(
                axis="xy"[axis],
                span_m=[round(float(lo[axis]), 3), round(float(hi[axis]), 3)],
                height_m=[round(float(lo[2]), 3), round(float(hi[2]), 3)],
                through=len(cells),
                frames=witness_frames(scan, xyz),
            )
        )
    return result
