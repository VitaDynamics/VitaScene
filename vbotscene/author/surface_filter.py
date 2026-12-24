"""Local support before plane extraction. Never rewrite the sensor or free-space masks."""

from itertools import product

import numpy as np

from .scan import _codes

NEAR_M = 4.0  # Protect every measured point within the spatial anchor context.
LAYOUT_M = 6.0


def _supported(ids, eyes, size, baseline=0.20):
    """Require two real camera centres with a sufficient baseline, in any order."""
    first = np.full(size, -1, dtype=np.int32)
    confirmed = np.zeros(size, dtype=bool)
    outer = np.zeros(size, dtype=bool)
    for i, cells in enumerate(ids):
        fresh = cells[first[cells] < 0]
        first[fresh] = i
        pending = cells[~confirmed[cells]]
        delta = eyes[i] - eyes[first[pending]]
        distance2 = np.einsum("ij,ij->i", delta, delta)
        confirmed[pending] = distance2 >= baseline**2
        outer[pending] |= distance2 >= (baseline / 2) ** 2
    # Only near misses need an all-pairs check. If all cameras are within half
    # the baseline of the first, no pair can pass by the triangle inequality.
    pending = outer & ~confirmed
    if pending.any():
        groups = [cells[pending[cells] & (first[cells] != i)] for i, cells in enumerate(ids)]
        keys = np.concatenate(groups)
        order = np.argsort(keys)
        keys = keys[order]
        views = np.repeat(np.arange(len(ids)), list(map(len, groups)))[order]
        for offset in range(1, np.bincount(keys).max(initial=0)):
            same = (keys[offset:] == keys[:-offset]) & ~confirmed[keys[offset:]]
            if not same.any():
                break
            diff = eyes[views[offset:][same]] - eyes[views[:-offset][same]]
            confirmed[keys[offset:][same][np.einsum("ij,ij->i", diff, diff) >= baseline**2]] = True
    return confirmed


def isolated(cells, stable, protected):
    """Fewer than three stable cells in a 3x3x3 stencil, including the centre.

    Count distinct cells, not pixels or frames. The signed keys avoid an allocation
    proportional to the bounding volume of a scan with long-range outliers.
    """
    out = np.zeros(len(cells), bool)
    idx = np.flatnonzero(~protected)
    if not len(idx):
        return out
    known = np.unique(_codes(cells[stable]))
    if not len(known):
        # No independent views anywhere. There is no reference to test against.
        return out
    query = cells[idx]
    count = np.zeros(len(query), np.uint8)
    for delta in product((-1, 0, 1), repeat=3):
        key = _codes(query + delta)
        pos = np.minimum(np.searchsorted(known, key), len(known) - 1)
        count += known[pos] == key
    out[idx] = count < 3
    return out


class SurfaceFilter:
    """Separate local speckle from coherent but remote context on a measured grid."""

    def __init__(self, scan, stable):
        points = scan.centers
        padding = scan.pitch * np.sqrt(3) / 2
        # Only a camera that measured this cell can protect it by range.
        nearest = np.full(len(points), np.inf)
        witnesses = []
        for pose, eye, ids in zip(scan.poses, scan.eyes, scan.cells, strict=True):
            delta = points[ids] - eye
            distance = np.linalg.norm(delta, axis=1)
            # Oblique views may corroborate a distant return within the coverage
            # evaluator's axial depth band. Never substitute repeated rotations.
            far = distance > LAYOUT_M + padding
            axial = delta[far] @ pose[:3, 2]
            witnesses.append(ids[far][(axial > 0) & (axial <= LAYOUT_M)])
            nearest[ids] = np.minimum(nearest[ids], distance)
        self.pitch = scan.pitch
        self.grid = np.floor(points / self.pitch).astype(np.int64)
        self.near = nearest <= NEAR_M + padding
        self.sparse = isolated(self.grid, stable, self.near)
        paired = _supported(witnesses, scan.eyes, len(points))
        self.remote = (nearest > LAYOUT_M + padding) & ~self.sparse & ~paired
        self.usable = ~(self.sparse | self.remote)

    def point_mask(self, points, *, include_remote=False):
        """Lookup for measured Nx3 points in the scan frame. Unknown cells stay excluded."""
        keep = ~self.sparse if include_remote else self.usable
        return np.isin(_codes(np.floor(points / self.pitch)), _codes(self.grid[keep]))
