"""Find where reliable horizontal observations end, independent of the authored floor."""

from itertools import groupby

import numpy as np

from .boundary_floor import PITCH
from .wall_review import _stable


def _face_cells(xy):
    # Require two cells of support followed by two empty cells along the normal.
    # This avoids tracing every single missing pixel as an observation limit.
    index = {tuple(np.floor(p / PITCH).astype(int)): j for j, p in enumerate(xy)}
    for u in range(2):
        n = 1 - u
        for sign in (-1, 1):
            for cell, j in index.items():

                def key(step, cell=cell, n=n, sign=sign):
                    q = list(cell)
                    q[n] += step * sign
                    return tuple(q)

                if key(-1) in index and key(1) not in index and key(2) not in index:
                    yield u, sign, cell[n] + int(sign > 0), cell[u], j


def _continuation(scan, points, z):
    """Classify the first missing floor centres with an independent, longer range probe.

    Compare heights in world space. At grazing angles a small level offset can
    change optical depth by tens of centimetres. Never turn a drop into a hole.
    """
    seen = np.zeros((scan.n, len(points)), bool)
    high = np.zeros_like(seen)
    level = np.zeros_like(seen)
    for i, eye in enumerate(scan.eyes):
        if eye[2] <= z + 0.10:
            continue
        diff = points - eye
        camera = diff @ scan.poses[i, :3, :3]
        use = np.flatnonzero((camera[:, 2] >= 0.25) & (np.square(diff).sum(1) <= 36))
        pixel = camera[use] @ scan.K[i].T
        x, y = np.rint(pixel[:, :2] / pixel[:, 2:]).astype(int).T
        ok = (x >= 1) & (x < scan.width - 1) & (y >= 1) & (y < scan.height - 1)
        k = use[ok]
        ref = scan.z[i, y[ok], x[ok]]
        good = scan.valid[i, y[ok], x[ok]] & (ref >= 0.25) & (ref <= 6)
        delta = (eye[2] - z) * (1 - ref / camera[k, 2])
        seen[i, k] = good
        high[i, k] = good & (delta > 0.10)
        level[i, k] = good & (abs(delta) <= 0.10)
    # Weak returns, drops and conflicting observations stay undetermined.
    supported = _stable(level, scan.eyes)
    blocked = _stable(high, scan.eyes)
    states = np.full(len(points), "weak", dtype="U10")
    states[~seen.any(0)] = "limit"
    states[blocked & ~supported] = "occluded"
    states[supported & ~blocked] = "measured"
    return states


def frontier(scan, ground, z):
    """Trace straight runs of at least 3 cells. Frames refer to the measured side."""
    xy, views = ground
    cells = sorted(_face_cells(xy))
    if not cells:
        return []
    probe = np.empty((len(cells), 3))
    for i, (u, sign, line, x, _) in enumerate(cells):
        probe[i, u] = (x + 0.5) * PITCH
        probe[i, 1 - u] = (line + 0.5 * sign) * PITCH
        probe[i, 2] = z
    states = _continuation(scan, probe, z)
    result = []

    # Subtracting the index makes only consecutive tangential cells comparable.
    def group(i):
        u, sign, line, x, _ = cells[i]
        return u, sign, line, x - i, states[i]

    for (u, sign, line, _, state), ids in groupby(range(len(cells)), group):
        chunk = list(ids)
        if len(chunk) < 3:
            continue
        first, last = cells[chunk[0]], cells[chunk[-1]]
        frames = views[cells[chunk[len(chunk) // 2]][-1]]
        result.append(
            dict(
                kind=str(state),
                axis="xy"[u],
                outward=sign,
                at_m=line * PITCH,
                span_m=[first[3] * PITCH, (last[3] + 1) * PITCH],
                length_m=len(chunk) * PITCH,
                frames=frames,
            )
        )
    return result
