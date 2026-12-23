"""Closed geometry only between measured stair fronts. No inferred landing."""

import numpy as np


def solid(group):
    """Return one outward-oriented manifold, including the stepped side faces."""
    record = group["measured_steps"]
    if group["role"] != "other" or any(group.get(k) for k in ("items", "boxes", "cylinders", "flight")):
        raise ValueError("Measured steps require a separate structural group")
    rows = record["fronts"]
    if not 3 <= len(rows) <= 65:
        raise ValueError("Use three to 65 consecutive observed fronts")
    a, b = (np.array([r[k] for r in rows], float) for k in ("a", "b"))
    z = np.array([record["floor"], *(r["z"] for r in rows)], float)
    if (
        a.shape != (len(rows), 2)
        or b.shape != a.shape
        or not all(np.isfinite(q).all() for q in (a, b, z))
        or not np.all((np.diff(z) >= 0.06) & (np.diff(z) <= 0.30))
    ):
        raise ValueError("Invalid observed stair coordinates or rise")
    for row in rows:
        frames = row["frames"]
        if not all(type(i) is int and i >= 0 for i in frames) or len(set(frames)) < 2:
            raise ValueError("Each front needs two registered frame IDs")
    # An invertible strip has strictly convex cells and a common forward
    # half-plane on both rails. Reject a folded or self-intersecting flight.
    forward = (a[-1] + b[-1]) - (a[0] + b[0])
    length = np.linalg.norm(forward)
    if length < 0.12:
        raise ValueError("Measured fronts have no common ascent")
    forward /= length
    advance = np.stack([np.diff(p, axis=0) @ forward for p in (a, b)])
    spans = np.linalg.norm(b - a, axis=1)
    cells = np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1)
    edges = np.roll(cells, -1, axis=1) - cells
    following = np.roll(edges, -1, axis=1)
    cross = edges[..., 0] * following[..., 1] - edges[..., 1] * following[..., 0]
    if (
        min(spans) < 0.12
        or max(spans) > 5
        or advance.min() < 0.025
        or advance.max() > 0.65
        or cross.min() <= 1e-6
    ):
        raise ValueError("Bad step width, reversed fronts or crossing sides")
    for i, cell in enumerate(cells[:-2]):
        for other in cells[i + 2 :]:
            axes = np.concatenate([np.diff(np.vstack((p, p[0])), axis=0) for p in (cell, other)])
            normal = np.column_stack((-axes[:, 1], axes[:, 0]))
            x, y = cell @ normal.T, other @ normal.T
            if not np.any((x.max(0) < y.min(0)) | (y.max(0) < x.min(0))):
                raise ValueError("Non-adjacent treads intersect")
    triangles = []

    def quad(u, v, w, x):
        triangles.extend(((u, v, w), (w, x, u)))

    def at(p, h):
        return (*p, h)

    # Last measured front caps the preceding tread at its known end.
    # Its own outgoing depth is unknown, so it does not become a new tread.
    for i in range(len(rows) - 1):
        low, high = z[i : i + 2]
        u, v, w, x = cells[i]
        quad(*(at(p, high) for p in (u, v, w, x)))
        quad(*(at(p, z[0]) for p in (x, w, v, u)))
        quad(at(u, low), at(u, high), at(x, high), at(x, low))
        for start, end, sign in ((u, v, 1), (x, w, -1)):
            # Split the long edge at the preceding height for a watertight join.
            fan = [at(end, z[0]), at(end, high), at(start, high)]
            if i:
                fan.append(at(start, low))
            fan.append(at(start, z[0]))
            for j in range(1, len(fan) - 1):
                triangles.append((fan[0], fan[j], fan[j + 1])[::sign])
    quad(at(v, z[0]), at(w, z[0]), at(w, high), at(v, high))
    return np.asarray(triangles, float)
