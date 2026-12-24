"""Measure shared interiors on the exact full-height scene, after aperture cuts.

Boxes are solid. Other meshes require signed, balanced crossings in at least
two orthogonal projections at the same sample point. This avoids filling the
air underneath a table or in a concave piece of furniture. No layout is edited.
"""

from dataclasses import dataclass

import numpy as np

from ..section import aperture

TOL = 0.01
PAGE = 4


@dataclass
class Body:
    key: str
    role: str
    bounds: np.ndarray
    triangles: np.ndarray | None
    name: str
    opening: int | None = None
    glazed_leaf: bool = False


def _bodies(mesh, openings):
    index = {}
    groups = []
    lookup = []
    for part in mesh.parts:
        key = part["component"]
        if key not in index:
            index[key] = len(groups)
            groups.append(part)
        lookup.append(index[key])
    component = np.asarray(lookup)[mesh.ids]
    order = np.argsort(component, kind="stable")
    for part, indices in zip(
        groups, np.split(order, np.cumsum(np.bincount(component))[:-1]), strict=True
    ):
        tris = mesh.xyz[indices]
        lo, hi = tris.min((0, 1)), tris.max((0, 1))
        role = part["role"]
        if role == "glass":
            # Use a narrow probe across the actual sheet, never the entire wall opening.
            k = int(np.argmin(hi - lo))
            lo[k] -= 0.002
            hi[k] += 0.002
        yield Body(
            part["component"],
            role,
            np.array([lo, hi]),
            None if "/boxes/" in part["component"] else tris,
            part["asset"],
            part.get("opening_index"),
        )
    for i, op in enumerate(openings):
        if op["kind"] in {"door", "passage"}:
            lo, hi = np.array(aperture(op), float).reshape(2, 3)
            if hi[2] > lo[2]:
                yield Body(
                    f"openings/{i}",
                    "clearance",
                    np.array([lo, hi]),
                    None,
                    op["kind"],
                    i,
                    op["kind"] == "door" and op.get("leaf") == "closed_glass",
                )


def _inside(tris, axes):
    """Crossing histogram per parallel ray. Ignore unbalanced rays and grazing hits."""
    shape = tuple(map(len, axes))
    votes = np.zeros(shape, dtype=np.uint8)
    for k in range(3):
        u, v = (k + 1) % 3, (k + 2) % 3
        a, b, c = tris.transpose(1, 0, 2)
        d, e = b - a, c - a
        det = d[:, u] * e[:, v] - d[:, v] * e[:, u]
        idx = np.flatnonzero(abs(det) > 1e-12)
        if not len(idx):
            continue
        x, y = np.meshgrid(axes[u], axes[v], indexing="ij")
        delta = np.zeros((x.size, shape[k] + 1), dtype=np.int32)
        for offset in range(0, len(idx), 512):
            j = idx[offset : offset + 512]
            # Slightly offset the rays to avoid double counting triangulation diagonals.
            dx = x.ravel()[:, None] + 1.7e-8 - a[j, u]
            dy = y.ravel()[:, None] - 2.3e-8 - a[j, v]
            s = (dx * e[j, v] - dy * e[j, u]) / det[j]
            t = (dy * d[j, u] - dx * d[j, v]) / det[j]
            r, f = np.nonzero((s >= 0) & (t >= 0) & (s + t < 1))
            faces = j[f]
            hits = a[faces, k] + s[r, f] * d[faces, k] + t[r, f] * e[faces, k]
            np.add.at(delta, (r, np.searchsorted(axes[k], hits)), np.sign(det[faces]).astype(int))
        winding = delta.cumsum(axis=1)
        good = (winding[:, :-1] != 0) & (winding[:, -1:] == 0)
        votes.transpose(u, v, k)[:] += good.reshape(shape[u], shape[v], shape[k])
    return votes >= 2


def _shared(a, b, lo, hi):
    if a.triangles is None and b.triangles is None:
        return (lo + hi) / 2, float(np.prod(hi - lo))
    steps = np.clip(np.ceil((hi - lo) / 0.022), 4, 16).astype(int)
    axes = [lo[k] + (hi[k] - lo[k]) * (np.arange(n) + 0.5) / n for k, n in enumerate(steps)]
    valid = np.ones(steps, bool)
    for body in (a, b):
        if body.triangles is not None:
            valid &= _inside(body.triangles, axes)
            if not valid.any():
                return None
    points = np.argwhere(valid)
    closest = points[np.argmin(np.sum((points - np.mean(points, axis=0)) ** 2, axis=1))]
    return np.array([axis[j] for axis, j in zip(axes, closest, strict=True)]), float(
        np.prod(hi - lo) * valid.mean()
    )


_STRUCTURAL = {"wall", "door", "trim", "glass", "clearance"}


def _structure(a, b):
    """Test the compiled shell, including the entire threshold and all wall groups."""
    if a.role not in _STRUCTURAL or b.role not in _STRUCTURAL:
        return None
    if a.role == b.role == "clearance":
        return None
    if a.role == "clearance" or b.role == "wall":
        a, b = b, a
    # Only the inset glass of this explicitly closed leaf can occupy this aperture.
    # A neighbouring pane, an open passage or an intersecting route is still tested.
    if (
        b.role == "clearance"
        and b.glazed_leaf
        and a.role == "glass"
        and a.opening == b.opening
        and a.opening is not None
        and a.triangles is None
    ):
        normal = int(np.argmin(np.ptp(b.bounds[:, :2], axis=0)))
        if (
            np.ptp(a.bounds[:, normal]) <= 0.012
            and abs(a.bounds[:, normal].mean() - b.bounds[:, normal].mean()) < 0.001
            and np.all(a.bounds[0] > b.bounds[0])
            and np.all(a.bounds[1] < b.bounds[1])
        ):
            return None
    if b.role == "clearance" and b.name == "door" and a.role == "door":
        # A closed leaf may occupy its own doorway. A leaf crossing the doorway
        # on the opposite axis, or blocking an unframed passage, may not.
        u = int(np.argmax(np.ptp(b.bounds[:, :2], axis=0)))
        size = np.ptp(a.bounds, axis=0)
        if size[u] > size[1 - u] and all(
            a.bounds[0, k] >= b.bounds[0, k] - 1e-6 and a.bounds[1, k] <= b.bounds[1, k] + 1e-6
            for k in (u, 2)
        ):
            return None
    lo = np.maximum(a.bounds[0], b.bounds[0])
    hi = np.minimum(a.bounds[1], b.bounds[1])
    if min(hi - lo) <= 1e-6:
        return None
    hit = _shared(a, b, lo, hi)
    if hit is None:
        return None
    point, volume = hit
    row = dict(
        kind=f"{a.role}_{b.role}",
        blocking=True,
        a=a.key,
        b=b.key,
        point=point.round(6).tolist(),
        aabb_a=a.bounds.ravel().round(6).tolist(),
        aabb_b=b.bounds.ravel().round(6).tolist(),
        overlap_m=(hi - lo).round(6).tolist(),
        volume_l=round(1000 * volume, 5),
        method="box" if a.triangles is b.triangles is None else "sampled",
        action="Check both groups and the opening. Edit the original solid or move the opening. Preserve its full clear width.",
    )
    for obj in (a, b):
        if obj.opening is not None:
            row["opening"] = obj.opening
    return row


def _assembly_detail(a, b, span):
    """Allow soft finishes and small joints, never an entire role or group."""
    if b.role in {"curtain", "trim"}:
        return True
    if b.role not in {"furniture", "other"}:
        return False
    sizes = np.array([np.ptp(o.bounds, axis=0) for o in (a, b)])
    # A rug under furniture shares its base. A thin shelf passing through
    # another cabinet at mid-height is a different case.
    heights = sizes[:, 2]
    if heights.min() <= 0.035 + 1e-8 < heights.max() and abs(a.bounds[0, 2] - b.bounds[0, 2]) <= TOL:
        return True
    if a.key.partition("/")[0] != b.key.partition("/")[0] or any("/items/" in o.key for o in (a, b)):
        return False
    # Cross-joints between skinny members (e.g. a handrail and its posts).
    thin = sizes <= 0.10 + 1e-8
    if (thin.sum(axis=1) >= 2).all() and sizes[0].argmax() != sizes[1].argmax():
        return True
    # An inset finish must be thin, almost contained, and small relative to
    # its host. Two equal boxes or a cabinet inside a cabinet do not qualify.
    volumes = sizes.prod(axis=1)
    inset = volumes.argmin()
    return bool(
        thin[inset].any()
        and volumes[inset] <= 0.15 * volumes[1 - inset]
        and np.prod(span) >= 0.95 * volumes[inset]
    )


def _pair(a, b):
    if a.role not in {"furniture", "other"}:
        if b.role not in {"furniture", "other"}:
            return _structure(a, b)
        a, b = b, a
    base = b.bounds[0]
    if b.role == "clearance":
        base = base + np.array([0, 0, 0.04])  # allow furniture thresholds
    lo, hi = np.maximum(a.bounds[0], base), np.minimum(a.bounds[1], b.bounds[1])
    span = hi - lo
    pane = b.role == "glass"
    if min(span) <= 1e-6:
        return None
    # Use the distance to clear the envelopes for the contact tolerance.
    # A cabinet can pierce a partition thinner than TOL by much more than TOL.
    # This distance is not an exact penetration depth on concave meshes.
    delta = np.stack((base - a.bounds[1], b.bounds[1] - a.bounds[0]))
    axis_delta = delta[np.argmin(abs(delta), axis=0), np.arange(3)]
    if not pane and min(abs(axis_delta)) <= TOL + 1e-8:
        return None
    hit = _shared(a, b, lo, hi)
    if hit is None:
        return None
    point, volume = hit
    if volume < 0.000008:
        return None
    kind = {
        "clearance": "blocked_opening",
        "wall": "wall",
        "floor": "floor",
        "ceiling": "ceiling",
        "glass": "glass",
        "trim": "frame",
        "curtain": "curtain",
        "door": "door",
    }.get(b.role, "furniture")
    solid = min(abs(axis_delta)) >= 0.02 - 1e-8 and volume >= 0.0002 - 1e-10
    detail = _assembly_detail(a, b, span)
    if pane:
        normal = int(np.argmin(np.ptp(b.bounds, axis=0)))
        solid = abs(axis_delta[normal]) >= 0.02 and volume >= 0.00004
    if b.role == "clearance" and b.name == "door" and a.triangles is None:
        size = np.ptp(a.bounds, axis=0)
        opening = np.ptp(b.bounds, axis=0)
        normal = int(opening[:2].argmin())
        u = 1 - normal
        if (
            size[normal] <= 0.18
            and size[2] >= 1.55
            and span[u] > 0.8 * opening[u]
            and span[2] > 0.8 * opening[2]
            and size[u] < 1.25 * opening[u]
        ):
            kind = "possible_leaf"
            detail = True
    blocking = bool(solid and not detail)
    row = dict(
        kind=kind,
        blocking=blocking,
        a=a.key,
        b=b.key,
        point=point.round(5).tolist(),
        aabb_a=a.bounds.ravel().round(5).tolist(),
        aabb_b=b.bounds.ravel().round(5).tolist(),
        asset_a=a.name,
        asset_b=b.name,
        volume_l=round(1000 * volume, 4),
        method="sampled" if a.triangles is not None or b.triangles is not None else "box",
        clear_a_m=axis_delta.round(4).tolist(),
    )
    if b.opening is not None:
        row["opening"] = b.opening
    return row


def audit_contacts(mesh, openings=(), wall_sources=None):
    bodies = list(_bodies(mesh, openings))
    bounds = np.asarray([o.bounds for o in bodies])
    issues = []
    for j, b in enumerate(bodies):
        if j == 0:
            continue
        overlap = np.minimum(bounds[:j, 1], bounds[j, 1]) - np.maximum(bounds[:j, 0], bounds[j, 0])
        for i in np.flatnonzero((overlap > 1e-6).all(1)):
            row = _pair(bodies[i], b)
            if row:
                if row["kind"] == "wall" and wall_sources is not None:
                    row["source_wall"] = wall_sources.get(row["b"], row["b"])
                elif row["kind"].startswith("wall_") and wall_sources is not None:
                    row["source_wall"] = wall_sources.get(row["a"], row["a"])
                    if row["kind"] == "wall_wall":
                        row["other_wall"] = wall_sources.get(row["b"], row["b"])
                issues.append(row)
    issues.sort(key=lambda e: (not e["blocking"], -e["volume_l"], e["a"], e["b"]))
    for i, row in enumerate(issues, 1):
        row["id"] = f"C{i}"
    return dict(blockers=sum(r["blocking"] for r in issues), issues=issues)


def brief(report, start=0, count=PAGE):
    """The full contact list remains in the local audit. Bound the tool context."""
    rows = report["issues"]
    return dict(
        blockers=report["blockers"],
        review=len(rows) - report["blockers"],
        pages=(len(rows) + PAGE - 1) // PAGE,
        issues=rows[start : start + count],
    )


def translate(groups, moves, replaced):
    """Apply only the author's explicit per-component translations to a draft copy."""
    seen = set()
    for move in moves:
        key = move["key"]
        parts = key.split("/")
        if (
            len(parts) != 3
            or parts[1] not in ("items", "boxes", "cylinders")
            or not parts[2].isascii()
            or not parts[2].isdigit()
        ):
            raise ValueError("Expected group/items/i, group/boxes/i or group/cylinders/i")
        name, field, num = parts
        group = groups.get(name)
        i = int(num)
        if (
            group is None
            or group["role"] not in ("furniture", "other")
            or name in replaced
            or i >= len(group.get(field, ()))
            or str(i) != num
            or key in seen
        ):
            raise ValueError(
                "Translate each existing furniture or other component at most once. No concurrent group upsert."
            )
        seen.add(key)
        row = group[field][i]
        for start in {"boxes": (0, 3), "items": (1,), "cylinders": (0,)}[field]:
            for axis, dist in enumerate(move["move_m"]):
                row[start + axis] = round(row[start + axis] + dist, 8)
