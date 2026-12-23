"""Read-only face/centreline diagnostics for independent, thick low segments.

Pass the calibrated, dynamically masked survey.static and the already opened frames.
The returned patches are alternative proposals for review. They must go
through normal structure review and observation-loss checks if submitted.
"""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from ..geometry import build
from ..raster import render
from ..section import prepare
from .observation_coverage import BASELINE, PITCH, TOL
from .structure_compile import _edge
from .structure_local import compile_reviewed
from .structure_protocol import errors, patch, specs
from .wallgraph import MAX_SEAM


def _eligible(doc, seen):
    rows = doc.get("edges", []) + doc.get("lintels", [])
    uses = Counter(r[k] for r in rows for k in ("start_node", "end_node") if k in r)
    for row in doc.get("edges", []):
        if row.get("kind") != "low" or row.get("holes") or row.get("plane") or row.get("run"):
            continue
        if any(uses.get(row.get(k), 0) > 1 for k in ("start_node", "end_node")):
            continue
        if not row.get("frames") or not set(row["frames"]) <= seen:
            continue
        host = _edge(row["id"], row, doc.get("height", 2.7))
        # Oblique inputs, local returns and possible seam closures need joint review.
        if host.half < TOL or row["a"][1 - host.u] != row["b"][1 - host.u]:
            continue
        box = host.box(*host.ends, 0, host.height)
        for other in rows:
            if other is row:
                continue
            margin = [MAX_SEAM, MAX_SEAM]
            # Along the adjacent segment account for end seams only, across
            # it also allow for the thickness of the solid around its centre.
            normal = int(abs(other["a"][0] - other["b"][0]) > abs(other["a"][1] - other["b"][1]))
            margin[normal] += 0.5 * other.get("thickness", 0.12)
            if all(
                max(other["a"][j], other["b"][j]) >= box[j] - margin[j]
                and min(other["a"][j], other["b"][j]) <= box[j + 3] + margin[j]
                for j in (0, 1)
            ):
                break
        else:
            yield host


def _measure(scan, i, hosts, mesh):
    """Small first-hit raster, sampled at actual integer centres of the RGB-D image."""
    step = max(1, scan.width // 96)
    intrinsics = np.array(scan.K[i], float)
    intrinsics[:2] /= step
    z = scan.z[i]
    ok = scan.valid[i] & (z >= 0.25) & (z <= 2.0)
    if getattr(scan, "dynamic", None) is not None:
        ok &= ~scan.dynamic[i]
    h, w = ok[::step, ::step].shape
    _, depth, owner = render(mesh.xyz, mesh.rgba, mesh.groups, scan.poses[i], intrinsics, w, h)
    y, x = np.nonzero(ok[::step, ::step] & np.isin(owner, list(hosts)))
    a, b = x * step, y * step
    keep = (a > 0) & (b > 0) & (a + 1 < scan.width) & (b + 1 < scan.height)
    a, b = a[keep], b[keep]
    slots, first = owner[y[keep], x[keep]], depth[y[keep], x[keep]]
    rays = scan.poses[i, :3, :3] @ np.linalg.inv(scan.K[i])

    def point(x, y):
        return (np.column_stack((x, y, np.ones(len(x)))) @ rays.T) * z[y, x, None]

    keep = np.ones(len(a), bool)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        keep &= ok[b + dy, a + dx]
        keep &= abs(z[b + dy, a + dx] - z[b, a]) <= np.maximum(0.025, 0.035 * z[b, a])
    a, b, slots, first = (v[keep] for v in (a, b, slots, first))
    if not len(a):
        return
    delta = point(a, b)
    normal = np.cross(point(a + 1, b) - point(a - 1, b), point(a, b + 1) - point(a, b - 1))
    norm = np.linalg.norm(normal, axis=1)
    dist = np.linalg.norm(delta, axis=1)
    xyz = delta + scan.eyes[i]
    for slot in np.unique(slots):
        host = hosts[slot]
        u, v = host.u, 1 - host.u
        side = 1 if scan.eyes[i, v] < host.at else -1
        front = host.at - side * host.half
        if side * (front - scan.eyes[i, v]) <= 0:
            continue
        # Trust only a front crossing, never a projected side, end cap or grazing return.
        at = scan.eyes[i, v] + delta[:, v] * first / z[b, a]
        good = (slots == slot) & (abs(at - front) < 0.002) & (abs(normal[:, v]) > 0.9 * norm)
        good &= (dist <= 2.0) & (side * delta[:, v] >= 0.5 * dist)
        good &= (xyz[:, u] >= host.ends[0]) & (xyz[:, u] <= host.ends[1])
        good &= (xyz[:, 2] >= PITCH) & (xyz[:, 2] < host.height)
        if good.any():
            yield host.key, (i, side, xyz[good], np.c_[a[good], b[good]], z[b, a][good] - first[good])


def _broad(cells):
    return len(cells) >= 4 and all(len({c[j] for c in cells}) >= 2 for j in (0, 1))


def _fit(host, views, eyes):
    u, v = host.u, 1 - host.u
    support = []
    for frame, sign, q, uv, gap in views:
        cells = np.floor(q[:, [u, 2]] / PITCH).astype(int)
        # An observed old face on either side or two conflicting layers require a review.
        if _broad(set(map(tuple, cells[abs(gap) <= TOL]))):
            return None
        at = q[:, v]
        keep = (gap > TOL) & (abs(at - host.at) <= PITCH)
        if not keep.any():
            continue
        if not _broad(set(map(tuple, cells[keep]))):
            continue
        center = float(np.median(at[keep]))
        # Count only the coherent sheet. Peripheral returns and wrinkles may
        # depart by more than half a cell, but cannot dominate the fitted patch.
        aligned = keep & (abs(at - center) <= PITCH / 2)
        if aligned.sum() < 0.75 * keep.sum():
            return None
        bins = {tuple(cells[j]): j for j in np.flatnonzero(aligned)}
        if _broad(bins):
            support.append((frame, sign, center, bins, q, uv, gap))
    if len(support) < 2 or len({r[1] for r in support}) > 1:
        return None
    positions = [r[2] for r in support]
    if np.ptp(positions) > PITCH:
        return None
    measured = float(np.median(positions))
    sign = support[0][1]
    old, rear = host.at - sign * host.half, host.at + sign * host.half
    if sign * (measured - old) <= TOL or sign * (rear - measured) < PITCH:
        return None
    columns, pairs = set(), []
    for a, b in combinations(support, 2):
        baseline = float(np.linalg.norm(eyes[a[0], :2] - eyes[b[0], :2]))
        if baseline < BASELINE:
            continue
        shared = a[3].keys() & b[3].keys()
        if not _broad(shared):
            continue
        columns.update(c[0] for c in shared)
        pairs.append((len(shared), baseline, a, b, shared))
    # A small inset near one end cannot authorize a shift over a whole long segment.
    if not pairs or len(columns) * PITCH < 0.5 * (host.ends[1] - host.ends[0]):
        return None
    size, baseline, left, right, shared = max(pairs, key=lambda pair: pair[:2])
    cell = min(
        sorted(shared),
        key=lambda c: sum(abs(row[4][row[3][c], v] - measured) for row in (left, right)),
    )
    samples = []
    for frame, _, _, bins, q, uv, gap in (left, right):
        j = bins[cell]
        samples.append(
            dict(
                frame=frame,
                uv=uv[j].tolist(),
                xyz=q[j].round(4).tolist(),
                early_m=round(float(gap[j]), 4),
            )
        )
    return dict(
        edge=host.key,
        normal_axis="xy"[v],
        center_m=host.at,
        front_m=round(old, 6),
        measured_m=round(measured, 4),
        fixed_rear_m=round(rear, 6),
        samples=samples,
        support_frames=[r[0] for r in support],
        baseline_m=round(baseline, 4),
        shared_face_cells=size,
    )


def _proposal(host, fit, base):
    """Return a protocol delta, retaining all citations and the untouched rear plane."""
    rear, face = fit["fixed_rear_m"], fit["measured_m"]
    edge = dict(id=host.key, thickness=round(abs(rear - face), 6))
    nodes = []
    for end, node in (("a", "start_node"), ("b", "end_node")):
        xy = list(host.data[end])
        xy[1 - host.u] = round(0.5 * (rear + face), 6)
        if node in host.data:
            nodes.append(dict(id=host.data[node], xy=xy))
        else:
            edge[end] = xy
    return dict(base=base, nodes=nodes, edges=[edge])


def suggest(scan, doc, seen, *, base=0, limit=3):
    """Suggest individual revise_structure arguments. Do not edit, retire or reclassify anything."""
    if limit <= 0 or not any(row.get("kind") == "low" for row in doc.get("edges", [])):
        return []
    if not getattr(scan, "undistorted", False) and any(
        np.any(getattr(scan, attr, None)) for attr in ("distortion", "dist_coeffs", "distCoeffs")
    ):
        return []
    frames = {i for i in seen if type(i) is int and 0 <= i < scan.n}
    candidates = {h.key: h for h in _eligible(doc, frames)}
    if len(frames) < 2 or not candidates:
        return []
    # Avoid touching the rasterizer for segments nowhere near opened views.
    nearby = []
    for i in sorted(frames):
        for host in candidates.values():
            along = scan.eyes[i, host.u]
            gap = max(host.ends[0] - along, along - host.ends[1], 0.0)
            # Keep views near either *old face*, including possible objections
            # from cameras more than two metres away from the centreline.
            across = max(abs(scan.eyes[i, 1 - host.u] - host.at) - host.half, 0.0)
            if np.hypot(across, gap) <= 2.0 + TOL:
                nearby.append(i)
                break
    if len(nearby) < 2:
        return []
    scene = compile_reviewed(doc)
    prepared = prepare(scene)
    hosts = {i: candidates[g["id"]] for i, g in enumerate(prepared["objects"]) if g["id"] in candidates}
    mesh = build(prepared, None)
    rows = defaultdict(list)
    for i in nearby:
        for uid, sample in _measure(scan, i, hosts, mesh):
            rows[uid].append(sample)
    schema = next(
        t["function"]["parameters"] for t in specs() if t["function"]["name"] == "revise_structure"
    )
    output = []
    for uid, values in rows.items():
        host = candidates[uid]
        fit = _fit(host, values, scan.eyes)
        if not fit:
            continue
        change = _proposal(host, fit, base)
        if list(errors(change, schema)):
            continue
        try:
            after = compile_reviewed(patch(doc, change, {}))
        except ValueError:
            continue
        if (
            len(after["objects"]) != len(scene["objects"])
            or after["openings"] != scene["openings"]
            or any(
                a != b and (a["id"] != uid or b["id"] != uid)
                for a, b in zip(scene["objects"], after["objects"], strict=True)
            )
        ):
            continue
        fit["revise_structure"] = change
        fit["hint"] = (
            "Front observed near centreline. Compare the two marked pixels to confirm identity. "
            "Optional revise_structure preserves the modelled back. Recheck all views."
        )
        output.append(fit)
    return sorted(output, key=lambda r: (-r["shared_face_cells"], r["edge"]))[:limit]
