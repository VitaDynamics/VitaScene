"""Observed architectural columns. Point IDs survive revisions without becoming room boundaries."""

from copy import deepcopy
from math import hypot

import numpy as np

from ..geometry import build
from ..joinery import EPS, _overlap, _without
from ..raster import render
from .structure_compile import _coord, _group, _metric, _named, opening_clearance

KINDS = ("rectangular_column", "circular_column", "wall_pier", "boxed_column")


def patch_points(doc, changes, limit):
    """Merge complete records by ID. A deferred point is editable but never a solid."""
    previous = doc.get("points", []) + doc.get("pending_points", [])
    if not previous and not changes.get("points") and not changes.get("drop_points"):
        return
    points = dict(_named(previous, "points"))
    updates = dict(_named(changes.get("points", []), "points"))
    for key in changes.get("drop_points", []):
        if key not in points or key in updates:
            raise ValueError(f"drop_points: {key} must exist and cannot also be edited")
        del points[key]
    points.update(deepcopy(updates))
    if len(points) > limit:
        raise ValueError(f"Supply at most {limit} point structures")
    doc.pop("pending_points", None)
    doc["points"] = list(points.values())


def _primitive(key, row, height):
    kind = row.get("kind")
    if kind not in KINDS:
        raise ValueError(f"{key}.kind must be one of {KINDS}")
    frames = row.get("frames")
    if (
        not isinstance(frames, list)
        or any(type(i) is not int or i < 0 for i in frames)
        or len(set(frames)) < 2
    ):
        raise ValueError(f"{key} requires two different opened RGB frames")
    x, y = _coord(row.get("xy"), key + ".xy")
    dx, dy = _coord(row.get("size"), key + ".size")
    if min(dx, dy) < 0.04 or max(dx, dy) > 3:
        raise ValueError(f"{key}.size requires [X width, Y depth] in metres, each 0.04..3")
    h = _metric(row.get("height", height), key + ".height", 0.45, height)
    if (kind == "wall_pier") != bool(row.get("host")):
        raise ValueError(f"{key} needs a host wall ID for wall_pier only")
    tint = "#DBDCD7"
    group = _group(key, "other", [])
    group["structural_point"] = dict(deepcopy(row), height=h)
    box = [x - dx / 2, y - dy / 2, 0.0, x + dx / 2, y + dy / 2, h, tint]
    if kind == "circular_column":
        if dx != dy:
            raise ValueError(f"{key}.size must repeat the diameter [d,d] for circular_column")
        group["cylinders"] = [[x, y, 0.0, dx / 2, h, tint]]
    else:
        group["boxes"] = [box]
    return group, box


def _support_pair(scan, group, frames):
    """Test each cited view against the generated object's visible skin, not its centre."""
    mesh = build({"objects": [group]}, None)
    refs = []
    for i in dict.fromkeys(frames):
        _, z, _ = render(
            mesh.xyz, mesh.rgba, mesh.groups, scan.poses[i], scan.K[i], scan.width, scan.height
        )
        y, x = np.nonzero(scan.valid[i] & (z <= 4.0))
        if not len(x):
            continue
        ray = np.column_stack((x, y, np.ones_like(x))) @ scan.unproject[i].T
        norm = np.linalg.norm(ray, axis=1)
        near = z[y, x] * norm <= 4.0
        delta = (z[y, x] - scan.z[i, y, x]) * norm
        hits = near & (scan.z[i, y, x] * norm <= 4.0) & (abs(delta) <= 0.135)
        if hits.sum() < 8 or (near & (delta < -0.135)).sum() > hits.sum():
            continue
        if np.ptp((ray[:, 2] * z[y, x])[hits]) < 0.24:
            continue
        for j in refs:
            if np.linalg.norm(scan.eyes[j] - scan.eyes[i]) >= 0.2:
                return [int(j), int(i)]
        refs.append(i)
    return []


def _supported(scan, group):
    return bool(_support_pair(scan, group, group["structural_point"]["frames"]))


def point_leads(scan, doc, opened, limit=4):
    """Search the full trajectory. A depth pair is a lead, never an RGB citation."""
    leads = []
    for row in doc.get("pending_points", [])[:limit]:
        group, bounds = _primitive(row["id"], row, doc.get("height", 2.7))
        # Exact lower bound on camera-to-box distance safely culls distant views.
        delta = np.maximum(np.maximum(bounds[:3] - scan.eyes, scan.eyes - bounds[3:6]), 0)
        d = np.linalg.norm(delta, axis=1)
        order = sorted(np.flatnonzero(d <= 4), key=lambda i: (i not in opened, d[i], i))
        pair = _support_pair(scan, group, order)
        leads.append(dict(id=row["id"], frames=pair, candidates=len(order)))
    return leads


def admit_points(doc, scan):
    """Uncorroborated columns stay explicit and do not discard a valid building shell."""
    if not doc.get("points"):
        return doc
    keep, pending = [], []
    for key, row in _named(doc["points"], "points"):
        group, _ = _primitive(key, row, doc.get("height", 2.7))
        (keep if _supported(scan, group) else pending).append(row)
    return dict(doc, points=keep, pending_points=pending) if pending else doc


def _circle_box(cyl, box):
    x, y, z, radius, h, _ = cyl
    dx, dy = max(box[0] - x, x - box[3], 0), max(box[1] - y, y - box[4], 0)
    return min(z + h, box[5]) > max(z, box[2]) + EPS and hypot(dx, dy) < radius - EPS


def _touches(g, box):
    return any(_overlap(b, box) for b in g["boxes"]) or any(
        _circle_box(c, box) for c in g.get("cylinders", [])
    )


def _attached(box, wall):
    overlap = [min(wall[i + 3], box[i + 3]) - max(wall[i], box[i]) for i in (0, 1)]
    return min(overlap) >= -EPS and max(overlap) > EPS


def check_points(scene):
    """Use circular footprints for columns even when a later profile is rectangular."""
    for i, g in enumerate(scene["objects"]):
        if not g.get("structural_point"):
            continue
        for j, other in enumerate(scene["objects"]):
            if i == j or other["role"] == "floor" or (j < i and other.get("structural_point")):
                continue
            clash = any(_touches(g, b) for b in other["boxes"]) or any(
                _circle_box(c, b) for c in other.get("cylinders", []) for b in g["boxes"]
            )
            if clash or any(
                hypot(c[0] - d[0], c[1] - d[1]) < c[3] + d[3] - EPS
                for c in g.get("cylinders", [])
                for d in other.get("cylinders", [])
            ):
                raise ValueError(f"{g['id']} overlaps {other['id']}. Check column extent and wall ends")


def compile_points(doc, scene, height):
    objects = scene["objects"]
    occupied = {g["id"] for g in objects} | {e["id"] for e in doc.get("edges", [])}
    floors = [[*b[:2], -1, *b[3:5], 1] for g in objects if g["role"] == "floor" for b in g["boxes"]]
    for key, row in _named(doc["points"], "points"):
        if key in occupied or key.startswith("__"):
            raise ValueError(f"{key} conflicts with structure. Use a unique pillar ID")
        group, box = _primitive(key, row, height)
        if any(_touches(group, b) for op in scene["openings"] for b in opening_clearance(op)):
            raise ValueError(f"{key} intrudes into an opening or casing")
        if row["kind"] == "wall_pier":
            host = [
                b for g in objects if g["id"] == row["host"] and g["role"] == "wall" for b in g["boxes"]
            ]
            if not any(_attached(box, b) for b in host):
                raise ValueError(f"{key} must touch its host wall {row['host']}")
            group["boxes"] = _without(box, host)
            if not group["boxes"]:
                raise ValueError(f"{key} is entirely inside its host wall")
        missing = _without([*box[:5], 0.05], floors)
        if any(_touches(group, b) for b in missing):
            raise ValueError(f"{key} has unsupported floor footprint")
        objects.append(group)
    check_points(scene)
