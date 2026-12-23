"""Audit closed spaces separately from connectivity of the surrounding wall solids."""

from collections import defaultdict

import numpy as np

from . import structure_edges
from .structure_observations import patches
from .wall_profile import sample


def _contacts(level, room, ledger):
    # Windows are barriers for circulation, even when they transmit depth.
    parts = []
    for op in level["openings"]:
        if op["hosted"] and op["kind"] in ("door", "passage"):
            bounds = op.get("numeric_bounds", op["bounds"])
            parts.append(("entry", op.get("plan_bridge", {}).get("barrier_bounds", bounds)))
    parts.extend(structure_edges.parts(level))
    sides = defaultdict(list)
    unknown = 0.0
    for edge in structure_edges.edges(room):
        u, at, side, lo, hi = edge
        for piece in structure_edges.label(edge, parts):
            length = piece["hi"] - piece["lo"]
            if piece["role"] == "entry" and length > 0.05:
                return {}
            if piece["role"] == "unknown":
                unknown += length
        # Associate the exposed inner face with nearby wall centre lines
        # on the outside of the room. Only used to choose where to inspect.
        for row in ledger["edges"]:
            if row["kind"] != "wall":
                continue
            a, b = row["a"], row["b"]
            if abs(a[1 - u] - b[1 - u]) > 1e-5 or not -0.005 <= side * (a[1 - u] - at) <= 0.32:
                continue
            start, end = sorted([a[u], b[u]])
            overlap = max(start, lo), min(end, hi)
            if overlap[1] - overlap[0] > 0.05:
                sides[row["id"]].append(overlap)
    # A scan limit or exposed floor edge is not an enclosed room.
    return {} if unknown > 0.10 else dict(sides)


def _unentered(level, eyes):
    def visited(room):
        return any(
            np.any((eyes[:, 0] >= x) & (eyes[:, 0] < a) & (eyes[:, 1] >= y) & (eyes[:, 1] < b))
            for x, y, a, b in room["rectangles_xy"]
        )

    if len(level["spaces"]) < 2 or abs(level["z_m"]) > 0.1:
        return
    visited_ids = {room["id"] for room in level["spaces"] if visited(room)}
    if not visited_ids:
        return
    for room in level["spaces"]:
        if room["id"] in visited_ids or room["area_m2"] < 0.75:
            continue
        yield room


def _probe_grid(edge, at, height):
    u = int(abs(edge["b"][1] - edge["a"][1]) > abs(edge["b"][0] - edge["a"][0]))
    lo, hi = sorted([edge["a"][u], edge["b"][u]])
    # Refine only the suspect 72 cm band. A thin slit behind an open leaf
    # may illuminate just one coarse column. Its width is NOT the door width.
    along = at + 0.03 * np.arange(-12, 13)
    z = np.arange(0.105, min(2.10, edge.get("height", height)), 0.06)
    y, h = np.meshgrid(along, z)
    p = np.full((*y.shape, 3), edge["a"][1 - u], float)
    p[..., u], p[..., 2] = y, h
    valid = (y >= lo + 0.03) & (y <= hi - 0.03)
    for opening in edge.get("holes", []):
        a, b = sorted(opening["span"])
        valid &= (y < a - 0.05) | (y > b + 0.05)
    return p, valid, u


def _refine(scan, doc, targets):
    # One vectorized pass over the cameras, at most 6 * 25 * 34 samples.
    edges = {r["id"]: r for r in doc["edges"]}
    grids = {
        name: _probe_grid(edges[name], targets[name], doc.get("height", 2.7))
        for name in sorted(targets)[:6]
        if name in edges
    }
    if not grids:
        return {}
    xyz = np.concatenate([p[ok] for p, ok, _ in grids.values()])
    if not len(xyz):
        return {}
    owners = np.repeat(np.arange(len(grids)), [ok.sum() for _, ok, _ in grids.values()])
    normals = np.array([1 - u for _, _, u in grids.values()])[owners]
    (_, clear), _ = sample(scan, xyz, normals, owners, len(grids))
    result = {}
    for i, (key, (p, ok, u)) in enumerate(grids.items()):
        visible = np.zeros_like(ok)
        visible[ok] = clear[owners == i]
        if found := patches(scan, p, visible, u):
            result[key] = found
    return result


def review(survey, doc, levels, ledger):
    """A named room needs an entrance or a visit. Keep unknown shell patches editable."""
    candidates = []
    targets = {}
    rows = {r["id"]: r for r in ledger["edges"]}
    for level in levels:
        for room in _unentered(level, survey.scan.eyes):
            sides = _contacts(level, room, ledger)
            if not sides:
                continue
            candidates.append((room, sides))
            for key, spans in sides.items():
                at = rows[key].get("probe_at_m")
                if at is not None and any(a <= at <= b for a, b in spans):
                    targets[key] = at
    fine = _refine(survey.static, doc, targets)
    issues = []
    for room, sides in candidates:
        leads = []
        for key, spans in sides.items():
            for patch in fine.get(key, rows[key].get("intervals", [])):
                lo, hi = patch["span_m"]
                if any(a <= hi and lo <= b for a, b in spans):
                    leads.append(dict(edge=key, **patch))
        names = sorted(z["id"] for z in room["zones"])
        # Withdrawing a room label must not erase a measured contradiction.
        # Conversely, shafts and boxed columns can legitimately be sealed.
        if not names and not leads:
            continue
        x, y, x2, y2 = np.asarray(room["rectangles_xy"]).T
        # A narrow cupboard-sized recess deserves a reminder, not an invented door.
        narrow = min(x2.max() - x.min(), y2.max() - y.min()) < 0.65
        issues.append(
            dict(
                test="room_access",
                blocking=bool(names) and not narrow,
                key=names[0] if names else room["id"],
                rooms=names,
                area_m2=room["area_m2"],
                boundary=list(sides)[:10],
                passages_to_check=sorted(leads, key=lambda p: -p["through"])[:3],
                reason="Enclosed space without a door, passage or camera visit.",
                next="Inspect near frames. Correct only a verified opening; ray spans are not widths. "
                "Otherwise keep the shell, send all remaining rooms with replace_rooms:true "
                "and list unresolved space in pending. Do not invent a door."
                if names
                else "Keep this space pending. Check near frames before changing its boundary.",
            )
        )
    return issues
