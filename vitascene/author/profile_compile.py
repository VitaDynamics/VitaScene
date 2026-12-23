"""Compile only verified fixed relationships, keeping geometry and function separate."""

from copy import deepcopy

import numpy as np
from PIL import Image

from ..joinery import _overlap, _without
from ..section import _glazed, aperture, bay_cut
from .profile_frame import intersects, local_scan, orient, world_path
from .profile_review import description
from .protocol import validate_scene
from .structure_compile import _group, _named

FUNCTIONS = {
    "fixed_step": "unknown",
    "fixed_bench": "sit",
    "fixed_counter": "counter",
    "window_base": "sill",
    "bay_window": "sill",
}


def _window(scene, row):
    """Resolve a real opening, not a wall inferred from a pair of depth steps."""
    u = int(row["axis"] == "y")
    n = 1 - u
    a, b = row["span"]
    front, back = row["front"], row["back"]
    sign = 1 if back > front else -1
    if row.get("yaw_deg"):
        raise ValueError("no matching oblique window host")
    bay = row["profile"] == "bay_window"
    if bay and abs(back - front) < 0.25:
        raise ValueError("shallow setback for bay")
    matches = []
    for op in scene["openings"]:
        if op["kind"] not in ("window", "glazing") or op["axis"] != row["axis"] or not op.get("wall"):
            continue
        cut = aperture(op)
        common = min(b, cut[u + 3]) - max(a, cut[u])
        # No association across an unrelated opening on the same facade.
        if common < 0.60 * min(b - a, op["width"]) or cut[2] < 0.20:
            continue
        if abs(cut[2] - row["low"]) > (0.12 if bay else 0.24):
            continue
        if min(row["high"], cut[5]) - max(row.get("back_bottom", row["low"]), cut[2]) < 0.18:
            continue
        inner, outer = (cut[n], cut[n + 3]) if sign > 0 else (cut[n + 3], cut[n])
        if abs(back - inner) <= 0.12 or abs(back - op["center"][n]) <= 0.12:
            position = "existing"
        elif bay and abs(front - inner) <= 0.12 and sign * (back - outer) >= 0.18:
            if common >= 0.60 * max(op["width"], b - a):
                position = "recessed"
            elif common >= b - a - 1e-6:
                # Do not move a whole pane based on a local witness to the ledge.
                position = "partial_sill"
            else:
                continue
        else:
            continue
        pane_at = back if position == "recessed" else op["center"][n]
        matches.append((op, dict(wall=op["wall"], cut=cut, position=position, pane_at=pane_at)))
    if len(matches) != 1 or "bay_profile" in matches[0][0]:
        raise ValueError("missing, occupied or ambiguous window host")
    return matches[0]


def _bay_parts(scene, row):
    """The existing wall owns A. A cantilevered sill adds no walkable or exterior floor."""
    op, host = _window(scene, row)
    if row["window"] != host or host["position"] not in {"recessed", "partial_sill"}:
        raise ValueError("bay window host changed")
    cut = host["cut"]
    u = int(row["axis"] == "y")
    n = 1 - u
    if host["position"] == "partial_sill":
        cut = cut.copy()
        cut[u], cut[u + 3] = row["span"]
    rear = row["back"]
    sign = 1 if rear > row["front"] else -1
    inner, outer = (cut[n], cut[n + 3]) if sign > 0 else (cut[n + 3], cut[n])
    # Require a continuous grounded wall below the entire mouth, without any other hole.
    foot = cut.copy()
    foot[2], foot[5] = 0.0, cut[2]
    wall = [
        b
        for g in scene["objects"]
        if g["id"] == host["wall"] and g["role"] == "wall"
        for b in g["boxes"]
    ]
    if _without(foot, wall) or any(_overlap(foot, aperture(p)) for p in scene["openings"]):
        raise ValueError("unsupported bay host")
    support = foot.copy()
    support[n], support[n + 3] = sorted((inner, (inner + outer) / 2))
    floors = [b for g in scene["objects"] if g["role"] == "floor" for b in g["boxes"]]
    if _without(support, [[*b[:2], -1, *b[3:5], cut[2] + 1] for b in floors]):
        raise ValueError("unsupported bay approach")
    # Only the measured sill and sash are instantiated. No guessed solid backing or side walls.
    slab = cut.copy()
    slab[2], slab[5] = cut[2] - 0.03, cut[2]
    slab[n], slab[n + 3] = sorted((outer, rear))
    free = slab.copy()
    if host["position"] == "recessed":
        free[5] = cut[5]
        free[n], free[n + 3] = sorted((outer, rear + sign * min(0.035, op["depth"] / 2)))
    if any(_overlap(free, aperture(p)) for p in scene["openings"]):
        raise ValueError("bay overlaps another opening")
    if any(_overlap(free, b) for g in scene["objects"] for b in g.get("boxes", [])):
        raise ValueError("bay intrudes on existing geometry")
    return [slab + [row["colors"][0]]]


def _boxes(row):
    u = int(row["axis"] == "y")
    a, b = row["span"]
    front, back = row["front"], row["back"]

    def box(x, y, top, color):
        lo, hi = sorted([x, y])
        return [lo, a, 0, hi, b, top, color] if u else [a, lo, 0, b, hi, top, color]

    if row["shape"] == "lower_face":
        # A is measured. The gap to B does not authorize a box, a seat, or an upper wall.
        inside = round(front + (0.03 if back > front else -0.03), 6)
        return [box(front, inside, row["low"], row["colors"][0])]
    boxes = [box(front, back, row["low"], row["colors"][0])]
    # B on a window is a witness to the setback, never permission to fill the pane.
    if row["shape"] == "two_level":
        # One fine cell for the visible face. The unobserved rear thickness stays unknown.
        rear = round(back + (0.03 if back > front else -0.03), 6)
        boxes.append(box(back, rear, row["high"], row["colors"][1]))
    return boxes


def _swept_parts(scene, row, floor_cutters):
    parts, quads = orient(_boxes(row), row["yaw_deg"])
    for b, q in zip(parts, quads, strict=True):
        if any(intersects(b, q, aperture(op)) for op in scene["openings"]):
            raise ValueError("opening intrusion")
        base = [*b[:2], 0, *b[3:5], 0.1]
        if any(intersects(base, q, hole) for hole in _without(base, floor_cutters)):
            raise ValueError("unsupported floor footprint")
        for g in scene["objects"]:
            if g["role"] == "floor":
                continue
            for j, other in enumerate(g.get("boxes", [])):
                quad = g["profile_quads"][j] if "profile_quads" in g else None
                if intersects(b, q, other, quad):
                    raise ValueError("overlapping fixed geometry")
    return parts


def _parts(scene, row):
    if row.get("window", {}).get("position") in {"recessed", "partial_sill"}:
        return _bay_parts(scene, row)
    boxes = _boxes(row)
    floors = [b for g in scene["objects"] if g["role"] == "floor" for b in g["boxes"]]
    floor_cutters = [[*b[:2], -1, *b[3:5], 1] for b in floors]
    if row.get("yaw_deg"):
        return _swept_parts(scene, row, floor_cutters)
    for op in scene["openings"]:
        if any(_overlap(b, aperture(op)) for b in boxes):
            raise ValueError("opening intrusion")
    walls = [b for g in scene["objects"] if g["role"] == "wall" for b in g["boxes"]]
    parts = []
    for i, box in enumerate(boxes):
        remaining = _without(box, walls)
        if not i:
            # A measured back may fall inside the host. Only the residual solid needs floor.
            if any(_without([*p[:2], 0, *p[3:5], 0.1], floor_cutters) for p in remaining):
                raise ValueError("unsupported floor footprint")

            def volume(b):
                return (b[3] - b[0]) * (b[4] - b[1]) * (b[5] - b[2])

            if sum(map(volume, remaining)) < 0.75 * volume(box):
                raise ValueError("existing shell occupies base")
        parts.extend(remaining)
    for group in scene["objects"]:
        if group["role"] in ("floor", "wall"):
            continue
        if any(
            intersects(b, None, c, group["profile_quads"][j])
            if "profile_quads" in group
            else _overlap(b, c)
            for b in parts
            for j, c in enumerate(group.get("boxes", []))
        ):
            raise ValueError("overlapping fixed geometry")
    return parts


def compile_profiles(doc, scene):
    for key, row in _named(doc["fixed_profiles"], "fixed_profiles"):
        if any(g["id"] == key for g in scene["objects"]):
            raise ValueError("duplicate fixed profile")
        parts = _parts(scene, row)
        if parts != row["parts"]:
            raise ValueError("wall edit changed a measured fixed surface")
        if "window" in row:
            op, host = _window(scene, row)
            if host != row["window"]:
                raise ValueError("window host changed")
            if host["position"] == "recessed":
                op["bay_profile"] = key
        scene["objects"].append(
            dict(
                _group(key, "other", parts),
                fixed_profile=description(row),
                function=row["function"],
                shape=row["shape"],
            )
        )
        if row.get("yaw_deg"):
            _, quads = orient(_boxes(row), row["yaw_deg"])
            scene["objects"][-1]["profile_quads"] = quads
    validate_scene(scene, {})


def _colors(scan, views):
    samples = {"A": [], "B": []}
    for view in views:
        with Image.open(scan.photos / f"{view['frame']:04d}.jpg") as im:
            rgb = np.asarray(im.convert("RGB"))
        for k in samples:
            x, y = view["marks"][k]["pixel"]
            samples[k].append(np.median(rgb[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3], axis=(0, 1)))
    return ["#" + bytes(np.median(v, axis=0).astype("u1")).hex() for v in samples.values()]


def _check_projection(scan, row):
    """Test the generated solids, including new horizontal ledges, against nearby views."""
    checks = []
    solids = row["parts"]
    if row.get("yaw_deg"):
        scan = local_scan(scan, row["yaw_deg"])
        solids = _boxes(row)
    if row.get("window", {}).get("position") == "recessed":
        u = int(row["axis"] == "y")
        host = row["window"]
        bars, pane = _glazed(bay_cut(host["cut"], u, host["pane_at"]), u, row["colors"][1])
        solids = [*solids, *bars, pane]
    for view in row["views"]:
        i = view["frame"]
        y, x = np.nonzero(scan.valid[i, ::3, ::3])
        x, y = x * 3, y * 3
        rays = np.c_[x, y, np.ones(len(x))] @ scan.unproject[i].T
        lengths = np.linalg.norm(rays, axis=1)
        direction = rays / lengths[:, None]
        inv = 1 / np.where(abs(direction) < 1e-9, 1e-9, direction)
        first = np.full(len(x), np.inf)
        for b in solids:
            a0 = (np.array(b[:3]) - scan.eyes[i]) * inv
            a1 = (np.array(b[3:6]) - scan.eyes[i]) * inv
            start = np.minimum(a0, a1).max(axis=1)
            stop = np.maximum(a0, a1).min(axis=1)
            use = (start > 0) & (start <= stop)
            first[use] = np.minimum(first[use], start[use])
        delta = first - lengths * scan.z[i, y, x]
        supported = int(((first <= 4) & (abs(delta) <= 0.12)).sum())
        early = int(((first <= 4) & (delta < -0.12)).sum())
        checks.append(dict(frame=i, supported=supported, early=early))
    return checks


def _fit_ends(scan, scene, row):
    """Only shorten an oblique join. Re-test both faces on the retained span."""
    try:
        return dict(row, parts=_parts(scene, row))
    except ValueError as exc:
        if not row.get("yaw_deg") or str(exc) != "overlapping fixed geometry":
            raise
    from .profile_fit import _validate

    local = local_scan(scan, row["yaw_deg"])
    lo, hi = row["span"]
    axis = int(row["axis"] == "y")
    lower = row["front"], 0.09, row["low"]
    upper = row["back"], row.get("back_bottom", row["low"]), row["high"]
    for cells in range(1, 9):
        trim = cells * 0.06
        if trim > min((hi - lo) * 0.25, hi - lo - 0.90):
            break
        for span in ([round(lo + trim, 3), hi], [lo, round(hi - trim, 3)]):
            part = dict(row, span=span, source_span=row["span"])
            try:
                part["parts"] = _parts(scene, part)
            except ValueError:
                continue
            if _validate(local, axis, *span, lower, upper):
                part["path_xy"] = world_path(part, row["back"])
                return part
    raise ValueError("overlapping fixed geometry")


def attach_profiles(survey, doc, scene, fits, sections):
    """Only locally reviewed, measured fits may enter the shell. Recheck the whole house."""
    from .boundary_exchange import guarded_shell

    questions = {q["id"]: q for q in sections.get("profile_questions", [])}
    decisions = {r["id"]: r for r in sections.get("profile_decisions", [])}
    ledger = []
    for fit in sorted(fits, key=lambda r: bool(r.get("yaw_deg"))):
        key = fit["id"]
        decision = decisions.get(key, {})
        choice = decision.get("choice", "unknown")
        item = dict(**description(fit), choice=choice, status="pending")
        ledger.append(item)
        if choice not in FUNCTIONS or decision.get("status") != "answered" or key not in questions:
            item["reason"] = choice if decision else "not_offered"
            continue
        window = choice in ("window_base", "bay_window")
        gap = not window and fit.get("back_bottom", fit["low"]) > fit["low"] + 0.24
        views = questions[key]["views"]
        refs = {v["frame"] for v in views}
        if len(refs) < 2 or not refs.issubset(fit["frames"]):
            item["reason"] = "missing paired profile frames"
            continue
        row = dict(
            **fit,
            profile=choice,
            function=FUNCTIONS[choice],
            views=views,
            shape="sill" if window else "two_level",
            rear_thickness_m=None,
            colors=_colors(survey.static, views),
        )
        if gap:
            row.update(shape="lower_face", function="unknown", unresolved=["upper_attachment", "depth"])
            item["unresolved"] = row["unresolved"]
        try:
            if window:
                _, row["window"] = _window(scene, row)
                item["window"] = row["window"]
                if row["window"]["position"] == "recessed":
                    row["unresolved"] = ["side_returns", "soffit", "sill_thickness"]
                    item["unresolved"] = row["unresolved"]
                elif row["window"]["position"] == "partial_sill":
                    row["unresolved"] = ["glazing", "sill_extent"]
                    item["unresolved"] = row["unresolved"]
            row = _fit_ends(survey.static, scene, row)
            item.update(description(row), shape=row["shape"])
            item["reprojection"] = _check_projection(survey.static, row)
            if any(
                c["supported"] < 8 or c["early"] > 0.08 * c["supported"] for c in item["reprojection"]
            ):
                raise ValueError("insufficient support or early occlusion")
            item["local_projection"] = "supported"
            proposed = deepcopy(doc)
            proposed.setdefault("fixed_profiles", []).append(row)
            updated = guarded_shell(survey, doc, proposed)
        except ValueError as exc:
            item["reason"] = str(exc)[:200]
            if item.get("local_projection") == "supported":
                # Preserve the tested geometry separately. Never turn a whole-house veto
                # into "unrecognized", or let an unapproved solid enter the export.
                item["held_geometry"] = {
                    k: row[k]
                    for k in ("id", "parts", "shape", "yaw_deg", "function", "colors")
                    if k in row
                }
            continue
        doc, scene = proposed, updated
        item["status"] = "built"
    return dict(doc, profile_review=ledger), scene, ledger
