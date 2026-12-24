"""Local geometry measurements on immutable scan support, in room metres.

The denominator is measured vertical *face* length (including both sides when
actually observed), not an estimate of architectural perimeter. A gap is a
request to inspect the surface class. It is never permission to add a wall.
"""

from collections import defaultdict
from hashlib import sha256
from itertools import pairwise

import numpy as np

from ..floors import PITCH, Z_TOL, _contains
from ..section import aperture

# Same eligibility as shell_graph._runs, and minimum run as wall_candidates.
MIN_FACE = 0.65
MIN_HEIGHT = 1.15
MIN_GAP = 0.45
FACE_TOL = 0.135
EPS = 1e-6
NON_WALL = {"cabinet", "furniture", "other"}


def _union(spans):
    result = []
    for a, b in sorted(spans):
        if b - a < EPS:
            continue
        if result and a <= result[-1][1] + EPS:
            result[-1][1] = max(result[-1][1], float(b))
        else:
            result.append([float(a), float(b)])
    return result


def _intersect(a, b):
    return _union((max(x, u), min(y, v)) for x, y in a for u, v in b)


def _subtract(spans, cuts):
    # Absolute tangent coordinates. A missing observation or a through ray
    # splits a run, even when there is strong support on both sides.
    kept = []
    for a, b in spans:
        for x, y in cuts:
            if x >= b:
                break
            if a < x:
                kept.append((a, x))
            a = max(a, y)
        if a < b:
            kept.append((a, b))
    return _union(kept)


def _length(spans):
    return round(sum(b - a for a, b in spans), 5)


def _max_run(spans):
    return round(max((b - a for a, b in spans), default=0.0), 5)


def _joined_faces(groups, material, holes):
    """Recover continuous vertical faces split by a profile on the other side.

    Each group belongs to one physical wall, one axis and one exact, oriented
    face. FACE_TOL is for comparing to the scan, never for joining solids.
    """
    for (u, side, at), boxes in groups.items():
        if len(boxes) < 2:
            continue
        v = 1 - u
        # Clip in both tangent and height. An opening can cross the seam
        # between boxes even if neither piece contains a door-height cut.
        cuts = [
            (op["kind"], cut)
            for op, cut in holes
            if any(min(b[v + 3], cut[v + 3]) > max(b[v], cut[v]) for b in boxes)
        ]
        # A neighbouring layer of this host may cover an apparent face.
        # Never join through its internal seam, even at identical coordinates.
        cuts.extend(
            ("internal", p)
            for p in material
            if (p[v] <= at < p[v + 3] if side else p[v] < at <= p[v + 3])
        )
        ticks = {x for b in boxes for x in (b[u], b[u + 3])}
        ticks.update(x for _, b in cuts for x in (b[u], b[u + 3]))
        for a, b in pairwise(sorted(ticks)):
            layers = [(p[2], p[5]) for p in boxes if p[u] <= a and b <= p[u + 3]]
            if len(layers) < 2:
                continue
            gaps = [(kind, c[2], c[5]) for kind, c in cuts if c[u] <= a and b <= c[u + 3]]
            for lo, hi in _union(layers):
                if any(z0 <= lo and z1 >= hi for z0, z1 in layers):
                    continue  # Already evaluated by the single-box rule.
                if any(
                    kind in ("door", "passage") and min(hi, z1) - max(lo, z0) >= MIN_HEIGHT
                    for kind, z0, z1 in gaps
                ):
                    # Preserve the opening annotation without granting wall coverage.
                    yield u, (at,), (lo, hi), (a, b), [(a, b)], "wall", None
                    continue
                for solid in _subtract([(lo, hi)], [(z0, z1) for _, z0, z1 in gaps]):
                    yield u, (at,), solid, (a, b), [], "wall", None


def _surfaces(scene, dividers):
    """Keep independently authored dividers distinct from walls and furniture.

    A glazing assembly remains a boundary. A door or passage cuts its host,
    but does not imply a deletion of the supporting wall in a revision.
    """
    holes = [(o, aperture(o)) for o in scene.get("openings", ())]
    cuts = [(o, cut) for o, cut in holes if o["kind"] in ("door", "passage")]
    for g in scene.get("objects", ()):
        if g["role"] != "wall":
            continue
        material = g.get("boxes", ())
        faces = defaultdict(list)
        for j, b in enumerate(material):
            u = int(b[4] - b[1] > b[3] - b[0])
            v = 1 - u
            doors = []
            for op, cut in cuts:
                if op.get("wall", g["id"]) != g["id"] or op.get("box", j) != j:
                    continue
                if op["axis"] == "xy"[u] and min(b[v + 3], cut[v + 3]) > max(b[v], cut[v]):
                    if min(b[5], cut[5]) - max(b[2], cut[2]) >= MIN_HEIGHT:
                        doors.append((cut[u], cut[u + 3]))
            yield u, (b[v], b[v + 3]), (b[2], b[5]), (b[u], b[u + 3]), _union(doors), "wall", None
            for side, at in enumerate((b[v], b[v + 3])):
                faces[u, side, at].append(b)
            # A broad structural core can have measured faces in both directions.
            # Never turn a thin end cap into support. An aperture touching one
            # return makes that end ambiguous without affecting the opposite end.
            if b[v + 3] - b[v] >= MIN_GAP:
                for side, end in enumerate((b[u], b[u + 3])):
                    if any(
                        op.get("wall", g["id"]) == g["id"]
                        and op.get("box", j) == j
                        and cut[u] - EPS <= end <= cut[u + 3] + EPS
                        and min(b[v + 3], cut[v + 3]) > max(b[v], cut[v])
                        and min(b[5], cut[5]) > max(b[2], cut[2])
                        for op, cut in holes
                    ):
                        continue
                    yield v, (end,), (b[2], b[5]), (b[v], b[v + 3]), [], "wall", None
                    faces[v, side, end].append(b)
        if len(material) > 1:
            yield from _joined_faces(
                faces, material, [(o, c) for o, c in holes if o.get("wall", g["id"]) == g["id"]]
            )
    for d in dividers:
        u = ("x", "y").index(d["axis"])
        if d["kind"] != "none":
            yield (
                u,
                (d["at_m"],),
                (d["bottom_m"], d["top_m"]),
                d["span_m"],
                [],
                d["kind"],
                d.get("plane"),
            )


def _measure(key, plane, profile, label, surfaces):
    u = ("x", "y").index(plane["axis"])
    a, b = sorted((float(plane["start"][u]), float(plane["end"][u])))
    lo, hi = map(float, plane["z_range_m"])
    if b - a < MIN_FACE - EPS or hi - lo < MIN_HEIGHT - EPS:
        return None
    fit = profile.get("fit", {})
    at = float(fit.get("at_m", plane["start"][1 - u]))
    strong = _intersect([[a, b]], profile.get("strong", ()))
    strong = _subtract(strong, _union(profile.get("clear_spans_m", ())))
    # Profile frames are spatially separated by the profile sampler. A pair of
    # frame IDs alone cannot upgrade spatial-only support on an unseen section.
    frames = list(dict.fromkeys(map(int, profile.get("frames", ()))))
    paired = _intersect(strong, profile.get("near", ())) if len(frames) >= 2 else []
    walls, dividers, openings = [], [], []
    for axis, faces, (z0, z1), span, cuts, kind, owner in surfaces:
        if owner is not None and owner != key:
            continue
        if u != axis or min(abs(p - at) for p in faces) > FACE_TOL + EPS:
            continue
        # Reject lintels, low rails and geometry on another storey. Evaluate
        # the actual measured height, including a partial-height observation.
        minimum = 0.6 if kind == "low" else MIN_HEIGHT
        if min(hi, z1) - max(lo, z0) < max(minimum, 0.70 * (hi - lo)) - EPS:
            continue
        overlap = _intersect(strong, [span])
        if kind == "wall":
            walls.extend(_subtract(overlap, cuts))
            openings.extend(_intersect(overlap, cuts))
        else:
            dividers.extend(overlap)
    covered = _union(walls + dividers)
    missing = _subtract(strong, covered)
    if isinstance(label, dict):
        label = label["kind"]
    return dict(
        plane=key,
        axis=plane["axis"],
        at_m=at,
        z_range_m=[lo, hi],
        label=label,
        fit=fit.get("reason", fit.get("status", "plain")),
        frames=frames or list(map(int, plane.get("reference_frames", ())))[:4],
        supported=strong,
        paired=paired,
        covered=covered,
        missing=missing,
        walls=_union(walls),
        dividers=_union(dividers),
        openings=_union(openings),
        longest_gap_m=_max_run(missing),
    )


def _patches(cells):
    """Four-connected patches. Preserve counts for narrow traces but never gate on them."""
    remaining = set(cells)
    patches = []
    while remaining:
        seed = remaining.pop()
        todo = [seed]
        x0, y0 = x1, y1 = seed
        count = 0
        while todo:
            x, y = todo.pop()
            count += 1
            x0, y0 = min(x0, x), min(y0, y)
            x1, y1 = max(x1, x), max(y1, y)
            for p in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if p in remaining:
                    remaining.remove(p)
                    todo.append(p)
        # As in floor_residual, require 16 cells and at least three rows and columns.
        if count >= 16 and min(x1 - x0, y1 - y0) >= 2:
            patches.append(
                dict(
                    cells=count,
                    area_m2=round(count * PITCH**2, 5),
                    bounds_m=[round(v * PITCH, 4) for v in (x0, y0, x1 + 1, y1 + 1)],
                )
            )
    return sorted(patches, key=lambda p: (-p["cells"], p["bounds_m"]))


def ground_slabs(scene):
    """Use the same reference storey for the sketch and the coverage audit."""
    return [
        b
        for group in scene.get("objects", ())
        if group["role"] == "floor"
        for b in group.get("boxes", ())
        if abs(b[5]) <= Z_TOL
    ]


def covered_ground(slabs, xy):
    inside = np.zeros(len(xy), dtype=bool)
    for b in slabs:
        inside |= _contains(xy, b)
    return inside


def _floor(scene, ground):
    if ground is None:
        return None
    xy = np.asarray(ground, dtype=float)
    if not xy.size:
        xy = xy.reshape(0, 2)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("ground must contain finite, calibrated XY cell centres")
    cells, index = np.unique(np.floor(xy / PITCH).astype(np.int64), axis=0, return_index=True)
    xy = xy[index]
    inside = covered_ground(ground_slabs(scene), xy)
    outside = cells[~inside].tolist()
    # Lossless compact column runs, so revisions compare the same individual cells.
    runs = []
    for x, y in outside:
        if runs and runs[-1][0] == x and runs[-1][2] == y:
            runs[-1][2] += 1
        else:
            runs.append([x, y, y + 1])
    return dict(
        cells=len(cells),
        outside=len(outside),
        pitch_m=PITCH,
        grid_sha256=sha256(cells.astype("<i8", copy=False).tobytes()).hexdigest(),
        outside_runs=runs,
        patches=_patches(map(tuple, outside)),
    )


def _risk(face, span):
    pair = _intersect(face["paired"], [span])
    return dict(
        kind="surface_gap",
        severity="review",
        plane=face["plane"],
        axis=face["axis"],
        at_m=face["at_m"],
        span_m=[round(v, 5) for v in span],
        length_m=_length([span]),
        paired_m=_length(pair),
        longest_paired_m=_max_run(pair),
        label=face["label"],
        frames=face["frames"][:4],
        fit=face["fit"],
    )


def assess(scene, planes, profiles, *, dividers=(), ground=None):
    """Return a compact summary and local details. No missing observation votes for free space.

    Use the same calibrated planes, profiles and stable 9 cm XY ground centres
    for every compared version. Optional plane labels affect interpretation only.
    """
    if not isinstance(planes, dict):
        planes = {p["id"]: p for p in planes}
    labels = scene.get("plane_labels", {})
    if not isinstance(labels, dict):
        labels = {label["id"]: label for label in labels}
    surfaces = list(_surfaces(scene, dividers))
    faces, risks = [], []
    for key, plane in sorted(planes.items()):
        label = labels.get(key, plane.get("label", "unknown"))
        face = _measure(key, plane, profiles.get(key, {}), label, surfaces)
        if face is not None:
            faces.append(face)
            if face["label"] not in NON_WALL:
                for gap in _subtract(face["missing"], face["openings"]):
                    if _length([gap]) >= MIN_GAP:
                        risks.append(_risk(face, gap))
    risks.sort(key=lambda r: (-r["longest_paired_m"], -r["length_m"], r["plane"]))
    floor = _floor(scene, ground)
    if floor is not None:
        risks.extend(dict(kind="floor_gap", severity="review", frames=[], **p) for p in floor["patches"])
    supported = _length(s for f in faces for s in f["supported"])
    covered = _length(s for f in faces for s in f["covered"])
    paired = _length(s for f in faces for s in f["paired"])
    explained = _length(s for f in faces for s in _intersect(f["paired"], f["covered"]))
    wall_length = _length(s for f in faces for s in f["walls"])
    summary = dict(
        wall_covered_m=wall_length,
        divider_only_m=round(covered - wall_length, 5),
        supported_m=supported,
        covered_m=covered,
        coverage=round(covered / supported, 5) if supported else None,
        paired_m=paired,
        paired_covered_m=explained,
        paired_coverage=round(explained / paired, 5) if paired else None,
        longest_gap_m=max((f["longest_gap_m"] for f in faces), default=0.0),
        floor_cells=floor["cells"] if floor else None,
        outside_cells=floor["outside"] if floor else None,
        outside_m2=round(floor["outside"] * PITCH**2, 5) if floor else None,
    )
    return dict(summary=summary, risks=risks, faces=faces, floor=floor)


def _outside(floor):
    return {(x, y) for x, start, stop in floor["outside_runs"] for y in range(start, stop)}


def compare(before, after):
    """Report newly lost continuous intervals, never offset by gains elsewhere.

    A lost measured surface still requires a semantic decision. Weak or
    ambiguous evidence and deliberate host openings only warrant review.
    """
    old = {r["plane"]: r for r in before["faces"]}
    losses = []
    for face in after["faces"]:
        previous = old.get(face["plane"])
        if not previous or any(previous[k] != face[k] for k in ("axis", "at_m", "z_range_m")):
            continue
        missing = _intersect(previous["covered"], face["missing"])
        # A new portal protects its own extent only. A neighbouring lost
        # stretch still needs to be evaluated on its own evidence.
        for span in _subtract(missing, face["openings"]) + _intersect(missing, face["openings"]):
            item = _risk(face, span)
            if item["length_m"] < MIN_GAP:
                continue
            item["kind"] = "surface_loss"
            if _intersect([span], face["openings"]):
                reason = "opening"
            elif face["label"] in NON_WALL or previous["label"] in NON_WALL:
                reason = "non_wall"
            elif face["fit"] in ("oblique", "unstable", "depth_layers", "uncertain"):
                reason = "ambiguous_fit"
            elif _max_run(_intersect(_intersect(previous["paired"], face["paired"]), [span])) < MIN_GAP:
                reason = "weak_local_evidence"
            else:
                item["severity"] = "loss"
                reason = "measured_surface"
            losses.append(dict(item, reason=reason))
    a, b = before["floor"], after["floor"]
    if a and b and a["grid_sha256"] == b["grid_sha256"]:
        losses.extend(
            dict(kind="floor_loss", severity="loss", frames=[], **patch)
            for patch in _patches(_outside(b) - _outside(a))
        )
    return sorted(losses, key=lambda r: r["severity"] != "loss")
