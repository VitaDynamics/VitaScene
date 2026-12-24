"""Phase 2A: local metric corrections to a compiled first draft.

Return independent proposals, never an accepted revision. Recompile and
re-audit after each application; proposals from different reviews do not
compose. No room seeds or unseen walls are inferred here.
"""

import hashlib
import json
from copy import deepcopy

from ..section import aperture
from . import seam_sets, structure_edges
from .doorways import APPROACH
from .scene_budget import budget_for
from .structure_compile import _END_GAP, compile_draft

EPS = structure_edges.EPS


def _proposal(kind, doc, reason, **changes):
    key = json.dumps([kind, changes], sort_keys=True, allow_nan=False).encode()
    return dict(
        id=kind + "_" + hashlib.sha256(key).hexdigest()[:12],
        kind=kind,
        doc=doc,
        reason=reason,
        **changes,
    )


def _axis(box):
    return int(box[4] - box[1] > box[3] - box[0])


def _intersection(rect, box):
    return max(0, min(rect[2], box[3]) - max(rect[0], box[0])) * max(
        0, min(rect[3], box[4]) - max(rect[1], box[1])
    )


def _floor_seams(doc, review, walls, slabs):
    """Extend a floor only to a parallel, already built outward face."""
    if len(doc["floors"]) >= budget_for().floors:
        return
    # Use the raw contour for its direction, but respect all explicit limits,
    # open runs and unknowns subtracted by structure_review.exposed.
    free = [line for line in review["lines"] if line["kind"] == "unassigned"]
    hosts = {e["id"] for e in doc["edges"] if e["kind"] in ("wall", "glass", "low")}
    for s in structure_edges.inspect(review)["lines"]:
        if s["role"] != "unknown":
            continue
        u, n = s["u"], 1 - s["u"]
        at, sign = s["at"], s["normal"]
        for key, wall in walls.items():
            face = wall[n if sign > 0 else n + 3]
            gap = round(float((face - at) * sign), 6)
            if not EPS < gap <= _END_GAP or _axis(wall) != u or key not in hosts:
                continue
            for line in free:
                if max(abs(p[n] - at) for p in (line["a"], line["b"])) > EPS:
                    continue
                lo = max(s["lo"], wall[u], line["a"][u])
                hi = min(s["hi"], wall[u + 3], line["b"][u])
                if hi - lo < max(0.15, 4 * gap):
                    continue
                strip = [0.0] * 4
                strip[u], strip[u + 2] = float(lo), float(hi)
                strip[n], strip[n + 2] = sorted([float(at), face])
                if any(_intersection(strip, b) > EPS**2 for b in [*slabs, *walls.values()]):
                    continue
                out = deepcopy(doc)
                out["floors"].append(strip)
                yield _proposal(
                    "floor_seam",
                    out,
                    f"Extend the exposed floor {gap:g} m to the inner face of {key}.",
                    wall=key,
                    rect=strip,
                    gap_m=gap,
                    length_m=round(float(hi - lo), 6),
                )


def _protected(doc, scene):
    """Do not consume declared voids, reserved footprints or portal approaches."""
    for e in doc["edges"]:
        if e["kind"] in ("limit", "open", "unknown"):
            x, y = e["a"], e["b"]
            yield [
                min(x[0], y[0]) - EPS,
                min(x[1], y[1]) - EPS,
                0,
                max(x[0], y[0]) + EPS,
                max(x[1], y[1]) + EPS,
                1,
            ]
    for item in doc.get("reserve", []):
        x, y, r, t = item["rect"]
        yield [x, y, 0, r, t, 1]
    for opening in scene["openings"]:
        if opening["kind"] in ("passage", "door"):
            cut = aperture(opening)
            n = int(opening["axis"] == "x")
            cut[n] -= APPROACH
            cut[n + 3] += APPROACH
            yield cut


def _wall_seams(doc, review, scene, walls):
    """Above compiler snap distance, require two-view support across the gap."""
    plain = {
        e["id"]: i for i, e in enumerate(doc["edges"]) if e["kind"] == "wall" and not e.get("holes")
    }
    for gap in seam_sets._candidates([(k, walls[k]) for k in plain]):
        if not _END_GAP < gap["width_m"] <= 0.09:
            continue
        u = "xy".index(gap["axis"])
        n = 1 - u
        lo, hi = gap["span_m"]
        left, right = gap["jamb"], gap["other_jamb"]
        first, second = (left, right) if _axis(walls[left]) == u else (right, left)
        host, other = walls[first], walls[second]
        if _axis(other) == u and any(host[k] != other[k] for k in (n, n + 3, 5)):
            continue
        strip = list(gap["barrier_bounds"])
        strip[n], strip[n + 2] = host[n], host[n + 3]
        if any(_intersection(strip, b) > EPS**2 for b in _protected(doc, scene)):
            continue
        # Stop at the near face. Require continuous paired evidence spanning
        # both sides, not merely support on either side of a missing interval.
        face = next(
            (
                f
                for f in review["whole"]["faces"]
                if f["axis"] == gap["axis"]
                and len(set(f["frames"])) >= 2
                and min(abs(host[k] - f["at_m"]) for k in (n, n + 3)) <= _END_GAP
                and any(a < lo and b > hi for a, b in f["paired"])
            ),
            None,
        )
        if face is None:
            continue
        out = deepcopy(doc)
        edge = out["edges"][plain[first]]
        end = "a" if (edge["a"][u] > edge["b"][u]) == (first == left) else "b"
        if ("start_node" if end == "a" else "end_node") in edge:
            continue
        edge[end][u] = hi if first == left else lo
        expected = deepcopy(walls)
        expected[first][u + 3 if first == left else u] = edge[end][u]
        # A new L joint can move the other wall too. Reject such compound
        # changes rather than silently extending to the outer face.
        try:
            edited = compile_draft(out)
        except ValueError:
            continue
        if _walls(edited) != expected or scene["openings"] != edited["openings"]:
            continue
        yield _proposal(
            "wall_seam",
            out,
            f"Extend {first} to the face of {second} within a continuous paired measurement.",
            wall=first,
            target=second,
            plane=face["plane"],
            gap_m=gap["width_m"],
        )


def _contact_wall(issue, walls):
    for field in ("a", "b"):
        key = (issue.get(field) or "").split("/")[0]
        if key in walls:
            return key
    return None


def _window_jambs(doc, walls, contacts):
    """A confirmed head-on wall collision may clip a pane at one jamb."""
    for issue in contacts:
        if issue["reason"] not in ("wall_trim", "wall_glass") or not issue.get("point"):
            continue
        cross_id = _contact_wall(issue, walls)
        cross = walls.get(cross_id)
        if cross is None:
            continue
        u = 1 - _axis(cross)
        n = 1 - u
        point = issue["point"]
        for i, edge in enumerate(doc["edges"]):
            host = walls.get(edge["id"])
            if host is None or _axis(host) != u or not host[n] <= point[n] <= host[n + 3]:
                continue
            for j, h in enumerate(edge.get("holes", [])):
                if h["kind"] not in ("window", "glass", "glazing"):
                    continue
                lo, hi = sorted(h["span"])
                sill = h.get("sill", 0.85 if h["kind"] == "window" else 0)
                if not (lo <= point[u] <= hi and sill <= point[2] <= h.get("top", host[5])):
                    continue
                if cross[u] <= lo < cross[u + 3] < hi:
                    span = [cross[u + 3], hi]
                elif lo < cross[u] < hi <= cross[u + 3]:
                    span = [lo, cross[u]]
                else:
                    continue
                clipped = round((hi - lo) - (span[1] - span[0]), 6)
                if not EPS < clipped <= min(0.09, (hi - lo) * 0.15):
                    continue
                out = deepcopy(doc)
                out["edges"][i]["holes"][j]["span"] = span
                yield _proposal(
                    "pane_jamb",
                    out,
                    f"Fit the colliding pane to {cross_id} without moving either wall.",
                    wall=edge["id"],
                    crossing=cross_id,
                    hole=j,
                    span=span,
                    clipped_m=clipped,
                )


def _stair_seams(doc, scene, walls, slabs, contacts):
    """Translate an isolated flight sideways only for a full-length side clash."""
    if len(doc.get("stairs", [])) != 1:
        return
    stair = doc["stairs"][0]
    steps = next(g["boxes"] for g in scene["objects"] if g.get("flight"))
    rect = [min(b[k] for b in steps) for k in (0, 1)] + [max(b[k] for b in steps) for k in (3, 4)]
    u = int(stair["start"][1] != stair["end"][1])
    n = 1 - u
    for issue in contacts:
        if issue["reason"] != "wall" or not issue.get("point"):
            continue
        key = _contact_wall(issue, walls)
        wall = walls.get(key)
        if wall is None or _axis(wall) != u or wall[u] > rect[u] or wall[u + 3] < rect[u + 2]:
            continue
        if any(o["wall"] == key for o in scene["openings"]):
            continue
        if not any(all(b[k] <= issue["point"][k] <= b[k + 3] for k in range(3)) for b in steps):
            continue
        if wall[n] <= rect[n] < wall[n + 3]:
            shift = wall[n + 3] - rect[n]
        elif wall[n] < rect[n + 2] <= wall[n + 3]:
            shift = wall[n] - rect[n + 2]
        else:
            continue
        shift = round(shift, 6)
        if not EPS < abs(shift) <= min(0.06, 0.1 * stair["width"]):
            continue
        moved = rect.copy()
        for k in (n, n + 2):
            moved[k] = round(moved[k] + shift, 6)
        area = (moved[2] - moved[0]) * (moved[3] - moved[1])
        if sum(_intersection(moved, b) for b in slabs) < area - EPS:
            continue
        if any(_intersection(moved, b) > EPS for b in walls.values()):
            continue
        if any(_intersection(moved, b) > EPS**2 for b in _protected(doc, scene)):
            continue
        out = deepcopy(doc)
        for p in ("start", "end"):
            out["stairs"][0][p][n] = round(stair[p][n] + shift, 6)
        yield _proposal(
            "stair_side",
            out,
            f"Clear the side collision with {key} while retaining tread dimensions and direction.",
            wall=key,
            stair=stair["id"],
            axis="xy"[n],
            shift_m=shift,
        )
        return


def _walls(scene):
    return {g["id"]: g["boxes"][0] for g in scene["objects"] if g["role"] == "wall"}


def proposals(doc, review):
    """Return serializable alternatives against exactly this audited draft."""
    scene = compile_draft(doc)
    walls = _walls(scene)
    slabs = next(g["boxes"] for g in scene["objects"] if g["role"] == "floor")
    contacts = review["detail"]["hard"]
    candidates = [
        *_window_jambs(doc, walls, contacts),
        *_stair_seams(doc, scene, walls, slabs, contacts),
        *_floor_seams(doc, review, walls, slabs),
        *_wall_seams(doc, review, scene, walls),
    ]
    return list({c["id"]: c for c in candidates}.values())
