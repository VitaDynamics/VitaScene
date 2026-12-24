"""Local floor recovery from stable horizontal cells, before any wall edits.

Each proposal extends one exterior slab edge by a supported rectangle. Its
inner and outer samples must be contiguous in every single column. Neither a
room label, a wall nor a trajectory can substitute for a missing floor sample.
"""

from copy import deepcopy
from hashlib import sha256
from math import ceil, floor

import numpy as np

from ..floors import PITCH
from ..joinery import _without
from ..section import aperture
from .envelope_metrics import covered_ground, ground_slabs
from .observation_boundary import EPS, outline
from .scene_budget import budget_for

# The same near fringe as observation_boundary._inspect. Do not propagate to
# arbitrary distances in a single edit or across an unsupported row.
FRINGE = 5 * PITCH


def _cells(survey, slabs):
    """Survey.xy comes from floor_points (static, flat, >=3 votes in 3 m)."""
    xy = np.asarray(survey.xy, dtype=float).reshape(-1, 2)
    eyes = np.asarray(survey.scan.eyes)
    inside = covered_ground(slabs, xy)
    result = {}
    for p, refs, covered in zip(xy, survey.floor_refs, inside, strict=True):
        if len(refs) != 2 or min(refs) < 0 or max(refs) >= len(eyes):
            continue
        pair = eyes[list(refs)]
        if np.ptp(pair[:, :2], axis=0).max() < 0.5 - EPS:
            continue
        # The measured point can be up to half a cell diagonal from its centre.
        if np.linalg.norm(pair[:, :2] - p, axis=1).max() > 3.0 + PITCH / np.sqrt(2):
            continue
        key = tuple(np.floor(p / PITCH).astype(int))
        result[key] = (bool(covered), tuple(map(int, refs)))
    return result


def _barriers(doc, review):
    """Protect intact hosts including doors, windows and explicit observation limits."""
    scene = review["scene"]
    for group in scene["objects"]:
        if group["role"] == "wall" or group.get("flight"):
            for b in group["boxes"]:
                yield b[0], b[1], b[3], b[4]
    for op in scene["openings"]:
        b = aperture(op)
        yield b[0], b[1], b[3], b[4]
    for edge in doc["edges"]:
        if edge["kind"] in ("open", "unknown", "limit"):
            a, b = edge["a"], edge["b"]
            yield min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])
    for edge in review.get("perimeter", {}).get("edges", []):
        if edge["kind"] not in ("wall", "opening", "limit", "candidate"):
            continue
        lo, hi = edge["span_m"]
        t = edge["at_m"]
        yield (lo, t, hi, t) if edge["axis"] == "x" else (t, lo, t, hi)


def _column(cells, blockers, u, at, sign, i):
    """Sample from the last inside centre through to the first unsupported cell."""
    x, y = i * PITCH, (i + 1) * PITCH
    at_grid = at / PITCH - 0.5
    j = floor(at_grid + EPS) if sign > 0 else ceil(at_grid - EPS)
    start = sign * ((j + 0.5) * PITCH - at)
    stop = FRINGE
    for a, b, near, far in blockers:
        if a >= y - EPS or b <= x + EPS:
            continue
        if far >= start - EPS:
            stop = min(stop, near)
    if stop <= 0:
        return []
    refs = []
    for step in range(7):
        k = j + step * sign
        cell = cells.get((i, k) if u == 0 else (k, i))
        if cell is None or cell[0] != (step == 0):
            break
        if step:
            dist = sign * ((k + 0.5) * PITCH - at)
            if dist > stop + EPS:
                break
            refs.append((min(dist + 0.5 * PITCH, stop), cell[1]))
    return refs


def _best(edge, cells, barriers):
    u, at, sign, lo, hi = edge
    n = 1 - u
    blockers = []
    for b in barriers:
        near, far = sorted([sign * (b[k] - at) for k in (n, n + 2)])
        if near <= FRINGE + EPS and far >= -PITCH - EPS:
            blockers.append((b[u], b[u + 2], near, far))
    # Iterate observed columns, never the potentially very large scan bounds.
    columns = {}
    for i in sorted({key[u] for key, (covered, _) in cells.items() if not covered}):
        if i * PITCH < lo - EPS or (i + 1) * PITCH > hi + EPS:
            continue
        values = _column(cells, blockers, u, at, sign, i)
        if len(values) >= 2:
            columns[i] = values
    best = None
    for rows in range(2, max(map(len, columns.values()), default=0) + 1):
        runs = []
        for i, values in columns.items():
            if len(values) < rows:
                continue
            if not runs or i != runs[-1][-1] + 1:
                runs.append([])
            runs[-1].append(i)
        for run in runs:
            count = rows * len(run)
            if len(run) < 3 or count < 12:
                continue
            reach = min(columns[i][rows - 1][0] for i in run)
            if best and best[0] >= count:
                continue
            rect = [0.0] * 4
            rect[u], rect[u + 2] = run[0] * PITCH, (run[-1] + 1) * PITCH
            rect[n], rect[n + 2] = sorted([at, at + sign * reach])
            frames = sorted({f for i in run for _, pair in columns[i][:rows] for f in pair})
            best = count, [round(float(v), 6) for v in rect], frames
    return best


def proposals(survey, doc, review):
    """Return independent alternatives. Re-evaluate the scene before applying another."""
    if len(doc["floors"]) >= budget_for(survey).floors:
        return []
    slabs = ground_slabs(review["scene"])
    cells = _cells(survey, slabs)
    barriers = list(_barriers(doc, review))
    candidates = {}
    for edge in outline(slabs):
        best = _best(edge, cells, barriers)
        if best is None:
            continue
        count, rect, frames = best
        updated = deepcopy(doc)
        updated["floors"].append(rect)
        key = "floor_" + sha256(str(rect).encode()).hexdigest()[:12]
        candidates[key] = dict(
            id=key,
            kind="floor_support",
            reason=f"Recover {count} contiguous measured floor cells beside the existing slab.",
            rect=rect,
            cells=count,
            frames=frames,
            area_m2=round((rect[2] - rect[0]) * (rect[3] - rect[1]), 6),
            doc=updated,
        )
    # A concave corner can describe exactly the same patch from both axes.
    # Keep the larger supported rectangle, avoiding redundant whole-scene audits.
    kept = []
    for item in sorted(candidates.values(), key=lambda c: (-c["cells"], -c["area_m2"], c["id"])):
        x, y, r, t = item["rect"]
        if not any(a <= x and b <= y and c >= r and d >= t for a, b, c, d in (k["rect"] for k in kept)):
            kept.append(item)
    return kept


def orphan_area(review):
    return sum(level["unassigned_area_m2"] for level in review["levels"])


def _route_hits(eyes, rect):
    """Test every centre and every continuous segment against the candidate rectangle."""
    low, high = np.array(rect[:2]), np.array(rect[2:])
    if np.any(((eyes[:, :2] >= low) & (eyes[:, :2] <= high)).all(axis=1)):
        return True
    for a, b in zip(eyes[:-1], eyes[1:], strict=True):
        if np.linalg.norm(a - b) > 0.8:
            continue
        start, stop = 0.0, 1.0
        for j in (0, 1):
            d = b[j] - a[j]
            if abs(d) < 1e-9:
                if not low[j] <= a[j] <= high[j]:
                    break
            else:
                lo, hi = sorted(((low[j] - a[j]) / d, (high[j] - a[j]) / d))
                start, stop = max(lo, start), min(hi, stop)
        else:
            if start <= stop:
                return True
    return False


def trim_orphan(survey, base, trial):
    """Only consider one new rectangular exterior offcut, never a room or existing island."""
    area = orphan_area(trial)
    if orphan_area(base) or not 0 < area <= 0.30 or len(trial["levels"]) != 1:
        return None

    def solid(r):
        return [float(r[0]), float(r[1]), 0.0, float(r[2]), float(r[3]), 1.0]

    level = trial["levels"][0]
    slabs = ground_slabs(trial["scene"])
    taken = [solid(r) for r in level["walls"]]
    taken.extend(solid(r) for space in level["spaces"] for r in space["rectangles_xy"])
    remain = [b for s in slabs for b in _without(solid(s[:2] + s[3:5]), taken)]
    if not remain:
        return None
    rect = [min(b[j] for b in remain) for j in (0, 1)] + [max(b[j] for b in remain) for j in (3, 4)]
    if abs((rect[2] - rect[0]) * (rect[3] - rect[1]) - area) > 0.000051:
        return None
    if not any(
        abs(rect[1 - u + (2 if sign > 0 else 0)] - at) < EPS
        and min(rect[u + 2], hi) - max(rect[u], lo) > EPS
        for u, at, sign, lo, hi in outline(slabs)
    ):
        return None
    doc = trial["doc"]
    # Floor observations near the boundary, rooms, reserved objects, stair flights
    # and modelled apertures all take precedence over removing a plan fragment.
    xy = np.asarray(survey.xy, dtype=float).reshape(-1, 2)
    # An adjacent cell sharing only the exterior edge loses no area.
    if not len(xy) or np.any(
        ((xy + PITCH / 2 > np.array(rect[:2]) + EPS) & (xy - PITCH / 2 < np.array(rect[2:]) - EPS)).all(
            axis=1
        )
    ):
        return None
    if _route_hits(np.asarray(survey.scan.eyes), rect):
        return None
    avoid = [r["rect"] for r in doc.get("reserve", [])]
    for o in trial["scene"]["openings"]:
        b = aperture(o)
        avoid.append(b[:2] + b[3:5])
    for g in trial["scene"]["objects"]:
        if g.get("flight"):
            avoid.extend(b[:2] + b[3:5] for b in g["boxes"])
    if any(all(min(rect[j + 2], r[j + 2]) > max(rect[j], r[j]) + EPS for j in (0, 1)) for r in avoid):
        return None
    out = deepcopy(doc)
    out["floors"] = []
    for x, y, r, t in doc["floors"]:
        b = solid([min(x, r), min(y, t), max(x, r), max(y, t)])
        out["floors"].extend(v[:2] + v[3:5] for v in _without(b, [solid(rect)]))
    if len(out["floors"]) > budget_for(survey).floors:
        return None
    return out, rect
