"""Read-only seating and furniture assembly review on the prepared full-height scene."""

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from ..facing import _DIRECTIONS, _separated, facing_items
from .contacts import _bodies, _pair


@dataclass
class _Target:
    key: str
    kind: str
    bounds: np.ndarray
    round: bool = False
    solid: bool = False


def _targets(scene, items):
    for obj in items:
        if obj.kind in {"table", "desk", "media"} and obj.data[0] != "computerScreen":
            yield _Target(obj.key, obj.kind, obj.bounds(obj.data[-1]), obj.data[0].endswith("Round"))
    # Author-built tabletops can be slabs over supports, low disks or solid placeholders.
    # Only a coherent cluster of chairs may establish a solid box as a possible table.
    for g in scene["objects"]:
        if g["role"] != "furniture":
            continue
        for i, row in enumerate(g.get("boxes", ())):
            bounds = np.array(row[:6], float).reshape(2, 3)
            w, d, h = bounds[1] - bounds[0]
            if min(w, d) >= 0.42 and 0.65 <= max(w, d) <= 3.5 and h <= 1.05:
                yield _Target(f"{g['id']}/boxes/{i}", "slab", bounds, False, bool(h > 0.16))
        for i, (x, y, z, r, h, _) in enumerate(g.get("cylinders", ())):
            if 0.28 <= r <= 1.5 and h <= 1.05:
                bounds = np.array([[x - r, y - r, z], [x + r, y + r, z + h]])
                yield _Target(f"{g['id']}/cylinders/{i}", "slab", bounds, True, h > 0.16)


def _match(seat, target, walls):
    """Pair against the closest edge and reject diagonal corner or cross-wall guesses."""
    _, x, y, z, _, _, height, _ = seat.data
    lo, hi = target.bounds
    if seat.kind == "chair":
        if target.kind == "media" or not max(0.4, 0.5 * height) <= hi[2] - z <= 1.08:
            return
        reach = 0.82
    elif target.kind == "media":
        if not -0.12 <= lo[2] - z <= 1.55:
            return
        reach = 5.5
    else:
        if target.kind == "desk" or not 0.26 <= hi[2] - z <= 0.74:
            return
        reach = 2.1
    center = np.array([x, y])
    half = (hi[:2] - lo[:2]) / 2
    delta = (lo[:2] + hi[:2]) / 2 - center
    if target.round:
        radius = np.linalg.norm(delta / half)
        if radius < 0.9:
            return
        to_edge = delta * (1 - 1 / radius)
        vector = delta
    else:
        to_edge = np.clip(center, lo[:2], hi[:2]) - center
        if not to_edge.any():
            # A partially tucked chair may have its centre just inside the tabletop.
            if np.min(half - abs(delta)) > 0.12:
                return
            vector = delta / half
        else:
            vector = to_edge
    distance = float(np.linalg.norm(to_edge))
    if distance > reach or np.max(abs(vector)) < 1.45 * np.min(abs(vector)) + 1e-7:
        return
    if _separated(center, center + delta, walls, z + min(0.62, height * 0.7)):
        return
    front = int(np.argmax(_DIRECTIONS @ vector))
    penalty = 0.25 if target.solid else 0.1 if target.kind == "slab" else 0
    return distance / reach + penalty, front


def _blocked_turn(body, delta, bodies):
    """Test a single proposed rotation at its authored pivot against actual solids and doorways."""
    pivot = body.bounds.mean(0)
    v = body.triangles - pivot
    for _ in range(delta % 4):
        v = v[:, :, [1, 0, 2]] * [-1, 1, 1]
    v += pivot
    trial = replace(body, triangles=v, bounds=np.array([v.min((0, 1)), v.max((0, 1))]))
    blocked = []
    for other in bodies:
        if other is body:
            continue
        hit = _pair(trial, other)
        if hit and hit["blocking"]:
            blocked.append(other.key)
    return blocked


def seat_pairs(scene, items, *, unique_target=False):
    """Share the orientation review's candidates. Tracking also needs unambiguous identity."""
    seats = [item for item in items if item.kind in {"chair", "sofa"}]
    walls = np.array(
        [
            b[:6]
            for g in scene["objects"]
            if g["role"] in {"wall", "door", "glass"}
            for b in g.get("boxes", ())
        ],
        float,
    ).reshape(-1, 2, 3)
    options = defaultdict(list)
    solids = []
    for t in _targets(scene, items):
        matched = []
        for seat in seats:
            match = _match(seat, t, walls)
            if match is not None:
                matched.append((seat, *match))
        if t.solid:
            chair_sides = {front for seat, _, front in matched if seat.kind == "chair"}
            if len(chair_sides) < 2:
                continue
            solids.append(t)
        for seat, score, front in matched:
            options[seat.key].append((score, front, t.key))

    pairs = []
    for seat in seats:
        choices = sorted(options[seat.key])
        if not choices:
            continue
        score, front, partner = choices[0]
        if any((unique_target or f != front) and s - score < 0.18 for s, f, _ in choices[1:]):
            continue
        pairs.append((seat, front, partner))
    return solids, pairs


def review_relations(scene, contacts, assets=None, *, mesh=None):
    """Flag likely assembly errors. Ambiguous furniture pairings are deliberately left alone."""
    items = list(facing_items(scene, assets))
    solids, pairs = seat_pairs(scene, items)
    by_key = defaultdict(list)
    for issue in contacts.get("issues", ()):
        for key in (issue["a"], issue["b"]):
            by_key[key].append(issue["id"])
    issues = [
        dict(
            kind="solid_table_candidate",
            key=t.key,
            check_asset="paramTableRound" if t.round else "paramTableLegs",
            contact_ids=by_key[t.key][:4],
        )
        for t in solids
    ]
    bodies = None
    for seat, front, partner in pairs:
        before = seat.data[-1] % 4
        turn = (front - seat.front) % 4
        if before == turn or (seat.kind == "sofa" and (before - turn) % 2):
            continue  # side seating around a coffee table can be intentional
        blocked = []
        if mesh is not None:
            if bodies is None:
                bodies = {b.key: b for b in _bodies(mesh, scene.get("openings", ()))}
            blocked = _blocked_turn(bodies[seat.key], turn - before, bodies.values())
        row = dict(
            kind=f"{seat.kind}_facing",
            key=seat.key,
            partner=partner,
            before=before,
            suggested_turn=None if blocked else turn,
            contact_ids=by_key[seat.key][:4],
        )
        if blocked:
            row["turn_blocked_by"] = blocked[:4]
        issues.append(row)
    return dict(pairs=len(pairs), review=len(issues), issues=issues[:12])
