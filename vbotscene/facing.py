"""Conservative quarter-turn audit for axis-aligned, metric room layouts.

In Kenney Furniture Kit 2.0, converted from glTF XYZ to (X, -Z, Y), cabinet
handles, display front normals, chair fronts and the feet of beds face -Y.
Straight stairs ascend +X. The corner stair ascends +X then +Y.
Symmetric objects have no preferred front. A library
may override these conventions with facing.json next to its GLBs, e.g.
{"customSeat": {"kind": "chair", "front": 1}}. Front 0 denotes -Y and positive
values rotate counterclockwise by quarter turns. Use kind "fixed" to opt out.
"""

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .casework import WALL_MOUNTED
from .forms import SOFAS, TABLES
from .interiors import TEMPLATES

_DIRECTIONS = np.array([[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
_AXES = ("-Y", "+X", "+Y", "-X")
# Whitelist only asset families with a verified, unambiguous convention.
_FAMILIES = {
    "chair": (
        "chair",
        "chairCushion",
        "chairDesk",
        "chairModernCushion",
        "chairModernFrameCushion",
        "chairRounded",
        "paramChairDining",
    ),
    "sofa": (
        "loungeChair",
        "loungeChairRelax",
        "loungeDesignChair",
        "loungeDesignSofa",
        "loungeSofa",
        "loungeSofaLong",
        *SOFAS,
    ),
    "bed": ("bedSingle", "bedDouble"),
    "cabinet": (
        "bookcaseClosed",
        "bookcaseClosedDoors",
        "bookcaseClosedWide",
        "kitchenFridge",
        "kitchenFridgeLarge",
        "kitchenMicrowave",
    ),
    "counter": (
        "kitchenCabinet",
        "kitchenCabinetDrawer",
        "kitchenCabinetUpper",
        "kitchenCabinetUpperDouble",
        "kitchenSink",
    ),
    "media": ("cabinetTelevision", "cabinetTelevisionDoors", "televisionModern"),
    "desk": ("desk", "computerScreen"),
    "table": (
        "table",
        "tableCloth",
        "tableCoffee",
        "tableCross",
        "tableCrossCloth",
        "tableRound",
        "tableGlass",
        "tableCoffeeGlass",
        "tableCoffeeGlassSquare",
        "tableCoffeeSquare",
        *TABLES,
    ),
    "stairs": ("stairs", "stairsOpen", "stairsOpenSingle"),
    "movable": ("suitcaseRolling", "laundryBasket"),
    "appliance": ("paramStandingFan", "paramRobotVacuum", "paramServiceRobot", "paramTreadmill"),
}
_KIND = {name: kind for kind, names in _FAMILIES.items() for name in names}
# Two flights need two directed axes. Never treat this as a straight stair in orient().
_KIND["stairsCorner"] = "stairs_corner"
for _name, _spec in TEMPLATES.items():
    if _name in _KIND:
        continue
    _KIND[_name] = {
        "chair": "chair",
        "other": "movable",
        "tv": "media",
        "console": "media",
        "storage": "cabinet",
        "desk": "desk",
        "appliance": "appliance",
        "shelf": "cabinet",
    }[_spec.category]
# Candidate relation weights and maximum horizontal reach from the target edge.
_TARGETS = {
    "chair": {"table": (1.4, 0.9), "desk": (1.4, 0.95), "counter": (0.85, 0.7)},
    "desk": {"chair": (1.2, 1.25)},
    "sofa": {"media": (1.0, 5.5), "table": (0.75, 1.9)},
    "media": {"sofa": (1.0, 5.5)},
}


@dataclass
class _Item:
    key: str
    data: list
    kind: str
    front: int

    def bounds(self, turn):
        _, x, y, z, w, d, h, _ = self.data
        if turn % 2:
            w, d = d, w
        return np.array([[x - w / 2, y - d / 2, z], [x + w / 2, y + d / 2, z + h]], dtype=float)


def _intersect(boxes, bounds):
    return np.minimum(boxes[:, 1], bounds[1]) - np.maximum(boxes[:, 0], bounds[0])


def _separated(start, end, walls, height):
    """Segment/rectangle clipping, including segments parallel to a wall."""
    lo, hi = walls[:, 0], walls[:, 1]
    valid = (lo[:, 2] < height) & (height < hi[:, 2])
    enter, leave = np.zeros(len(walls)), np.ones(len(walls))
    for axis, velocity in enumerate(end - start):
        if abs(velocity) < 1e-8:
            valid &= (lo[:, axis] < start[axis]) & (start[axis] < hi[:, axis])
            continue
        a = (lo[:, axis] - start[axis]) / velocity
        b = (hi[:, axis] - start[axis]) / velocity
        enter = np.maximum(enter, np.minimum(a, b))
        leave = np.minimum(leave, np.maximum(a, b))
    return bool(np.any(valid & (leave > enter)))


def _relation(item, items, walls):
    """Aim at the closest point on a plausible, unobstructed partner."""
    center = np.array(item.data[1:3], float)
    terms = []
    for other in items:
        rule = _TARGETS.get(item.kind, {}).get(other.kind)
        if not rule:
            continue
        weight, reach = rule
        lo, hi = other.bounds(other.data[-1])
        # Ignore targets on other storeys and overhead cupboards.
        if abs(lo[2] - item.data[3]) > 1.45:
            continue
        if item.kind == "chair" and lo[2] - item.data[3] > 0.45:
            continue
        target = np.clip(center, lo[:2], hi[:2])
        length = np.linalg.norm(target - center)
        if not 0.03 < length <= reach:
            continue
        height = max(lo[2], item.data[3]) + 0.35
        if _separated(center, target, walls, height):
            continue
        terms.append(weight * (1 - 0.35 * length / reach) * (target - center) / length)
    if not terms:
        return np.zeros(2)
    # Opposing target directions cancel.
    return np.mean(terms, axis=0)


def _pressure(bounds, walls, front):
    """Fraction of the width blocked within 40 cm, weighted by proximity."""
    if not len(walls):
        return 0.0
    axis = int(front[1] != 0)
    span = 1 - axis
    overlap = _intersect(walls, bounds)
    gap = walls[:, 0, axis] - bounds[1, axis] if front[axis] > 0 else bounds[0, axis] - walls[:, 1, axis]
    aligned = (overlap[:, 2] > 0.03) & (gap > -0.15)
    width = bounds[1, span] - bounds[0, span]
    contact = np.clip(overlap[:, span] / width, 0.0, 1.0) * np.clip(1 - gap / 0.4, 0.0, 1.0)
    return float(np.max(np.where(aligned, contact, 0.0)))


def _observations(item, points, center, half):
    """Estimate stair ascent or seat back evidence from unique surface cells."""
    if not len(points) or item.kind not in ("stairs", "chair", "sofa", "table"):
        return np.zeros(4)
    _, x, y, z, w, d, h, turn = item.data
    p = points[
        (abs(points[:, 0] - x) < max(w, d) / 2)
        & (abs(points[:, 1] - y) < max(w, d) / 2)
        & (points[:, 2] > z)
        & (points[:, 2] < z + h + 0.04)
    ]
    # Repeated views of a stationary patch must not outweigh area coverage.
    if len(p) < 12:
        return np.zeros(4)
    _, first = np.unique(np.floor(p / 0.04), axis=0, return_index=True)
    q = p[first, :2] - center
    height = (p[first, 2] - z) / h
    inside = (np.abs(q) <= half).all(axis=1)
    if item.kind == "table":
        top = abs(height - 1) < 0.07
        alternate = (np.abs(q) <= half[::-1]).all(axis=1)
        n = np.count_nonzero(top & inside & ~alternate)
        m = np.count_nonzero(top & alternate & ~inside)
        if max(n, m) < 40:
            return np.zeros(4)
        return (np.arange(4) % 2 != (turn + item.front) % 2) * ((m - n) / (n + m))
    if item.kind == "stairs":
        norm = q[inside] / (2 * half)
        if len(norm) < 20 or np.ptp(height[inside]) < 0.55:
            return np.zeros(4)
        errors = np.abs(norm @ _DIRECTIONS.T + 0.55 - height[inside, None])
        return 1.8 * np.clip(1 - np.median(errors, axis=0) / 0.32, 0.0, 1.0)
    high = q[inside & (height > 0.75)] / half
    if len(high) < 15:
        return np.zeros(4)
    return -0.34 * (_DIRECTIONS @ np.median(high, axis=0))


def _can_rotate(old, new, solids, eyes, floors):
    """Do not sweep into adjacent solids, lose support or block a new camera."""
    if np.array_equal(old, new):
        return True
    # Require the destination footprint of a width/depth swap to be clear.
    if np.any((_intersect(solids, new) > 1e-4).all(axis=1)):
        return False
    if np.any(((eyes > new[0]) & (eyes < new[1])).all(axis=1)):
        return False
    if len(floors):
        u = np.array([[0.05, 0.05], [0.05, 0.95], [0.95, 0.05], [0.95, 0.95]])
        corners = new[0, :2] + u * (new[1, :2] - new[0, :2])
        within = ((corners[:, None] >= floors[:, 0, :2]) & (corners[:, None] <= floors[:, 1, :2])).all(
            axis=2
        )
        if not (within & (abs(floors[:, 1, 2] - new[0, 2]) < 0.12)).any(axis=1).all():
            return False
    return True


def _conventions(assets):
    metadata = Path(assets) / "facing.json" if assets is not None else None
    catalog = json.loads(metadata.read_text(encoding="utf8")) if metadata and metadata.is_file() else {}
    if not isinstance(catalog, dict):
        raise ValueError("Expected an asset-name mapping in facing.json.")
    return catalog


def _convention(name, catalog):
    meta = catalog.get(name, {})
    if not isinstance(meta, dict):
        raise ValueError(f"Invalid facing metadata for {name}.")
    kind = meta.get("kind", _KIND.get(name, "unknown"))
    if not isinstance(kind, str) or (
        kind not in _FAMILIES and kind not in ("stairs_corner", "fixed", "unknown")
    ):
        raise ValueError(f"Unknown orientation category {kind!r}.")
    front = meta.get("front", 1 if kind in ("stairs", "stairs_corner") else 0)
    if type(front) is not int or front not in range(4):
        raise ValueError(f"Invalid local front for {name}. Use quarter turns 0 to 3.")
    return kind, front


def asset_axes(names, assets=None):
    """Return turn-indexed world directions for verified fronts and uphill paths.

    The local direction is the entry for turn zero. A null direction means the
    object is symmetric, explicitly fixed or lacks a verified convention.
    """
    catalog = _conventions(assets)
    result = {}
    for name in names:
        kind, front = _convention(name, catalog)
        if kind == "fixed" or (kind in ("unknown", "table") and "front" not in catalog.get(name, {})):
            turns = [None] * 4
        elif kind == "stairs_corner":
            turns = [f"{_AXES[k % 4]} then {_AXES[(k + 1) % 4]}" for k in range(front, front + 4)]
        else:
            turns = [_AXES[(front + turn) % 4] for turn in range(4)]
        result[name] = dict(kind=kind, native=turns[0], turns=turns)
    return result


def facing_items(scene, assets):
    """Read the exact local front convention for each asset, including custom overrides."""
    catalog = _conventions(assets)
    for group in scene["objects"]:
        for i, raw in enumerate(group.get("items", [])):
            kind, front = _convention(raw[0], catalog)
            yield _Item(f"{group['id']}/items/{i}", raw, kind, front)


def blocked_fronts(scene, assets=None):
    """Check verified access faces against solid, already cut wall pieces.

    A bed against a wall, or a side-facing chair, can be intentional. Restrict
    the gate to a cabinet access face or a display completely facing a wall.
    """
    walls = [
        (f"{g['id']}/boxes/{j}", np.asarray(b[:6], float).reshape(2, 3))
        for g in scene["objects"]
        if g["role"] == "wall"
        for j, b in enumerate(g.get("boxes", ()))
    ]
    issues = []
    for item in facing_items(scene, assets):
        if item.kind not in {"cabinet", "media", "counter"} and not (
            item.kind == "desk" and item.data[0] == "computerScreen"
        ):
            continue
        turn = item.data[-1]
        face = (turn + item.front) % 4
        direction = _DIRECTIONS[face]
        k = int(direction[1] != 0)
        side = 1 - k
        lo, hi = item.bounds(turn)
        for key, wall in walls:
            gap = wall[0, k] - hi[k] if direction[k] > 0 else lo[k] - wall[1, k]
            if not -0.01 <= gap <= 0.05:
                continue
            cover = (np.minimum(wall[1], hi) - np.maximum(wall[0], lo)) / (hi - lo)
            if cover[side] >= 0.90 and cover[2] >= 0.75:
                issues.append(
                    dict(
                        key=item.key,
                        asset=item.data[0],
                        turn=turn,
                        front=_AXES[face],
                        wall=key,
                        gap_m=round(float(gap), 3),
                    )
                )
                break
    return dict(blockers=len(issues), issues=issues)


def orient(scene: dict, points: np.ndarray, eyes: np.ndarray, assets: Path | None):
    """Return an independent scene plus a serializable audit of all changes.

    Inputs use metres, XY floor and Z up. Eyes and points may be empty. Unknown
    assets and unsupported orientations retain their authored transform.
    """
    result = deepcopy(scene)
    items = list(facing_items(result, assets))
    fixed, walls, floors = [], [], []
    for group in result["objects"]:
        for x, y, z, r, h, _ in group.get("cylinders", []):
            fixed.append([x - r, y - r, z, x + r, y + r, z + h])
        for box in group.get("boxes", []):
            if group["role"] == "floor":
                floors.append(box[:6])
            else:
                fixed.append(box[:6])
                if group["role"] in ("wall", "door"):
                    walls.append(box[:6])
    walls, fixed, floors = (np.asarray(v, float).reshape(-1, 2, 3) for v in (walls, fixed, floors))
    points, eyes = (np.asarray(v, float).reshape(-1, 3) for v in (points, eyes))
    edits, audit = [], []
    for item in sorted(items, key=lambda x: x.key):
        # A fan may intentionally point away from traffic. The treadmill's
        # console faces its belt even when its housing backs onto a wall.
        if (
            item.kind not in _FAMILIES
            or item.kind in ("appliance", "movable")
            or item.data[0] in WALL_MOUNTED
        ):
            continue
        start = item.data[-1] % 4
        old = item.bounds(start)
        center = old.mean(0)[:2]
        half = (old[1, :2] - old[0, :2]) / 2
        near = eyes[:, :2] - center
        dist = np.linalg.norm(near, axis=1)
        visits = near[(dist < 3.0) & (dist > 0.25) & (abs(eyes[:, 2] - old[0, 2]) < 2.0)]
        approach = np.zeros(2)
        if len(visits):
            approach = np.mean(visits / np.linalg.norm(visits, axis=1)[:, None], axis=0)
        relation = _relation(item, items, walls)
        obs = _observations(item, points, center, half)
        other = [x.bounds(x.data[-1]) for x in items if x is not item]
        solids = np.concatenate([fixed, np.asarray(other).reshape(-1, 2, 3)])
        options = {}
        for q in range(4):
            bounds = item.bounds(q)
            if (q - start) % 2 and (
                item.kind not in ("chair", "table") or not _can_rotate(old, bounds, solids, eyes, floors)
            ):
                continue
            if item.kind == "table" and q not in (start, (start + 1) % 4):
                continue
            f = (q + item.front) % 4
            vector = _DIRECTIONS[f]
            structure = traffic = 0.0
            if item.kind not in ("table", "stairs"):
                structure = _pressure(bounds, walls, -vector) - _pressure(bounds, walls, vector)
                traffic = 0.14 * float(approach @ vector)
            terms = {
                "walls": structure,
                "target": float(vector @ relation),
                "trajectory": traffic,
                "surface": float(obs[f]),
            }
            options[q] = dict(total=sum(terms.values()), **terms)
        ranking = sorted(options, key=lambda i: -options[i]["total"])
        best = ranking[0]
        margin = options[best]["total"] - options[ranking[1]]["total"] if len(ranking) > 1 else 0.0
        gain = options[best]["total"] - options[start]["total"]
        swap = (best - start) % 2
        change = gain > (0.8 if swap else 0.6) and margin > 0.28
        # A positive relation score can oppose observed upper surfaces, e.g.
        # when a chair is facing the viewer but should face its table. Mark
        # those cases for a visual check without silently moving any centers.
        conflict = change and options[best]["surface"] < options[start]["surface"] - 0.15
        row = dict(
            key=item.key,
            asset=item.data[0],
            before=start,
            after=best if change else start,
            local_front=item.front,
            conflicts_with_surface=bool(conflict),
            gain=round(gain, 3),
            margin=round(margin, 3),
            scores={str(q): {k: round(v, 3) for k, v in s.items()} for q, s in options.items()},
        )
        audit.append(row)
        if change:
            item.data[-1] = best
            edits.append(row)
    return result, dict(
        total=len(items),
        evaluated=len(audit),
        changed=len(edits),
        review=[e["key"] for e in edits if e["conflicts_with_surface"]],
        edits=edits,
        audit=audit,
    )
