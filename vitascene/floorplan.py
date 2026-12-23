"""Read-only plan export after selection. All coordinates remain in the authored XY frame."""

import html
import json
import math
from pathlib import Path

import numpy as np

from .portals import _occupied, bridge, crossings, thresholds, wall_runs
from .section import aperture

PALETTE = ("#a7d9cb", "#e8c796", "#bdcfea", "#e6b4a6", "#bbd6a9", "#cdbfe2", "#ddddae")
INK = "#213c43"
MUTED = "#536d72"
KINDS = {
    "door": ("门", "#b37323"),
    "passage": ("通道", "#79669b"),
    "window": ("窗", "#2879da"),
    "glazing": ("玻璃墙", "#008888"),
}


def _rect(b):
    return [b[0], b[1], b[3], b[4]]


def _levels(scene):
    """Respect explicit split levels. Only legacy layouts use finish-height clustering."""
    floors = [b for g in scene["objects"] if g["role"] == "floor" for b in g.get("boxes", ())]
    tolerance = 1e-6 if scene.get("levels") else 0.45
    layers = []
    for b in sorted(floors, key=lambda v: v[5]):
        if not layers or b[5] - layers[-1][0][5] > tolerance:
            layers.append([])
        layers[-1].append(b)
    return layers


def _components(mask, x, y):
    """Edge adjacency, with exact rectangular coordinates on the compressed grid."""
    ny, nx = mask.shape
    labels = np.full((ny, nx), -1, dtype=int)
    sizes = []
    for j, i in zip(*np.nonzero(mask), strict=True):
        if labels[j, i] != -1:
            continue
        cells = [(int(j), int(i))]
        labels[j, i] = len(sizes)
        area = 0.0
        for row, col in cells:
            area += (y[row + 1] - y[row]) * (x[col + 1] - x[col])
            for a, b in ((row + 1, col), (row - 1, col), (row, col + 1), (row, col - 1)):
                if 0 <= a < ny and 0 <= b < nx and mask[a, b] and labels[a, b] < 0:
                    labels[a, b] = len(sizes)
                    cells.append((a, b))
        sizes.append(float(area))
    # Coalesce runs to avoid one SVG element per cell.
    runs = [[] for _ in sizes]
    last = {}
    for row, line in enumerate(labels):
        ends = np.r_[0, np.flatnonzero(np.diff(line)) + 1, nx]
        active = {}
        for a, b in zip(ends[:-1], ends[1:], strict=True):
            k = line[a]
            if k < 0:
                continue
            key = (k, a, b)
            if key in last:
                run = last[key]
                run[3] = y[row + 1]
            else:
                run = [x[a], y[row], x[b], y[row + 1]]
                runs[k].append(run)
            active[key] = run
        last = active
    return labels, sizes, runs


def _host_bounds(op, r, walls):
    """A declared opening can close a split between two jambs, never an arbitrary empty span."""
    axis = int(op["axis"] == "y")
    n = 1 - axis
    ends = [[], []]
    for key, box_id, wall in walls:
        if op.get("wall", key) != key:
            continue
        if "box" in op and (op.get("wall") != key or op["box"] != box_id):
            continue
        if min(r[n + 2], wall[n + 2]) <= max(r[n], wall[n]):
            continue
        # A perpendicular wall touching one end is insufficient. Require a
        # host or jamb on *both* sides of the declared opening.
        # Use the same numerical tolerance for topology and host recognition.
        # Even an ulp of positive empty space is a cell in the exact edge grid.
        if wall[axis] <= r[axis] + 1e-6 and wall[axis + 2] >= r[axis] - 1e-6:
            ends[0].append(min(wall[axis + 2], r[axis]))
        if wall[axis] <= r[axis + 2] + 1e-6 and wall[axis + 2] >= r[axis + 2] - 1e-6:
            ends[1].append(max(wall[axis], r[axis + 2]))
    if not all(ends):
        return None
    barrier = list(r)
    barrier[axis], barrier[axis + 2] = max(ends[0]), min(ends[1])
    return barrier


def _hosted(op, r, walls):
    return _host_bounds(op, r, walls) is not None


def _elevated_glazing(scene, op, hole, z):
    """An upper wall fragment can host a pane without crossing the plan cut."""
    slot = op.get("box")
    if op["kind"] not in ("window", "glazing") or type(slot) is not int:
        return False
    for g in scene["objects"]:
        if g["role"] != "wall" or g["id"] != op.get("wall"):
            continue
        boxes = g.get("boxes", ())
        if not 0 <= slot < len(boxes):
            return False
        box = boxes[slot]
        u = int(op["axis"] == "y")
        return (
            box[2] > z + 1.1
            and box[u + 3] - box[u] > box[4 - u] - box[1 - u]
            and all(box[k] <= hole[k] + 1e-6 and box[k + 3] >= hole[k + 3] - 1e-6 for k in range(3))
        )
    return False


def _door_corner(scene, runs, host, path, z):
    """Find a tiny gap at a perpendicular return on a traversed, solid door host."""
    wall, idx, b = host
    u = int(b[4] - b[1] > b[3] - b[0])
    n = 1 - u
    for j, op in enumerate(scene.get("openings", ())):
        if (
            op["kind"] != "door"
            or op.get("wall") != wall
            or op.get("box", idx) != idx
            or op["axis"] != "xy"[u]
            or abs(op["center"][2] - z) > 0.08
            or op["height"] < 1.6
        ):
            continue
        r = _rect(aperture(op))
        at = op["center"][n]
        if not (b[u] <= r[u] < r[u + 2] <= b[u + 3] and b[n] <= at <= b[n + 3]):
            continue
        hits = [
            q["frames"]
            for q in crossings(path, u, at, r[u], r[u + 2])
            if z + 0.1 < q["eye_z_m"] < min(b[5], z + op["height"])
        ]
        if len({path[a, n] < at for a, _ in hits}) != 2:
            continue
        for end, sign in ((u, -1), (u + 3, 1)):
            other = u + 3 if sign < 0 else u
            targets = [
                (g, k, c)
                for g, k, c in runs
                if c[n + 3] - c[n] > c[u + 3] - c[u]
                and min(abs(c[n + 3] - b[n]), abs(b[n + 3] - c[n])) <= 1e-6
                and 1e-6 < sign * (c[other] - b[end]) <= 0.010 + 1e-6
            ]
            if len(targets) != 1:
                continue
            g, k, c = targets[0]
            rect = _rect(b)
            rect[u], rect[u + 2] = sorted((b[end], c[other]))
            # Coordinate compression retains sub-micron positive gaps.
            rect[n] = min(rect[n], c[n + 3])
            rect[n + 2] = max(rect[n + 2], c[n])
            yield rect, dict(door=j, return_wall=f"{g}/boxes/{k}", crossing_frames=hits[:4])
        return


def _edge_bridges(scene, floors, runs, eyes, z):
    """Only change the 2D connectivity mask, preserving openings and the actual trajectory."""
    if eyes is None:
        return
    path = np.asarray(eyes, dtype=float)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all():
        return
    on_level = (path[:, 2] > z + 0.05) & (path[:, 2] < z + 2.40)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    if not np.any(on_level[:-1] & on_level[1:] & (steps > 1e-6) & (steps <= 0.8)):
        return

    holes = [aperture(o) for o in scene.get("openings", ())]
    # Some wall diagnostics partition without assigning room names. Protect
    # the original seeds even in those passes, so their topology agrees.
    seeds = [r["seed"] for r in scene.get("rooms", ()) if abs(r["seed"][2] - z) <= 0.30]

    def grounded(b):
        w, d = b[3] - b[0], b[4] - b[1]
        return abs(b[2] - z) <= 0.05 and max(w, d) >= 0.4 and 0.04 <= min(w, d) <= 0.32

    def candidates(host):
        yield from _door_corner(scene, runs, host, path, z)
        if len(floors) != 1:
            return
        floor = floors[0]
        _, _, b = host
        for u in (0, 1):
            n = 1 - u
            lo, hi = max(b[n], floor[n]), min(b[n + 3], floor[n + 3])
            if hi - lo < 0.04 - 1e-6:
                continue
            for end, sign in ((u, -1), (u + 3, 1)):
                gap = sign * (floor[end] - b[end])
                if not 1e-6 < gap <= 0.010 + 1e-6:
                    continue
                rect = _rect(b)
                rect[u], rect[u + 2] = sorted((b[end], floor[end]))
                rect[n], rect[n + 2] = lo, hi
                yield rect, dict(slab_edge="xy"[u] + ("min" if sign < 0 else "max"))

    runs = [host for host in runs if grounded(host[2])]
    for host in runs:
        for rect, proof in candidates(host):
            x, y, r, t = rect
            if not any(f[0] <= x and f[1] <= y and f[3] >= r and f[4] >= t for f in floors):
                continue
            guard = [x - 0.025, y - 0.025, z - 0.05, r + 0.025, t + 0.025, z + 2.40]
            if _occupied(guard, holes, path) or any(
                guard[0] <= px <= guard[3] and guard[1] <= py <= guard[4] for px, py, _ in seeds
            ):
                continue
            yield dict(
                wall=host[0],
                box=host[1],
                gap_m=round(min(r - x, t - y), 6),
                barrier_bounds=rect,
                **proof,
            )


def _partition(scene, floors, index, seeds, warnings, *, eyes=None, probe=None):
    z = float(np.median([b[5] for b in floors]))
    slab = [_rect(b) for b in floors]
    bounds = [
        min(b[0] for b in slab),
        min(b[1] for b in slab),
        max(b[2] for b in slab),
        max(b[3] for b in slab),
    ]

    def near(r):
        return all(min(bounds[i + 2], r[i + 2]) >= max(bounds[i], r[i]) - 0.35 for i in (0, 1))

    # Work with original solids. A door or passage cut in a wall would otherwise
    # open a path between neighboring spaces and collapse the entire floor.
    walls = [
        (g["id"], k, _rect(b))
        for g in scene["objects"]
        if g["role"] == "wall"
        for k, b in enumerate(g.get("boxes", ()))
        if b[2] <= z + 1.1 and b[5] > z + 0.4 and near(_rect(b))
    ]
    runs = wall_runs(scene, z)
    cuts = []
    barriers = [r for _, _, r in walls]
    for j, op in enumerate(scene.get("openings", ())):
        hole = aperture(op)
        r = _rect(hole)
        if not near(r) or hole[5] <= z + 0.2 or hole[2] >= z + 2.35:
            continue
        bounds2d = _host_bounds(op, r, walls)
        hosted = bounds2d is not None or _elevated_glazing(scene, op, hole, z)
        proof = None if hosted else bridge(op, r, runs, z, eyes)
        # A high pane has a valid host but cannot close a walkable path below it.
        if bounds2d is not None:
            barriers.append(bounds2d)
        elif proof:
            barriers.append(proof["barrier_bounds"])
        if not hosted and not proof:
            warnings.append(dict(level=index, reason="unconfirmed_host", opening=j))
        cuts.append(
            dict(
                index=j,
                kind=op["kind"],
                axis=op["axis"],
                bounds=r,
                hosted=hosted or bool(proof),
                **({"plan_bridge": proof} if proof else {}),
                **({"numeric_bounds": bounds2d} if bounds2d is not None and bounds2d != r else {}),
                curtain=op.get("curtain", "none"),
                **{key: op[key] for key in ("wall", "box") if key in op},
            )
        )
    if probe is not None:
        barriers.append(probe)
    edges = []
    for axis in (0, 1):
        # A coordinate split for each edge is exact for rectangular inputs.
        # Limit both dimensions independently even if input coordinates are extreme.
        vals = sorted(
            {
                q
                for r in slab + barriers
                for q in (r[axis], r[axis + 2])
                if bounds[axis] <= q <= bounds[axis + 2]
            }
        )
        if len(vals) > 385:
            vals = np.linspace(bounds[axis], bounds[axis + 2], 385)
            warnings.append(dict(level=index, reason="bounded_grid", axis="xy"[axis]))
        edges.append(np.array(vals, dtype=float))
    # An individual edge of a slab union may lie inside a real passage.
    # The full-resolution grid already contains the wall and slab coordinates.
    bridges = []
    if not any(w.get("level") == index and w["reason"] == "bounded_grid" for w in warnings):
        bridges = list(_edge_bridges(scene, floors, runs, eyes, z))
        barriers.extend(b["barrier_bounds"] for b in bridges)
    x, y = edges
    free = np.zeros((len(y) - 1, len(x) - 1), dtype=bool)
    for boxes, value in ((slab, True), (barriers, False)):
        for r in boxes:
            a, b = np.searchsorted((x[1:] + x[:-1]) / 2, r[::2])
            c, d = np.searchsorted((y[1:] + y[:-1]) / 2, r[1::2])
            free[c:d, a:b] = value
    labels, sizes, runs = _components(free, x, y)
    zones = [[] for _ in sizes]
    for i, seed in seeds:
        px, py, _ = seed["seed"]
        col, row = np.searchsorted(x, px, side="right") - 1, np.searchsorted(y, py, side="right") - 1
        if 0 <= col < free.shape[1] and 0 <= row < free.shape[0] and free[row, col]:
            zones[labels[row, col]].append(dict(seed, index=i))
    keep = [i for i, area in enumerate(sizes) if zones[i] or area >= 0.30]
    keep.sort(key=lambda k: (not zones[k], -sizes[k]))
    if len(keep) > 256:
        warnings.append(dict(level=index, reason="region_display_limit", count=len(keep) - 256))
        keep = keep[:256]
    leftover = sum(sizes) - sum(sizes[i] for i in keep)
    if leftover > 1.0e-6:
        warnings.append(dict(level=index, reason="unassigned_fragments", area_m2=round(leftover, 4)))
    spaces = []
    for k in keep:
        number = len(spaces) + 1
        names = [a["label"] for a in zones[k]]
        spaces.append(
            dict(
                id=f"L{index}-{number:02d}",
                label=" / ".join(names) or f"空间 {number:02d}",
                zones=zones[k],
                area_m2=round(sizes[k], 4),
                rectangles_xy=runs[k],
                color=PALETTE[(number - 1) % len(PALETTE)] if names else "#dce1e5",
            )
        )
    return dict(
        level=index,
        z_m=z,
        bounds=bounds,
        walls=[b for _, _, b in walls],
        **({"plan_edge_bridges": bridges} if bridges else {}),
        openings=cuts,
        spaces=spaces,
        area_m2=round(sum(sizes[i] for i in keep), 4),
        unassigned_area_m2=round(leftover, 4),
    )


def _text(x, y, value, size=14, fill=INK, anchor="start", weight=500):
    safe = html.escape("".join(ch for ch in str(value) if ch.isprintable()))
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" fill="{fill}" '
        f'font-size="{size}" font-weight="{weight}">{safe}</text>'
    )


def _box(x, y, w, h, fill, r=0):
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{fill}"/>'


def _line(x, y, u, v, color, width=1, dash="none"):
    return (
        f'<path d="M{x:.2f} {y:.2f}L{u:.2f} {v:.2f}" stroke="{color}" '
        f'stroke-width="{width}" stroke-dasharray="{dash}"/>'
    )


def _symbol(x, y, w, h, axis, kind, curtain=False):
    c = KINDS[kind][1]
    length = w if axis == "x" else h
    half = length / 2
    a = 90 if axis == "y" else 0
    parts = [f'<g transform="translate({x + w / 2:.2f},{y + h / 2:.2f}) rotate({a})">']
    if kind == "glazing":
        parts.extend(_line(-half, t, half, t, c, 2) for t in (-2, 2))
    else:
        parts.append(_line(-half, 0, half, 0, c, 3, "5 4" if kind == "passage" else "none"))
    parts.extend(_line(i, -5, i, 5, c, 2) for i in (-half, half))
    if curtain:
        parts.append(_line(-half, 7, half, 7, "#a55279", 3, "2 2"))
    return "".join(parts) + "</g>"


def _panel(level, top, height):
    spaces = level["spaces"]
    x0, y0, x1, y1 = level["bounds"]
    w, h = x1 - x0, y1 - y0
    scale = min(690 / max(w, 1e-7), 492 / max(h, 1e-7))
    x, y = 412 - w * scale / 2, 334 - h * scale / 2

    def box(r):
        return [
            x + (r[0] - x0) * scale,
            y + (y1 - r[3]) * scale,
            (r[2] - r[0]) * scale,
            (r[3] - r[1]) * scale,
        ]

    s = [
        f'<g transform="translate(0,{top})">',
        _box(24, 0, 1152, height - 14, "white", 18),
        _text(49, 38, f"标高组 {level['level']:02d}   ·   Z {level['z_m']:.2f} m", 17, weight=700),
        _text(
            1148, 38, f"{len(spaces)} 个连通分区   /   约 {level['area_m2']:.1f} m²", 16, anchor="end"
        ),
        _line(50, 56, 1150, 56, "#e3ebea"),
        _line(811, 78, 811, height - 38, "#e3ebea"),
        _text(50, 92, "↑ +Y    → +X", 13, MUTED),
        _line(x, y - 14, x + w * scale, y - 14, "#95aaa9"),
        _line(x - 14, y, x - 14, y + h * scale, "#95aaa9"),
        _text(412, y - 20, f"{w:.2f} m", 13, MUTED, "middle"),
        f'<g transform="translate({x - 21:.2f},334) rotate(-90)">',
        _text(0, 0, f"{h:.2f} m", 13, MUTED, "middle"),
        "</g>",
        f'<clipPath id="map{level["level"]}"><rect x="48" y="80" width="748" height="514"/></clipPath>',
        f'<g clip-path="url(#map{level["level"]})">',
    ]
    for sp in spaces:
        s.append('<g shape-rendering="crispEdges">')
        s.extend(_box(*box(r), sp["color"]) for r in sp["rectangles_xy"])
        s.append("</g>")
    s.extend(_box(*box(r), INK) for r in level["walls"])
    for op in level["openings"]:
        if op["hosted"]:
            rect = box(op["bounds"])
            s.append(_box(*rect, "white"))
            s.append(_symbol(*rect, op["axis"], op["kind"], op["curtain"] != "none"))
    for j, sp in enumerate(spaces, 1):
        rects = list(map(box, sp["rectangles_xy"]))
        a, b, c, d = max(rects, key=lambda r: min(r[2:]))
        cx, cy = a + c / 2, b + d / 2
        if min(c, d) >= 17:
            size = min(12, min(c, d) / 2)
            s.extend(
                [
                    _box(cx - size, cy - size, 2 * size, 2 * size, INK, size),
                    _text(cx, cy + 4, f"{j:02d}", min(12, size), "white", "middle", 700),
                ]
            )
        for zone in sp["zones"]:
            px, py, _ = zone["seed"]
            u, v = x + (px - x0) * scale, y + (y1 - py) * scale
            if math.hypot(cx - u, cy - v) > 18 or min(c, d) < 17:
                s.append(
                    f'<circle cx="{u:.2f}" cy="{v:.2f}" r="4" fill="#fff" stroke="#374854" stroke-width="2"/>'
                )
    s.extend(
        [
            "</g>",
            _text(840, 94, "分区  /  功能区", 16, weight=700),
            _text(1145, 94, "面积估计", 13, MUTED, "end"),
        ]
    )
    for j, sp in enumerate(spaces):
        yy = 125 + j * 29
        title = sp["label"] if sp["zones"] else "无标记 · 待核"
        label = title if len(title) <= 13 else title[:12] + "…"
        s.extend(
            [
                _box(840, yy - 15, 31, 21, sp["color"], 6),
                _text(855, yy, f"{j + 1:02d}", 12, INK, "middle", 700),
                _text(881, yy, label, 14),
                _text(1146, yy, f"{sp['area_m2']:.1f} m²", 14, MUTED, "end"),
            ]
        )
    length = 10 ** math.floor(math.log10(120 / scale))
    length *= max(k for k in (1, 2, 5) if k * length * scale <= 120.00001)
    s.extend(
        [
            _line(54, 622, 54 + length * scale, 622, INK, 3),
            _text(66 + length * scale, 627, f"{length:g} m", 13),
        ]
    )
    for j, (kind, (label, _)) in enumerate(KINDS.items()):
        u = 292 + 91 * j
        s.extend([_symbol(u, 618, 29, 6, "x", kind), _text(u + 36, 626, label, 13)])
    s.extend([_line(674, 622, 702, 622, "#a55279", 3, "2 2"), _text(710, 626, "窗帘", 13), "</g>"])
    return "".join(s)


def _svg(levels, summary):
    heights = [max(674, 158 + 29 * len(level["spaces"])) for level in levels]
    total = 172 + sum(heights)
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{total}" viewBox="0 0 1200 {total}" '
        'font-family="system-ui, PingFang SC, Microsoft YaHei, sans-serif">',
        "<title>VitaScene 选版户型示意图</title>",
        _box(0, 0, 1200, total, "#f0f5f4"),
        _text(40, 43, "VitaScene   /   户型分间", 24, weight=700),
        _text(
            1150, 43, f"功能区标记 {summary['zones']}    待核对 {summary['warnings']}", 14, MUTED, "end"
        ),
        _text(
            40,
            76,
            "按楼板和墙体连通性分区，显式门与通道仅在计算时临时封闭。同一区域内的多个命名表示开放功能区。",
            15,
            MUTED,
        ),
    ]
    y = 102
    for level, height in zip(levels, heights, strict=True):
        s.append(_panel(level, y, height))
        y += height
    if not levels:
        s.append(_text(40, 110, "缺少楼板，无法分间。", 15))
    s.extend(
        [
            _text(
                40,
                y + 24,
                "尺寸为楼板外包范围，面积为分区投影估算。墙体缺口、重叠楼层和未观测区域会影响结果，详见 rooms.json。",
                14,
                MUTED,
            ),
            "</svg>",
        ]
    )
    return "".join(s)


def plan_levels(scene, *, eyes=None, warnings=None):
    """Shared by live review, wall revision checks and final export."""
    layers = _levels(scene)
    if warnings is None:
        warnings = []
    assigned = [[] for _ in layers]
    for i, seed in enumerate(scene.get("rooms", ())):
        x, y, z = seed["seed"]
        options = [
            (abs(b[5] - z), j)
            for j, floors in enumerate(layers)
            for b in floors
            if b[0] <= x <= b[3] and b[1] <= y <= b[4]
        ]
        if options:
            dz, j = min(options)
            # Avoid silently assigning a seed to a nearby split level when
            # its declared floor elevation is outside the matching footprint.
            if dz <= (0.05 if scene.get("levels") else 0.30):
                assigned[j].append((i, seed))
    return [
        _partition(scene, floors, i + 1, assigned[i], warnings, eyes=eyes)
        for i, floors in enumerate(layers)
    ]


def probe_threshold(scene, level, gap, eyes):
    """Test one closed 2D threshold in isolation. The trial is never a published level."""
    u = int(gap["axis"] == "y")
    at = gap["at_m"]
    a, b = gap["span_m"]
    rect = [a, at - 0.08, b, at + 0.08] if u == 0 else [at - 0.08, a, at + 0.08, b]
    index = level["level"]
    seeds = [(r["index"], r) for s in level["spaces"] for r in s["zones"]]
    trial = _partition(scene, _levels(scene)[index - 1], index, seeds, [], eyes=eyes, probe=rect)
    prior = {z["id"]: s["id"] for s in level["spaces"] for z in s["zones"]}
    branches = {}
    for space in trial["spaces"]:
        for zone in space["zones"]:
            branches.setdefault(prior[zone["id"]], {}).setdefault(space["id"], []).append(zone["id"])
    lost = sorted(prior.keys() - {z["id"] for s in trial["spaces"] for z in s["zones"]})
    splits = [list(parts.values()) for parts in branches.values() if len(parts) > 1]
    return dict(barrier_bounds=rect, split_groups=splits, lost_seeds=lost), trial


def narrow_leaks(level, scene, eyes):
    """Find sub-body-width joins that actually merge named rooms, without sealing them.

    Probe the tightest eight seams first. A single elbow can have several adjacent
    faces. Report the shortest witness for a given split just once.
    """
    if not any(len(space["zones"]) > 1 for space in level["spaces"]):
        return
    runs = wall_runs(scene, level["z_m"])
    near = []
    for i, (g, k, a) in enumerate(runs):
        for h, j, b in runs[i + 1 :]:
            for u in (0, 1):
                n = 1 - u
                lo, hi = min(a[u + 3], b[u + 3]), max(a[u], b[u])
                start, end = max(a[n], b[n]), min(a[n + 3], b[n + 3])
                if 1e-6 < hi - lo <= 0.18 and end >= start:
                    near.append((hi - lo, u, lo, hi, (start + end) / 2, g, k, h, j))
    seen = set()
    for _, u, lo, hi, at, g, k, h, j in sorted(near)[:8]:
        gap = dict(
            axis="xy"[u], at_m=at, span_m=[lo, hi], jamb=f"{g}/boxes/{k}", other_jamb=f"{h}/boxes/{j}"
        )
        proof, _ = probe_threshold(scene, level, gap, eyes)
        key = tuple(sorted(tuple(sorted(ids)) for split in proof["split_groups"] for ids in split))
        if not key or key in seen or proof["lost_seeds"]:
            continue
        seen.add(key)
        yield dict(gap, probe=proof)


def unregistered(level, scene, eyes):
    """Keep traversed thresholds separate from declared, potentially misaligned openings."""
    for gap in thresholds(wall_runs(scene, level["z_m"]), eyes, level["z_m"]):
        u = int(gap["axis"] == "y")
        if any(
            o["kind"] in ("door", "passage")
            and o["axis"] == gap["axis"]
            and o["hosted"]
            and o["bounds"][u] - 0.05 <= gap["path"]["along_m"] <= o["bounds"][u + 2] + 0.05
            and abs(scene["openings"][o["index"]]["center"][1 - u] - gap["at_m"]) <= 0.18
            for o in level["openings"]
        ):
            continue
        overlap = [
            o["index"]
            for o in level["openings"]
            if o["kind"] in ("door", "passage")
            and o["axis"] == gap["axis"]
            and abs(scene["openings"][o["index"]]["center"][1 - u] - gap["at_m"]) <= 0.18
            and min(o["bounds"][u + 2], gap["span_m"][1]) > max(o["bounds"][u], gap["span_m"][0])
        ]
        yield dict(gap, overlapping_openings=overlap)


def export_plan(scene, out: Path, *, eyes=None):
    """Write a schematic plan and machine-readable rectangles. The selected layout is never mutated."""
    warnings = []
    levels = plan_levels(scene, eyes=eyes, warnings=warnings)
    for level in levels:
        for leak in narrow_leaks(level, scene, eyes):
            warnings.append(dict(level=level["level"], reason="narrow_leak", **leak))
        for j, gap in enumerate(unregistered(level, scene, eyes)):
            if j < 8:
                gap["probe"] = probe_threshold(scene, level, gap, eyes)[0]
            warnings.append(dict(level=level["level"], reason="unregistered_crossing", **gap))
    spaces = [s for level in levels for s in level["spaces"]]
    used = {zone["index"] for sp in spaces for zone in sp["zones"]}
    unplaced = [seed for i, seed in enumerate(scene.get("rooms", ())) if i not in used]
    if unplaced:
        warnings.append(dict(reason="unplaced_seeds", count=len(unplaced)))
    if not levels:
        warnings.append(dict(reason="no_floor"))
    summary = dict(
        levels=len(levels),
        spaces=len(spaces),
        named_spaces=sum(bool(s["zones"]) for s in spaces),
        zones=len(used),
        unplaced_seeds=len(unplaced),
        area_m2=round(sum(s["area_m2"] for s in spaces), 2),
        warnings=len(warnings),
    )
    doc = dict(
        summary=summary,
        units="metres",
        frame="XY floor, +Y up in the plan",
        method="Union of floor slabs less wall footprints. Explicit portals closed for connectivity only. "
        "Plan bridges record trajectory-backed portal corrections. Plan edge bridges cover only "
        "protected millimetre seams at slab edges or returns of traversed doors. Probes are advisory only. "
        "Multiple seeds in a connected space remain functional zones. No semantic boundaries inferred.",
        levels=levels,
        unplaced_seeds=unplaced,
        warnings=warnings,
    )
    if scene.get("structure_evidence"):
        doc["structure_evidence"] = scene["structure_evidence"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for filename, text in [
        ("rooms.json", json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n"),
        ("plan.svg", _svg(levels, summary)),
    ]:
        tmp = out / (filename + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(out / filename)
    return summary
