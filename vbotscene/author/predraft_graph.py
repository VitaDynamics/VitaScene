"""Survey-only wall-run hypotheses. No model, authored draft, scene name or room labels."""

from itertools import combinations, groupby

import numpy as np

from .passage import LEVELS, decide, measure_columns
from .structure_survey import _crossings
from .wall_profile import sample

STEP = 0.09


def _overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _xy(u, at, t):
    return [at, t] if u else [t, at]


def _groups(survey):
    # Fit to one measured host, never to the mean of two distinct layers.
    groups = []
    for key, p in sorted(
        survey.lines.items(), key=lambda kv: (-sum(b - a for a, b in kv[1]["stable"]), kv[0])
    ):
        u = int(p["axis"] == "y")
        at = p["a"][1 - u]
        a, b = sorted([p["a"][u], p["b"][u]])
        layer = survey.fit[key]["status"] == "layered"

        def compatible(g, at=at, u=u, a=a, b=b, layer=layer):
            tol = 0.025 if layer or g["layer"] else 0.075
            return (
                u == g["u"]
                and max(abs(d - at) for d in g["positions"]) <= tol
                and max(a - g["b"], g["a"] - b) <= 3.6
            )

        group = min(filter(compatible, groups), key=lambda g, at=at: abs(g["at"] - at), default=None)
        if group is None:
            group = dict(
                u=u,
                at=at,
                face=p["observed_face"],
                a=a,
                b=b,
                layer=layer,
                planes=[],
                positions=[],
                source="guide",
            )
            groups.append(group)
        group["positions"].append(at)
        group["planes"].append(key)
        group["layer"] |= layer
        group["a"], group["b"] = min(group["a"], a), max(group["b"], b)
    return groups


def _high_bands(survey, groups):
    """Find long upper bands that the below-ceiling fitted planes may have omitted."""
    p = survey.points
    high = p[(p[:, 2] >= 1.6) & (p[:, 2] < 2.95)]
    cells = np.floor(high / STEP).astype(int)
    rows = []
    for u in (0, 1):
        n = 1 - u
        for col in np.unique(cells[:, n]):
            hits = cells[abs(cells[:, n] - col) <= 1]
            t, count = np.unique(np.unique(hits[:, [u, 2]], axis=0)[:, 0], return_counts=True)
            good = t[count >= 4]
            for run in np.split(good, np.flatnonzero(np.diff(good) > 5) + 1):
                if len(run) < 12 or len(run) < 0.6 * (run[-1] - run[0] + 1):
                    continue
                a, b = run[0] * STEP, (run[-1] + 1) * STEP
                face = (col + 0.5) * STEP
                rows.append((len(run), u, float(face), float(a), float(b)))
    result = []
    for _, u, face, a, b in sorted(rows, reverse=True):
        if any(
            g["u"] == u
            and abs(g["face"] - face) < 0.19
            and _overlap([g["a"], g["b"]], [a, b]) > 0.4 * min(b - a, g["b"] - g["a"])
            for g in groups + result
        ):
            continue
        eye = survey.static.eyes
        near = eye[(eye[:, u] >= a - 1) & (eye[:, u] <= b + 1) & (abs(eye[:, 1 - u] - face) < 4)]
        if len(near) < 2:
            continue
        side = 1 if np.median(near[:, 1 - u]) > face else -1
        result.append(
            dict(
                u=u,
                at=round(face - 0.06 * side, 4),
                face=round(face, 4),
                a=round(a, 4),
                b=round(b, 4),
                planes=[],
                source="high",
            )
        )
        if len(result) >= 12:
            break
    return result


def _links(groups):
    """Two aligned physical ends can bound an opening even with no trace between them."""
    links = []
    for p, q in combinations(groups, 2):
        if p["u"] != q["u"] or min(p["b"] - p["a"], q["b"] - q["a"]) < 0.8:
            continue
        u = 1 - p["u"]
        a, b = sorted([p["at"], q["at"]])
        if not 1.25 <= b - a <= 5.4:
            continue
        for k in ["a", "b"]:
            if abs(p[k] - q[k]) > 0.18:
                continue
            at = round((p[k] + q[k]) / 2, 4)
            if any(
                g["u"] == u and abs(g["at"] - at) < 0.18 and _overlap([a, b], [g["a"], g["b"]]) > 0.2
                for g in groups + links
            ):
                continue
            links.append(dict(u=u, at=at, face=at, a=a, b=b, planes=[], source="returns"))
    return sorted(links, key=lambda g: g["a"] - g["b"])[:12]


def _foreground(scan, pts, normals):
    """Positive depth in front of an interval requires two separated viewpoints."""
    lo = np.full((len(pts), 2), np.inf)
    hi = -lo
    for i, eye in enumerate(scan.eyes):
        rel = pts - eye
        cam = rel @ scan.poses[i, :3, :3]
        dist = np.linalg.norm(rel, axis=1)
        j = np.flatnonzero(
            (dist < 4) & (cam[:, 2] > 0.2) & (abs(rel[np.arange(len(pts)), normals]) > 0.4 * dist)
        )
        uv = np.rint((cam[j] @ scan.K[i].T)[:, :2] / cam[j, 2:]).astype(int)
        take = (uv >= 2).all(1) & (uv < [scan.width - 2, scan.height - 2]).all(1)
        x, y = uv[take].T
        j = j[take]
        z = scan.z[i, y, x]
        ids = j[scan.valid[i, y, x] & (z > 0.25) & (z + 0.25 < cam[j, 2])]
        lo[ids] = np.minimum(lo[ids], eye[:2])
        hi[ids] = np.maximum(hi[ids], eye[:2])
    return np.max(hi - lo, axis=1) >= 0.5


def _measure(survey, groups):
    grids = []
    normals = []
    idx = []
    for i, g in enumerate(groups):
        pad = 0 if g["source"] == "returns" else 30
        x = np.arange(-pad, int(np.ceil((g["b"] - g["a"]) / STEP)) + pad + 1) * STEP + g["a"]
        g["ticks"] = x
        pts = np.full((len(x) - 1, len(LEVELS), 3), float(g["face"]))
        pts[:, :, g["u"]] = ((x[1:] + x[:-1]) / 2)[:, None]
        pts[:, :, 2] = LEVELS
        grid = pts.reshape(-1, 3)
        grids.append(grid)
        idx.extend([i] * len(grid))
        normals.extend([1 - g["u"]] * len(grid))
    if not grids:
        return
    pts = np.concatenate(grids)
    normal = np.array(normals)
    (hit, clear), views = sample(survey.static, pts, normal, np.array(idx), len(groups))
    fore = _foreground(survey.static, pts, normal)
    offset = 0
    for grid, g, rank in zip(grids, groups, views, strict=True):
        sl = slice(offset, offset + len(grid))
        h, c, f = (a[sl].reshape(-1, len(LEVELS)) for a in (hit, clear, fore))
        measure_columns(g, h, c, f, survey.xy, survey.points)
        g["rank"] = rank
        offset += len(grid)


def _extent(g, groups):
    """Bound extension by repeated returns or a local, supported perpendicular intersection."""
    a, b = g["a"], g["b"]
    if g["source"] == "returns":
        return a, b
    t = g["ticks"]
    mid = (t[:-1] + t[1:]) / 2
    support = (g["upper"] | g["solid"]) & ~g["free"]
    mask = support & (np.r_[False, support[:-1]] | np.r_[support[1:], False])
    for side in (-1, 1):
        target = g["a"] if side < 0 else g["b"]
        selected = mid[mask & ((mid - target) * side > 0)]
        for point in sorted(selected, key=lambda x, side=side: x * side):
            if abs(point - target) > 0.72:
                break
            target = point
        if side < 0:
            a = min(a, target - 0.045 if target < g["a"] else target)
        else:
            b = max(b, target + 0.045 if target > g["b"] else target)
    for side in (-1, 1):
        start = a if side < 0 else b
        choices = []
        for h in groups:
            if h["u"] == g["u"] or h["source"] != "guide":
                continue
            d = (h["at"] - start) * side
            if not 0 < d <= min(2.4, 2.7 - abs(start - g["a" if side < 0 else "b"])):
                continue
            if not h["a"] - 0.22 <= g["at"] <= h["b"] + 0.22:
                continue
            portion = (mid >= min(h["at"], start)) & (mid <= max(h["at"], start))
            supported = np.sum((support | g["fore"] | g["free"])[portion])
            if d > 0.36 and supported < 0.5 * portion.sum():
                continue
            choices.append((d, h["at"]))
        if choices:
            if side < 0:
                a = min(choices)[1]
            else:
                b = min(choices)[1]
    return round(float(a), 4), round(float(b), 4)


def _segments(g, a, b, walks):
    ticks = g["ticks"]
    cells = []
    for j, (lo, hi) in enumerate(zip(ticks[:-1], ticks[1:], strict=True)):
        lo, hi = round(float(max(lo, a)), 4), round(float(min(hi, b)), 4)
        if hi - lo < 1e-5:
            continue
        if any(lo - 0.18 <= t <= hi + 0.18 for _, t in walks):
            kind = "crossing"
        elif g["free"][j]:
            kind = "through"
        elif g["solid"][j]:
            kind = "measured"
        elif g["upper"][j]:
            kind = "upper"
        elif g["fore"][j]:
            kind = "occluded"
        else:
            kind = "uncertain"
        cells.append((kind, lo, hi, bool(g["upper"][j])))
    spans = []
    for kind, chunk in groupby(cells, key=lambda cell: cell[0]):
        rows = list(chunk)
        spans.append(
            dict(
                span=[rows[0][1], rows[-1][2]],
                kind=kind,
                upper_columns=sum(r[-1] for r in rows),
                columns=len(rows),
            )
        )
    return spans


def _intersections(runs):
    nodes = {}
    for x, y in combinations(runs, 2):
        if x["axis"] == y["axis"]:
            continue
        if x["axis"] == "y":
            x, y = y, x
        a, b = y["a"][0], x["a"][1]
        if not x["a"][0] <= a <= x["b"][0] or not y["a"][1] <= b <= y["b"][1]:
            continue
        nodes.setdefault((a, b), set()).update([x["id"], y["id"]])
    return [
        dict(id=f"J{i:03}", xy=list(xy), runs=sorted(keys))
        for i, (xy, keys) in enumerate(sorted(nodes.items()), 1)
    ]


def generate(survey):
    groups = _groups(survey)
    groups.extend(_high_bands(survey, groups))
    groups.extend(_links(groups))
    _measure(survey, groups)
    runs = []
    for g in groups:
        u = g["u"]
        a, b = _extent(g, groups)
        axis = "xy"[u]
        at = g["at"]
        walks = _crossings(survey.static, axis, at, a, b, limit=None)
        passage = decide(g, a, b, walks)
        parts = _segments(g, a, b, walks)
        lengths = {
            k: round(sum(z["span"][1] - z["span"][0] for z in parts if z["kind"] == k), 4)
            for k in ("measured", "upper", "occluded", "through", "crossing", "uncertain")
        }
        if g["source"] == "high" and lengths["upper"] + lengths["measured"] < 0.72:
            continue
        if g["source"] == "returns" and sum(z["upper_columns"] for z in parts) < 3 and not walks:
            continue
        frames = []
        for i in np.argsort(-g["rank"], kind="stable"):
            if g["rank"][i] < 5 or len(frames) >= 5:
                break
            if all(
                np.linalg.norm(survey.static.eyes[i, :2] - survey.static.eyes[j, :2]) >= 0.5
                for j in frames
            ):
                frames.append(int(i))
        if g["source"] != "guide" and len(frames) < 2:
            continue
        if not frames:
            frames = list(dict.fromkeys(i for k in g["planes"] for i in survey.lines[k]["references"]))[
                :4
            ]
        runs.append(
            dict(
                axis=axis,
                a=_xy(u, at, a),
                b=_xy(u, at, b),
                planes=g["planes"],
                source=g["source"],
                frames=frames,
                segments=parts,
                passage=passage,
                walks=walks,
                observed_face=g["face"],
                lengths=lengths,
            )
        )
    runs.sort(
        key=lambda r: (
            -(r["lengths"]["measured"] + 0.6 * r["lengths"]["upper"] + 0.15 * sum(r["lengths"].values()))
        )
    )
    for i, r in enumerate(runs, 1):
        r["id"] = f"B{i:03d}"
    return dict(version=1, units="m", guides=survey.lines, runs=runs, nodes=_intersections(runs))
