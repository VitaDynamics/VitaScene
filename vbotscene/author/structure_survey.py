"""Read-only multi-view measurements shared by every structure revision."""

from io import BytesIO
from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw

from ..geometry import build
from ..raster import render
from ..section import section
from . import wall_profile, wall_regularize
from .boundary_review import BoundaryReview
from .plane_media import _font, plan_sheet
from .planes import fit_planes
from .scene_budget import DEFAULT
from .view_planning import ViewPlan


def jpeg(im):
    out = BytesIO()
    im.convert("RGB").save(out, "JPEG", quality=87, subsampling=0)
    return out.getvalue()


def aerial(view):
    """Elevated +Y-up perspective from the exported cutaway, independent of floorplan raster."""
    low, _, _ = section(view.scene, infer_portals=False)
    mesh = build(low, None)
    pts = mesh.xyz.reshape(-1, 3)
    centre = (pts.min(0) + pts.max(0)) * 0.5
    extent = max(1.0, float(np.ptp(pts, axis=0).max()))
    camera = np.eye(4)
    camera[:3, :3] = [[1, 0, 0], [0, -0.8, 0.6], [0, -0.6, -0.8]]
    camera[:3, 3] = centre - camera[:3, 2] * extent * 3.5
    xyz = (pts - camera[:3, 3]) @ camera[:3, :3]
    p = xyz[:, :2] / xyz[:, 2:]
    f = min((np.array([870, 605]) / np.maximum(np.ptp(p, axis=0), 1e-4)).tolist())
    x, y = np.array([460, 325]) - 0.5 * f * (p.min(0) + p.max(0))
    intr = np.array([[f, 0, x], [0, f, y], [0, 0, 1]])
    colors = mesh.rgba.copy()
    t = mesh.xyz
    normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    colors[:, :3] = (
        (colors[:, :3] * (0.63 + 0.35 * abs(normals @ [0.21, 0.4, 0.88]))[:, None])
        .clip(0, 255)
        .astype("u1")
    )
    rgb, depth, _ = render(mesh.xyz, colors, mesh.groups, camera, intr, 920, 650)
    rgb[~np.isfinite(depth)] = [243, 247, 246]
    return jpeg(Image.fromarray(rgb))


def intersections(lines):
    """Measured surfaces produce guides, not mandatory solid edges."""
    result = []
    for (i, p), (j, q) in combinations(lines.items(), 2):
        if p["axis"] == q["axis"]:
            continue
        xrow, yrow = (p, q) if p["axis"] == "x" else (q, p)
        x, y = yrow["a"][0], xrow["a"][1]
        d = max(0.0, xrow["a"][0] - x, x - xrow["b"][0], yrow["a"][1] - y, y - yrow["b"][1])
        if d <= 0.8:
            result.append([i, j, x, y, round(d, 3)])
    return sorted(result, key=lambda p: p[-1])[:48]


def runs_from_planes(raw, fit):
    runs = {}
    for k, p in raw.items():
        u = int(p["axis"] == "y")
        runs[k] = (p["axis"], fit[k]["at_m"], p["normal"][1 - u], p["start"][u], p["end"][u])
    return runs


def _crossings(scan, axis, at, lo, hi, *, limit=6):
    u = int(axis == "y")
    path = scan.eyes
    before, after = path[:-1], path[1:]
    delta = after - before
    use = (np.linalg.norm(delta, axis=1) <= 0.8) & (np.abs(delta[:, 1 - u]) > 1e-5)
    i = np.flatnonzero(use)
    t = (at - before[i, 1 - u]) / delta[i, 1 - u]
    along = before[i, u] + t * delta[i, u]
    take = (t >= 0) & (t < 1) & (along >= lo - 0.1) & (along <= hi + 0.1)
    return [[int(f), round(float(a), 3)] for f, a in zip(i[take], along[take], strict=True)][:limit]


class Survey:
    def __init__(self, scan):
        self.scan = scan
        self.boundary = BoundaryReview(scan)
        self.static = self.boundary.scan
        self.xy, self.floor_refs = self.boundary.ground
        plan = self.plan = ViewPlan(scan)
        self.points = scan.centers[plan.layout]
        self.planes = {p["id"]: p for p in fit_planes(scan, plan)}
        self.fit = wall_regularize.verified(self.planes, self.points, self.static)
        runs = runs_from_planes(self.planes, self.fit)
        self.profiles = wall_profile.profiles(self.static, runs, self.points)
        self.lines = {}
        for k, (axis, at, side, lo, hi) in runs.items():
            p = self.planes[k]
            f = self.profiles[k]
            f["fit"] = self.fit[k]
            centre = round(at - 0.06 * side, 3)

            def xy(t, axis=axis, centre=centre):
                return [t, centre] if axis == "x" else [centre, t]

            refs = list(dict.fromkeys(f["frames"] + p["reference_frames"] + p["alternate_frames"]))[:7]
            self.lines[k] = dict(
                axis=axis,
                a=xy(lo),
                b=xy(hi),
                z=p["z_range_m"],
                family=self.fit[k]["family"],
                observed_face=round(at, 3),
                stable=f["strong"][:6],
                upper=f["upper"][:5],
                through=f["clear_spans_m"][:6],
                walks=_crossings(scan, axis, centre, lo, hi),
                references=refs,
            )
        self.junctions = intersections(self.lines)
        self.sheet = plan_sheet(scan, plan, list(self.planes.values()))
        self.spatial_plan = None

    def plan_space(self):
        """Share one evidence partition across authoring stages, independent of model edits."""
        from .spatial_plan import SpatialPlan

        self.spatial_plan = SpatialPlan.from_survey(self)
        return self.spatial_plan

    def fit_profiles(self, limit):
        """Fit on the dynamic-masked survey without changing the identity or acceptance grids."""
        from .profile_fit import fit_sections

        return fit_sections(self.static)[:limit]

    def opening(self, limit):
        # The original whole-house sample includes plane witnesses and route endpoints.
        # Larger plans supplement it instead of replacing it with only high-scoring views.
        base = DEFAULT.opening
        if self.spatial_plan is not None and limit > base:
            original = self.opening(base)
            extra = self.plan.suggest(set(original), limit - len(original))
            return original + [row["frame"] for row in extra]
        # Spread views both across observed occupancy and along the recorded route.
        seed = [x["frame"] for x in self.plan.suggest(set(), max(1, limit - 6))]
        for p in sorted(self.lines.values(), key=lambda row: -sum(b - a for a, b in row["stable"])):
            if len(seed) >= limit:
                break
            if not set(seed).intersection(p["references"]) and p["references"]:
                seed.append(p["references"][0])
        for i in np.linspace(0, self.scan.n - 1, min(limit, self.scan.n), dtype=int):
            if len(seed) >= limit:
                break
            if int(i) not in seed:
                seed.append(int(i))
        return sorted(seed)

    def witnesses(self, a, b):
        axis = "x" if abs(b[0] - a[0]) > abs(b[1] - a[1]) else "y"
        u = int(axis == "y")
        lo, hi = sorted([a[u], b[u]])
        at = (a[1 - u] + b[1 - u]) / 2
        if hi - lo < 0.02 or hi - lo > 100:
            raise ValueError("Inspect a span between .02 and 100 metres")
        f = wall_profile.profiles(self.static, {"span": (axis, at, 0, lo, hi)}, self.points)["span"]
        return dict(
            heights=wall_profile.LEVELS,
            measured=f["hit"],
            through=f["clear"],
            columns=f["columns"],
            strong=f["strong"],
            unobstructed=f["clear_spans_m"],
            upper=f["upper"],
            walk_frame_along=_crossings(self.scan, axis, at, lo, hi),
            frames=f["frames"],
        )

    def map_canvas(self, levels=None, graph=None):
        """Identical world-to-image coordinates for the opening and region overlays."""
        ext = [
            self.scan.eyes[:, :2],
            np.array([p["a"] for p in self.lines.values()]).reshape(-1, 2),
            np.array([p["b"] for p in self.lines.values()]).reshape(-1, 2),
            self.xy,
        ]
        if levels:
            ext.extend(np.array(level["bounds"]).reshape(2, 2) for level in levels)
        if graph and graph["runs"]:
            ext.append(np.array([r[k] for r in graph["runs"] for k in ("a", "b")]))
        if graph and (spatial := getattr(self, "spatial_plan", None)) is not None:
            ext.extend(np.asarray(r.bounds).reshape(2, 2) for r in spatial.regions)
        xy = np.vstack(ext)
        lo = np.floor(xy.min(0) - 0.35)
        hi = np.ceil(xy.max(0) + 0.35)
        s = min(1060 / (hi[0] - lo[0]), 750 / (hi[1] - lo[1]))
        im = Image.new("RGB", (1190, 889), "#fbfcfc")
        draw = ImageDraw.Draw(im)

        def uv(x, y):
            return (595 + (x - (hi[0] + lo[0]) / 2) * s, 467 - (y - (hi[1] + lo[1]) / 2) * s)

        return im, draw, uv, lo, hi, s

    def map(self, scene=None, levels=None, unknown=(), *, graph=None):
        # Shared metric axes. Orange is a diagnostic with no solid geometry.
        pts = self.points
        im, draw, uv, lo, hi, s = self.map_canvas(levels, graph)

        def rect(r, c):
            x, y, a, b = r
            draw.rectangle((*uv(x, b), *uv(a, y)), fill=c)

        for level in levels or ():
            for j, room in enumerate(level["spaces"]):
                for r in room["rectangles_xy"]:
                    rect(r, ["#e3f2ff", "#f8eecf", "#e9ebff", "#ffe9e4"][j % 4])
        for x in np.arange(lo[0], hi[0] + 0.1, max(1, int(np.ceil(38 / s)))):
            draw.line([uv(x, lo[1]), uv(x, hi[1])], "#dae3e6", 1)
            draw.text(uv(x, hi[1]), f"{x:g}", fill="#35515d", anchor="mb", font=_font(14))
        for y in np.arange(lo[1], hi[1] + 0.1, max(1, int(np.ceil(38 / s)))):
            draw.line([uv(lo[0], y), uv(hi[0], y)], "#dae3e6", 1)
            draw.text(uv(lo[0] - 0.12, y), f"{y:g}", fill="#35515d", anchor="rm", font=_font(14))
        r = max(0.8, 0.044 * s)
        for x, y in self.xy:
            a, b = uv(x, y)
            draw.rectangle((a - r, b - r, a + r, b + r), fill="#8ddac3")
        if not levels:
            cloud = pts[(pts[:, 2] > 0.3) & (pts[:, 2] < 2.5)]
            for x, y in np.unique(cloud[:, :2], axis=0):
                a, b = uv(x, y)
                if 20 < a < 1170 and 70 < b < 871:
                    draw.point((a, b), fill="#426569")
            rows = self.lines.items() if graph is None else [(r["id"], r) for r in graph["runs"]]
            for key, p in rows:
                a, b = uv(*p["a"]), uv(*p["b"])
                if graph is None:
                    draw.line([a, b], fill="#2151b7", width=3)
                else:
                    colors = dict(
                        measured="#107659",
                        upper="#276fc7",
                        through="#e18620",
                        crossing="#bb3a42",
                        occluded="#9684aa",
                        uncertain="#b2b9bc",
                    )
                    for seg in p["segments"]:
                        points = [
                            uv(t, p["a"][1]) if p["axis"] == "x" else uv(p["a"][0], t)
                            for t in seg["span"]
                        ]
                        draw.line(points, fill=colors[seg["kind"]], width=4)
                draw.text(
                    ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2),
                    key,
                    fill="#243d79",
                    font=_font(13),
                    anchor="mm",
                    stroke_width=2,
                    stroke_fill="#fff",
                )
        for level in levels or ():
            for w in level["walls"]:
                rect(w, "#203e47")
            for op in level["openings"]:
                rect(op["bounds"], "#2290cd" if op["kind"] in ("window", "glazing") else "#fff")
            for room in level["spaces"]:
                for zone in room["zones"]:
                    draw.text(
                        uv(*zone["seed"][:2]),
                        zone["id"],
                        fill="#26493b",
                        anchor="mm",
                        font=_font(14),
                        stroke_width=2,
                        stroke_fill="#fff",
                    )
        for a, b in unknown:
            draw.line([uv(*a), uv(*b)], fill="#db7123", width=3)
        for p, q in zip(self.scan.eyes[:-1], self.scan.eyes[1:], strict=True):
            if np.linalg.norm(q - p) <= 0.8:
                draw.line([uv(*p[:2]), uv(*q[:2])], fill="#9b167f", width=2)
        label = (
            "draft: walls / blue glass / white passages / orange unassigned floor edges"
            if scene
            else "survey: blue guides may also be furniture"
        )
        if graph is not None:
            label = "B runs: green surface, blue upper, orange through, red walk, purple occluded, gray unknown"
        draw.text(
            (20, 18),
            "XY metres   +Y up   |   mint measured floor   |   purple route   |   " + label,
            fill="#163d48",
            font=_font(17),
        )
        return jpeg(im)
