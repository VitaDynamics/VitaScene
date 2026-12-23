"""Measure the model's proposal, keeping the geometry and selection immutable."""

from collections import Counter
from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import Image

from ..appearance import preview_colors
from ..asset_manifest import mount_warnings
from ..facing import asset_axes, blocked_fronts, orient
from ..floors import support_warnings
from ..forms import nominal_sizes
from ..geometry import asset, build
from ..raster import render
from ..section import aperture, prepare
from ..stairs import review_stairs
from .contacts import audit_contacts
from .doorways import review_doorways
from .freespace import Sightlines, camera_path
from .object_review import ObjectEvidence
from .relations import review_relations
from .residuals import SurfaceGaps
from .scan import jpeg
from .shell import shell_warnings
from .spatial import SlabCrossings, comparisons
from .wallgraph import review_shell


def inventory(assets):
    from .catalog import Catalog

    return Catalog.load(assets)


def _native_sizes(assets, skip=()):
    catalog = {}
    for path in sorted(Path(assets).glob("*.glb")):
        if path.stem in skip:
            continue
        xyz, _ = asset(path)
        size = np.ptp(xyz.reshape(-1, 3), axis=0)
        catalog[path.stem] = size.round(4).tolist()
    if not catalog and not skip:
        raise ValueError("Provide a directory of furniture GLBs")
    return {
        **catalog,
        **nominal_sizes(include_tables=True, include_equipment=True, include_casework=True),
    }


def _bounds(scene):
    for group in scene["objects"]:
        for i, box in enumerate(group["boxes"]):
            yield f"{group['id']}/boxes/{i}", group["role"], np.asarray(box[:6], float)
        for i, (x, y, z, r, h, _) in enumerate(group.get("cylinders", [])):
            yield (
                f"{group['id']}/cylinders/{i}",
                "asset",
                np.array([x - r, y - r, z, x + r, y + r, z + h]),
            )
        for i, item in enumerate(group["items"]):
            _, x, y, z, w, d, h, turn = item
            if turn % 2:
                w, d = d, w
            yield (
                f"{group['id']}/items/{i}",
                "asset",
                np.array([x - w / 2, y - d / 2, z, x + w / 2, y + d / 2, z + h]),
            )


def geometry_warnings(scene, eyes):
    """Envelope checks are warnings. Chairs under tables often intersect in projection."""
    parts = list(_bounds(scene))
    bounds = np.array([b for _, _, b in parts]).reshape(-1, 2, 3)
    walls = np.array([role == "wall" for _, role, _ in parts])
    assets = np.array([role == "asset" for _, role, _ in parts])
    inside = ((eyes[:, None] > bounds[:, 0]) & (eyes[:, None] < bounds[:, 1])).all(2)
    pairs = []
    for j in np.flatnonzero(assets | walls):
        overlaps = np.minimum(bounds[:j, 1], bounds[j, 1]) - np.maximum(bounds[:j, 0], bounds[j, 0])
        compare = assets[:j] | (assets[j] & walls[:j])
        for i in np.flatnonzero((overlaps > 0.01).all(1) & compare):
            pairs.append([round(float(overlaps[i].prod()), 4), parts[i][0], parts[j][0]])
        if len(pairs) > 64:
            pairs = sorted(pairs, reverse=True)[:12]
    blocked = []
    for n, p in enumerate(scene["openings"]):
        lo, hi = np.array(aperture(p)).reshape(2, 3)
        overlap = np.minimum(bounds[:, 1], hi) - np.maximum(bounds[:, 0], lo)
        for i in np.flatnonzero((overlap > 0.01).all(1) & (walls | assets)):
            blocked.append([n, parts[i][0]])
    contacts = np.where(inside & walls)
    return dict(
        wall_camera_frames=int(inside[:, walls].any(1).sum()),
        examples=[[int(i), parts[j][0]] for i, j in zip(*contacts, strict=False)][:10],
        aperture_obstructions=blocked[:12],
        envelope_overlap_m3=sorted(pairs, reverse=True)[:12],
    )


def layout_hints(scene, scan, assets):
    """Report problems in the proposal. No suggested change is applied to it."""
    warning = geometry_warnings(scene, scan.eyes)
    warning["asset_support_warnings"] = (mount_warnings(scene, assets) + support_warnings(scene))[:12]
    _, facing = orient(scene, scan.centers, scan.eyes, assets)
    warning["orientation_candidates"] = [
        {k: row[k] for k in ("key", "before", "after", "gain", "conflicts_with_surface")}
        for row in facing["edits"][:12]
    ]
    axes = asset_axes([e["asset"] for e in facing["edits"]], assets)
    for hint, edit in zip(warning["orientation_candidates"], facing["edits"], strict=False):
        turns = axes[edit["asset"]]["turns"]
        hint.update(
            asset=edit["asset"],
            current_direction=turns[edit["before"]],
            suggested_direction=turns[edit["after"]],
        )
    # XY footprint gaps under the recorded cameras also occur at stairs and thresholds.
    covered = np.zeros(scan.n, bool)
    for _, role, b in _bounds(scene):
        if role == "floor":
            covered |= ((scan.eyes[:, :2] >= b[:2]) & (scan.eyes[:, :2] <= b[3:5])).all(1) & (
                scan.eyes[:, 2] > b[5]
            )
    missing = np.flatnonzero(~covered)
    warning["camera_floor_gaps"] = dict(
        count=len(missing), examples=[[int(i), *scan.eyes[i].round(3).tolist()] for i in missing[:12]]
    )
    tops = sorted({float(b[5]) for _, role, b in _bounds(scene) if role == "floor"})
    if tops and scan.low_surfaces["frames"]:
        z = scan.low_surfaces["median_z_m"]
        nearest = min(tops, key=lambda top: abs(top - z))
        warning["floor_z_check"] = dict(
            **scan.low_surfaces,
            nearest_floor_z_m=nearest,
            measured_minus_floor_m=round(z - nearest, 3),
        )
    return warning


class Projection:
    def __init__(self, scan, scene, assets, *, seen=None):
        self.scan = scan
        self.original = scene
        self.wall_sources = {}
        self.joinery = {}
        self.scene = prepare(scene, wall_sources=self.wall_sources, join_report=self.joinery)
        self.assets = assets
        self.seen = seen
        self.full = build(self.scene, assets)
        self.mesh = self.full.xyz, self.full.rgba, self.full.groups

    @cached_property
    def contacts(self):
        return audit_contacts(self.full, self.original.get("openings", ()), self.wall_sources)

    @cached_property
    def path(self):
        return camera_path(self.full, self.scan.eyes, self.wall_sources)

    @cached_property
    def network(self):
        network = review_shell(self.original, self.scan, self.seen)
        doors = review_doorways(self.original, self.scene, self.wall_sources)
        k = network["blockers"]
        network["issues"][k:k] = doors["issues"]
        network["blockers"] += doors["blockers"]
        network["approaches"] = doors["approaches"]
        network["joinery"] = self.joinery
        return network

    @cached_property
    def stairs(self):
        return review_stairs(self.original, self.scan, self.assets)

    @cached_property
    def fronts(self):
        return blocked_fronts(self.scene, self.assets)

    def render(self, i):
        s = self.scan
        return render(*self.mesh, s.poses[i], s.K[i], s.width, s.height)

    @cached_property
    def preview_rgba(self):
        return preview_colors(self.full)

    def preview(self, i):
        s = self.scan
        image = render(
            self.full.xyz, self.preview_rgba, self.full.groups, s.poses[i], s.K[i], s.width, s.height
        )[0]
        return jpeg(Image.fromarray(image))

    def check(self, previous=None, *, object_review=False):
        rays = Sightlines(self.full, self.wall_sources)
        if object_review:
            self.object_evidence = ObjectEvidence(self, rays)
            gaps = SurfaceGaps(self.scan)
        crossings = SlabCrossings(self.original)
        s = self.scan
        counts, scores, blockers = Counter(), {}, {}
        for i, valid in enumerate(self.scan.valid):
            n = int(valid.sum())
            if not n:
                continue
            _, depth, owner = render(
                self.full.xyz, self.full.rgba, rays.ids, s.poses[i], s.K[i], s.width, s.height
            )
            hit = valid & (depth > 0) & np.isfinite(depth)
            err = np.subtract(depth, self.scan.z[i], out=np.zeros_like(depth), where=hit)
            near = hit & (err < -0.135)
            matched = int((hit & (np.abs(err) <= 0.135)).sum())
            counts.update(
                valid=n,
                aligned=matched,
                near=int(near.sum()),
                far=int((hit & (err > 0.135)).sum()),
                missed=int((valid & ~hit).sum()),
            )
            scores[i] = round(matched / n, 4)
            blockers[i] = rays.observe(s, i, owner, depth, hit, near)
            if object_review:
                self.object_evidence.observe(i, owner, depth)
                gaps.observe(i, depth)
            crossings.observe(s, i, owner, rays.keys)

        def row(i):
            return dict(frame=i, match=scores[i], front_group=blockers.get(i))

        report = {k: round(v / counts["valid"], 5) for k, v in counts.items() if k != "valid"}
        report["worst"] = [row(i) for i in sorted(scores, key=scores.get)[:6]]
        report["warnings"] = layout_hints(self.scene, self.scan, self.assets)
        report["contacts"] = self.contacts
        report["path"] = self.path
        report["early_hits"] = rays.report(s.eyes)
        report["slab_crossings"] = crossings.report(s.eyes)
        report["comparisons"] = comparisons(s, self.seen, rays, report)
        if object_review:
            self.gaps = gaps.report(self.seen or set())
            report["surface_gaps"] = self.gaps
        report["relations"] = review_relations(self.scene, self.contacts, self.assets, mesh=self.full)
        report["network"] = self.network
        report["stairs"] = self.stairs
        report["fronts"] = self.fronts
        report["shell"] = shell_warnings(self.original, self.scan.eyes)
        if previous:
            drop = {i: previous[i] - s for i, s in scores.items() if s < previous[i] - 0.05}
            report["regressed"] = [row(i) for i in sorted(drop, key=drop.get, reverse=True)[:6]]
        return report, scores
