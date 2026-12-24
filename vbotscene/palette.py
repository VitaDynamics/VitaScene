"""Resolve one design palette and verify exceptions on the full-height mesh."""

import re
from collections import Counter, defaultdict

import numpy as np

from .appearance import apply_palette, paint, resolve_palette
from .finishes import fixed_swatch, surface
from .geometry import linear

PALETTE_KEYS = ("wall", "wood", "fabric", "metal", "accent")


def validate_palette(palette):
    if not isinstance(palette, dict) or set(palette) != set(PALETTE_KEYS):
        raise ValueError(f"Expected scene palette with {', '.join(PALETTE_KEYS)}")
    for name, value in palette.items():
        if not isinstance(value, str) or not re.fullmatch("#[0-9a-fA-F]{6}", value):
            raise ValueError(f"Expected #RRGGBB for scene palette {name}")
    return {name: palette[name].upper() for name in PALETTE_KEYS}


def validate_feature_walls(claims, seen):
    """Keep citations attached to the original box and a single layout version."""
    result = []
    keys = set()
    versions = set()
    for claim in claims:
        if not isinstance(claim, dict) or set(claim) != {"key", "frames", "color", "version"}:
            raise ValueError("Expected a feature wall key, color, version and cited frames")
        key, frames, color, v = (claim[k] for k in ("key", "frames", "color", "version"))
        if (
            not isinstance(key, str)
            or not re.fullmatch(r"[^/]+/boxes/(0|[1-9][0-9]*)", key)
            or key in keys
        ):
            raise ValueError("Use one distinct original key per painted wall")
        if not isinstance(color, str) or not re.fullmatch("#[0-9a-fA-F]{6}", color):
            raise ValueError("Expected a wall paint color in #RRGGBB")
        if type(v) is not int or v < 0 or (versions and v not in versions):
            raise ValueError("Cite one layout version for all feature walls")
        if (
            not isinstance(frames, list)
            or not 2 <= len(frames) <= 6
            or any(type(i) is not int or i not in seen for i in frames)
            or len(set(frames)) != len(frames)
        ):
            raise ValueError("Cite distinct observed RGB frames for the painted surface")
        keys.add(key)
        versions.add(v)
        result.append(dict(claim, color=color.upper()))
    return result


class Evidence:
    """Depth agreement across all views and spatial extent of the accepted RGB votes."""

    def __init__(self, mesh, wall_sources=None):
        self.counts = np.zeros((3, len(mesh.parts)), dtype=np.int64)
        self.lows = np.full(len(mesh.parts), np.inf)
        highs = np.full(len(mesh.parts), -np.inf)
        np.minimum.at(self.lows, mesh.ids, mesh.xyz[:, :, 2].min(1))
        np.maximum.at(highs, mesh.ids, mesh.xyz[:, :, 2].max(1))
        self.heights = highs - self.lows
        self.patches = {}
        self.broad = set()
        # Check horizontal coverage against the uncut source. A tall but
        # narrow return beside a door cannot authorize paint across the room.
        walls = defaultdict(list)
        for i, part in enumerate(mesh.parts):
            if part["role"] == "wall":
                key = part["component"]
                walls[(wall_sources or {}).get(key, key)].append(i)
        self.spans = {}
        xy = mesh.xyz[:, :, :2]
        lo = np.full((len(mesh.parts), 2), np.inf)
        hi = np.full_like(lo, -np.inf)
        np.minimum.at(lo, mesh.ids, xy.min(1))
        np.maximum.at(hi, mesh.ids, xy.max(1))
        for slots in walls.values():
            lower = lo[slots].min(0)
            width = hi[slots].max(0) - lower
            axis = int(width.argmax())
            for i in slots:
                self.spans[i] = axis, lower[axis], width[axis]

    def observe(self, interior, consistent, early):
        self.counts += np.stack([interior, consistent, early])

    def patch(self, slot, frame, world_z, *, world_xy=None):
        # Use the same precise, non-grazing samples as the colour estimator.
        t = (world_z - self.lows[slot]) / max(self.heights[slot], 1e-6)
        v = np.clip((t * 8).astype(int), 0, 7)
        self.patches[slot, frame] = np.bincount(v, minlength=8)
        if slot in self.spans and world_xy is not None and len(v) >= 100:
            axis, start, width = self.spans[slot]
            u = np.clip(((world_xy[:, axis] - start) * 8 / max(width, 1e-6)).astype(int), 0, 7)
            grid = np.bincount(8 * v + u, minlength=64).reshape(8, 8)
            supported = grid >= max(3, len(v) * 0.003)
            if supported.any(0).sum() >= 4 and supported.any(1).sum() >= 4 and supported.sum() >= 12:
                self.broad.add((slot, frame))

    def assess(self, slot, raw, eyes):
        interior, strict, early = map(int, self.counts[:, slot])
        coverage = strict / max(1, interior)
        conflict = early / max(1, interior)
        bins = np.zeros(8, dtype=int)
        views = []
        broad = []
        for i in raw.get("supporting_frames", []):
            counts = self.patches.get((slot, i))
            if counts is None or counts.sum() < 12:
                continue
            bins += counts
            if (slot, i) in self.broad:
                broad.append(i)
            if all(np.linalg.norm(eyes[i] - eyes[j]) >= 0.20 for j in views):
                views.append(i)
        occupied = int((bins >= max(6, bins.sum() * 0.025)).sum())
        if raw["mode"] != "multi":
            reason = "no_multiview_vote"
        elif conflict >= 0.50:
            reason = "free_space_conflict"
        elif len(views) < 2 or bins.sum() < 80:
            reason = "insufficient_independent_support"
        elif self.heights[slot] >= 0.60 and occupied < 3:
            reason = "local_height_patch"
        elif raw["spread"] > 28:
            reason = "inconsistent_rgb"
        elif coverage < 0.10:
            # Repeated views of a displaced object may still agree on a finish.
            # Require wide support and restrict any transfer to its own set.
            local = (
                coverage >= 0.05
                and conflict < 0.25
                and len(views) >= 3
                and bins.sum() >= 400
                and raw["spread"] <= 15
            )
            reason = "local_consensus" if local else "low_depth_coverage"
        else:
            reason = "measured"
        return dict(
            reason=reason,
            interior_px=interior,
            strict_px=strict,
            coverage=round(coverage, 5),
            free_space_conflict=round(conflict, 5),
            independent_views=views,
            broad_frames=broad,
            height_coverage=occupied,
            height_m=round(float(self.heights[slot]), 4),
            height_histogram=bins.tolist(),
        )


def _lab(rgb):
    # CIE Lab, D65 reference white. Compare finishes without averaging distinct hues.
    xyz = np.array(
        [[0.41246, 0.35758, 0.18044], [0.21267, 0.71515, 0.07218], [0.01933, 0.11919, 0.95030]]
    ) @ linear(rgb)
    v = xyz / [0.95047, 1.0, 1.08883]
    x, y, z = np.where(v > (6 / 29) ** 3, np.cbrt(v), v * (29 / 6) ** 2 / 3 + 4 / 29)
    return np.array([116 * y - 16, 500 * (x - y), 200 * (y - z)])


def _confirm_paint(claim, pieces, records, eyes):
    """A proposal must describe paint on the actual wall, across the cited views.

    A single coherent, broad fragment can support all pieces of an uncut wall.
    A contradictory well-observed piece vetoes the exception.
    """
    target = list(bytes.fromhex(claim["color"][1:]))
    tone = _lab(target)
    if tone[0] < 30 or np.linalg.norm(tone[1:]) < 12:
        return None, "weak_paint_color"
    cited = set(claim["frames"])
    verified = []
    for key in pieces:
        entry = records[key]
        stats, sample = entry["evidence"], entry["raw"]
        if (
            stats["reason"] != "measured"
            or stats["coverage"] < 0.30
            or stats["free_space_conflict"] > 0.10
        ):
            continue
        if sample["spread"] > 14:
            continue
        if np.linalg.norm(tone - _lab(sample["rgb"])) > 18:
            return None, "conflicting_surface"
        if stats["height_m"] < 0.60 or stats["height_coverage"] < 4:
            continue
        # Cited views can differ from the first representatives that survived
        # greedy baseline sampling. Require real patch evidence in those views.
        valid = [i for i in stats["broad_frames"] if i in cited]
        if len(valid) < 2:
            continue
        points = eyes[valid]
        if np.linalg.norm(points[:, None] - points, axis=-1).max() >= 0.25:
            verified = valid
    if not verified:
        return None, "insufficient_wall_evidence"
    return paint(claim["color"], source=claim["key"], frames=verified), "confirmed"


def harmonize(mesh, raw, evidence, eyes, palette, wall_sources=None, *, feature_walls=()):
    """Resolve the whole home once, before either the horizontal or detail cut."""
    requested = validate_palette(palette)
    resolved = resolve_palette(requested)
    records, result = {}, {}
    by_wall = defaultdict(list)
    for i, part in enumerate(mesh.parts):
        key = part["key"]
        sample = raw.get(key, dict(mode="original", rgb=part["color"]))
        stats = evidence.assess(i, sample, eyes)
        choice = apply_palette(part, resolved)
        source = {
            "scene": "scene_palette",
            "original": "protected" if fixed_swatch(part) else "authored",
        }.get(choice["mode"], choice["mode"])
        result[key] = choice
        record = records[key] = dict(
            role=part["role"],
            authored=part["color"],
            raw=sample,
            evidence=stats,
            surface=surface(part),
            source=source,
        )
        if choice["mode"] == "wall_white":
            component = part["component"]
            wall = (wall_sources or {}).get(component, component)
            by_wall[wall].append(key)
            record["wall_source"] = wall

    checks = {}
    for claim in feature_walls:
        wall = claim["key"]
        if wall not in by_wall or wall in checks:
            raise ValueError("Feature walls must reference distinct original wall boxes")
        choice, reason = _confirm_paint(claim, by_wall[wall], records, eyes)
        checks[wall] = dict(reason=reason, requested=claim)
        if choice:
            for key in by_wall[wall]:
                result[key] = choice
                records[key]["source"] = "feature_wall"

    for key, record in records.items():
        record["final"] = result[key]
    summary = dict(
        total=len(records),
        changed=sum(r["raw"]["rgb"] != r["final"]["rgb"] for r in records.values()),
        sources=dict(Counter(r["source"] for r in records.values())),
        original_walls=len(by_wall),
        feature_walls=sum(check["reason"] == "confirmed" for check in checks.values()),
    )
    return result, dict(
        palette=requested,
        resolved_palette=resolved,
        wall_checks=checks,
        summary=summary,
        materials=records,
    )
