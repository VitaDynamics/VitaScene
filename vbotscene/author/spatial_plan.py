"""Observation regions for one global reconstruction. No rooms or walls are inferred here."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import ceil

import numpy as np

from .scan import _codes
from .scene_budget import DEFAULT, SceneBudget
from .surface_filter import NEAR_M, _supported

# Planning cells are coarser than the metric voxels used to accept a proposal.
PITCH = 0.5
MAX_REGIONS = 24


def _near_views(survey):
    """Keep corroborated first hits actually measured at close range by this camera."""
    scan = survey.static
    xyz = scan.centers
    usable = survey.plan.layout & (xyz[:, 2] >= -0.25) & (xyz[:, 2] < 2.8)
    views = []
    for i, source in enumerate(scan.cells):
        ids = source[usable[source]]
        ids = ids[np.linalg.norm(xyz[ids] - scan.eyes[i], axis=1) <= NEAR_M]
        # Detached scans may supply masks in addition to the original validity map.
        if not np.array_equal(scan.valid[i], survey.scan.valid[i]) and len(ids):
            y, x = np.nonzero(scan.valid[i])
            keys = np.floor(scan._world(i, x, y) / scan.pitch)
            ids = ids[np.isin(_codes(xyz[ids] // scan.pitch), _codes(keys))]
        views.append(ids)
    confirmed = _supported(views, scan.eyes, len(xyz))
    return [ids[confirmed[ids]] for ids in views], confirmed


def _tiles(xy):
    cells, count = np.unique(np.floor(xy / PITCH).astype(np.int64), axis=0, return_counts=True)
    # Several distinct geometric samples per tile, not a count of repeated frames.
    strong = {tuple(k) for k in cells[count >= 4]}
    return sorted(
        (x, y)
        for x, y in strong
        if any((x + a, y + b) in strong for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)))
    )


def _partition(cells):
    """Split large patches near a narrow cross section. Never rasterize an empty bounding box."""
    parts = [np.arange(len(cells))]
    while len(parts) < MAX_REGIONS:
        ranks = []
        for idx, ids in enumerate(parts):
            span = np.ptp(cells[ids], axis=0) + 1
            load = max(len(ids) * PITCH**2 / 38, span.max() * PITCH / 9)
            if load > 1 and len(ids) >= 32:
                ranks.append((load, idx, int(span.argmax())))
        if not ranks:
            break
        _, idx, axis = max(ranks)
        ids = parts[idx]
        col = cells[ids, axis]
        unique, counts = np.unique(col, return_counts=True)
        left = counts.cumsum()[:-1]
        # Balance work but prefer gaps or a narrow shared seam over a dense surface.
        seam = np.where(np.diff(unique) > 1, 0, counts[:-1] + counts[1:])
        valid = (left >= 12) & (len(ids) - left >= 12)
        if not valid.any():
            break
        score = abs(left / len(ids) - 0.5) + 0.12 * seam / max(1, counts.mean() * 2)
        split = unique[np.argmin(np.where(valid, score, np.inf))]
        parts[idx : idx + 1] = [ids[col <= split], ids[col > split]]
    return parts


@dataclass
class Region:
    id: str
    bounds: list
    tiles: np.ndarray
    frames: list
    neighbors: list


class SpatialPlan:
    """Work regions shared across phases. Citation history stays with each caller."""

    def __init__(self, eyes, directions, regions, budget, metrics, eligible, views=None):
        self.eyes = eyes
        self.directions = directions
        self.regions = regions
        self.budget = budget
        self.metrics = metrics
        self.eligible = eligible
        self.views = views
        self.runs = {}

    @classmethod
    def from_survey(cls, survey):
        scan = survey.static
        views, stable = _near_views(survey)
        ids = np.flatnonzero(stable)
        xy = scan.centers[ids, :2]
        cells = np.asarray(_tiles(np.vstack((xy, survey.xy))), dtype=np.int64).reshape(-1, 2)
        parts = _partition(cells) if len(cells) else []
        owners = {tuple(cells[j]): i for i, part in enumerate(parts) for j in part}
        adjacent = defaultdict(set)
        for (x, y), owner in owners.items():
            for p in ((x + 1, y), (x, y + 1)):
                other = owners.get(p)
                if other is not None and other != owner:
                    adjacent[owner].add(other)
                    adjacent[other].add(owner)
        # Votes belong to the observed surface, not to the camera's own position.
        which = np.full(len(stable), -1, dtype=np.int32)
        which[ids] = [owners.get(tuple(k), -1) for k in np.floor(xy / PITCH).astype(int)]
        votes = np.zeros((len(parts), scan.n), dtype=int)
        for i, view in enumerate(views):
            votes[:, i] = np.bincount(which[view] + 1, minlength=len(parts) + 1)[1:]
        # Low horizontal cells can still have two independent witnesses where fine
        # voxel centres did not coincide. Do not assign the same floor vote twice.
        floor_votes = np.zeros_like(votes)
        for point, pair in zip(survey.xy, survey.floor_refs, strict=True):
            owner = owners.get(tuple(np.floor(point / PITCH).astype(int)))
            if owner is not None:
                floor_votes[owner, pair] += 1
        np.maximum(votes, floor_votes, out=votes)
        regions = []
        names = [f"Z{j + 1:02d}" for j in range(len(parts))]
        for j, part in enumerate(parts):
            points = cells[part]
            bounds = np.r_[points.min(0), points.max(0) + 1] * PITCH
            # Reject incidental grazing observations for a large region.
            row = votes[j]
            ranked = np.argsort(-row, kind="stable")
            frames = ranked[row[ranked] >= max(6, row.max() * 0.05)]
            regions.append(
                Region(
                    names[j],
                    bounds.tolist(),
                    points,
                    frames.tolist(),
                    [names[k] for k in sorted(adjacent[j])],
                )
            )

        area = len(cells) * PITCH**2
        supported = ids[which[ids] >= 0]
        # Dense, tall furniture can need more evidence even on a small footprint.
        raised = ((scan.centers[supported, 2] > 0.18) & (scan.centers[supported, 2] < 2.2)).sum()
        surface = float(raised * scan.pitch**2)
        factor = min(4, max(1, ceil(area / 90), ceil(surface / 180), ceil(len(parts) / 5)))
        limits = SceneBudget.for_factor(factor)
        budget = replace(
            limits,
            photos=min(scan.n, limits.photos),
            opening=min(scan.n, max(2, ceil(scan.n * 0.75)), limits.opening),
        )
        metrics = dict(
            frames=scan.n,
            stable_near_voxels=len(ids),
            supported_xy_m2=area,
            raised_voxel_area_m2=round(surface, 2),
            planning_pitch_m=PITCH,
            near_m=NEAR_M,
            regions=len(parts),
        )
        eligible = np.flatnonzero(scan.valid.any(axis=(1, 2))).tolist()
        return cls(scan.eyes, scan.poses[:, :3, 2], regions, budget, metrics, eligible, views)

    def compare_opening(self, survey, opened):
        """Offline controls separate the effect of more views from regional selection."""
        total = self.metrics["stable_near_voxels"]
        mask = np.zeros(len(survey.static.centers), dtype=bool)

        def measure(frames):
            mask.fill(False)
            for frame in frames:
                mask[self.views[frame]] = True
            status = self.context(set(frames))
            return dict(
                opened=len(frames),
                paired=sum(r["separated_views"] for r in status["regions"]),
                uncovered=status["uncovered"],
                near_coverage=round(int(mask.sum()) / total, 5) if total else None,
            )

        return dict(
            baseline=measure(survey.opening(min(DEFAULT.opening, survey.scan.n))),
            same_count_global=measure(survey.opening(len(opened)) if opened else []),
            adaptive=measure(opened),
        )

    def select(self, preferred, limit):
        """Protect global priorities and reserve independent close views in every observed region."""
        limit = min(limit, self.budget.photos)
        if limit <= 0:
            return []
        eligible = set(self.eligible)
        ranked = list(dict.fromkeys(int(i) for i in preferred if i in eligible))
        chosen = []

        def add(i):
            if len(chosen) >= limit or i in chosen or i not in eligible:
                return False
            if chosen:
                distance = np.linalg.norm(self.eyes[chosen] - self.eyes[i], axis=1)
                facing = self.directions[chosen] @ self.directions[i]
                similar = (distance < 0.18) & (facing > 0.985)
                if np.any(similar):
                    # Small translations near a doorway can still reveal hidden surfaces.
                    if self.views is None:
                        return False
                    covered = np.concatenate([self.views[j] for j in np.asarray(chosen)[similar]])
                    if np.count_nonzero(~np.isin(self.views[i], covered)) < 4:
                        return False
            chosen.append(i)
            return True

        # Do not trade away already covered surfaces for more photos of one partition.
        # De-duplicate stationary video; use the remaining places for missing views first.
        for i in ranked[: DEFAULT.opening]:
            add(i)
        # Scarce regions first. One view can cover several sectors. Never claim
        # two views of a region prove two views of a particular item.
        for need in (1, 2):
            for region in sorted(self.regions, key=lambda r: len(r.frames)):
                existing = [i for i in region.frames if i in chosen]
                if existing and (need == 1 or self._independent(existing)):
                    continue
                for i in region.frames:
                    if existing and not self._independent([*existing, i]):
                        continue
                    if add(i):
                        break
        for i in ranked:
            add(i)
        return sorted(chosen)

    def _independent(self, frames):
        points = self.eyes[frames]
        return bool(len(points) >= 2 and np.any(np.linalg.norm(points[:, None] - points, axis=2) >= 0.2))

    def enable_queries(self, schema):
        """Add region IDs only to this scene's tool definition."""
        if self.regions:
            schema["properties"]["zones"] = dict(
                type="array",
                items=dict(type="string", enum=[r.id for r in self.regions]),
                minItems=1,
                maxItems=len(self.regions),
                description="Open up to two complementary nearby photos per work region. Shares the frame budget.",
            )

    def zone_views(self, zones, seen):
        """Round-robin the first views before spending slots on a second view."""
        regions = {r.id: r for r in self.regions}
        pairs = []
        for zone in dict.fromkeys(zones):
            ranked = regions[zone].frames
            known = [i for i in ranked if i in seen]
            pair = []
            for _ in range(2):
                remaining = [i for i in ranked if i not in seen and i not in pair]
                if not remaining:
                    break
                if known or pair:
                    # Prefer fresh viewpoints over near-duplicate consecutive frames.
                    reference = self.eyes[known + pair]
                    distance = np.linalg.norm(self.eyes[remaining, None] - reference, axis=2).min(1)
                    remaining = [i for i, d in zip(remaining, distance, strict=True) if d >= 0.2]
                if not remaining:
                    break
                pair.append(remaining[0])
            pairs.append(pair)
        return list(dict.fromkeys(p[j] for j in range(2) for p in pairs if j < len(p)))

    def context(self, seen):
        """Only delivered evidence in this particular message history is citable."""
        rows = []
        for r in self.regions:
            opened = [i for i in r.frames if i in seen]
            pending = [i for i in r.frames if i not in seen]
            if opened and not self._independent(opened):
                pending.sort(key=lambda i: not self._independent([*opened, i]))
            rows.append(
                dict(
                    id=r.id,
                    bounds_m=r.bounds,
                    neighbors=r.neighbors,
                    runs=self.runs.get(r.id, []),
                    citable_rgb=opened,
                    inspect_only=pending[:4],
                    separated_views=self._independent(opened),
                )
            )
        return dict(
            units="XY metres [xmin,ymin,xmax,ymax]. Work regions only, NOT rooms, walls or floor limits.",
            metrics=self.metrics,
            regions=rows,
            uncovered=[r["id"] for r in rows if not r["citable_rgb"]],
        )

    def overlay(self, survey, graph, seen):
        """Show actual measured support, trajectory and common boundary runs, never solid zone boxes."""
        from .region_map import draw_regions

        self.runs = {r.id: [] for r in self.regions}
        for run in graph["runs"]:
            a, b = np.minimum(run["a"], run["b"]), np.maximum(run["a"], run["b"])
            for region in self.regions:
                x, y, u, v = region.bounds
                if b[0] >= x - PITCH and b[1] >= y - PITCH and a[0] <= u + PITCH and a[1] <= v + PITCH:
                    self.runs[region.id].append(run["id"])
        return draw_regions(survey, self.regions, graph, PITCH, self.context(seen)["regions"])
