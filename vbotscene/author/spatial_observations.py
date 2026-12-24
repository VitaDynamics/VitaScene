"""Persistent, class-agnostic patches on the scan's measured stable grid.

The grid identifies observed surfaces. IDs never refer to generated mesh slots.
A patch may be one face of an object, a wall, or part of a larger assembly.
"""

from collections import Counter
from itertools import product

import numpy as np

from .observation_coverage import BASELINE, PITCH

PRIMARY_M = 2.5
CONTEXT_M = 4.0
_MIN_SHARED = 6
_NEIGHBOURS = tuple(product((-1, 0, 1), repeat=3))
_STATES = ("unknown", "occluded", "free_conflict", "voxel_shadow", "visible")


class _Occupancy:
    """Dense bool grid in ordinary scans, sorted sparse lookup for large outliers."""

    def __init__(self, cells):
        self.lo = cells.min(axis=0) - 1
        self.shape = cells.max(axis=0) - self.lo + 2
        self.strides = np.array([self.shape[1] * self.shape[2], self.shape[2], 1])
        self.index = np.sort((cells - self.lo) @ self.strides)
        self.mask = None
        if np.prod(self.shape) < 32_000_000:
            self.mask = np.zeros(self.shape, bool)
            self.mask[tuple((cells - self.lo).T)] = True

    def occupied(self, cells):
        v = cells - self.lo
        if self.mask is not None:
            return self.mask[tuple(v.T)]
        keys = v @ self.strides
        ix = np.searchsorted(self.index, keys)
        return self.index[np.minimum(ix, len(self.index) - 1)] == keys

    def blocked(self, eye, xyz):
        """Visit each crossed voxel, excluding endpoint neighbours for quantization."""
        # The target is inside the grid. Walk backwards to stop on grid exit.
        ray = (eye - xyz) / PITCH
        length = np.linalg.norm(ray, axis=1)
        safe = np.where(ray != 0, ray, 1)
        delta = np.where(ray != 0, np.abs(1.0 / safe), np.inf)
        step = np.sign(ray).astype(int)
        cells = np.floor(xyz / PITCH).astype(int)
        plane = cells + (step > 0)
        t = np.where(ray != 0, (plane - xyz / PITCH) / safe, np.inf)
        blocked = np.zeros(len(xyz), bool)
        active = np.flatnonzero(length > 3.0)
        while len(active):
            times = t[active]
            entry = times.min(axis=1)
            move = times <= entry[:, None] + 1e-10
            cells[active] += step[active] * move
            t[active] += np.where(move, delta[active], 0)
            ok = (entry * length[active] < length[active] - 1.0) & (
                (cells[active] >= self.lo) & (cells[active] < self.lo + self.shape)
            ).all(axis=1)
            active = active[ok]
            # An adjacent voxel along the same physical face is not a foreground object.
            interior = active[entry[ok] * length[active] > 1.5]
            blocked[interior] = self.occupied(cells[interior])
            active = active[~blocked[active]]
        return blocked


def _patches(occ, cells, candidates):
    """Grow locally planar components. Limit each tangent extent to 19 cells."""
    xyz = cells[candidates]
    # Estimate principal face from spatial neighbours, independent of camera count.
    density = np.zeros((len(xyz), 3), dtype=int)
    neighbours = []
    for axis in range(3):
        offsets = [d for d in _NEIGHBOURS if not d[axis] and any(d)]
        neighbours.append(offsets)
        for offset in offsets:
            density[:, axis] += occ.occupied(xyz + offset)
    lookup = {tuple(row): i for i, row in enumerate(xyz.tolist())}
    normals = density.argmax(axis=1).tolist()
    filled = density.max(axis=1)
    for j in np.argsort(-filled, kind="stable"):
        seed = tuple(xyz[j].tolist())
        if seed not in lookup:
            continue
        axis = normals[j]
        group = [lookup.pop(seed)]
        stack = [seed]
        # Stay on the same face across a small depth step. Don't turn corners.
        a, b = (axis + 1) % 3, (axis + 2) % 3
        offsets = neighbours[axis] + [d for d in _NEIGHBOURS if d[axis] and not d[a] and not d[b]]
        while stack:
            x, y, z = stack.pop()
            for dx, dy, dz in offsets:
                p = (x + dx, y + dy, z + dz)
                i = lookup.get(p)
                if i is None or abs(p[a] - seed[a]) > 9 or abs(p[b] - seed[b]) > 9:
                    continue
                if p[axis] != seed[axis] and (abs(p[axis] - seed[axis]) > 1 or normals[i] != axis):
                    continue
                group.append(lookup.pop(p))
                stack.append(p)
        if len(group) >= _MIN_SHARED:
            yield candidates[group], axis


def _project(scan, occ, i, points):
    """Classify patch samples in one camera. No valid measured depth means unknown."""
    offset = points - scan.eyes[i]
    distance = np.linalg.norm(offset, axis=1)
    uvw = offset @ (scan.K[i] @ np.linalg.inv(scan.poses[i, :3, :3])).T
    u, v, z = uvw.T
    in_frame = (
        (distance <= CONTEXT_M)
        & (z > 0)
        & (u >= -0.5 * z)
        & (u < (scan.width - 0.5) * z)
        & (v >= -0.5 * z)
        & (v < (scan.height - 0.5) * z)
    )
    at = np.flatnonzero(in_frame)
    u, v = np.floor(uvw[at, :2] / z[at, None] + 0.5).astype(int).T
    delta = scan.z[i, v, u] - z[at]
    # At oblique angles axial depth can be much shorter than range. Keep both bounded.
    tol = np.minimum(0.09, 0.04 + 0.015 * z[at])
    ok = scan.valid[i, v, u]
    states = np.zeros(len(at), dtype="u1")
    states[ok & (delta < -tol)] = 1
    states[ok & (delta > tol)] = 2
    consistent = np.flatnonzero(ok & (abs(delta) <= tol))
    if len(consistent):
        blocked = occ.blocked(scan.eyes[i], points[at[consistent]])
        states[consistent] = np.where(blocked, 3, 4)
    return at, states


def _view(scan, coverage, frame, rows, ranges):
    """Use observed pixel locations in verified cells. Context cannot validate a pair."""
    cells = coverage.ids[rows]
    near = ranges[rows] <= PRIMARY_M
    primary = len(np.unique(cells[near])) >= 3 and int(near.sum()) >= 5
    if primary:
        rows = rows[near]
    uv = coverage.uv[rows] * coverage.step
    ids = np.unique(coverage.ids[rows])
    if len(ids) < 3 or len(rows) < 5:
        return
    pad = max(1, coverage.step // 2)
    lo = np.maximum(0, uv.min(axis=0) - pad)
    hi = np.minimum([scan.width, scan.height], uv.max(axis=0) + pad + 1)
    width, height = hi - lo
    if min(width, height) < 3:
        return
    distance = float(np.median(ranges[rows]))
    area = min(int(width * height), len(uv) * coverage.step**2)
    midpoint = np.median(uv, axis=0)
    center = uv[np.square(uv - midpoint).sum(axis=1).argmin()]
    return (
        dict(
            frame=frame,
            box=[*lo.tolist(), *hi.tolist()],
            uv=center.tolist(),
            pixels=area,
            samples=len(rows),
            distance_m=round(distance, 4),
            primary=primary,
            cells=len(ids),
        ),
        rows,
        frozenset(ids.tolist()),
    )


class SpatialObservations:
    """One per calibrated scan. Neither image choice nor edits change the patch IDs."""

    def __init__(self, scan, coverage):
        self.scan, self.coverage = scan, coverage
        self.records, self.indices = {}, {}
        self._rows, self._pairs = {}, {}
        self._checks = Counter()
        self._scores = np.zeros((scan.n, 0))
        if not len(coverage.centers):
            return
        cells = np.floor(coverage.centers / PITCH).astype(int)
        occ = _Occupancy(cells)
        ranges = np.linalg.norm(coverage.points - scan.eyes[coverage.frames], axis=1)
        candidate = np.zeros(len(cells), bool)
        candidate[coverage.ids[ranges <= CONTEXT_M]] = True
        # Exclude the ground slab. Keep doors, low furniture and visible upper surfaces.
        z = coverage.centers[:, 2]
        candidate &= (z >= 0.12) & (z <= max(2.40, scan.eyes[:, 2].max() + 1.75))
        groups = list(_patches(occ, cells, np.flatnonzero(candidate)))
        if not groups:
            return
        # Pick an actual measured point nearest the cell centre. A voxel centroid
        # at an occlusion edge may float in front of the measured surface.
        error = np.square(coverage.points - coverage.centers[coverage.ids]).sum(axis=1)
        best = np.full(len(cells), np.inf)
        np.minimum.at(best, coverage.ids, error)
        closest = np.flatnonzero(error == best[coverage.ids])
        source = np.full(len(cells), len(error), dtype=int)
        np.minimum.at(source, coverage.ids[closest], closest)
        points = coverage.points[source]
        patch = np.full(len(cells), -1, dtype=int)
        for j, (ids, _) in enumerate(groups):
            patch[ids] = j
        views = [[] for _ in groups]
        counts = np.zeros((len(groups), len(_STATES)), dtype=int)
        ix = np.flatnonzero(patch >= 0)
        visible = np.zeros(len(cells), bool)
        for i, span in enumerate(coverage.slices):
            nearby = ix[np.square(points[ix] - scan.eyes[i]).sum(axis=1) <= CONTEXT_M**2]
            at, states = _project(scan, occ, i, points[nearby])
            at = nearby[at]
            np.add.at(counts, (patch[at], states), 1)
            visible[:] = False
            visible[at[states == 4]] = True
            rows = np.flatnonzero(visible[coverage.ids[span]] & (ranges[span] <= CONTEXT_M)) + span.start
            if not len(rows):
                continue
            group_ids = patch[coverage.ids[rows]]
            order = np.argsort(group_ids, kind="stable")
            js, starts, sizes = np.unique(group_ids[order], return_index=True, return_counts=True)
            for j, start, size in zip(js, starts, sizes, strict=True):
                if size < 5:
                    continue
                result = _view(scan, coverage, i, rows[order[start : start + size]], ranges)
                if result:
                    views[j].append(result)
        self._checks.update(dict(zip(_STATES, counts.sum(axis=0).tolist(), strict=True)))
        for j, (ids, axis) in enumerate(groups):
            if views[j]:
                self._record(ids, axis, counts[j], views[j])
        self._scores = np.zeros((scan.n, len(self.records)))
        for j, rec in enumerate(self.records.values()):
            for view in rec["views"]:
                self._scores[view["frame"], j] = self._weight(view, rec["cells"])

    def _weight(self, view, size):
        footprint = min(1.0, view["pixels"] / (self.scan.width * self.scan.height * 0.035))
        distance = max(1, view["distance_m"] / 1.8)
        weight = np.sqrt(footprint * view["cells"] / size) / distance
        return float(weight * (1.0 if view["primary"] else 0.12))

    def _record(self, ids, axis, counts, views):
        aid = f"A{len(self.records) + 1:03d}"
        self.indices[aid] = ids
        xyz = self.coverage.centers[ids]
        center = xyz[np.square(xyz - np.median(xyz, axis=0)).sum(axis=1).argmin()]
        lo, hi = xyz.min(0) - PITCH / 2, xyz.max(0) + PITCH / 2
        ranked = sorted(views, key=lambda r: -self._weight(r[0], len(ids)))
        for row, samples, _ in ranked:
            self._rows[aid, row["frame"]] = samples
        # Rank independent views on the same subregion, not disjoint sides of a broad patch.
        pairs = []
        near = [r for r in ranked if r[0]["primary"]]
        for j, (a, _, first) in enumerate(near):
            i = a["frame"]
            for b, _, second in near[:j]:
                k = b["frame"]
                shared = len(first & second)
                if shared < max(_MIN_SHARED, 0.15 * min(len(first), len(second))):
                    continue
                distance = np.linalg.norm(self.scan.eyes[i] - self.scan.eyes[k])
                if distance < BASELINE:
                    continue
                weight = min(self._weight(a, len(ids)), self._weight(b, len(ids)))
                pairs.append((weight * np.sqrt(shared) * min(1.0, distance / 0.4), k, i))
        pairs.sort(reverse=True)
        self._pairs[aid] = [(k, i) for _, k, i in pairs]
        pair = self.pair(aid)
        ordered = sorted(ranked, key=lambda r: (r[0]["frame"] not in pair, not r[0]["primary"]))
        self.records[aid] = dict(
            id=aid,
            center_m=center.round(4).tolist(),
            bounds_m=np.r_[lo, hi].round(4).tolist(),
            cells=len(ids),
            axis="xyz"[axis],
            status="paired" if pair else "single_view" if near else "context_only",
            pair=pair,
            views=[r[0] for r in ordered],
            checks=dict(zip(_STATES, counts.tolist(), strict=True)),
        )

    def samples(self, aid, frame):
        """Verified, ordered (u,v) samples at original RGB coordinates."""
        rows = self.sample_indices(aid, frame)
        return self.coverage.uv[rows] * self.coverage.step

    def sample_indices(self, aid, frame):
        """Rows in Coverage.points with verified visibility in this camera."""
        rows = self._rows.get((aid, frame))
        return rows.copy() if rows is not None else np.empty(0, dtype=int)

    def pair(self, aid, seen=None):
        """Return two independent primary frames, or no pair for a weak anchor."""
        available = None if seen is None else set(seen)
        for i, j in self._pairs.get(aid, ()):
            if available is None or (i in available and j in available):
                return [i, j]
        return []

    def supplement(self, seen, limit, focus=None):
        """Choose missing near views by extra independent pairs per new camera.

        Ranking uses the already validated overlaps. No photo is opened here.
        A patch with no independent pair remains weak at any photo budget.
        """
        seen = set(seen)
        aids = set(self._pairs if focus is None else focus)
        chosen = []
        while len(chosen) < limit:
            single, both = {}, {}
            for aid in aids:
                if self.pair(aid, seen):
                    continue
                for i, j in self._pairs.get(aid, ()):
                    if i in seen or j in seen:
                        single.setdefault(j if i in seen else i, set()).add(aid)
                    elif len(chosen) + 1 < limit:
                        both.setdefault(tuple(sorted((i, j))), set()).add(aid)
            scores = [(len(ids), len(ids), (i,)) for i, ids in single.items()]
            for (i, j), ids in both.items():
                gain = len(ids | single.get(i, set()) | single.get(j, set()))
                scores.append((gain / 2, gain, (i, j)))
            if not scores:
                break
            frames = max(scores)[2]
            seen.update(frames)
            chosen.extend(frames)
        return chosen

    def choose(self, limit, seen=()):
        """Spend a bounded photo budget on useful nearby views and their independent mates."""
        seen = set(seen)
        available = self.scan.valid.any(axis=(1, 2))
        available[list(seen)] = False
        chosen = []
        mass = np.array([min(r["cells"], 140) ** 0.5 for r in self.records.values()])
        covered = np.zeros(len(mass))
        diversity = np.ones(self.scan.n)
        mates = np.zeros_like(self._scores)
        paired = np.zeros(len(mass), bool)
        edges = {}
        for j, pairs in enumerate(self._pairs.values()):
            for a, b in pairs:
                edges.setdefault(a, []).append((b, j))
                edges.setdefault(b, []).append((a, j))

        def add(i):
            available[i] = False
            np.maximum(covered, self._scores[i], out=covered)
            for k, j in edges.get(i, ()):
                if paired[j]:
                    continue
                if k in seen:
                    paired[j] = True
                    mates[:, j] = 0
                else:
                    mates[k, j] = self._scores[k, j]
            shift = np.linalg.norm(self.scan.eyes - self.scan.eyes[i], axis=1) / 4
            change = 1 - self.scan.poses[:, :3, 2] @ self.scan.poses[i, :3, 2]
            np.minimum(diversity, shift + change, out=diversity)

        for i in sorted(seen):
            add(i)
        while len(chosen) < limit and available.any():
            novel = np.maximum(0, self._scores - covered) @ mass
            pair = mates @ mass
            gain = novel + (1.8 if len(chosen) % 2 else 0.65) * pair
            score = gain + 0.15 * max(1.0, gain.max()) * diversity
            i = int(np.argmax(np.where(available, score, -np.inf)))
            seen.add(i)
            add(i)
            chosen.append(i)
        return chosen

    def overview(self):
        return dict(
            anchors=len(self.records),
            cells=sum(map(len, self.indices.values())),
            pitch_m=PITCH,
            primary_m=PRIMARY_M,
            context_m=CONTEXT_M,
            baseline_m=BASELINE,
            min_pair_cells=_MIN_SHARED,
            status=dict(Counter(r["status"] for r in self.records.values())),
            checks=dict(self._checks),
        )
