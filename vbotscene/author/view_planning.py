"""Rank calibrated observations. No scene labels, RGB uploads or layout edits."""

import numpy as np

from .surface_filter import SurfaceFilter, _supported


def _ray_samples(scan, i):
    """Sparse samples *before* each first hit. Depth is camera Z, not range."""
    step = max(1, scan.width // 40)
    off = step // 2
    v, u = np.nonzero(scan.valid[i, off::step, off::step])
    x, y = u * step + off, v * step + off
    rays = np.c_[x, y, np.ones(len(x))] @ scan.unproject[i].T
    norm = np.linalg.norm(rays, axis=1)
    distance = scan.z[i, y, x] * norm
    # Leave room for quantisation and depth noise. Cap work on invalid far returns.
    stop = distance - np.maximum(2 * scan.pitch, distance * 0.05)
    steps = np.arange(scan.pitch, min(8.0, stop.max(initial=0.0)), scan.pitch)
    a, b = np.nonzero(steps[None] < stop[:, None])
    return scan.eyes[i] + rays[a] * (steps[b] / norm[a])[:, None]


def _grid(scan):
    """Index traversed cells separately. No evidence behind a hit or at a missing depth."""
    p = scan.pitch
    lo = np.floor(np.minimum(scan.centers.min(0), scan.eyes.min(0)) / p).astype(int) - 1
    shape = np.floor(np.maximum(scan.centers.max(0), scan.eyes.max(0)) / p).astype(int) - lo + 2

    def keys(points):
        return np.ravel_multi_index((np.floor(points / p).astype(int) - lo).T, shape)

    views = [np.unique(keys(_ray_samples(scan, i))) for i in range(scan.n)]
    codes, inv = np.unique(np.concatenate(views), return_inverse=True)
    paths = np.split(inv.ravel().astype(np.int32), np.cumsum(list(map(len, views)))[:-1])
    confirmed = _supported(paths, scan.eyes, len(codes))
    _, surface, through = np.intersect1d(
        keys(scan.centers), codes, assume_unique=True, return_indices=True
    )
    disputed = np.zeros(len(scan.centers), dtype=bool)
    disputed[surface] = confirmed[through]
    confirmed[through] = False
    centers = (np.array(np.unravel_index(codes, shape)).T + lo + 0.5) * p
    return paths, centers, confirmed, disputed


def _opening(scan, i):
    """Find two vertical near edges flanking a farther region. This is a view cue only."""
    if scan.width < 32 or scan.height < 12:
        return None
    # Compare patches across the same image rows. Invalid pixels never count as free.
    u = np.linspace(0, scan.width - 1, min(80, scan.width)).round().astype(int)
    v = np.linspace(0.16, 0.66, 15) * (scan.height - 1)
    v = v.round().astype(int)
    good = scan.valid[i, v[:, None], u]
    z = np.where(good, scan.z[i, v[:, None], u], 0.0)
    k = max(1, len(u) // 32)
    left, right = z[:, : -2 * k], z[:, 2 * k :]
    valid = good[:, : -2 * k] & good[:, 2 * k :]
    jump = (right - left) / np.maximum(0.6, np.minimum(left, right))
    up = valid & (right - left > 0.50) & (jump > 0.45)
    down = valid & (left - right > 0.50) & (jump < -0.45)
    a, b = np.meshgrid(np.flatnonzero(up.mean(0) >= 0.4), np.flatnonzero(down.mean(0) >= 0.4))
    keep = (b - a >= len(u) * 0.12) & (b - a <= len(u) * 0.78)
    a, b = a[keep], b[keep]
    if not len(a):
        return None
    mid = (a + b) // 2 + k
    sides = np.maximum(left[:, a], right[:, b])
    coherent = up[:, a] & down[:, b] & good[:, mid] & (z[:, mid] > sides + 0.45)
    central = 1 - np.abs(u[mid] / scan.width - 0.5)
    contrast = np.clip(np.minimum(jump[:, a], -jump[:, b]), 0.0, 1.0)
    quality = (coherent * (0.6 + 0.4 * contrast)).mean(0) * central
    j = quality.argmax()
    if quality[j] < 0.30:
        return None
    x = np.array([u[a[j]], u[b[j] + 2 * k]])
    depths = np.median(z[coherent[:, j]][:, [a[j], b[j] + 2 * k]], axis=0)
    rays = np.c_[x, np.full(2, v[len(v) // 2]), np.ones(2)] @ scan.unproject[i].T
    edge_xyz = scan.eyes[i] + rays * depths[:, None]
    return dict(
        frame=i,
        score=round(float(quality[j]), 3),
        flank_u=x.tolist(),
        near_xy_m=edge_xyz[:, :2].round(2).tolist(),
    )


def _crossings(eyes, edges):
    """Test short trajectory segments in XY. Crossing does not certify a door."""
    a, b = np.array(edges)
    tangent = b - a
    if np.linalg.norm(tangent) < 0.1:
        return 0
    normal = np.array([-tangent[1], tangent[0]])
    side = (eyes[:, :2] - a) @ normal
    short = np.linalg.norm(np.diff(eyes, axis=0), axis=1) <= 0.4
    cross = short & ((side[:-1] < 0) != (side[1:] < 0))
    t = side[:-1][cross] / (side[:-1][cross] - side[1:][cross])
    along = (eyes[:, :2] - a) @ tangent / (tangent @ tangent)
    at = along[:-1][cross] * (1 - t) + along[1:][cross] * t
    return int(((at > 0) & (at < 1)).sum())


class ViewPlan:
    def __init__(self, scan):
        self.scan = scan
        self.paths, self.centers, self.clear, self.disputed = _grid(scan)
        self.stable = _supported(scan.cells, scan.eyes, len(scan.centers)) & ~self.disputed
        # Keep scores, ray traversal and original measurements on the fixed grid.
        # Only the working geometry used to propose a layout is filtered.
        self.surfaces = SurfaceFilter(scan, self.stable)
        self.cues = [cue for i in range(scan.n) if (cue := _opening(scan, i))]
        for cue in self.cues:
            cue["crossings"] = _crossings(scan.eyes, cue["near_xy_m"])

    @property
    def layout(self):
        return self.stable & self.surfaces.usable

    def _reverse(self, cue):
        """Look through the same segment from the opposite side, testing axial depth."""
        s = self.scan
        i = cue["frame"]
        a, b = np.array(cue["near_xy_m"])
        normal = np.array([a[1] - b[1], b[0] - a[0]])
        length = np.linalg.norm(normal)
        if not 0.35 <= length <= 2.5:
            return None
        side = (s.eyes[:, :2] - a) @ (normal / length)
        if abs(side[i]) < 0.12:
            return None
        # Sample a vertical rectangle inside the two *putative* sides. A frame
        # gets credit only for projections in front of a farther measured hit.
        x, z = np.meshgrid(np.linspace(0.12, 0.88, 9), np.linspace(-0.15, 0.65, 7))
        points = np.c_[a + x.ravel()[:, None] * (b - a), z.ravel() + s.eyes[i, 2]]
        facing = s.poses[:, :3, 2] @ s.poses[i, :3, 2]
        ids = np.flatnonzero(
            (np.sign(side[i]) * side < -0.12)
            & (facing < 0)
            & (np.linalg.norm(s.eyes[:, :2] - (a + b) / 2, axis=1) < 4)
        )
        if not len(ids):
            return None
        camera = (points - s.eyes[ids, None]) @ s.poses[ids, :3, :3]
        depth = camera[:, :, 2]
        uv = (camera @ s.K[ids].transpose(0, 2, 1))[:, :, :2] / np.maximum(depth[:, :, None], 0.05)
        u, v = np.rint(uv).astype(int).transpose(2, 0, 1)
        visible = (depth > 0.05) & (u >= 0) & (u < s.width) & (v >= 0) & (v < s.height)
        rows, cols = np.nonzero(visible)
        pix = (ids[rows], v[rows, cols], u[rows, cols])
        visible[rows, cols] = s.valid[pix] & (s.z[pix] > depth[rows, cols] + 0.20)
        weight = 1 - 0.6 * np.abs(u / s.width - 0.5)
        # Favour close views and centred evidence while retaining some context.
        score = (weight * visible).mean(1) / (1 + np.maximum(depth.mean(1), 0) / 2)
        j = score.argmax()
        if score[j] < 0.15:
            return None
        return dict(frame=int(ids[j]), opposite_of=i, samples_past=int(visible[j].sum()))

    def _lower(self, seen, budget):
        """Seek two views of each major patch below a reliable ground estimate."""
        s = self.scan
        ground = getattr(s, "ground", {})
        if not ground.get("applied") or ground.get("spread_m") is None:
            return []
        low = self.layout & (s.centers[:, 2] < -max(0.2, 3 * ground["spread_m"]))
        for i in seen:
            low[s.cells[i]] = False
        choices = []
        for _ in range(min(2, budget)):
            if not low.any():
                break
            counts = [int(low[c].sum()) for c in s.cells]
            i = int(np.argmax(counts))
            if counts[i] < 24:
                break
            choices.append(dict(frame=i, reason="below_floor", new_lower_cells=counts[i]))
            # A second view of the same return helps distinguish the lower
            # surface from a reflection. It need not add any new cells.
            if len(choices) < budget:
                patch = np.zeros_like(low)
                patch[s.cells[i]] = low[s.cells[i]]
                far = np.linalg.norm(s.eyes - s.eyes[i], axis=1) >= 0.20
                overlap = [int(patch[c].sum()) if far[j] else 0 for j, c in enumerate(s.cells)]
                j = int(np.argmax(overlap))
                if overlap[j] >= 12:
                    choices.append(dict(frame=j, reason="lower_check", paired_with=i))
                    low[s.cells[j]] = False
            low[s.cells[i]] = False
            if len(choices) >= budget:
                break
        return choices

    def _edges(self, seen, budget):
        """Deduplicate the same sightline, leaving room for the reverse view."""
        selected = self._lower(seen, budget)
        covered = set(seen) | {p["frame"] for p in selected}
        groups = []

        def priority(cue):
            return cue["score"] * (1.25 if cue["crossings"] else 1.0)

        for cue in sorted(self.cues, key=priority, reverse=True):
            if len(selected) >= budget:
                break
            if cue["score"] < 0.50:
                continue
            i = cue["frame"]
            center = np.mean(cue["near_xy_m"], axis=0)
            forward = self.scan.poses[i, :3, 2]
            if any(np.linalg.norm(center - p) < 0.65 and forward @ d > 0.45 for p, d in groups):
                continue
            groups.append((center, forward))
            if i not in covered:
                selected.append(dict(cue, reason="depth_edges"))
                covered.add(i)
            if len(selected) < budget:
                reverse = self._reverse(cue)
                if reverse and reverse["frame"] not in covered:
                    selected.append(dict(reverse, reason="reverse"))
                    covered.add(reverse["frame"])
        return selected

    def _conflicts(self, seen, audit, budget):
        """Cover distinct problem components before repeated views of the same one."""
        selected = []
        covered = set(seen)
        reviewed = set()
        for kind in ("slab_crossings", "early_hits"):
            for problem in audit.get(kind, ()):
                key = problem["key"]
                if key in reviewed or len(selected) >= budget:
                    continue
                for probe in problem["examples"]:
                    i = probe["frame"]
                    if i not in covered:
                        selected.append(dict(frame=i, reason=kind, key=key))
                        covered.add(i)
                        reviewed.add(key)
                        break
        return selected

    def suggest(self, seen, limit, scores=None, audit=None):
        """Return candidate IDs only. The author decides which images to request."""
        s = self.scan
        limit = min(limit, s.n - len(seen))
        if limit <= 0:
            return []
        proposals = []
        if audit:
            from .residuals import gap_frames

            for gap in audit.get("surface_gaps", ()):
                if len(proposals) >= min(2, limit):
                    break
                known = seen | {p["frame"] for p in proposals}
                first = next((i for i in gap_frames(gap) if i not in known), None)
                if first is not None:
                    proposals.append(dict(frame=first, reason="surface_gap", xyz_m=gap["xyz_m"]))
        remaining = limit - len(proposals)
        if remaining:
            proposals.extend(self._edges(seen | {p["frame"] for p in proposals}, (remaining + 3) // 4))
        chosen = set(seen) | {p["frame"] for p in proposals}
        if audit:
            extra = self._conflicts(chosen, audit, min(limit - len(proposals), limit // 2))
            proposals.extend(extra)
            chosen.update(p["frame"] for p in extra)
        if len(proposals) >= limit:
            return proposals[:limit]
        surface = np.where(self.stable, 1.0, 0.15)
        surface[~self.surfaces.usable] = 0.0
        free = self.clear.astype(float)

        def mark(i):
            surface[s.cells[i]] = 0.0
            free[self.paths[i]] = 0.0

        for i in chosen:
            mark(i)
        while len(proposals) < limit:
            available = set(range(s.n)) if scores is None else set(scores)
            ids = np.array(sorted(available - chosen))
            if not len(ids):
                break
            a = np.array([surface[s.cells[i]].sum() for i in ids])
            b = np.array([free[self.paths[i]].sum() for i in ids])
            quality = 0.75 * a / max(a.max(), 1.0) + 0.25 * b / max(b.max(), 1.0)
            if scores is not None:
                quality = 0.65 * quality + 0.35 * np.array([1 - scores[i] for i in ids])
            if chosen:
                other = sorted(chosen)
                distance = np.linalg.norm(s.eyes[ids, None] - s.eyes[other], axis=2)
                cosine = s.poses[ids, :3, 2] @ s.poses[other, :3, 2].T
                diversity = np.clip(distance / 0.8 + (1 - cosine) / 0.35, 0.0, 1.0).min(1)
                quality *= 0.25 + 0.75 * diversity
            j = quality.argmax()
            if quality[j] <= 0:
                break
            i = int(ids[j])
            proposals.append(
                dict(
                    frame=i,
                    reason="coverage" if scores is None else "review",
                    new_stable=int((surface[s.cells[i]] == 1).sum()),
                    new_clear=int(b[j]),
                )
            )
            mark(i)
            chosen.add(i)
        return proposals

    def describe(self, limit):
        return dict(
            pitch_m=self.scan.pitch,
            stable_cells=int(self.stable.sum()),
            layout_cells=int(self.layout.sum()),
            sparse_cells=int(self.surfaces.sparse.sum()),
            sparse_stable_cells=int((self.stable & self.surfaces.sparse).sum()),
            remote_stable_cells=int((self.stable & self.surfaces.remote).sum()),
            clear_cells=int(self.clear.sum()),
            disputed_cells=int(self.disputed.sum()),
            candidates=self.suggest(set(), limit),
            guidance=(
                "Choose complementary RGB views with observe. Check paired depth_edges and reverse "
                "views together. flank_u are approximate image columns. near_xy_m are foreground "
                "samples, which may be furniture. crossings count short trajectory segments in XY. "
                "Verify openings in RGB and elevation before splitting or merging rooms. "
                "For below_floor check for a lower level or drift. Revisit early_hits and "
                "slab_crossings before removing a wall or closing a gap. Clear cells have measured "
                "rays passing through. Glass and missing depth require separate checks."
            ),
        )
