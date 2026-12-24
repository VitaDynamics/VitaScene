"""Read-only first-hit diagnostics against a fixed, measured surface grid.

Keep a Coverage instance for the whole run. The index never grows with a proposal.
Independent views must agree for a cell to count, and separately for a component
to own that cell. A structural hit cannot count towards furniture. These are
geometric checks, not category labels or evidence for inventing missing objects.
"""

from dataclasses import dataclass

import numpy as np

from ..raster import render
from .scan import Scan, _codes
from .view_planning import ViewPlan, _supported

PITCH = 0.09
BASELINE = 0.20
TOL = 0.135
CLASSES = ("unmatched", "ambiguous", "structure", "template", "proxy", "other")
UNMATCHED, AMBIGUOUS, STRUCTURE, TEMPLATE, PROXY, OTHER = range(len(CLASSES))


@dataclass(frozen=True)
class Result:
    """A small cache entry. Only brief and report are intended for serialization."""

    brief: dict
    report: dict
    _index: object
    _classes: np.ndarray
    _owners: np.ndarray
    _keys: tuple
    _matched_rays: np.ndarray | None = None

    def lost_item_support(self, previous):
        """Distinguish shared voxel ownership from lost first hits in a wall-only trial."""
        if previous._index is not self._index:
            raise ValueError("Use a single fixed observation grid")
        if self._matched_rays is None or previous._matched_rays is None:
            raise ValueError("Measure both alternatives with track_hits=True")
        # Slot numbers can change when a wall is split. The final entry
        # represents -1 (a miss), while -2 represents a removed component.
        slots = {key: i for i, key in enumerate(self._keys)}
        remap = np.array([slots.get(k, -2) for k in previous._keys] + [-1], dtype="i4")
        size = len(previous._keys)
        cells, rays = previous._owners, previous._matched_rays
        lost = (cells >= 0) & (remap[cells] != self._owners)
        blocked = (rays >= 0) & (remap[rays] != self._matched_rays)
        count = np.bincount(cells[lost], minlength=size)
        shared = np.bincount(cells[lost & (self._classes == AMBIGUOUS)], minlength=size)
        hits = np.bincount(rays[blocked], minlength=size)
        return [
            dict(
                key=p["key"],
                lost_cells=int(count[i]),
                now_ambiguous=int(shared[i]),
                lost_matched_rays=int(hits[i]),
            )
            for i, p in enumerate(previous.report["components"])
            if p["kind"] in ("template", "proxy") and (count[i] or hits[i])
        ]


def _kind(part, stairs):
    key = part["component"]
    role = part["role"]
    if role in {"wall", "floor", "ceiling", "door", "trim", "glass", "curtain"}:
        return STRUCTURE
    if key.split("/")[0] in stairs:
        return STRUCTURE
    if "/items/" in key:
        return TEMPLATE
    if role == "furniture":
        return PROXY
    return OTHER


def _glass(eye, points, panes):
    """Ignore returns beyond modeled panes without removing cells from the denominator."""
    ignore = np.zeros(len(points), bool)
    for pane in panes:
        u = int(pane["axis"] == "y")
        n = 1 - u
        center = pane["center"]
        delta = points[:, n] - eye[n]
        t = np.divide(center[n] - eye[n], delta, out=np.zeros(len(points)), where=abs(delta) > 1e-9)
        h = eye[2] + (points[:, 2] - eye[2]) * t
        x = eye[u] + (points[:, u] - eye[u]) * t
        ignore |= (
            (t > 0)
            & (t < 1)
            & (abs(x - center[u]) <= pane["width"] / 2)
            & (h >= center[2])
            & (h <= center[2] + pane["height"])
        )
    return ignore


def _count(classes):
    values = np.bincount(classes, minlength=len(CLASSES))
    counts = {k: int(v) for k, v in zip(CLASSES, values, strict=True)}
    return dict(stable=len(classes), matched=len(classes) - counts["unmatched"], **counts)


def _delta(before, after):
    a, b = before != UNMATCHED, after != UNMATCHED
    out = dict(gained=int((b & ~a).sum()), lost=int((a & ~b).sum()))
    for role in (TEMPLATE, PROXY):
        out[CLASSES[role] + "_gained"] = int(((before != role) & (after == role)).sum())
        out[CLASSES[role] + "_lost"] = int(((before == role) & (after != role)).sum())
    return out


class Coverage:
    """Sample the same original depth pixels and 9 cm cell IDs for every edit."""

    def __init__(self, scan, plan=None):
        if plan is not None and plan.scan is not scan:
            raise ValueError("The view plan must use this same calibrated scan")
        if not hasattr(scan, "cells") or not hasattr(scan, "unproject"):
            # Calibrated arrays used by offline checks need the same dense conflict mask.
            scan = Scan.from_arrays(".", scan.poses, scan.K, scan.z, scan.valid)
            scan.unproject = scan.poses[:, :3, :3] @ np.linalg.inv(scan.K)
            scan.centers, scan.cells = scan._occupancy()
        if scan.pitch != PITCH:
            raise ValueError("Coverage requires a 9 cm surface map")
        self.scan = scan
        self._index = object()
        self.step = step = max(1, scan.width // 96)
        points, uv, zs = [], [], []
        for i, valid in enumerate(scan.valid):
            y, x = np.nonzero(valid[::step, ::step])
            z = scan.z[i, y * step, x * step]
            keep = (z >= 0.25) & (z <= 6)
            x, y, z = x[keep], y[keep], z[keep]
            # The inverse intrinsics multiply original integer RGB pixel centres.
            rays = np.c_[x * step, y * step, np.ones(len(y))] @ scan.unproject[i].T
            points.append(scan.eyes[i] + rays * z[:, None])
            uv.append(np.c_[x, y].astype("i4"))
            zs.append(z)

        xyz = np.concatenate(points)
        counts = np.array(list(map(len, points)))
        del points
        codes, ids = np.unique(_codes(np.floor(xyz / PITCH)), return_inverse=True)
        ids = ids.ravel()
        if len(codes):
            eligible = scan.centers[(plan if plan is not None else ViewPlan(scan)).stable]
            stable = np.isin(codes, _codes(np.floor(eligible / PITCH)))
            stable &= self._votes(ids, counts.cumsum()[:-1], len(codes))
        else:
            stable = np.zeros(0, bool)
        keep = stable[ids]
        self.centers = (codes[stable].view("<i4").reshape(-1, 3) + 0.5) * PITCH
        self.ids = np.cumsum(stable, dtype="i4")[ids[keep]] - 1
        self.points = xyz[keep]
        self.uv = np.concatenate(uv)[keep]
        self.z = np.concatenate(zs)[keep]
        self.frames = np.repeat(np.arange(scan.n, dtype="i4"), counts)[keep]
        ends = np.bincount(self.frames, minlength=scan.n).cumsum()
        self.stops = ends[:-1]
        self.slices = [slice(a, b) for a, b in zip([0, *self.stops], ends, strict=True)]
        self.near = np.zeros(len(self.centers), bool)
        self.near[self.ids[self.z <= 2]] = True
        self.band = self.near & (self.centers[:, 2] >= 0.12) & (self.centers[:, 2] < 2.3)
        self.order = np.argsort(self.ids, kind="stable")
        self.offsets = np.r_[0, np.bincount(self.ids).cumsum()]

    def overview(self):
        return dict(
            pitch_m=PITCH,
            baseline_m=BASELINE,
            stable=len(self.centers),
            near_stable=int(self.near.sum()),
            definition=(
                "同场固定实测格。near 至少一帧轴深≤2m。首碰差≤13.5cm且多视角支持才吻合。"
                "template 模板、proxy 家具代理单独计，墙地不能替代。未观测不等于空地。"
                "check 给原图半开框与采样点，first 为编译后首碰。先核对 RGB 再改，深度不能证明类别。"
            ),
        )

    def _votes(self, ids, stops, size):
        votes = [np.unique(x) for x in np.split(ids.ravel(), stops)]
        return _supported(votes, self.scan.eyes, size, baseline=BASELINE)

    def _supported(self, mask):
        at = np.flatnonzero(mask)
        return self._votes(self.ids[at], np.searchsorted(at, self.stops), len(self.centers))

    def _assign(self, first, hit):
        """Only one independently supported component may claim a matched cell."""
        size = len(self.centers)
        owner = np.full(size, -1, "i4")
        at = np.flatnonzero(hit)
        if len(at):
            codes = first[at].astype(np.int64) * size + self.ids[at]
            refs, inv = np.unique(codes, return_inverse=True)
            witnessed = self._votes(inv, np.searchsorted(at, self.stops), len(refs))
            parts, cells = np.divmod(refs[witnessed], size)
            owner[cells] = parts
            owner[np.bincount(cells, minlength=size) > 1] = -1
        return owner

    def _project(self, scene, mesh, slots):
        scan = self.scan
        first = np.full(len(self.z), -1, "i4")
        projected = np.full(len(self.z), np.inf, "f4")
        masked = np.zeros(len(self.z), bool)
        panes = [o for o in scene.get("openings", ()) if o["kind"] in {"glazing", "window"}]
        h, w = scan.valid[0, :: self.step, :: self.step].shape
        # Pixel (u,v) of this pinhole is exactly (step*u,step*v) of the scan.
        intrinsics = scan.K.copy()
        intrinsics[:, :2] /= self.step
        labels = np.asarray(slots, "i4")[mesh.ids]
        for i, span in enumerate(self.slices):
            if span.start == span.stop:
                continue
            _, depth, ids = render(mesh.xyz, mesh.rgba, labels, scan.poses[i], intrinsics[i], w, h)
            if getattr(self, "ray_monitor", None) is not None:
                self.ray_monitor(i, depth, ids)
            x, y = self.uv[span].T
            first[span], projected[span] = ids[y, x], depth[y, x]
            if panes:
                masked[span] = _glass(scan.eyes[i], self.points[span], panes)
        return first, projected, masked

    def _witness(self, cells, rays, keys, first, depth, masked):
        """Choose a real local mode, then two separated views of a single observed cell."""
        candidates = np.flatnonzero(cells)
        xyz = self.centers[candidates]
        # A centroid across two distant surfaces can suggest a fictional object in between.
        _, bins, counts = np.unique(
            _codes(np.floor(xyz / 0.45)), return_inverse=True, return_counts=True
        )
        indices = np.flatnonzero(bins.ravel() == np.argmax(counts))
        cluster = xyz[indices]
        center = np.median(cluster, axis=0)
        cell = candidates[indices[np.argmin(np.linalg.norm(cluster - center, axis=1))]]
        at = self.order[self.offsets[cell] : self.offsets[cell + 1]]
        if rays is not None:
            at = at[rays[at]]
        _, unique = np.unique(self.frames[at], return_index=True)
        at = at[unique]
        eyes = self.scan.eyes[self.frames[at]]
        distances = np.linalg.norm(eyes[:, None] - eyes, axis=-1)
        a, b = np.unravel_index(np.argmax(distances), distances.shape)
        if distances[a, b] < BASELINE - 1e-10:
            raise RuntimeError("Witness pair does not meet the stability threshold")
        samples = []
        pad = max(8, 3 * self.step)
        for j in at[[a, b]]:
            u, v = map(int, self.uv[j] * self.step)
            box = [
                max(0, u - pad),
                max(0, v - pad),
                min(self.scan.width, u + pad + 1),
                min(self.scan.height, v + pad + 1),
            ]
            gap = depth[j] - self.z[j]
            if masked[j]:
                state = "through_glass"
            elif first[j] < 0:
                state = "miss"
            elif abs(gap) <= TOL:
                state = "match"
            else:
                state = "early" if gap < 0 else "late"
            samples.append(
                dict(
                    frame=int(self.frames[j]),
                    box=box,
                    uv=[u, v],
                    state=state,
                    observed_m=round(float(self.z[j]), 4),
                    rendered_m=round(float(depth[j]), 4) if first[j] >= 0 else None,
                    first=keys[first[j]] if first[j] >= 0 else None,
                )
            )
        return dict(
            xyz_m=self.centers[cell].round(4).tolist(),
            baseline_m=round(float(distances[a, b]), 4),
            views=samples,
        )

    def _severe_views(self, first, early, depth, keys):
        """Flag widespread early hits on measured near samples, independent of net gains."""
        present = self.z <= 2
        blocked = present & early & (first >= 0)
        near_n = np.bincount(self.frames[present], minlength=len(self.slices))
        early_n = np.bincount(self.frames[blocked], minlength=len(self.slices))
        area = self.scan.valid[0, :: self.step, :: self.step].size
        severe = np.flatnonzero((near_n >= 0.20 * area) & (early_n >= 0.90 * near_n))
        examples = []
        for i in sorted(severe, key=lambda j: -early_n[j])[:3]:
            span = self.slices[i]
            rows = np.flatnonzero(blocked[span]) + span.start
            owner = int(np.bincount(first[rows]).argmax())
            rows = rows[first[rows] == owner]
            uv = self.uv[rows] * self.step
            center = np.median(uv, axis=0)
            j = np.argmin(np.square(uv - center).sum(axis=1))
            examples.append(
                dict(
                    frame=int(i),
                    early=int(early_n[i]),
                    near_samples=int(near_n[i]),
                    first=keys[owner],
                    first_early=len(rows),
                    uv=uv[j].tolist(),
                    observed_m=round(float(self.z[rows[j]]), 4),
                    rendered_m=round(float(depth[rows[j]]), 4),
                )
            )
        return dict(count=len(severe), frames=severe.tolist(), examples=examples)

    def measure(self, scene, mesh, previous=None, *, track_hits=False):
        """Project a full-height proposal without editing it or changing acceptance gates."""
        if previous is not None and previous._index is not self._index:
            raise ValueError("Compare results from the same Coverage index")
        stairs = {g["id"] for g in scene["objects"] if "flight" in g or "measured_steps" in g}
        ids, slots, kinds, components = {}, [], [], []
        for p in mesh.parts:
            key = p["component"]
            if key not in ids:
                ids[key] = len(ids)
                kinds.append(_kind(p, stairs))
                components.append(dict(key=key, kind=CLASSES[kinds[-1]], asset=p.get("asset")))
            slots.append(ids[key])
        keys = tuple(ids)
        first, depth, masked = self._project(scene, mesh, slots)
        diff = depth - self.z
        hit = (first >= 0) & (abs(diff) <= TOL) & ~masked
        early = (diff < -TOL) & ~masked
        late = (diff > TOL) & ~masked
        severe = self._severe_views(first, early, depth, keys)
        matched = self._supported(hit)
        owner = self._assign(first, hit)
        classes = np.where(matched, AMBIGUOUS, UNMATCHED).astype("u1")
        unique = owner >= 0
        classes[unique] = np.asarray(kinds, "u1")[owner[unique]]
        if np.any(unique & ~matched):
            raise RuntimeError("Inconsistent component and surface support")

        def tally(labels):
            return np.bincount(labels[labels >= 0], minlength=len(keys))

        fields = dict(
            cells=tally(owner),
            near_cells=tally(owner[self.near]),
            visible_samples=tally(first[~masked]),
            matched_samples=tally(first[hit]),
            early_samples=tally(first[early]),
        )
        for i, part in enumerate(components):
            part.update({field: int(counts[i]) for field, counts in fields.items()})
        items = [p for p in components if p["kind"] == "template"]
        blocked = ~matched & self._supported(early)
        missing = ~matched & self._supported(late)
        totals, near, band = _count(classes), _count(classes[self.near]), _count(classes[self.band])
        # A gap and an obstruction can be observed from different sides of one cell.
        checks, losses = [], []
        delta = near_delta = None

        def check(reason, cells, rays=None, prior=None):
            if cells.any():
                focus = cells & self.band
                if not focus.any():
                    focus = cells & self.near
                if not focus.any():
                    focus = cells
                if prior is not None:
                    # Show a pair with the same measured failure when available.
                    # A replacement, e.g. a floor at tabletop depth, may still match.
                    if np.any(focus & (blocked | missing)):
                        if np.count_nonzero(focus & blocked) >= np.count_nonzero(focus & missing):
                            focus, rays = focus & blocked, early
                        else:
                            focus, rays = focus & missing, late
                    elif np.any(focus & unique):
                        focus, rays = focus & unique, hit & (first == owner[self.ids])
                samples = self._witness(focus, rays, keys, first, depth, masked)
                checks.append(dict(reason=reason, cells=int(cells.sum()), previous=prior, **samples))

        if previous is not None:
            before, old_ids = previous._classes, previous._owners
            delta = _delta(before, classes)
            near_delta = _delta(before[self.near], classes[self.near])
            # Compare spatial ownership, never slot numbers or names across drafts.
            lost = (old_ids >= 0) & ~matched
            lost |= np.isin(before, (TEMPLATE, PROXY)) & (before != classes)
            lost_ids = old_ids[lost]
            if len(lost_ids):
                counts = np.bincount(lost_ids)
                roles = np.zeros(len(counts), "u1")
                roles[lost_ids] = before[lost]
                # Extensive shell edits must not crowd item losses out of the brief.
                ranked = np.lexsort((-counts, ~np.isin(roles, (TEMPLATE, PROXY))))
                # Only the witness list is a preview. Retirement checks need every lost owner.
                for i in ranked[counts[ranked] > 0]:
                    mask = lost & (old_ids == i)
                    losses.append(
                        dict(
                            key=previous._keys[i],
                            kind=CLASSES[roles[i]],
                            cells=int(counts[i]),
                            to=_count(classes[mask]),
                        )
                    )
                for part in losses[:2]:
                    index = previous._keys.index(part["key"])
                    check(part["kind"] + "_lost", lost & (old_ids == index), prior=part["key"])
        check("early", blocked, early)
        check("late_or_miss", missing, late)
        # Unmatched rays are not proof of vacancy. Geometry changes can mask a window.
        report = dict(
            **totals,
            near=near,
            near_band=band,
            pitch_m=PITCH,
            baseline_m=BASELINE,
            tolerance_m=TOL,
            stride=self.step,
            cells_early=int(blocked.sum()),
            severe_views=severe,
            cells_late_or_miss=int(missing.sum()),
            through_glass_samples=int(masked.sum()),
            delta=delta,
            near_delta=near_delta,
            losses=losses,
            check=checks,
            components=components,
            items=len(items),
            supported_items=sum(p["cells"] > 0 for p in items),
            six_cell_items=sum(p["cells"] >= 6 for p in items),
            matched_rate=totals["matched"] / len(classes) if len(classes) else None,
            template_rate=totals["template"] / len(classes) if len(classes) else None,
        )
        brief = dict(
            **totals,
            near={k: near[k] for k in ("stable", "matched", "template", "proxy")},
            items=len(items),
            supported_items=report["supported_items"],
            severe_views=severe,
            delta=delta,
            check=[],
        )
        for issue in checks[:2]:
            row = dict(reason=issue["reason"], cells=issue["cells"], views=issue["views"])
            if issue["previous"]:
                row["previous"] = issue["previous"]
            brief["check"].append(row)
        rays = np.where(hit, first, -1) if track_hits else None
        return Result(brief, report, self._index, classes, owner, keys, rays)
