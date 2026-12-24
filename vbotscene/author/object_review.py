"""Read-only tests of individual authored components against calibrated depth.

A hit substantially in front of a measured surface contradicts free space.
An occluded component or missing depth gives no evidence of its absence.
Frame numbers refer to the scan. Only observe() in the studio can open RGB.
"""

import numpy as np

from ..raster import render
from .freespace import Sightlines

TOL = 0.135
MAX_VIEWS = 8


def _valid(scan, i):
    z = scan.z[i]
    return scan.valid[i] & (z >= 0.25) & (z <= 6.0)


def _interior(labels):
    """A 5x5 neighbourhood must contain a single valid first-hit ID."""
    a = np.pad(labels, 2, mode="edge")
    same = a[:, 1:] == a[:, :-1]
    run = same[:, 1:] & same[:, :-1]
    rows = run[:, 2:] & run[:, :-2]
    # After checking every row it suffices to compare the middle column.
    center = a[:, 2:-2]
    pairs = rows[1:] & rows[:-1] & (center[1:] == center[:-1])
    triples = pairs[1:] & pairs[:-1]
    return (labels >= 0) & triples[2:] & triples[:-2]


def _span(eyes):
    if len(eyes) < 2:
        return 0.0
    return float(np.linalg.norm(eyes[:, None] - eyes, axis=-1).max())


def _masks(ref, depth, inside):
    delta = np.subtract(ref, depth, out=np.zeros_like(depth), where=inside)
    return inside & (delta > np.maximum(0.25, ref * 0.10)), inside & (np.abs(delta) <= TOL)


class ObjectEvidence:
    """Reuse Projection.check's first-hit IDs, merged by wall source and material."""

    def __init__(self, projection, rays):
        self.scan = projection.scan
        self.keys = rays.keys
        self.ids = rays.ids
        # Generated trims, panes, curtains and steps are not independently editable.
        self.roles = {
            g["id"]: g["role"]
            for g in projection.original["objects"]
            if "flight" not in g and g.get("compiled_from") != "openings"
        }
        self.counts = np.zeros((self.scan.n, rays.n, 3), dtype=np.int32)
        self.minimum = max(32, round(300 * self.scan.height * self.scan.width / (480 * 270)))

    def observe(self, i, owner, depth):
        ref = self.scan.z[i]
        valid = _valid(self.scan, i) & np.isfinite(depth) & (depth > 0)
        inside = _interior(np.where(valid, owner, -1))
        early, match = _masks(ref, depth, inside)
        for k, mask in enumerate((inside, early, match)):
            self.counts[i, :, k] = np.bincount(owner[mask], minlength=len(self.keys))

    def summary(self, j):
        area, early, aligned = self.counts[:, j].T
        ok = area >= self.minimum
        bad = ok & (early >= 0.60 * area)
        good = ok & (aligned >= 0.60 * area)
        baseline = _span(self.scan.eyes[bad])
        total = int(area[ok].sum())
        conflict = float(early[ok].sum() / total) if total else None
        support = float(aligned[ok].sum() / total) if total else None
        status = "unknown"
        if bad.sum() >= 3 and baseline >= 0.50 and conflict >= 0.60:
            status = "conflict"
        elif bad.any() and good.any():
            status = "mixed"
        elif good.sum() >= 3 and support >= 0.60 and _span(self.scan.eyes[good]) >= 0.50:
            status = "supported"
        key = self.keys[j]
        return dict(
            key=key,
            role=self.roles[key.split("/")[0]],
            status=status,
            views=int(ok.sum()),
            conflict_views=int(bad.sum()),
            support_views=int(good.sum()),
            conflict_fraction=round(conflict, 4) if total else None,
            support_fraction=round(support, 4) if total else None,
            baseline_m=round(baseline, 3),
        )

    def frames(self, j, seen, limit):
        """Show both sides of a contradiction, then favour spatially distinct views."""
        area, early, aligned = self.counts[:, j].T
        usable = np.flatnonzero(area >= self.minimum).tolist()
        eyes = self.scan.eyes
        if seen is None:
            seen = ()

        def choose(pool):
            picked = []
            distance = np.full(len(eyes), 0.50)
            while pool and len(picked) < limit:
                # Prefer a supporting view after the strongest counterexample.
                votes = aligned if len(picked) == 1 else early
                if not any(votes[i] >= 0.60 * area[i] for i in pool):
                    votes = area
                scores = ((votes[i] >= 0.60 * area[i], distance[i], votes[i], -i) for i in pool)
                best = -max(scores)[-1]
                pool.remove(best)
                picked.append(best)
                distance = np.minimum(distance, np.linalg.norm(eyes - eyes[best], axis=1))
            return picked

        return dict(
            seen_frames=choose([i for i in usable if i in seen]),
            unseen_frames=choose([i for i in usable if i not in seen]),
        )


def _evidence(projection):
    """Also support a projection inspected independently of a full scene audit."""
    if hasattr(projection, "object_evidence"):
        return projection.object_evidence
    mesh = projection.full
    evidence = ObjectEvidence(projection, Sightlines(mesh, projection.wall_sources))
    s = projection.scan
    for i in range(s.n):
        if s.valid[i].any():
            _, z, owner = render(
                mesh.xyz, mesh.rgba, evidence.ids, s.poses[i], s.K[i], s.width, s.height
            )
            evidence.observe(i, owner, z)
    projection.object_evidence = evidence
    return evidence


def review(projection, seen, limit=4):
    """Rank repeated contradictions. Never turn an unseen object into a deletion cue."""
    evidence = _evidence(projection)
    ranked = []
    for j, key in enumerate(evidence.keys):
        if key.split("/")[0] not in evidence.roles:
            continue
        row = evidence.summary(j)
        if row["status"] != "conflict" and not (
            row["status"] == "mixed" and row["conflict_views"] >= 2 and row["baseline_m"] >= 0.20
        ):
            continue
        priority = (
            row["status"] == "conflict",
            row["role"] in ("furniture", "other"),
            int(evidence.counts[:, j, 1].sum()),
        )
        ranked.append((priority, j, row))
    results = []
    for _, j, row in sorted(ranked, reverse=True)[: max(limit, 0)]:
        results.append(dict(row, **evidence.frames(j, seen, 2)))
    return results


def _variants(xyz, role):
    """Local sensitivity tests only. Do not move other objects or infer valid placements."""
    yield dict(name="original"), xyz
    yield dict(name="remove"), None
    if role in ("furniture", "other"):
        bottom = xyz[..., 2].min()
        height = xyz[..., 2].max() - bottom
        for scale in (0.50, 0.25):
            lowered = xyz.copy()
            lowered[..., 2] = bottom + scale * (xyz[..., 2] - bottom)
            yield (
                dict(name=f"height_{int(scale * 100)}pct", height_m=round(float(height * scale), 3)),
                lowered,
            )
    for i, axis in enumerate("xy"):
        for step in (-0.30, 0.30):
            offset = [0.0] * 3
            offset[i] = step
            yield dict(name=f"move_{axis}{step:+.2f}", offset_m=offset), xyz + offset


def _example(scan, i, original, background):
    """Give the author a visible pixel on the target, even for a hollow or occluded object."""
    ref = scan.z[i]
    visible = _valid(scan, i) & (original < background)
    inside = _interior(np.where(visible, 0, -1))
    if not inside.any():
        return None
    early, matched = _masks(ref, original, inside)
    threshold = 0.60 * inside.sum()
    mask = next((m for m in (early, matched) if m.sum() >= threshold), inside)
    y, x = np.nonzero(mask)
    k = np.argmin((x - np.median(x)) ** 2 + (y - np.median(y)) ** 2)
    u, v = int(x[k]), int(y[k])
    return dict(
        frame=i,
        uv=[u, v],
        model_z=round(float(original[v, u]), 3),
        measured_z=round(float(ref[v, u]), 3),
    )


def probe(projection, key, seen):
    """Compare identical measured rays across all candidates, including newly blocked rays.

    Scores are fractions over the union of affected pixels on the sampled views.
    Changing a component is a geometric test, not a validated or committed edit.
    """
    evidence = _evidence(projection)
    if key not in evidence.keys or key.split("/")[0] not in evidence.roles:
        raise ValueError(f"Expected an authored component key, got {key!r}")
    j = evidence.keys.index(key)
    choices = evidence.frames(j, seen, MAX_VIEWS)
    frames = []
    for k in range(MAX_VIEWS):
        for ids in choices.values():
            if len(ids) > k and len(frames) < MAX_VIEWS:
                frames.append(ids[k])
    result = dict(
        evidence.summary(j),
        seen_frames=choices["seen_frames"][:2],
        unseen_frames=choices["unseen_frames"][:2],
        frames=frames,
        pixels=0,
        examples=[],
        candidates=[],
    )
    if not frames:
        return result
    mesh, s = projection.full, projection.scan
    target = evidence.ids == j
    background = mesh.xyz[~target], mesh.rgba[~target], evidence.ids[~target]
    colors, ids = mesh.rgba[target], evidence.ids[target]
    variants = list(_variants(mesh.xyz[target], result["role"]))
    totals = np.zeros((len(variants), 4), dtype=np.int64)
    for i in frames:
        camera = s.poses[i], s.K[i], s.width, s.height
        base = render(*background, *camera)[1]
        depths = []
        affected = np.zeros_like(base, bool)
        for _, xyz in variants:
            z = base if xyz is None else np.minimum(base, render(xyz, colors, ids, *camera)[1])
            affected |= z < base
            depths.append(z)
        if i in result["seen_frames"] or i in result["unseen_frames"]:
            sample = _example(s, i, depths[0], base)
            if sample is not None:
                result["examples"].append(sample)
        affected &= _valid(s, i)
        reference = s.z[i][affected]
        for k, z in enumerate(depths):
            diff = z[affected] - reference
            hit = np.isfinite(diff)
            totals[k] += [
                (np.abs(diff) <= TOL).sum(),
                (diff < -TOL).sum(),
                (hit & (diff > TOL)).sum(),
                (~hit).sum(),
            ]
    result["pixels"] = int(totals[0].sum())
    if result["pixels"]:
        for (candidate, _), counts in zip(variants, totals, strict=True):
            for name, value, original in zip(
                ("aligned", "near", "far", "missed"), counts, totals[0], strict=True
            ):
                candidate[name] = round(float(value / result["pixels"]), 4)
                candidate[f"delta_{name}"] = round(float((value - original) / result["pixels"]), 4)
            result["candidates"].append(candidate)
    return result
