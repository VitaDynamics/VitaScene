"""Read-only camera evidence for draft review. All frame indices are zero-based."""

from collections import defaultdict

import numpy as np


class SlabCrossings:
    """Locate rays ending below a proposed slab, even when a wall hides the slab."""

    def __init__(self, scene):
        self.slabs = defaultdict(list)
        self.cells = defaultdict(list)
        for g in scene["objects"]:
            if g["role"] == "floor":
                for i, box in enumerate(g["boxes"]):
                    self.slabs[box[5]].append((f"{g['id']}/boxes/{i}", box))

    def observe(self, scan, i, owner, keys):
        eye = scan.eyes[i]
        levels = [z for z in self.slabs if eye[2] > z + 0.10]
        if not levels:
            return
        # Near-vertical viewing directions are uncommon here. Sample the whole
        # raster, since a tilted camera need not place the floor in its lower half.
        step = max(1, scan.width // 200)
        v, u = np.nonzero(scan.valid[i, ::step, ::step])
        v *= step
        u *= step
        rays = scan.poses[i, :3, :3] @ np.linalg.inv(scan.K[i])
        dz = rays[2, 0] * u + rays[2, 1] * v + rays[2, 2]
        end_z = eye[2] + dz * scan.z[i, v, u]
        for top in levels:
            below = end_z < top - 0.20
            if not below.any():
                continue
            x, y, z = u[below], v[below], end_z[below]
            # Intersect the ray at the slab top. The observed endpoint itself
            # can be far outside the opening or on a different wall.
            t = (top - eye[2]) / dz[below]
            xy = eye[:2] + (np.c_[x, y, np.ones_like(x)] @ rays[:2].T) * t[:, None]
            for key, box in self.slabs[top]:
                ok = ((xy > np.array(box[:2]) + 0.03) & (xy < np.array(box[3:5]) - 0.03)).all(1)
                ids = np.flatnonzero(ok)
                if len(ids) < 8:
                    continue
                cells = np.floor(xy[ids] / 0.25).astype(int)
                unique, inv, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
                for k in np.flatnonzero(count >= 8):
                    group = ids[inv.ravel() == k]
                    j = group[len(group) // 2]
                    part = owner[y[j], x[j]]
                    self.cells[key, top, *unique[k]].append(
                        dict(
                            frame=i,
                            samples=len(group),
                            uv=[int(x[j]), int(y[j])],
                            observed_z_m=round(float(z[j]), 3),
                            first_hit=keys[part] if part >= 0 else None,
                        )
                    )

    def report(self, eyes):
        # A few neighbouring bins on one slab often describe the same opening.
        rows = []
        for (key, top, x, y), samples in self.cells.items():
            order = sorted(samples, key=lambda row: -row["samples"])
            for j, first in enumerate(order[:-1]):
                second = next(
                    (
                        r
                        for r in order[j + 1 :]
                        if np.linalg.norm(eyes[first["frame"]] - eyes[r["frame"]]) >= 0.20
                    ),
                    None,
                )
                if second is not None:
                    rows.append(
                        dict(
                            key=key,
                            top_m=top,
                            cell_xy_m=[float((x + 0.5) * 0.25), float((y + 0.5) * 0.25)],
                            frames=len(samples),
                            examples=[first, second],
                        )
                    )
                    break
        results = []
        for row in sorted(rows, key=lambda r: (-r["frames"], -r["examples"][0]["samples"])):
            if not any(
                prev["key"] == row["key"]
                and np.linalg.norm(np.subtract(prev["cell_xy_m"], row["cell_xy_m"])) < 0.80
                for prev in results
            ):
                results.append(row)
                if len(results) == 4:
                    break
        return results


def comparisons(scan, seen, sightlines, report):
    """Select up to two existing observations. This never opens a new camera."""
    if not seen:
        return []
    candidates = defaultdict(dict)
    for row in report["slab_crossings"]:
        for s in row["examples"]:
            if s["frame"] in seen:
                candidates[s["frame"]].setdefault(("below_slab", row["key"]), s)
    for row in report["early_hits"]:
        for s in sightlines.rows[sightlines.keys.index(row["key"])]:
            if s["frame"] in seen:
                candidates[s["frame"]]["early_hit", row["key"]] = s
    # Cover several distinct components in context before repeating close-ups.
    selected = []
    covered = set()
    while candidates and len(selected) < 2:

        def score(i):
            new = candidates[i].keys() - covered
            return (
                any(k[0] == "below_slab" for k in new),
                len(new),
                sum(s.get("pixels", 0) for s in candidates[i].values()),
                -i,
            )

        i = max(candidates, key=score)
        evidence = candidates.pop(i)
        if any(np.linalg.norm(scan.eyes[i] - scan.eyes[p["frame"]]) < 0.20 for p in selected):
            continue
        probes = [dict(reason=kind, key=key, uv=s["uv"]) for (kind, key), s in evidence.items()]
        selected.append(dict(frame=i, probes=probes))
        covered.update(evidence)
    return selected
