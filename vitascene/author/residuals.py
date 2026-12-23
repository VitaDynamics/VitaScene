"""Find observed surfaces absent from a draft, including regions with no object ID.

Votes come from distinct camera origins in the same metric voxel. Missing depth,
glass and temporary objects must not turn a diagnostic into an insertion rule.
"""

import numpy as np

from .object_review import _valid
from .scan import _codes

PITCH = 0.09
BASELINE = 0.20


class SurfaceGaps:
    def __init__(self, scan):
        self.scan = scan
        self.unproject = scan.poses[:, :3, :3] @ np.linalg.inv(scan.K)
        self.samples = []
        self.step = max(1, scan.width // 96)

    def observe(self, i, depth):
        s, step = self.scan, self.step
        ref = s.z[i]
        valid = _valid(s, i)
        # A miss (infinity) is kept distinct from a finite hit behind the measurement.
        missing = valid & (depth > ref + np.maximum(0.16, 0.07 * ref))
        y, x = np.nonzero(missing[::step, ::step])
        x, y = x * step, y * step
        rays = np.column_stack((x, y, np.ones_like(x))) @ self.unproject[i].T
        xyz = s.eyes[i] + rays * ref[y, x, None]
        # VitaScene's ground reference is z=0. Exclude floor and ceiling from this
        # furniture review. Floor continuity has a separate camera/slab audit.
        keep = (xyz[:, 2] >= 0.12) & (xyz[:, 2] < 2.30)
        if keep.any():
            uv = np.column_stack((x, y))[keep]
            self.samples.append(
                (i, xyz[keep], uv, depth[y[keep], x[keep]], int(valid[::step, ::step].sum()))
            )

    def report(self, seen, limit=6):
        if len(self.samples) < 2:
            return []
        s = self.scan
        xyz = np.concatenate([a for _, a, *_ in self.samples])
        frames = np.repeat([i for i, *_ in self.samples], [len(a) for _, a, *_ in self.samples])
        codes, inv = np.unique(_codes(np.floor(xyz / PITCH)), return_inverse=True)
        inv = inv.ravel()
        lo = np.full((len(codes), 3), np.inf)
        hi = np.full_like(lo, -np.inf)
        np.minimum.at(lo, inv, s.eyes[frames])
        np.maximum.at(hi, inv, s.eyes[frames])
        # At least one axis alone must establish the baseline. Frame count alone
        # does not distinguish a camera turning in place from a second observation.
        stable = np.max(hi - lo, axis=1) >= BASELINE
        rows = []
        start = 0
        for i, pts, uv, z, count in self.samples:
            ids = inv[start : start + len(pts)]
            start += len(pts)
            mask = stable[ids]
            if mask.sum() < max(12, count * 0.06):
                continue
            # Peak local neighbourhood, so two walls on opposite sides do not
            # average to a fictitious point in the middle of the room.
            xy = pts[mask, :2]
            cells, votes = np.unique(np.floor(xy / 0.45), axis=0, return_counts=True)
            center = (cells[votes.argmax()] + 0.5) * 0.45
            local = mask & (np.linalg.norm(pts[:, :2] - center, axis=1) < 0.75)
            support = np.unique(ids[local])
            if len(support) < 8 or local.sum() < max(10, count * 0.04):
                continue
            idx = np.flatnonzero(local)
            median = np.median(pts[local], axis=0)
            j = idx[np.argmin(np.linalg.norm(pts[local] - median, axis=1))]
            u, v = uv[j].tolist()
            row = dict(
                frame=i,
                uv=[u, v],
                xyz_m=pts[j].round(3).tolist(),
                measured_z=round(float(s.z[i, v, u]), 3),
                model_z=round(float(z[j]), 3) if np.isfinite(z[j]) else None,
                fraction=round(float(local.sum() / count), 4),
                no_hit_fraction=round(float((~np.isfinite(z[local])).sum() / count), 4),
                stable_voxels=len(support),
                seen=i in seen,
            )
            # Avoid letting a close-up containing only a few voxels win every round.
            weight = row["fraction"] * min(1.0, len(support) / 60) ** 0.5
            rows.append((weight, row, support))
        selected = []
        for _, row, support in sorted(rows, key=lambda item: -item[0]):
            i = row["frame"]
            if any(
                np.linalg.norm(np.subtract(row["xyz_m"][:2], p["xyz_m"][:2])) < 0.90 for p in selected
            ):
                continue
            same = np.isin(inv, support)
            votes = np.bincount(frames[same], minlength=s.n)
            distance = np.linalg.norm(s.eyes - s.eyes[i], axis=1)
            votes[distance < BASELINE] = 0
            alternatives = np.argsort(-votes, kind="stable")
            # Require several shared voxels, not just many pixels on one uncertain hit.
            peers = []
            for k in alternatives:
                if votes[k] < 8:
                    break
                shared = np.unique(inv[same & (frames == k)]).size
                if shared >= 6:
                    peers.append(
                        dict(
                            frame=int(k),
                            shared_voxels=shared,
                            seen=int(k) in seen,
                            baseline_m=round(float(distance[k]), 3),
                        )
                    )
                    if len(peers) == 3:
                        break
            if peers:
                selected.append(dict(row, corroboration=peers))
                if len(selected) >= limit:
                    break
        return selected


def gap_frames(gap):
    return [gap["frame"], *(p["frame"] for p in gap["corroboration"])]
