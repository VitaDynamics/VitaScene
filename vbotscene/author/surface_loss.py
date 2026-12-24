"""Classify changed first hits without trading one observed surface for another."""

from collections import Counter

import numpy as np

from .object_review import TOL
from .structure_witness import STEP

# Use the structural survey grid and the existing object camera separation.
_HALF = STEP / 2
_BASELINE = 0.20


def _edge(z, ok, y, x):
    """Depth discontinuity in a fully measured cross. Missing depth is unknown."""
    yy = y[:, None] + [0, 0, -1, 1]
    xx = x[:, None] + [-1, 1, 0, 0]
    inside = (yy >= 0) & (yy < len(z)) & (xx >= 0) & (xx < z.shape[1])
    yy, xx = np.where(inside, yy, 0), np.where(inside, xx, 0)
    return (inside & ok[yy, xx]).all(1) & (abs(z[yy, xx] - z[y, x, None]) > TOL).any(1)


def _hits(scan, frame, points, hosts, samples):
    """Project to the precise first hit of the same host, never a scene-wide vote."""
    pixel, owner, depth = samples
    pose = scan.poses[frame]
    cam = (points - pose[:3, 3]) @ pose[:3, :3]
    use = np.flatnonzero(cam[:, 2] > 0.25)
    xy = (cam[use] @ scan.K[frame].T)[:, :2] / cam[use, 2:]
    x, y = np.rint(xy).astype(int).T
    h, w = scan.z[frame].shape
    target = y * w + x
    ix = np.searchsorted(pixel, target).clip(max=len(pixel) - 1)
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (pixel[ix] == target)
    valid &= (hosts[use] == owner[ix]) & (abs(cam[use, 2] - depth[ix]) <= _HALF)
    return use[valid]


class SurfaceLoss:
    """Keep sparse first-hit changes only. Raw match totals are never altered."""

    def __init__(self, before, after, moving):
        self.scan = before.scan
        self.loss = Counter(
            fixed_item=0,
            moving_item=0,
            structure_blank=0,
            structure_occluded=0,
            structure_core=0,
            repeated_edge=0,
            unresolved_edge=0,
            supported_edge=0,
        )
        self.sites = []
        self.gains, self.losses = {}, {}
        self.calibrated = not moving and all(hasattr(self.scan, k) for k in ("poses", "K", "eyes"))
        self.mobile = np.array([g["id"] in moving for g in before.scene["objects"]] + [False])
        walls = {
            g["id"]: i
            for i, g in enumerate(before.scene["objects"])
            if g.get("role") == "wall" and not g.get("items")
        }

        def slots(view):
            return np.asarray(
                [
                    walls.get(g["id"], -1) if g.get("role") == "wall" and not g.get("items") else -1
                    for g in view.scene["objects"]
                ]
                + [-1],
                dtype="i4",
            )

        self.old, self.new = slots(before), slots(after)

    def observe(self, frame, z, valid, d0, d1, k0, k1, item_ids):
        old = valid & (abs(d0 - z) <= TOL)
        new = valid & (abs(d1 - z) <= TOL)
        lost = old & ~new
        item = lost & (item_ids[k0] >= 0)
        moved = int(self.mobile[k0[item]].sum())
        self.loss.update(
            fixed_item=int(item.sum()) - moved,
            moving_item=moved,
            structure_blank=int((lost & ~item & ~np.isfinite(d1)).sum()),
            structure_occluded=int((lost & ~item & np.isfinite(d1) & (d1 < z - TOL)).sum()),
        )
        behind = lost & ~item & np.isfinite(d1) & (d1 >= z - TOL)
        self.loss["structure_core"] += int(behind.sum())
        if not self.calibrated or z.ndim != 2:
            return

        # Store rays only where a previously matched wall was lost or a new
        # wall match is well inside tolerance. The point must itself be visible.
        self._save(self.losses, frame, lost, self.old, k0, d0)
        self._save(self.gains, frame, new & ~old & (abs(d1 - z) <= STEP), self.new, k1, d1)
        if not behind.any():
            return
        # Only a threshold crossing within half a grid step, on the same
        # wall and at a measured depth edge, can be reconsidered.
        y, x = np.nonzero(behind & (d0 - z >= TOL - _HALF) & (d1 - z <= TOL + _HALF))
        host = self.old[k0[y, x]]
        take = (host >= 0) & (host == self.new[k1[y, x]]) & _edge(z, valid, y, x)
        if not take.any():
            return
        x, y = x[take], y[take]
        pose = self.scan.poses[frame]
        ray = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(self.scan.K[frame]).T @ pose[:3, :3].T
        p, q = [pose[:3, 3] + ray * d[y, x, None] for d in (d0, d1)]
        self.sites.append((np.full(len(x), frame), host[take], p, q))
        self.loss["structure_core"] -= len(x)

    @staticmethod
    def _save(table, frame, mask, slots, labels, depth):
        indices = np.flatnonzero(mask)
        host = slots[labels.ravel()[indices]]
        keep = host >= 0
        if keep.any():
            ids = indices[keep].astype("i4")
            table[frame] = ids, host[keep], depth.ravel()[ids]

    def _resolve(self):
        scan = self.scan
        origin, hosts, old, new = (np.concatenate(x) for x in zip(*self.sites, strict=True))
        eye = scan.eyes[origin, :2]
        repeated = np.zeros(len(origin), bool)
        votes = [0] * len(origin)
        supported = np.zeros(len(origin), bool)
        for samples, points in ((self.losses, old), (self.gains, new)):
            for i, row in samples.items():
                at = _hits(scan, i, points, hosts, row)
                delta = eye[at] - scan.eyes[i, :2]
                at = at[np.linalg.norm(delta, axis=1) >= _BASELINE]
                if samples is self.losses:
                    repeated[at] = True
                    continue
                # The two corroborating views must also be separated from
                # each other. Repeated frames from the same camera count once.
                # A centre view can be too close to both extremes. Retain
                # all voters so their order never decides the outcome.
                baseline = np.linalg.norm(scan.eyes[:, :2] - scan.eyes[i, :2], axis=1)
                far = int.from_bytes(np.packbits(baseline >= _BASELINE, bitorder="little"), "little")
                for j in at[~supported[at]]:
                    supported[j] = bool(votes[j] & far)
                    votes[j] |= 1 << i
        self.loss.update(
            repeated_edge=int(repeated.sum()),
            unresolved_edge=int((~repeated & ~supported).sum()),
            supported_edge=int((~repeated & supported).sum()),
        )

    def summary(self, count):
        if self.sites:
            self._resolve()
        if sum(self.loss.values()) != count:
            raise ValueError("Incomplete first-hit loss accounting")
        return dict(
            lost_by_cause=dict(self.loss),
            protected=count - self.loss["supported_edge"],
            supported_edge=self.loss["supported_edge"],
        )
