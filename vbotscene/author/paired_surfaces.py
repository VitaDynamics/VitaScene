"""Separate a visible foreground part from already explained structure.

A layer is an observation in a pair of photographs. It has no identity, final
dimensions or confidence by itself, and cannot override an editor's marks.
"""

from itertools import combinations, product

import numpy as np

from ..raster import render
from .object_witness import _visible_in
from .observation_coverage import BASELINE, PITCH, TOL, _glass
from .photo_inventory import _inside


def _components(points, other):
    # Find connected cells in the intersection, never the union of both rays.
    def index(xyz):
        rows = {}
        for k, p in enumerate(np.floor(xyz / PITCH).astype(int).tolist()):
            rows.setdefault(tuple(p), []).append(k)
        return rows

    a, b = index(points), index(other)
    cells = a.keys() & b.keys()
    for first in sorted(cells):
        if first not in cells:
            continue
        todo = [first]
        cells.remove(first)
        group = []
        while todo:
            cell = todo.pop()
            group.append(cell)
            for key in product(*(range(i - 1, i + 2) for i in cell)):
                if key in cells:
                    cells.remove(key)
                    todo.append(key)
        if len(group) < 3:
            continue
        left, right = ([j for k in group for j in m[k]] for m in (a, b))
        if min(len(left), len(right)) < 5:
            continue
        # Equal weighting of the two cameras even when their sampling rates differ.
        q = [np.quantile(p, [0.05, 0.5, 0.95], axis=0) for p in (points[left], other[right])]
        yield np.mean(q, axis=0), len(group), [len(left), len(right)]


class Foreground:
    def __init__(self, view):
        self.scan = view.scan
        self.mesh = view.full
        self.panes = [
            op
            for op in view.original.get("openings", ())
            if op["kind"] in ("window", "glazing") or op.get("leaf") == "closed_glass"
        ]
        self._shell = {}

    def _clear(self, i, x, y):
        s = self.scan
        if i not in self._shell:
            mesh = self.mesh
            self._shell[i] = render(
                mesh.xyz, mesh.rgba, mesh.ids, s.poses[i], s.K[i], s.width, s.height
            )[1]
        z = s.z[i, y, x]
        valid = s.valid[i, y, x] & (z >= 0.25) & (z <= 4)
        if getattr(s, "dynamic", None) is not None:
            valid &= ~s.dynamic[i, y, x]
        return valid & (z + TOL < self._shell[i][y, x])

    def _sample(self, i, box):
        s = self.scan
        lo, hi = np.reshape(box, (2, 2)) * [s.width / 1000, s.height / 1000]
        step = max(1, int(np.ceil(np.sqrt(np.prod(hi - lo) / 8192))))
        x, y = np.meshgrid(
            *(np.arange(int(low), int(high), step) for low, high in zip(lo, hi, strict=True))
        )
        x, y = x.ravel(), y.ravel()
        ok = self._clear(i, x, y) & _inside(s, np.c_[x, y], box)
        p = s._world(i, x[ok], y[ok])
        keep = (p[:, 2] > 0.12) & (np.linalg.norm(p - s.eyes[i], axis=1) <= 4)
        return p[keep & ~_glass(s.eyes[i], p, self.panes)]

    def _common(self, p, j, box):
        s = self.scan
        ix, uv = _visible_in(s, j, p)
        keep = _inside(s, uv, box) & self._clear(j, *uv.T)
        p = p[ix[keep]]
        near = np.linalg.norm(p - s.eyes[j], axis=1) <= 4
        return p[near & ~_glass(s.eyes[j], p, self.panes)]

    def layers(self, boxes):
        s = self.scan
        samples = {}
        results = []
        for i, j in combinations(sorted(boxes), 2):
            if np.linalg.norm(s.eyes[i, :2] - s.eyes[j, :2]) < BASELINE:
                continue
            for f in (i, j):
                if f not in samples:
                    samples[f] = self._sample(f, boxes[f])
            a = self._common(samples[i], j, boxes[j])
            b = self._common(samples[j], i, boxes[i])
            for (lo, mid, hi), cells, counts in _components(a, b):
                results.append(
                    dict(
                        frames=[i, j],
                        cells=cells,
                        hits=counts,
                        surface=np.r_[lo, hi].round(4).tolist(),
                        point=mid.round(4).tolist(),
                    )
                )
        return sorted(results, key=lambda r: (-r["cells"], -min(r["hits"])))[:3]


def hypotheses(scan, answer, offer, layers, supports):
    """Try both small and large patches without changing the original touch tests."""
    from .part_poses import _mounts, _poses, _sizes

    marks = {v["frame"]: v for v in answer["views"]}
    levels = _mounts(answer, offer, supports)
    directions = offer.get("directions_by_turn") or [None] * 4
    sizes = list(_sizes(offer, answer, {}))
    out = {}
    for row in layers:
        lo, hi = np.reshape(row["surface"], (2, 3))
        point = np.asarray(row["point"])
        axis = int(np.argmin(hi - lo))
        frames = row["frames"]
        for f, level, size, turn in product(frames, levels, sizes, range(4)):
            dims = np.asarray(size if turn % 2 == 0 else [size[1], size[0], size[2]])
            if np.any(hi - lo > dims + TOL):
                continue
            for pose in _poses(
                marks[f], (point, lo, hi, axis), scan.eyes[f], size, turn, level, directions[turn]
            ):
                if not pose["basis"].endswith(("/patch", "/touch", "/face")):
                    continue
                pose["basis"] = f"shared{frames[0]}+{frames[1]}/" + pose["basis"]
                key = (*pose["position"], *size, turn)
                out.setdefault(key, pose)
    return list(out.values())[:96]


def scaled(scan, answer, offer, layers, supports):
    """Try a visible height as a lower-bound hypothesis, not a measured total size.

    Both marks must land on the same layer. Preserve the nominal plan aspect,
    and try centres from the surface to one cell behind it. These are only
    floor suggestions, subject to the same mount, size and rendering checks.
    """
    from .association_review import _touch
    from .part_poses import _mounts, _sizes

    if not offer.get("parametric") or 0.0 not in _mounts(answer, offer, supports):
        return []
    nominal = np.asarray(offer.get("nominal_size", offer["size"]))
    marks = {v["frame"]: _touch(scan, v) for v in answer["views"]}
    for layer in layers:
        lo, hi = np.reshape(layer["surface"], (2, 3))
        mid = np.asarray(layer["point"])
        frames = layer["frames"]
        if not all(
            marks[f] is not None and (lo - PITCH <= marks[f]).all() and (marks[f] <= hi + PITCH).all()
            for f in frames
        ):
            continue
        delta = mid[:2] - scan.eyes[frames, :2].mean(0)
        direction = delta / max(0.01, np.linalg.norm(delta))
        span = max((hi - lo)[:2])
        poses = {}
        for margin in (PITCH / 2, PITCH, 0):
            height = hi[2] + margin
            factor = height / nominal[2]
            if not 0.6 <= factor <= 1.4:
                continue
            widths = (factor, (span + PITCH) / max(nominal[:2]), (span + PITCH / 2) / max(nominal[:2]))
            for width in widths:
                if not 0.5 <= width <= 1.5:
                    continue
                size = tuple(np.r_[nominal[:2] * width, height].round(4).tolist())
                if size not in set(_sizes(offer, dict(answer, size=list(size)), {})):
                    continue
                for turn, distance in product(range(4), (0, PITCH / 2, PITCH)):
                    position = (*(mid[:2] + direction * distance).round(4).tolist(), 0.0)
                    poses[size, turn, position] = dict(
                        position=list(position),
                        size=list(size),
                        turn=turn,
                        basis=f"shared{frames[0]}+{frames[1]}/floor_scale",
                    )
        # A single common measured part, up to 9 sizes, 4 turns and 3 offsets.
        if poses:
            return list(poses.values())
    return []
