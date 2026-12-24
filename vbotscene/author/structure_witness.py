"""Structure-only reprojection on sensor support frozen before examining a draft.

The survey has already removed dynamically masked pixels. A pixel belongs to
at most one measured face, independently of the author's wall IDs or floor.
Unsupported columns are unknown and break runs of mismatch. Even a long run
is evidence to investigate, never a decision to add or remove a wall.
"""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import export
from ..geometry import build, geometry
from ..raster import render
from ..section import prepare

STEP = 0.09
TOL = 0.135
_ROLES = {"floor": 1, "wall": 2, "trim": 3, "door": 4, "divider": 5, "glass": 6}


def _static(scan, i, limit):
    z = scan.z[i]
    mask = scan.valid[i] & (z >= 0.25) & (z <= limit)
    if getattr(scan, "dynamic", None) is not None:
        mask &= ~scan.dynamic[i]
    return mask


def _spans(planes, profiles):
    groups = []
    offset = 0
    for p in planes.values():
        u = int(p["axis"] == "y")
        a, b = p["start"][u], p["end"][u]
        z0, z1 = p["z_range_m"]
        intervals = profiles[p["id"]]["strong"]
        if b - a < 2.0 or z1 - z0 < 1.15 or sum(j - i for i, j in intervals) < 0.45 - 1e-6:
            continue
        size = int(np.rint((b - a) / STEP))
        if abs(size * STEP - (b - a)) > 1e-4:
            raise ValueError("survey face does not use the 9 cm grid")
        mid = a + (np.arange(size) + 0.5) * STEP
        support = np.logical_or.reduce([(mid >= x) & (mid < y) for x, y in intervals])
        groups.append(
            dict(
                id=p["id"],
                axis=p["axis"],
                u=u,
                at=p["start"][1 - u],
                start=a,
                end=b,
                z0=z0,
                z1=z1,
                support=support,
                offset=offset,
                size=size,
            )
        )
        offset += size
    return groups, offset


def _assign(scan, frame, uv, groups):
    z = scan.z[frame]
    good = _static(scan, frame, 6)
    keep = good[1:-1, 1:-1] & good[1:-1, :-2] & good[1:-1, 2:] & good[:-2, 1:-1] & good[2:, 1:-1]
    rays = scan.poses[frame, :3, :3] @ np.linalg.inv(scan.K[frame])
    rel = (uv @ rays.T) * np.where(good, z, 0.0)[..., None]
    keep &= (rel[1:-1, 1:-1] ** 2).sum(-1) <= 36
    ids = np.flatnonzero(keep)
    world = rel[1:-1, 1:-1][keep] + scan.eyes[frame]
    dx = rel[1:-1, 2:][keep] - rel[1:-1, :-2][keep]
    dy = rel[2:, 1:-1][keep] - rel[:-2, 1:-1][keep]
    normal = np.cross(dx, dy)
    length = np.linalg.norm(normal, axis=1)
    valid = (length > 1e-10) & ((dx * dx).sum(1) < 0.18**2) & ((dy * dy).sum(1) < 0.18**2)
    valid &= (world[:, 2] > 0.20) & (abs(normal[:, :2]).max(1) > 0.90 * length)
    world, ids = world[valid], ids[valid]
    axes = np.argmax(abs(normal[valid, :2]), axis=1)
    best = np.full(len(ids), np.inf)
    cols = np.full(len(ids), -1, dtype=int)
    for g in groups:
        u = g["u"]
        if abs(scan.eyes[frame, 1 - u] - g["at"]) > 6.09:
            continue
        dist = abs(world[:, 1 - u] - g["at"])
        eligible = (
            (axes == 1 - u)
            & (dist <= 0.09)
            & (dist < best)
            & (world[:, u] >= g["start"])
            & (world[:, u] < g["end"])
            & (world[:, 2] >= g["z0"])
            & (world[:, 2] <= g["z1"])
        )
        j = np.flatnonzero(eligible)
        ix = np.floor((world[j, u] - g["start"]) / STEP).astype(int).clip(0, g["size"] - 1)
        ok = g["support"][ix]
        best[j[ok]] = dist[j[ok]]
        cols[j[ok]] = ix[ok] + g["offset"]
    ok = cols >= 0
    y, x = np.divmod(ids[ok], scan.width - 2)
    return ((y + 1) * scan.width + x + 1).astype("i4"), cols[ok], world[ok, 2]


def _mask(scan, groups, size):
    """Cache only sparsely sampled pixels. Require height support in two separated views."""
    counts = np.zeros((scan.n, size), dtype="i8")
    high = np.zeros_like(counts, dtype=bool)
    uv = np.ones((scan.height, scan.width, 3))
    uv[..., 1], uv[..., 0] = np.ogrid[: scan.height, : scan.width]
    samples = []
    for i in range(scan.n):
        if not groups:
            samples.append((np.empty(0, dtype="i4"), np.empty(0, dtype="i4")))
            continue
        pixels, cols, height = _assign(scan, i, uv, groups)
        counts[i] = np.bincount(cols, minlength=size)
        lo = np.full(size, np.inf)
        hi = -lo
        np.minimum.at(lo, cols, height)
        np.maximum.at(hi, cols, height)
        high[i] = (counts[i] >= 4) & (hi - lo >= 0.45) & (hi >= 1.35)
        samples.append((pixels, cols.astype("u2" if size <= 65536 else "i4")))
    dual = np.zeros(size, bool)
    for v in scan.eyes[:, :2].T:
        far = np.where(high, v[:, None], -np.inf).max(axis=0)
        near = np.where(high, v[:, None], np.inf).min(axis=0)
        dual |= far - near >= 0.50
    counts[:, ~dual] = 0
    for i, (pixels, cols) in enumerate(samples):
        take = dual[cols]
        samples[i] = (pixels[take], cols[take])
    return counts, samples


def _layers(scene):
    """Round-trip the same full-height GLB as delivery, including frame cuts and glass."""
    with TemporaryDirectory() as folder:
        path = Path(folder) / "full.glb"
        export.save(path, build(prepare(scene), None), {}, {})
        raw = path.read_bytes()
    doc = json.loads(raw[20 : 20 + int.from_bytes(raw[12:16], "little")])
    nodes = {n["name"]: n["extras"] for n in doc["nodes"] if "mesh" in n}
    objects = {g["id"]: g for g in scene["objects"]}
    xyz, roles = [], []
    for key, _, vertices in geometry(raw):
        attr = nodes[key]
        role = attr["role"]
        component = attr["component"]
        group = component.split("/")[0]
        if role == "other" and group.startswith("__screen_") and group[9:] in objects:
            role = "divider"
        if role == "other" and (
            objects.get(group, {}).get("fixed_profile") or objects.get(group, {}).get("structural_point")
        ):
            role = "divider"
        if role not in _ROLES:
            continue
        piece = vertices[:, [0, 2, 1]].reshape(-1, 3, 3) * [1, -1, 1]
        xyz.append(piece)
        roles.append(np.full(len(piece), _ROLES[role], dtype="i4"))
    if not roles:
        raise ValueError("Structure must contain physical geometry")
    parts = np.concatenate(roles)
    tri = np.concatenate(xyz)
    colors = np.full((len(parts), 4), 255, dtype="u1")
    opaque = parts != _ROLES["glass"]
    if opaque.all():
        return (tri, colors, parts), None
    return (tri[opaque], colors[opaque], parts[opaque]), (tri, colors, parts)


def _ratio(a, b):
    return round(int(a) * 100 / int(b), 4) if b else None


def _runs(mask):
    changes = np.diff(np.asarray(mask, dtype="i1"), prepend=0, append=0)
    for lo, hi in np.flatnonzero(changes).reshape(-1, 2):
        yield int(lo), int(hi)


def _views(eyes, seen, misses):
    """Prioritize failed pixels. Keep a baseline if the most relevant frame allows one."""
    rank = [int(i) for i in np.lexsort((-seen, -misses)) if seen[i]]
    if not rank:
        return []
    result = rank[:1]
    for i in rank[1:]:
        if np.max(abs(eyes[i, :2] - eyes[result[0], :2])) >= 0.5:
            result.append(i)
            break
    return result


def _interval(face, a, b):
    def count(key):
        return sum(face[key][a:b])

    raw = count("samples")
    hits = count("hits")
    opaque = count("opaque")
    early = count("early")
    kind = "mismatch"
    if opaque * 2 >= raw > 2 * hits:
        kind = "glass"
    elif early * 2 >= raw:
        kind = "early"
    return dict(
        plane=face["plane"],
        axis=face["axis"],
        at=face["at"],
        span=[round(face["start"] + p * STEP, 5) for p in (a, b)],
        length_m=round((b - a) * STEP, 2),
        kind=kind,
        pixels=raw,
        matched=hits,
        early=early,
        opaque=opaque,
    )


def _digest(obj):
    payload = json.dumps(obj, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class Witness:
    """One reusable static measurement per survey. Only evaluate() sees the modeled architecture."""

    def __init__(self, survey):
        self.scan = survey.static
        self.groups, self.size = _spans(survey.planes, survey.profiles)
        self.counts, self.samples = _mask(self.scan, self.groups, self.size)
        self.mask_sha = _digest([self.counts.shape, hashlib.sha256(self.counts.tobytes()).hexdigest()])
        self.grid_sha = _digest(
            [
                self.mask_sha,
                self.scan.poses.tolist(),
                self.scan.K.tolist(),
                [[f[k] for k in ("id", "axis", "at", "start", "end", "z0", "z1")] for f in self.groups],
            ]
        )

    def evaluate(self, scene):
        s = self.scan
        opaque, panes = _layers(scene)
        hits = np.zeros_like(self.counts)
        opaque_counts = np.zeros(self.size, dtype="i8")
        early_counts = np.zeros(self.size, dtype="i8")
        glass_counts = np.zeros(self.size, dtype="i8")
        near_total = near_early = 0
        frame_counts = []
        for i, (at, columns) in enumerate(self.samples):
            pose = (s.poses[i], s.K[i], s.width, s.height)
            _, depth, role = render(*opaque, *pose)
            diff = depth - s.z[i]
            premature = (diff < -TOL) & (role >= 2)
            near = _static(s, i, 2)
            near_total += int(near.sum())
            count = int((premature & near).sum())
            near_early += count
            frame_counts.append(count)
            if not len(at):
                continue

            # Opaque-only tests detect an early solid barrier, even behind glass.
            early_counts += np.bincount(columns[premature.ravel()[at]], minlength=self.size)
            support = (abs(diff.ravel()[at]) <= TOL) & (role.ravel()[at] >= 2)
            opaque_counts += np.bincount(columns[support], minlength=self.size)
            if panes:
                _, depth, role = render(*panes, *pose)
                good = abs(depth.ravel()[at] - s.z[i].ravel()[at]) <= TOL
                support = good & (role.ravel()[at] >= 2)
                glass = good & (role.ravel()[at] == _ROLES["glass"])
                glass_counts += np.bincount(columns[glass], minlength=self.size)
            hits[i] = np.bincount(columns[support], minlength=self.size)

        counts = self.counts.sum(0)
        wall = hits.sum(0)
        explained = (counts > 0) & (2 * wall >= counts)
        failed = (counts > 0) & ~explained
        gaps, faces = [], []
        for g in self.groups:
            idx = slice(g["offset"], g["offset"] + g["size"])
            if not counts[idx].any():
                continue
            profile = np.where(
                counts[idx] == 0,
                ".",
                np.where(explained[idx], "w", np.where(2 * opaque_counts[idx] >= counts[idx], "a", "x")),
            )
            face = dict(
                plane=g["id"],
                axis=g["axis"],
                at=g["at"],
                start=g["start"],
                samples=counts[idx].tolist(),
                hits=wall[idx].tolist(),
                profile="".join(profile),
                opaque=opaque_counts[idx].tolist(),
                early=early_counts[idx].tolist(),
            )
            faces.append(face)
            for a, b in _runs(failed[idx]):
                src = slice(g["offset"] + a, g["offset"] + b)
                seen = self.counts[:, src].sum(1)
                misses = seen - hits[:, src].sum(1)
                views = _views(s.eyes, seen, misses)
                gaps.append(
                    dict(
                        **_interval(face, a, b),
                        frames=views,
                        frame_misses=[int(misses[i]) for i in views],
                    )
                )
        gaps.sort(key=lambda g: (-g["length_m"], -g["pixels"], g["plane"], g["span"]))
        n = int(counts.sum())
        return dict(
            grid_sha256=self.grid_sha,
            long_mask_sha256=self.mask_sha,
            long_pixels=n,
            long_wall=int(wall.sum()),
            long_glass=int(glass_counts.sum()),
            long_opaque=int(opaque_counts.sum()),
            long_early=int(early_counts.sum()),
            long_pct=_ratio(wall.sum(), n),
            opaque_pct=_ratio(opaque_counts.sum(), n),
            long_columns=int((counts > 0).sum()),
            matched_columns=int(explained.sum()),
            near_early_pct=_ratio(near_early, near_total),
            near=near_total,
            near_early=near_early,
            near_early_per_frame=frame_counts,
            longest_gap_m=(gaps[0]["length_m"] if gaps else 0.0) if n else None,
            gaps=gaps,
            faces=faces,
        )


def _changes(before, after, *, recovered=False):
    """Report disjoint intervals with frames from the side showing the mismatch."""
    changes = []
    for old, new in zip(before["faces"], after["faces"], strict=True):
        for key in ("plane", "axis", "at", "start", "samples"):
            if old[key] != new[key]:
                raise ValueError("Incompatible measured faces")
        failed = [x == "w" and y in "ax" for x, y in zip(old["profile"], new["profile"], strict=True)]
        for a, b in _runs(failed):
            previous, current = (new, old) if recovered else (old, new)
            issue = _interval(current, a, b)
            issue["previous_matched"] = sum(previous["hits"][a:b])
            if recovered:
                issue["kind"] = _interval(new, a, b)["kind"]
            issue["frames"] = next(
                g["frames"]
                for g in after["gaps"]
                if g["plane"] == issue["plane"]
                and g["span"][0] <= issue["span"][0]
                and g["span"][1] >= issue["span"][1]
            )
            changes.append(issue)
    return sorted(changes, key=lambda row: -row["length_m"])


def compare(before, after):
    """Compare snapshots on an identical immutable observation grid, without cancellation."""
    if before["grid_sha256"] != after["grid_sha256"]:
        raise ValueError("Different witness grids")
    losses, gains = _changes(before, after), _changes(after, before, recovered=True)

    def delta(key):
        a, b = before[key], after[key]
        return round(b - a, 4) if a is not None and b is not None else None

    return dict(
        losses=losses,
        gains=gains,
        lost_m=round(sum(x["length_m"] for x in losses), 2),
        gained_m=round(sum(x["length_m"] for x in gains), 2),
        long_pct_delta=delta("long_pct"),
        near_early_pct_delta=delta("near_early_pct"),
    )
