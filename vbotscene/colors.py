"""Project calibrated RGB onto eligible visible materials before cutting walls."""

from collections import defaultdict

import numpy as np
from PIL import Image

from .finishes import fixed_swatch, surface
from .raster import render

GATE = 0.135
DONOR_RANGE = 1.5


def _consistent(z, ref):
    """A nearer measured surface is evidence for occlusion, especially up close."""
    dz = z - ref
    return (dz <= np.minimum(0.075, 0.030 + 0.012 * ref)) & (
        -dz <= np.minimum(0.095, 0.050 + 0.015 * ref)
    )


def _receives_rgb(part):
    """Preserve designed finishes and any translucent material across all views."""
    return fixed_swatch(part) is None


class Projection:
    def __init__(self, mesh):
        self.mesh = mesh
        tri = mesh.xyz
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.normals = n / np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-20)
        self.ids = np.r_[mesh.ids, -1].astype(np.int32)
        assert self.ids.min() == -1 and self.ids.max() < len(mesh.parts)
        # Record display colours only to flag spill on nearby surfaces.
        self.observe = np.array(
            [_receives_rgb(p) or surface(p) == "display" for p in mesh.parts] + [False]
        )

    def sample_frame(self, inputs, i, photo, *, evidence=None):
        # Reject only when color is unreliable. Keep the original observations intact.
        eye, K = inputs.poses[i], inputs.K[i]
        _, z, ids = render(
            self.mesh.xyz,
            self.mesh.rgba,
            np.arange(len(self.mesh.xyz)),
            eye,
            K,
            inputs.width,
            inputs.height,
        )
        sl = self.ids[ids]
        ref = inputs.z[i]
        # Protected opaque surfaces still occlude. Glass passes through to the
        # nearest opaque surface. The final slot handles background (-1).
        visible = inputs.valid[i] & self.observe[sl]
        dz = np.abs(z - ref)
        clean = np.zeros_like(visible)
        core = sl[1:-1, 1:-1]
        clean[1:-1, 1:-1] = (
            (core == sl[:-2, 1:-1])
            & (core == sl[2:, 1:-1])
            & (core == sl[1:-1, :-2])
            & (core == sl[1:-1, 2:])
            & (core == sl[:-2, :-2])
            & (core == sl[:-2, 2:])
            & (core == sl[2:, :-2])
            & (core == sl[2:, 2:])
        )
        visible &= clean
        ok = visible & _consistent(z, ref)
        y, x = np.where(ok)
        if not len(y) and evidence is None:
            return []
        # Retain the denominator before depth gating. A tiny patch of matching
        # depth can otherwise recolour a whole, badly misregistered surface.
        interior = np.bincount(sl[visible], minlength=len(self.mesh.parts))
        consistent = np.bincount(sl[ok], minlength=len(self.mesh.parts))
        if evidence is not None:
            # Include every visible interior, even views that produce zero RGB votes.
            conflict = visible & (ref - z > np.maximum(0.25, 0.1 * ref))
            early = np.bincount(sl[conflict], minlength=len(self.mesh.parts))
            evidence.observe(interior, consistent, early)
        if not len(y):
            return []
        n = self.normals[ids[y, x]] @ eye[:3, :3]
        # Use camera-space ray at the original integer pixel center including skew.
        rays = np.c_[x, y, np.ones_like(x)] @ np.linalg.inv(K).T
        front = np.abs(np.einsum("ij,ij->i", rays, n)) / np.linalg.norm(rays, axis=1)
        # Near-grazing surfaces have poor spatial localization.
        use = front >= 0.22
        x, y, front = x[use], y[use], front[use]
        if evidence is not None:
            world = (rays[use] @ eye[:3, :3].T) * z[y, x, None] + eye[:3, 3]
        labels = sl[y, x]
        ix = np.argsort(labels, kind="stable")
        counts = np.bincount(labels, minlength=len(self.mesh.parts))
        ends = counts.cumsum()
        out = []
        for j in np.flatnonzero(counts >= 5):
            p = ix[ends[j] - counts[j] : ends[j]]
            a, b = y[p], x[p]
            err = dz[a, b]
            # Prefer interior pixels that also agree closely with measured depth.
            precise = err <= np.minimum(0.055, 0.020 + 0.010 * ref[a, b])
            if precise.sum() >= max(12, 0.20 * len(p)):
                p = p[precise]
                a, b = y[p], x[p]
                err = err[precise]
            c = photo[a, b, :]
            if evidence is not None:
                xy = world[p, :2] if self.mesh.parts[j]["role"] == "wall" else None
                evidence.patch(j, i, world[p, 2], world_xy=xy)
            med = np.median(c, axis=0)
            # Store a real interior RGB value, preferring high quality when tied.
            e = np.mean(np.abs(c - med), axis=1)
            k = int(np.argmin(e + err * 65 + (1 - front[p]) * 1.5))
            residual = float(np.median(err))
            cosine = float(np.median(front[p]))
            w = (min(len(p), 1600) ** 0.5) * (0.25 + 0.75 * cosine) / (1.0 + (residual / 0.04) ** 2)
            mad = float(np.median(e))
            w /= 1.0 + (mad / 40) ** 2
            w *= min(1.0, (consistent[j] / (0.25 * interior[j])) ** 0.5)
            if med.max() <= 5 or med.min() >= 250:
                w *= 0.35
            out.append(
                dict(
                    slot=int(j),
                    i=int(i),
                    u=int(b[k]),
                    v=int(a[k]),
                    rgb=c[k].tolist(),
                    z_m=round(float(ref[a[k], b[k]]), 5),
                    z_render_m=round(float(z[a[k], b[k]]), 5),
                    support=len(p),
                    interior_px=int(interior[j]),
                    consistent_px=int(consistent[j]),
                    w=round(w, 5),
                    mad=round(mad, 2),
                )
            )
        return out


def weighted_median(c, w):
    ix = np.argsort(c, axis=0, kind="stable")
    accum = np.cumsum(w[ix], axis=0)
    ids = (accum >= w.sum() / 2).argmax(axis=0)
    return c[ix[ids, np.arange(3)], np.arange(3)]


def _exposure(bins):
    """Estimate view brightness drift from repeated, well-supported finishes.

    Estimate relative changes only. Never alter the stored photographic pixels.
    """
    votes = defaultdict(list)
    for rows in bins.values():
        samples = {}
        for r in rows:
            if r["support"] < 50 or r.get("mad", 0) > 22:
                continue
            y = float(np.dot(r["rgb"], [0.2126, 0.7152, 0.0722]))
            if 20 < y < 235:
                samples[r["i"]] = np.log(y)
        if len(samples) < 3:
            continue
        mid = np.median(list(samples.values()))
        for i, value in samples.items():
            votes[i].append(value - mid)
    result = {}
    for i, group in votes.items():
        if len(group) < 3:
            continue
        delta = np.median(group)
        if np.median(np.abs(group - delta)) <= 0.09:
            result[i] = float(np.clip(delta, -0.25, 0.25))
    return result


def swatch(rows, eyes, exposure=None):
    if not rows:
        return None
    xyz = eyes[[r["i"] for r in rows]]
    # Stop stationary or slow camera segments from overwhelming other viewpoints.
    _, inv, counts = np.unique(
        np.floor(xyz / 0.25).astype(int), axis=0, return_inverse=True, return_counts=True
    )
    w = np.array([r["w"] for r in rows]) / np.sqrt(counts[inv.reshape(-1)])
    c = np.array([r["rgb"] for r in rows], float)
    shift = np.array([(exposure or {}).get(r["i"], 0.0) for r in rows])
    # Compare like exposures first, then choose a real pixel near neutral exposure.
    adjusted = c * np.exp(-shift[:, None])
    center = weighted_median(adjusted, w)
    dist = np.mean(abs(adjusted - center), axis=1)
    # Exclude extreme photometric outliers. Retain the actual pixel closest to consensus.
    limit = max(20.0, min(45.0, float(np.median(dist) * 2.5)))
    keep = dist <= limit
    if not np.any(keep):
        keep[np.argmin(dist)] = True
    q = np.flatnonzero(keep)
    n = sum(rows[k]["support"] for k in q)
    if n < 12:
        return None
    center = weighted_median(adjusted[keep], w[keep])
    residual = abs(c[keep] - center).mean(1)
    score = residual + 5 * (1 - w[keep] / w[keep].max()) + 14 * abs(shift[keep])
    pick = int(q[np.argmin(score)])
    anchor = rows[pick]
    baseline = np.linalg.norm(xyz[keep] - xyz[pick], axis=1)
    # Stationary repeats and isolated pixels do not provide independent support.
    enough = np.array([rows[k]["support"] >= 12 for k in q])
    multi = bool(anchor["support"] >= 12 and ((baseline >= 0.1) & enough).any())
    # Older cached votes have no per-part depth coverage statistics.
    ratios = [
        rows[k]["consistent_px"] / rows[k]["interior_px"]
        for k in q
        if rows[k].get("interior_px") and "consistent_px" in rows[k]
    ]
    return dict(
        mode="multi" if multi else "limited",
        rgb=anchor["rgb"],
        pixel={k: anchor[k] for k in ["i", "u", "v", "z_m", "z_render_m"]},
        supporting_frames=[int(rows[k]["i"]) for k in q],
        n_pixels=n,
        max_baseline_m=round(float(baseline.max()), 3),
        candidate_frames=len(rows),
        best_depth_coverage=round(float(max(ratios)), 5) if ratios else None,
        largest_patch_px=max(rows[k]["support"] for k in q),
        spread=round(float(np.median(abs(c[keep] - center).mean(1))), 2),
        source_depth_error_m=round(anchor["z_render_m"] - anchor["z_m"], 5),
        source_log_brightness_offset=round(float(shift[pick]), 4),
        exposure_checked=bool(exposure and anchor["i"] in exposure),
    )


def _weak_materials(parts, direct):
    """Protect a small secondary finish from sampling the main material by mistake."""
    groups = defaultdict(list)
    for i, r in direct.items():
        if r and parts[i]["asset"] != "box":
            groups[parts[i]["component"]].append(i)
    rejects = {}
    for indices in groups.values():
        for i in indices:
            detail = direct[i]
            for j in indices:
                primary = direct[j]
                if primary["mode"] != "multi" or primary["n_pixels"] < 5 * detail["n_pixels"]:
                    continue
                contrast = np.abs(np.subtract(parts[i]["color"], parts[j]["color"])).mean()
                observed = np.abs(np.subtract(detail["rgb"], primary["rgb"])).mean()
                if contrast < 35 or observed >= 15:
                    continue
                # Distinct finishes can have the same true colour. Respect a strong match.
                if (
                    detail["mode"] == "multi"
                    and len(detail["supporting_frames"]) >= 3
                    and detail["n_pixels"] >= 80
                    and abs(detail["source_depth_error_m"]) <= 0.04
                    and detail["spread"] <= 15
                ):
                    continue
                rejects[i] = dict(
                    reason="weak_secondary_finish",
                    neighbour=parts[j]["key"],
                    rejected_rgb=detail["rgb"],
                    rejected_pixel=detail["pixel"],
                )
                break
    return rejects


def _insufficient_support(direct):
    """A weak sample stays auditable but cannot repaint a material or serve as a donor."""
    rejects = {}
    for slot, vote in direct.items():
        if not vote:
            continue
        multi = vote["mode"] == "multi"
        coverage = vote["best_depth_coverage"]
        if coverage is not None and coverage < (0.015 if multi else 0.06):
            reason = "low_depth_coverage"
        elif not multi and vote["largest_patch_px"] < 48:
            reason = "small_single_view"
        else:
            continue
        rejects[slot] = dict(
            reason=reason,
            rejected_rgb=vote["rgb"],
            rejected_pixel=vote["pixel"],
            best_depth_coverage=coverage,
            largest_patch_px=vote["largest_patch_px"],
            n_pixels=vote["n_pixels"],
        )
    return rejects


def screen_ambiguities(parts, bounds, direct):
    """A saturated swatch apparently continuing a neighbouring display is ambiguous.
    Do not use a rejected estimate as a donor. No replacement hue is synthesized.
    """

    displays = [
        j for j, r in direct.items() if r and r["mode"] == "multi" and surface(parts[j]) == "display"
    ]
    rejects = {}
    for i, r in direct.items():
        if not r or surface(parts[i]) == "display":
            continue
        a = np.array(r["rgb"], float)
        if np.ptp(a) < 100:
            continue
        for j in displays:
            b = np.array(direct[j]["rgb"], float)
            if np.ptp(b) < 90:
                continue
            lo, hi = bounds[parts[i]["component"]]
            u, v = bounds[parts[j]["component"]]
            gap = float(np.linalg.norm(np.maximum(0, np.maximum(lo - v, u - hi))))
            if gap > GATE:
                continue
            x = a - a.mean()
            y = b - b.mean()
            if np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)) < 0.97:
                continue
            if len(set(r["supporting_frames"]) & set(direct[j]["supporting_frames"])) < 2:
                continue
            rejects[i] = dict(
                reason="possible_display_spill",
                neighbour=parts[j]["key"],
                gap_m=round(gap, 4),
                rejected_rgb=r["rgb"],
                rejected_pixel=r["pixel"],
            )
            break
    return rejects


def solve(parts, bounds, obs, eyes, exclude_mod=None):
    positions = {k: b.mean(0) for k, b in bounds.items()}
    eligible = [i for i, p in enumerate(parts) if _receives_rgb(p)]
    bins = defaultdict(list)
    for row in obs:
        if exclude_mod is None or row["i"] % 5 != exclude_mod:
            bins[row["slot"]].append(row)
    # A protected slot can neither donate nor borrow RGB, even with cached observations.
    exposure = _exposure({i: bins[i] for i in eligible})
    direct = {i: swatch(bins[i], eyes, exposure) for i in eligible}
    displays = {
        i: swatch(bins[i], eyes, exposure) for i, p in enumerate(parts) if surface(p) == "display"
    }
    rejects = screen_ambiguities(parts, bounds, direct | displays)
    for i in rejects:
        direct[i] = None
    rejects.update(_weak_materials(parts, direct))
    rejects.update({i: r for i, r in _insufficient_support(direct).items() if i not in rejects})
    for i in rejects:
        direct[i] = None
    has = [j for j, r in direct.items() if r is not None]
    answer = [fixed_swatch(p) or dict(mode="original", rgb=p["color"]) for p in parts]
    for i in eligible:
        p = parts[i]
        cmp = p["component"]
        if i in rejects:
            answer[i]["rejection"] = rejects[i]
            continue
        if direct[i] is not None:
            answer[i] = direct[i]
            continue
        can = []
        for j in has:
            b = parts[j]
            same_asset = p["asset"] == b["asset"]
            family = p["material"].split(".")[0] == b["material"].split(".")[0]
            near = float(np.linalg.norm(positions[cmp] - positions[b["component"]]))
            same_group = cmp.rpartition("/")[0] == b["component"].rpartition("/")[0]
            if not same_group or near > DONOR_RANGE or p["role"] != b["role"]:
                continue
            if near > 1e-6 and direct[j]["mode"] != "multi":
                continue
            if not same_asset or not family or p["color"] != b["color"]:
                continue
            can.append((direct[j]["mode"] != "multi", near, j))
        if can:
            _, sep, j = min(can)
            ref = direct[j]
            answer[i] = dict(
                mode="shared",
                rgb=ref["rgb"],
                pixel=ref["pixel"],
                donor=parts[j]["key"],
                distance_m=round(sep, 3),
            )
    return answer


def sample(mesh, scan, *, evidence=None):
    proj = Projection(mesh)
    rows = []
    for i in range(scan.n):
        with Image.open(scan.photos / f"{i:04d}.jpg") as im:
            if im.size != (scan.width, scan.height):
                raise ValueError(f"Frame {i} and depth resolution differ")
            photo = np.array(im.convert("RGB"))
        rows.extend(proj.sample_frame(scan, i, photo, evidence=evidence))
    bounds = {}
    for i, p in enumerate(mesh.parts):
        xyz = mesh.xyz[mesh.ids == i]
        key = p["component"]
        a = np.array([xyz.min((0, 1)), xyz.max((0, 1))])
        if key in bounds:
            a = np.stack([np.minimum(bounds[key][0], a[0]), np.maximum(bounds[key][1], a[1])])
        bounds[key] = a
    return {
        p["key"]: r for p, r in zip(mesh.parts, solve(mesh.parts, bounds, rows, scan.eyes), strict=True)
    }
