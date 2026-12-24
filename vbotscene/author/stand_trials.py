"""Read-only tabletop hypotheses for a disputed two-sided freestanding object.

Only the reviewer may establish that both coloured patches belong to the same
object, that its top is centred, and that the proposed supports are real.
Neither a bounding box nor the inferred height certifies physical contact.
"""

import numpy as np
from PIL import Image

from ..geometry import build
from ..raster import render
from . import chroma_witness, joint_geometry, pad_support
from .hybrid_evidence import separated_pair
from .item_preflight import _size_problem
from .item_surfaces import bounds
from .object_review import _interior, _masks
from .surface_delta import compare_views

_STEP = 0.015
_RANGE = 4.0
_MAX_CELLS = 650_000
_MAX_VIEWS = 8


def _grid(patches, limits):
    spans = np.array([p["extent_m"] for p in patches])
    a, b = spans.min((0, 1)), spans.max((0, 1))
    margin = max(limits) / 2
    if not np.all(np.isfinite(spans)) or np.prod(np.ceil((b - a + 2 * margin) / _STEP)) > _MAX_CELLS:
        return None
    grid = [np.arange(start - margin, stop + margin, _STEP) for start, stop in zip(a, b, strict=True)]
    return np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, 3)


def _hull(scan, xyz, masks):
    """Require two separated first hits and a third confirming colour view.

    A nearer occluder, invalid pixel or dynamic pixel cannot vote either way.
    """
    votes, rejected = np.zeros((2, len(xyz)), dtype="u1")
    near = {}
    paired = np.zeros(len(xyz), bool)
    for i, mask in masks.items():
        cam = (xyz - scan.eyes[i]) @ scan.poses[i, :3, :3]
        front = np.flatnonzero((cam[:, 2] > 0.25) & (np.linalg.norm(cam, axis=1) <= _RANGE))
        p = cam[front] @ scan.K[i].T
        x, y = np.rint(p[:, :2] / p[:, 2:]).astype(int).T
        ok = (x >= 0) & (x < scan.width) & (y >= 0) & (y < scan.height)
        j, x, y = front[ok], x[ok], y[ok]
        dz = scan.z[i, y, x] - cam[j, 2]
        visible = chroma_witness._static(scan, i)[y, x] & (dz >= -0.10)
        hit = mask[y, x] & visible
        votes[j] += hit
        rejected[j] += visible & ~hit
        current = np.zeros(len(xyz), bool)
        current[j] = hit & (dz <= 0.10)
        for other, old in near.items():
            if np.linalg.norm(scan.eyes[i, :2] - scan.eyes[other, :2]) >= 0.20:
                paired |= current & old
        near[i] = current
    return xyz[paired & (votes >= 3) & (rejected <= 1)]


def _crest(scan, masks, axis, points, hue):
    """A centred crest can extend above the densely matched surface.

    Intersect coloured rays with the vertical midplane and pool views equally.
    Do not treat the upper edge as a triangulated hit or a support plane.
    """
    estimation = []
    center = np.median(points, axis=0)
    side = 1 - axis
    width = np.ptp(points[:, side])
    # Do not require depth continuity right at a photographed silhouette.
    # The hue mask below is only used to estimate the vertical extent, never as a
    # 3-D measurement. These registered photos have already passed _photo checks.
    for i in masks:
        try:
            with Image.open(scan.photos / f"{i:04d}.jpg", formats=["JPEG"]) as image:
                if image.size != (scan.width, scan.height) or image.getexif():
                    continue
                h, s, v = np.asarray(image.convert("HSV")).transpose(2, 0, 1)
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
        diff = abs(h.astype(int) - hue)
        mask = (
            (np.minimum(diff, 255 - diff) <= 14)
            & (s >= 102)
            & (v >= 48)
            & (s.astype(int) * v >= 36 * 255)
        )
        mask &= scan.valid[i]
        if getattr(scan, "dynamic", None) is not None:
            mask &= ~scan.dynamic[i]
        y, x = np.nonzero(mask)
        rays = np.c_[x, y, np.ones(len(x))] @ scan.unproject[i].T
        depth = (center[axis] - scan.eyes[i, axis]) / np.where(
            abs(rays[:, axis]) < 0.001, np.nan, rays[:, axis]
        )
        hits = scan.eyes[i] + rays * depth[:, None]
        ok = (depth > 0.25) & (np.linalg.norm(hits - scan.eyes[i], axis=1) <= _RANGE)
        ok &= abs(hits[:, side] - center[side]) < width * 0.5
        if ok.sum() >= 20:
            estimation.append(float(np.quantile(hits[ok, 2], 0.99)))
    if len(estimation) < 3:
        return None
    return float(np.median(estimation))


def _outline(scan, row, offer, views):
    hue = chroma_witness._hue(row["item"]["color"])
    grid = _grid(row["colour_patches"], offer["max_size"])
    if hue is None or grid is None:
        return None
    masks = {i: mask for i in views if (mask := chroma_witness._photo(scan, i, hue)) is not None}
    if len(masks) < 3 or any(not set(p["frames"]) <= masks.keys() for p in row["colour_patches"]):
        return None
    points = _hull(scan, grid, masks)
    if len(points) < 100:
        return None
    lo, hi = np.quantile(points, [0.01, 0.99], axis=0)
    axis = int(np.argmax((hi - lo)[:2]))
    if hi[axis] - lo[axis] < 1.25 * (hi[1 - axis] - lo[1 - axis]):
        return None
    for p in row["colour_patches"]:
        if not separated_pair(p["frames"], scan.eyes, 0.20):
            return None
        a, b = np.array(p["extent_m"])
        if not (((a - _STEP <= points) & (points <= b + _STEP)).all(axis=1)).any():
            return None
    base = float(np.quantile(points[:, 2], 0.001))
    apex = _crest(scan, masks, axis, points, hue)
    if apex is None or apex < hi[2] - 0.03 or apex - base > offer["max_size"][2]:
        return None
    return dict(lo=lo[:2], hi=hi[:2], base=base, apex=apex, axis=axis)


def _edge(scan, row):
    """Estimate the high edge of a measured vertical face, never its unseen top."""
    lo, hi = bounds(row["item"])
    for face in row.get("measured_faces", ()):
        if face.get("coincident_wall") or face["axis"] not in {"X", "Y"}:
            continue
        axis = "XY".index(face["axis"])
        along = 1 - axis
        if min(abs(face["at"] - lo[axis]), abs(face["at"] - hi[axis])) > 0.12:
            continue
        tops = {}
        for i in row["allowed"][:_MAX_VIEWS]:
            y, x = np.nonzero(chroma_witness._static(scan, i))
            pts = chroma_witness._world(scan, i, np.c_[x, y])
            mask = (
                (abs(pts[:, axis] - face["at"]) <= 0.04)
                & (pts[:, along] > lo[along])
                & (pts[:, along] < hi[along])
            )
            mask &= (
                (pts[:, 2] > lo[2])
                & (pts[:, 2] < hi[2] + 0.25)
                & (np.linalg.norm(pts - scan.eyes[i], axis=1) < _RANGE)
            )
            pt = pts[mask]
            strips = np.floor(pt[:, along] / 0.06).astype(int)
            heights = [
                np.quantile(z, 0.99)
                for k in np.unique(strips)
                if len(z := pt[strips == k, 2]) > 20 and np.ptp(z) > 0.2
            ]
            if len(heights) >= 3:
                tops[i] = float(np.median(heights))
        if not tops:
            continue
        edge = float(np.median(list(tops.values())))
        if separated_pair([i for i, z in tops.items() if abs(z - edge) < 0.05], scan.eyes, 0.20):
            return edge
    return None


def _poses(outline, hosts, edges, offer):
    """Snap only within measured uncertainty; never stretch the supporting top."""
    base, apex, u = outline["base"], outline["apex"], outline["axis"]
    v = 1 - u
    lo, hi = outline["lo"], outline["hi"]
    center = (lo + hi) / 2
    span = hi - lo
    lower, upper = map(np.array, zip(*(bounds(row["item"]) for row in hosts.values()), strict=True))
    if any(abs(edge - base) > 0.10 for edge in edges) or np.max(abs(upper[:, 2] - base)) > 0.20:
        return
    if len(hosts) > 1:
        if np.ptp(upper[:, 2]) > 0.04 or np.ptp(edges) > 0.08:
            return
        # Require the measured footprint to straddle a real seam, not an unrelated nearby table.
        if np.min(np.minimum(upper[:, u], hi[u]) - np.maximum(lower[:, u], lo[u])) < 0.04:
            return
    left, right = lower[:, v].max(), upper[:, v].min()
    if right - left < 0.75 * span[v]:
        return
    width = min(span[v], right - left - _STEP * 2)
    if width <= 0:
        return
    center[v] = np.clip(center[v], left + width / 2 + _STEP, right - width / 2 - _STEP)
    if abs(center[v] - (lo[v] + hi[v]) / 2) > 0.06:
        return
    # Try the two ends of the lowest supported colour cell. The real contact
    # can fall anywhere within it. Do not search a separate unobserved storey.
    for contact in (base - 0.5 * _STEP, base + 0.5 * _STEP):
        yield from _turns(hosts, offer, contact, center, width, span, u, v, apex)


def _turns(hosts, offer, base, center, width, span, u, v, apex):
    pos = np.r_[center, base].round(4).tolist()
    leaders = {
        k: dict(size=[*r["item"]["size"][:2], round(pos[2] - r["item"]["position"][2], 4)])
        for k, r in hosts.items()
    }
    for turn in range(4):
        if turn % 2 != v:
            continue
        size = np.array([width, span[u], apex - base]).round(4)
        if (size < offer["min_size"]).any() or (size > offer["max_size"]).any():
            continue
        yield dict(asset=offer["name"], position=pos, size=size.tolist(), turn=turn), leaders


def _mesh(assets, group):
    objects = []
    for key, item in group.items():
        raw = [item["asset"], *item["position"], *item["size"], item["turn"]]
        objects.append(dict(id=key, role="furniture", items=[raw]))
    return build(dict(objects=objects), assets)


def _refine(view, row, uid, pose, leaders, rows, views):
    """Screen a small displacement within the measured colour volume.

    Only score this load, rendered against the corrected support group and
    the original stationary room. No downsampled view grants a citation.
    """
    scan = view.scan
    u = 1 - pose["turn"] % 2
    m = view.full
    group = {k: {**rows[k]["item"], **change} for k, change in leaders.items()}
    keys = set(group) | {uid}
    fixed = np.array([p["component"].split("/")[0] not in keys for p in m.parts])[m.ids]
    candidates = []
    for shift in (0, 2, -2, 3, -3):
        for trim in (0, 2):
            pos = pose["position"][:]
            pos[u] = round(pos[u] + shift * _STEP, 4)
            size = pose["size"][:]
            size[1] = round(size[1] - trim * _STEP, 4)
            if size[1] <= 0:
                continue
            change = dict(pose, position=pos, size=size)
            try:
                mesh = _mesh(view.assets, {uid: change, **group})
            except ValueError:
                continue
            candidates.append(dict(change=change, mesh=mesh, matched=0, early=0, good=[]))
    for i in views:
        cam = scan.poses[i], scan.K[i], scan.width, scan.height
        bg = render(m.xyz[fixed], m.rgba[fixed], m.ids[fixed], *cam)[1]
        valid = chroma_witness._static(scan, i)
        for trial in candidates:
            mesh = trial["mesh"]
            _, depth, ids = render(mesh.xyz, mesh.rgba, mesh.groups, *cam)
            inside = _interior(np.where(valid & (depth < bg) & (ids == 0), 0, -1))
            early, matched = _masks(scan.z[i], depth, inside)
            trial["matched"] += int(matched.sum())
            trial["early"] += int(early.sum())
            if inside.sum() >= 32 and matched.sum() >= 0.60 * inside.sum():
                trial["good"].append(i)
    good = [trial for trial in candidates if separated_pair(trial["good"], scan.eyes, 0.20)]
    if not good:
        return None

    def score(trial):
        old_views = set(trial["good"]).intersection(row["item"]["frames"])
        return bool(separated_pair(sorted(old_views), scan.eyes, 0.20)), trial["matched"] - trial[
            "early"
        ]

    return max(good, key=score)["change"]


def _test(session, view, rows, uid, changes, report):
    from .item_review import refit_issues

    prior = session.saved[-1]
    group = {k: {**session.current[k], **change} for k, change in changes.items()}
    if any(_size_problem(session.catalog, v["asset"], v["size"]) for v in group.values()):
        return "size"
    pads = pad_support.issues(_mesh(session.assets, group), group, [uid])
    if pads:
        report["pads"] = pads
        return "pad_support"
    # Both halves must actually bear a foot. An unrelated nearby surface
    # must not be resized just because its bounding box touches the load.
    if len(group) > 2:
        for key in changes.keys() - {uid}:
            partial = {k: v for k, v in group.items() if k != key}
            if not pad_support.issues(_mesh(session.assets, partial), partial, [uid]):
                return "unused_support"
    items = {**session.current, **group}
    if joint_geometry.check_bindings(session.doc, items):
        return "support_binding"
    after = session.assess(session.shell, items, prior["measure"])
    report["hard"] = after["hard"]
    report["votes"] = {k: after["rays"][k] for k in group}
    if after["hard"]:
        return "whole_room"
    coverage = after["measure"].report
    retained = dict(prior.get("reviewed_refits", {}))
    for k in changes:
        if k not in retained or prior["rays"][k].get("cited_depth_pair"):
            retained[k] = prior["rays"][k]
    if not coverage["supported_items"] or any(refit_issues(retained, items, after["rays"], coverage)):
        return "refit"
    if joint_geometry._relations(after) - joint_geometry._relations(dict(view=view)):
        return "relations"
    for edge in session.doc["edges"]:
        if (owners := edge.get("transferred_to")) and joint_geometry.transfer_coverage(
            edge, items, owners, after["rays"]
        )[0] < 0.8:
            return "transfer"
    pairs = {k: after["rays"][k]["cited_depth_pair"] for k in group}
    if any(
        not pair or not set(pair) <= set(rows[k]["allowed"]) & session.seen for k, pair in pairs.items()
    ):
        return "citations"
    losses = after["measure"].lost_item_support(prior["measure"])
    report["losses"] = losses
    delta = compare_views(view, after["view"], moving=group)
    report["lost_other_frames"] = [
        row["frame"] for row in delta["by_frame"] if row.get("lost_stationary_item")
    ]
    report["impact"] = {k: v for k, v in delta.items() if k not in ("by_frame", "classification")}
    report["cells"] = {
        k: coverage[k] - prior["measure"].report[k] for k in ("matched", "template", "cells_early")
    }
    report["items"] = {
        k: {
            field: after["rays"][k][field] - old[field]
            for field in ("matched_pixels", "near_pixels", "early_pixels")
        }
        for k, old in prior["rays"].items()
    }
    return _regression(uid, group, prior["rays"], after["rays"], report)


def _regression(uid, group, before, after, report):
    """No cross-item credits for unrelated furniture or missing structure.

    Local review can choose an explicit joint geometry change. This is not
    the automatic correction path: expose all host losses and new early hits.
    """
    delta = report["impact"]
    if (
        delta["lost_stationary_item"]
        or delta["lost_structure"]
        or any(p["key"].split("/")[0] not in group for p in report["losses"])
    ):
        return "other_surface"
    if (
        delta["gained"] <= delta["lost"]
        or delta["before_early"] < delta["after_early"]
        or any(report["cells"][k] < 0 for k in ("template", "matched"))
    ):
        return "room_regression"
    members = report["items"]
    for k, old in before.items():
        current = after[k]
        if old["positive_pair"] and not current["positive_pair"]:
            return "lost_pair"
        if k == uid:
            if members[k]["matched_pixels"] <= 0:
                return "no_new_load_evidence"
        elif k in group:
            if current["near_pixels"] < 0.8 * old["near_pixels"] or members[k]["early_pixels"] > 0:
                return "host_evidence"
            if members[k]["matched_pixels"] < 0 and (
                current["matched_pixels"] * old["near_pixels"]
                <= old["matched_pixels"] * current["near_pixels"]
            ):
                return "host_evidence"
        elif members[k]["matched_pixels"] < 0 or members[k]["early_pixels"] > 0:
            return "unrelated_item"
    if sum(members[k]["matched_pixels"] for k in group if k != uid) < 0:
        return "net_host_loss"
    return None


def options(session, view, rows, *, audit=None):
    """Return directions for one joint identity decision. Never edit or open views."""
    if audit is None:
        audit = {}
    if not session.saved:
        return {}
    previous = session.saved[-1]
    if (
        previous.get("protected")
        or session.unmatched
        or any(not r["confirmed"] for r in session.retired.values())
    ):
        audit["reason"] = "unresolved_history"
        return {}
    for uid, row in rows.items():
        if (
            row.get("retired")
            or row.get("mount") != "floor"
            or not row.get("nearby_top_z")
            or len(row.get("colour_patches", ())) != 2
            or row["votes"].get("positive_pair")
        ):
            continue
        log = audit[uid] = dict(trials=[], reason="missing_eligible_context")
        offers = [
            o
            for o in row.get("mount_alternatives", ())
            if o.get("mounting") == "tabletop"
            and o.get("parametric")
            and len(o.get("directions_by_turn", [])) == 4
            and o.get("min_size")
            and o.get("max_size")
            and o["name"] in session.offers
        ]
        if len(offers) != 1:
            continue
        offer = offers[0]
        keys = list(row["nearby_top_z"])
        if (
            len(keys) > 2
            or uid in keys
            or any(
                k not in rows or rows[k].get("retired") or rows[k].get("supports") != uid for k in keys
            )
        ):
            continue
        hosts = {k: rows[k] for k in keys}
        if any(
            h["mount"] != "floor"
            or not h["votes"].get("cited_depth_pair")
            or not session.offers[h["item"]["asset"]].get("parametric")
            for h in hosts.values()
        ):
            continue
        if any(
            r["item"] != session.current.get(k) or not set(r["allowed"]) <= session.seen
            for k, r in [(uid, row), *hosts.items()]
        ):
            continue
        views = sorted(
            set(row["item"]["frames"]) | {i for p in row["colour_patches"] for i in p["frames"]}
        )
        if not 3 <= len(views) <= _MAX_VIEWS or not set(views) <= set(row["allowed"]):
            continue
        log.pop("reason")
        log["frames"] = views
        outline = _outline(session.scan, row, offer, views)
        if outline is None:
            log["reason"] = "weak_colour"
            return {}
        log["outline"] = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in outline.items()}
        edges = log["edges"] = [_edge(session.scan, r) for r in hosts.values()]
        if None in edges:
            log["reason"] = "no_edge"
            return {}
        accepted = []
        fits = {}
        for pose, leaders in _poses(outline, hosts, edges, offer):
            z = pose["position"][2]
            if z not in fits:
                fits[z] = _refine(view, row, uid, pose, leaders, rows, views)
            if not fits[z]:
                continue
            pose = dict(fits[z], turn=pose["turn"])
            changes = {uid: pose, **leaders}
            detail = dict(changes=changes)
            log["trials"].append(detail)
            try:
                reason = _test(session, view, rows, uid, changes, detail)
            except ValueError as exc:
                reason = str(exc)[:180]
            detail["reason"] = reason
            if reason:
                continue
            turn = pose["turn"]
            accepted.append(
                dict(
                    turn=turn,
                    direction=offer["directions_by_turn"][turn],
                    changes=changes,
                    pairs={k: v["cited_depth_pair"] for k, v in detail["votes"].items()},
                    automatic=False,
                    impact=detail["impact"],
                )
            )
        if not log["trials"]:
            log["reason"] = "no_paired_fit" if fits else "inconsistent_dimensions"
        # Bound model-facing options to one shared configuration and its reverse.
        if accepted:
            best = max(
                accepted,
                key=lambda q: q["impact"]["gained"] - q["impact"]["lost"] - q["impact"]["new_early"],
            )
            return {
                uid: [
                    q
                    for q in accepted
                    if q["changes"][uid]["position"] == best["changes"][uid]["position"]
                ]
            }
        return {}
    return {}
