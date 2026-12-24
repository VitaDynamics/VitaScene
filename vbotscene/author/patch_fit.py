"""Recover floor-object poses from a visible vertical face, never from a voxel centroid alone."""

import numpy as np

from ..geometry import build
from ..raster import render
from .observation_coverage import BASELINE, PITCH, TOL
from .surface_fit import _pixels


def _bounds(scan, patch, boxes):
    """Check identity at the marked pixel before a 2D outline can constrain a 3D fit."""
    witness = patch["witness"]
    marks = dict(zip(witness["frames"], witness["pixels"], strict=True))
    found = {}
    for row in boxes:
        frame = row["frame"]
        if row["patch"] != patch["id"] or frame not in patch["frames"]:
            continue
        box = np.asarray(row["box"], float).reshape(2, 2) / 1000
        if (
            frame in found
            or not np.isfinite(box).all()
            or box.min() < 0
            or box.max() > 1
            or min(box[1] - box[0]) <= 0
        ):
            return {}
        if frame in marks:
            p = marks[frame] / np.array([scan.width, scan.height])
            if (p < box[0]).any() or (p > box[1]).any():
                return {}
        found[frame] = (box, row["complete"])
    if len(found) != 2 or not set(found) & marks.keys() or not any(v for _, v in found.values()):
        return {}
    left, right = found
    if np.linalg.norm(scan.eyes[left] - scan.eyes[right]) < BASELINE:
        return {}
    return found


def _seed(scan, patch, axis, boxes):
    spans = []
    for frame, (box, complete) in boxes.items():
        if not complete:
            continue
        a, b = np.rint(box * [scan.width, scan.height]).astype(int)
        y, x = np.mgrid[a[1] : b[1] : 2, a[0] : b[0] : 2]
        good = scan.valid[frame, y, x]
        if getattr(scan, "dynamic", None) is not None:
            good &= ~scan.dynamic[frame, y, x].astype(bool)
        p = scan._world(frame, x[good], y[good])
        hit = (abs(p[:, axis] - patch["witness"]["xyz"][axis]) <= TOL) & (p[:, 2] > PITCH)
        hit &= np.linalg.norm(p - scan.eyes[frame], axis=1) <= 4
        if hit.sum() >= 24:
            spans.append(np.quantile(p[hit, 1 - axis], [0.02, 0.98]))
    return np.median(spans, axis=0) if spans else None


def _outline_score(mask, box):
    """A complete silhouette must agree at every edge, including the far edge of a thin panel."""
    y, x = np.nonzero(mask)
    if not len(x):
        return 0.0, False
    lo, hi = box
    a, b = np.array([[x.min(), y.min()], [x.max() + 1, y.max() + 1]]) / mask.shape[::-1]
    cross = np.prod(np.maximum(0, np.minimum(b, hi) - np.maximum(a, lo)))
    agreement = float(cross / (np.prod(b - a) + np.prod(hi - lo) - cross))
    # A crop can include a little background. Allow less overshoot, where a
    # larger mesh can earn false matches from adjacent geometry.
    uncertainty = 2 / np.array(mask.shape[::-1])
    outer = np.maximum((hi - lo) * 0.05, uncertainty)
    inner = np.maximum((hi - lo) * 0.15, uncertainty)
    gaps = np.array([a - lo, hi - b])
    return agreement, bool(((gaps >= -outer) & (gaps <= inner)).all())


def positions(patch, eyes, size, directions):
    """Each ray must arrive at the same side. The measured patch can be off centre."""
    if patch["axis"] not in ("x", "y") or set(directions or ()) != {"-Y", "+X", "+Y", "-X"}:
        return []
    if len(directions) != 4 or len(size) != 3 or not np.isfinite(size).all() or min(size) <= 0:
        return []
    if len(patch["pair"]) != 2 or len(set(patch["pair"])) != 2:
        return []
    axis = "xy".index(patch["axis"])
    tangent = 1 - axis
    box = np.asarray(patch["bounds"]).reshape(2, 3)
    point = np.asarray(patch["witness"]["xyz"])
    width, depth, height = size
    if point[2] > height + TOL or point[2] < 0 or box[1, axis] - box[0, axis] > 4 * PITCH:
        return []
    distances = eyes[patch["pair"], axis] - point[axis]
    if min(abs(distances)) < PITCH or np.prod(distances) <= 0:
        return []
    side = int(np.sign(distances[0]))
    turn = directions.index(("+" if side > 0 else "-") + "XY"[axis])
    centers = [box[:, tangent].mean()]
    for _, extent in patch.get("nearby_patches", []):
        other = np.array(extent).reshape(2, 3)
        lo = np.minimum(box[0], other[0])
        hi = np.maximum(box[1], other[1])
        if (
            hi[axis] - lo[axis] <= 4 * PITCH
            and hi[tangent] - lo[tangent] <= 1.5 * width
            and other[0, 2] < box[1, 2]
            and other[1, 2] > box[0, 2]
            and max(other[0, tangent] - box[1, tangent], box[0, tangent] - other[1, tangent]) <= PITCH
        ):
            centers.append((lo[tangent] + hi[tangent]) / 2)
    offsets = sorted(
        {round(c + width * t, 4) for c in centers[:3] for t in (-0.22, -0.11, 0, 0.11, 0.22)}
    )
    result = []
    for tang in offsets:
        if abs(tang - point[tangent]) > width / 2:
            continue
        for shift in (0.0, -0.5, 0.5, -1, 1):
            pos = np.zeros(3)
            pos[axis] = point[axis] - side * depth / 2 + PITCH * shift
            pos[tangent] = tang
            result.append(dict(position=pos.round(4).tolist(), turn=turn))
    return result


def _cameras(session, patch, maximum):
    """Keep both identity witnesses; space other depth samples along the visible trajectory."""
    primary = patch["pair"]
    valid = [
        v["frame"]
        for v in session.obs.records[patch["id"]]["views"]
        if v["primary"] and v["frame"] not in primary
    ]
    if len(valid) > maximum - 2:
        valid = [valid[j] for j in np.linspace(0, len(valid) - 1, maximum - 2, dtype=int)]
    return primary + valid


def propose(session, state, patch, choice, offer, *, boxes):
    if (
        choice.get("choice") != "fit"
        or offer.get("name") != choice.get("asset")
        or offer.get("mounting") != "floor"
        or not offer.get("parametric")
        or not boxes
        or len(offer.get("min_size", [])) != 3
        or len(offer.get("max_size", [])) != 3
        or len(choice.get("size", [])) != 3
        or len(choice.get("position", [])) != 3
        or abs(choice["position"][2]) > 0.04
        or not set(patch["pair"]) <= set(choice["frames"]) <= session.seen
    ):
        return None
    scan = session.scan
    original = np.array(choice["size"])
    if (original < offer["min_size"]).any() or (original > offer["max_size"]).any():
        return None
    poses = positions(patch, scan.eyes, choice["size"], offer.get("directions_by_turn"))
    if not poses:
        return None
    for row in poses:
        row["size"] = choice["size"]
    outlines = _bounds(scan, patch, boxes)
    if not outlines or not outlines.keys() <= session.seen:
        return None
    axis = "xy".index(patch["axis"])
    span = _seed(scan, patch, axis, outlines)
    if span is None:
        return None
    length = span[1] - span[0]
    if not 0.45 * original[0] <= length <= 1.6 * original[0]:
        return None
    base = poses[0]["position"][axis]
    turn = poses[0]["turn"]
    for width in sorted({original[0], round(length, 3)}):
        for height in original[2] * np.array([0.7, 0.85, 1.0, 1.15, 1.3]):
            if height + TOL < patch["witness"]["xyz"][2]:
                continue
            size = np.array([width, original[1], height]).round(4)
            if (size < offer["min_size"]).any() or (size > offer["max_size"]).any():
                continue
            for offset in (0, -0.5, 0.5):
                for shift in (0, -0.5, 0.5, -1, 1):
                    pos = np.zeros(3)
                    pos[axis] = base + shift * PITCH
                    pos[1 - axis] = span.mean() + offset * PITCH
                    if abs(pos[1 - axis] - patch["witness"]["xyz"][1 - axis]) > width / 2:
                        continue
                    poses.append(dict(position=pos.round(4).tolist(), turn=turn, size=size.tolist()))
    meshes = {}
    for pose in poses:
        key = tuple(pose["size"])
        if key not in meshes:
            raw = [choice["asset"], 0, 0, 0, *key, pose["turn"]]
            meshes[key] = build(
                dict(objects=[dict(id="probe", role="furniture", items=[raw])]), session.assets
            )
    scale = max(1, scan.width // 120)
    counts = np.zeros((len(poses), 10), dtype=int)
    good = np.zeros((len(poses), 2), bool)
    frames = list(dict.fromkeys([*_cameras(session, patch, 12), *outlines]))
    ious = np.zeros((len(poses), len(outlines)))
    edges = np.ones(len(poses), dtype=bool)
    for idx, i in enumerate(frames):
        k = scan.K[i].copy()
        k[:2] /= scale
        ref = scan.z[i, ::scale, ::scale]
        cam = scan.poses[i], k, ref.shape[1], ref.shape[0]
        valid = scan.valid[i, ::scale, ::scale] & (ref > 0.25) & (ref <= 4.0)
        if getattr(scan, "dynamic", None) is not None:
            valid &= ~scan.dynamic[i, ::scale, ::scale].astype(bool)
        bg = render(*state["view"].mesh, *cam)[1]
        for j, pose in enumerate(poses):
            mesh = meshes[tuple(pose["size"])]
            xyz = mesh.xyz + np.asarray(pose["position"], dtype=mesh.xyz.dtype)
            depth = render(xyz, mesh.rgba, mesh.groups, *cam)[1]
            if i in outlines:
                box, complete = outlines[i]
                iou, aligned = _outline_score(depth < bg, box)
                ious[j, list(outlines).index(i)] = iou
                if complete and not aligned:
                    edges[j] = False
            row = _pixels(ref, valid, bg, bg, depth)
            counts[j] += row
            if idx < 2:
                good[j, idx] = row[6] >= max(6, 0.60 * row[9])
    score = counts[:, 0] - 7 * (counts[:, 1] + counts[:, 2]) - counts[:, 3]
    valid = good.all(1) & (score > 0) & edges & (ious.min(axis=1) >= 0.5)
    if not valid.any():
        return None
    # When both outlines are plausible, prefer preserving existing first hits.
    agreement = ious.mean(axis=1)
    valid &= agreement >= 0.85 * agreement[valid].max()
    ranked = np.flatnonzero(valid)
    j = ranked[score[ranked].argmax()]
    return dict(
        pose=poses[j],
        box_iou=ious[j].round(4).tolist(),
        sampled_gain=int(counts[j, 0]),
        sampled_lost=int(counts[j, 1]),
        sampled_new_early=int(counts[j, 2]),
        depth_frames=frames,
        stride=scale,
        tried=len(poses),
        outline_frames=list(outlines),
        passed_edges=int(edges.sum()),
    )
