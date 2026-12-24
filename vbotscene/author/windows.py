"""Audit a proposed pane against wall solids and registered views. No layout edits."""

import numpy as np

from ..section import aperture

KINDS = ("glazing", "window")
BASELINE = 0.25
MARGIN = 0.135


def _overlaps(a, b, j):
    return max(0.0, min(a[j + 3], b[j + 3]) - max(a[j], b[j]))


def _pane_pairs(panes):
    for i, (a, box) in panes.items():
        u = int(a["axis"] == "y")
        n = 1 - u
        for j, (b, other) in panes.items():
            if j >= i or b["axis"] != a["axis"]:
                continue
            gap = abs(a["center"][n] - b["center"][n])
            if gap > 0.16:
                continue
            area = _overlaps(box, other, u) * _overlaps(box, other, 2)
            smaller = min(a["width"] * a["height"], b["width"] * b["height"])
            if area < 0.20 * smaller:
                continue
            # A tilted view can put the same pane on opposite faces of a wall.
            # Never reject two parallel walls with disjoint cuts based on XY alone.
            same = gap <= 0.025 or (
                gap <= 0.09 and _overlaps(box, other, n) > 0.01 and a.get("wall") == b.get("wall")
            )
            yield j, i, same and area >= 0.8 * smaller


def _panes(scene):
    return {i: (r, aperture(r)) for i, r in enumerate(scene.get("openings", [])) if r["kind"] in KINDS}


def validate_glazing(scene, scan, seen):
    """Reject fabricated photo IDs and coincident glazing. Geometry checks remain advisory."""
    panes = _panes(scene)
    for i, (r, _) in panes.items():
        ids = r.get("evidence", [])
        if any(type(k) is not int or not 0 <= k < len(scan.poses) or k not in seen for k in ids):
            raise ValueError(
                f"Opening {i} cites an unobserved frame. Use observe first or correct evidence."
            )
        if len(ids) != len(set(ids)):
            raise ValueError(f"Opening {i} repeats a frame. Cite distinct original photos.")
    for j, i, duplicate in _pane_pairs(panes):
        if duplicate:
            raise ValueError(
                f"Openings {j} and {i} duplicate one pane. Check their positions or merge them."
            )


def _host(scene, r, cut, issues):
    u = int(r["axis"] == "y")
    n = 1 - u
    choices = []
    for g in scene["objects"]:
        if g["role"] != "wall" or ("wall" in r and g["id"] != r["wall"]):
            continue
        for k, box in enumerate(g.get("boxes", [])):
            if "box" in r and k != r["box"]:
                continue
            depth = box[n + 3] - box[n]
            if box[u + 3] - box[u] < depth:
                continue
            distance = abs((box[n + 3] + box[n]) / 2 - r["center"][n])
            fraction = _overlaps(cut, box, u) * _overlaps(cut, box, 2) / (r["width"] * r["height"])
            # Prefer a physically near host and do not snap across to a distant wall.
            choices.append((distance + (1 - fraction) * 0.5, -fraction, g["id"], k, box))
    if not choices:
        issues.append("check_wall_id_or_axis")
        return None
    _, neg, group, k, b = min(choices)
    center = (b[n] + b[n + 3]) * 0.5
    if _overlaps(b, cut, n) <= 0 or neg == 0:
        issues.append("off_wall")
    elif neg > -0.999:
        issues.append("check_span_or_split_host")
    if abs(r["center"][n] - center) > 0.025:
        issues.append("off_center")
    if cut[n] > b[n] + 1e-6 or cut[n + 3] < b[n + 3] - 1e-6:
        issues.append("check_cut_depth")
    return dict(
        box=f"{group}/boxes/{k}",
        offset=round(center, 4),
        depth=round(b[n + 3] - b[n], 4),
        span=[b[u], b[u + 3]],
        z=[b[2], b[5]],
    )


def _bbox(corners, K, w, h, *, pad=0, near=0.05):
    """Clip the projected pane to the image and near plane, including partial views."""
    poly = corners @ K.T
    planes = ((2, near, 1), (0, -pad, 1), (0, w - 1 + pad, -1), (1, -pad, 1), (1, h - 1 + pad, -1))
    for coord, bound, sign in planes:
        dist = sign * (poly[:, coord] - (bound if coord == 2 else bound * poly[:, 2]))
        if (dist < 0).all():
            return None
        if (dist >= 0).all():
            continue
        out = []
        for i, p in enumerate(poly):
            if (dist[i - 1] < 0) != (dist[i] < 0):
                t = dist[i - 1] / (dist[i - 1] - dist[i])
                out.append(poly[i - 1] + t * (p - poly[i - 1]))
            if dist[i] >= 0:
                out.append(p)
        poly = np.array(out)
    pixels = poly[:, :2] / poly[:, 2:]
    return np.rint(np.r_[pixels.min(0), pixels.max(0)]).astype(int).tolist()


def _outside(scan, k, corners, n):
    """Reject only if even the full glass slab misses a padded image.

    section._glazed uses at most 4 mm either side of the host centre.
    Test all six faces with the full aperture size, including the trim area.
    """
    offset = scan.poses[k, n, :3] * 0.004
    front, back = corners + offset, corners - offset
    faces = [front, back, *(np.array([front[i - 1], front[i], back[i], back[i - 1]]) for i in range(4))]
    return all(
        _bbox(face, scan.K[k], scan.width, scan.height, pad=3, near=1e-5) is None for face in faces
    )


def _recommend(eye, good, refs, exclude):
    """Prefer depth-supported, well separated viewpoints. Never fabricate observations."""
    candidates = []
    weights = good.astype(float)
    weights[list(exclude)] = 0
    weights[good < 4] = 0
    for _ in range(2):
        selected = refs + candidates
        score = weights
        if selected:
            dist = np.linalg.norm(eye[:, None] - eye[selected], axis=2).min(axis=1)
            score = weights * (0.1 + 0.9 * np.minimum(dist / 0.5, 1.0))
        k = int(score.argmax())
        if score[k] <= 0:
            break
        candidates.append(k)
        weights[k] = 0
    return candidates


def _views(scan, r, cut, seen, issues):
    u = int(r["axis"] == "y")
    n = 1 - u
    a, z = np.meshgrid((np.arange(9) + 0.5) / 9, (np.arange(7) + 0.5) / 7)
    pts = np.tile(np.array(r["center"], float), (a.size + 4, 1))
    pts[:, u] = cut[u] + r["width"] * np.r_[a.ravel(), 0, 0, 1, 1]
    pts[:, 2] += r["height"] * np.r_[z.ravel(), 0, 1, 1, 0]
    eye = scan.poses[:, :3, 3]
    world = pts[None] - eye[:, None]
    cam = world @ scan.poses[:, :3, :3]
    p = cam[:, :-4]
    inside = (p[:, :, 2] > 0.05) & (abs(world[:, :-4, n]) > 0.2 * np.linalg.norm(p, axis=2))
    uv = (p @ scan.K.transpose(0, 2, 1))[:, :, :2] / np.maximum(p[:, :, 2:], 0.05)
    x, y = np.rint(uv).transpose(2, 0, 1)
    inside &= (x >= 0) & (y >= 0) & (x < scan.width) & (y < scan.height)
    frames, cell = np.nonzero(inside)
    xx, yy = x[frames, cell].astype(int), y[frames, cell].astype(int)
    valid = scan.valid[frames, yy, xx]
    dz = scan.z[frames, yy, xx] - p[frames, cell, 2]
    votes = np.stack(
        [
            np.bincount(frames[valid & mask], minlength=len(eye))
            for mask in (abs(dz) <= MARGIN, dz > MARGIN, dz < -MARGIN)
        ],
        axis=1,
    )
    good = votes[:, 0] + votes[:, 1]
    views = []
    usable = []
    refs = r.get("evidence", [])
    if r["kind"] in ("door", "passage") and not refs:
        refs = _recommend(eye, good, [], ())
    for k in refs:
        box = _bbox(cam[k, -4:], scan.K[k], scan.width, scan.height)
        if box is None:
            status = "outside" if _outside(scan, k, cam[k, -4:], n) else "edge"
        elif min(box[2] - box[0], box[3] - box[1]) < 4:
            status = "tiny"
        elif good[k] < 4:
            status = "occluded" if votes[k, 2] >= 4 else "uncertain"
        else:
            usable.append(k)
            status = "visible"
        views.append(dict(frame=k, bbox=box, votes=votes[k].tolist(), status=status))
    if len(usable) < len(views):
        issues.append("check_tiny_occluded_or_offscreen_evidence")
    baseline = max((np.linalg.norm(eye[i] - eye[j]) for i in usable for j in usable), default=0.0)
    if baseline < BASELINE:
        issues.append("need_separated_views")
    if r["kind"] in KINDS and usable and votes[usable, 0].sum() >= 0.9 * good[usable].sum():
        issues.append("depth_on_plane_check_opaque_wall_or_curtain")
    # An author at its photo limit can still inspect earlier, uncited originals.
    near = np.linalg.norm(world[:, :-4], axis=2) <= 4.0
    local = np.bincount(frames[valid & near[frames, cell] & (dz >= -MARGIN)], minlength=len(eye))
    observed = np.zeros_like(local)
    observed[list(seen)] = local[list(seen)]
    earlier = _recommend(eye, observed, usable, refs)
    candidates = _recommend(eye, local, usable, set(seen).union(refs))
    return views, round(float(baseline), 4), candidates, earlier


def window_review(scene, scan, seen):
    """Return per-opening geometry and depth diagnostics. They cannot identify glass by themselves."""
    panes = _panes(scene)
    warnings = {i: [] for i in panes}
    for j, i, duplicate in _pane_pairs(panes):
        reason = "duplicate" if duplicate else "check_overlap"
        warnings[j].append(f"{reason}_{i}")
        warnings[i].append(f"{reason}_{j}")
    items = []
    for i, (r, box) in panes.items():
        issues = warnings[i]
        host = _host(scene, r, box, issues)
        views, baseline, candidates, earlier = _views(scan, r, box, seen, issues)
        items.append(
            dict(
                index=i,
                issues=issues,
                host=host,
                views=views,
                baseline_m=baseline,
                next_frames=candidates,
                observed_alternatives=earlier,
            )
        )
    return dict(
        count=len(items),
        multi_view=sum(t["baseline_m"] >= BASELINE for t in items),
        flags=[t["index"] for t in items if t["issues"]],
        legend="Indices in openings. Host offsets normal to the wall. Bbox in RGB pixels. Votes at plane, beyond, nearer. Verify glass cues on RGB before keeping a cut.",
        items=items,
    )
