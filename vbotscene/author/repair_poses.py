"""Local XY hypotheses for one existing UID. No identity, citation or acceptance changes."""

import json
from itertools import combinations, product, zip_longest
from pathlib import Path

import numpy as np

from ..floors import support_warnings
from .item_surfaces import bounds, measured_faces, observations
from .observation_coverage import _glass
from .part_poses import _patch


def _receipt(session, name):
    data = getattr(session, name, None)
    if isinstance(data, dict):
        return data
    if getattr(session, "out", None):
        path = Path(session.out) / (name + ".json")
        if path.is_file():
            return json.loads(path.read_bytes())
    return {}


def _photos(session):
    if getattr(session, "associate_views", False) and (
        resolved := _receipt(session, "associated_inventory")
    ):
        return resolved
    return _receipt(session, "photo_inventory")


def _marks(session, uid, available):
    """Keep a measured touch distinct from a depth probe inside a visible box."""
    entry = _receipt(session, "identity_inventory").get("answers", {}).get(uid, {})
    if entry and entry.get("state") != "present":
        return
    for view in entry.get("views", ()):
        if view["frame"] in available:
            yield view, "touch"
    record = _photos(session).get("items", {}).get(uid, {})
    for key, box in record.get("boxes", {}).items():
        f = int(key)
        if f not in available:
            continue
        lo, hi = np.reshape(box, (2, 2))
        clipped = bool(min(lo) <= 5 or max(hi) >= 995)
        for r in (0.5, 0.25, 0.75):
            probe = lo + (hi - lo) * [r, 0.5]
            yield dict(frame=f, box=box, touch=probe, clipped=clipped), "box"


def _pictured(scan, marks, panes, lo, hi):
    """Combine independent near-face estimates only when both locate the same centre."""
    xy, half = (lo[:2] + hi[:2]) / 2, (hi[:2] - lo[:2]) / 2
    rows = []
    for view, source in marks:
        patch = _patch(scan, view, panes)
        if patch is None:
            continue
        p, a, b, n = patch
        if not lo[2] - 0.05 <= p[2] <= hi[2] + 0.05:
            continue
        f = view["frame"]
        center = (a[:2] + b[:2]) / 2
        if n < 2:
            center[n] = p[n] - np.sign(scan.eyes[f, n] - p[n]) * half[n]
        rows.append((f, center, p, n, source))
    for (i, a, p, _, _), (j, b, q, _, _) in combinations(rows, 2):
        if np.linalg.norm(scan.eyes[i, :2] - scan.eyes[j, :2]) < 0.20 or np.linalg.norm(a - b) > 0.14:
            continue
        target = (a + b) / 2
        if np.all(np.abs([p[:2] - target, q[:2] - target]) <= half + 0.065):
            yield target - xy, f"paired_box/{i}/{j}"
    for f, center, _, n, source in rows:
        yield center - xy, f"{source}/{f}"
        if n < 2:
            yield (center - xy) * np.eye(2)[n], f"{source}/{f}/normal"


def _surfaces(scan, frames, panes, edges, item):
    if len(frames) < 2 or not hasattr(scan, "_world"):
        return
    samples = {}
    for f in frames:
        p, axes = observations(scan, f)
        eye = scan.eyes[f]
        valid = (np.linalg.norm(p - eye, axis=1) <= 4) & ~_glass(eye, p, panes)
        samples[f] = p[valid], axes[valid]
    lo, hi = bounds(item)
    xy, half = (lo[:2] + hi[:2]) / 2, (hi[:2] - lo[:2]) / 2
    for face in measured_faces(item, frames, samples, scan.eyes, edges):
        if face["axis"] == "Z" or face.get("coincident_wall"):
            continue
        n = "XY".index(face["axis"])
        a, b = np.asarray(face["extent"])
        i, j = face["witness"]
        d = np.zeros(2)
        d[n] = face["at"] - np.sign(scan.eyes[i, n] - face["at"]) * half[n] - xy[n]
        yield d.copy(), f"depth_face/{i}/{j}"
        d[1 - n] = (a[1 - n] + b[1 - n]) / 2 - xy[1 - n]
        yield d, f"depth_face/{i}/{j}/center"


def _support_window(uid, items, mount, walls):
    """Preserve the existing host and any load it carries in the horizontal plane."""
    item = items[uid]
    lo, hi = bounds(item)
    p = np.array(item["position"][:2])
    lower, upper = np.full(2, -np.inf), np.full(2, np.inf)
    hosted = lo[2] <= 0.04 and mount not in ("wall", "tabletop")
    if mount == "wall":
        n, t = 1 - item["turn"] % 2, item["turn"] % 2
        for a, b in walls:
            if (
                a[t] <= p[t] <= b[t]
                and a[2] <= (lo[2] + hi[2]) / 2 <= b[2]
                and any(-0.01 <= gap <= 0.08 for gap in (lo[n] - b[n], a[n] - hi[n]))
            ):
                lower[n] = upper[n] = 0
                lower[t], upper[t] = a[t] - p[t], b[t] - p[t]
                hosted = True
                break
    for other, obj in items.items():
        if other == uid:
            continue
        a, b = bounds(obj)
        q = np.array(obj["position"][:2])
        if abs(a[2] - hi[2]) <= 0.04 and np.all((lo[:2] <= q) & (q <= hi[:2])):
            lower = np.maximum(lower, q - hi[:2])
            upper = np.minimum(upper, q - lo[:2])
        if mount != "wall" and abs(b[2] - lo[2]) <= 0.04 and np.all((a[:2] <= p) & (p <= b[:2])):
            lower = np.maximum(lower, a[:2] - p)
            upper = np.minimum(upper, b[:2] - p)
            hosted = True
    if hosted:
        return lower, upper


def _clear(uid, hard, lo, hi, eyes):
    for block in hard:
        if not isinstance(block, dict):
            continue
        for contact in block.get("examples", ()):
            if not isinstance(contact, dict) or not contact.get("blocking", True):
                continue
            for k, m in (("a", "b"), ("b", "a")):
                if str(contact.get(k)).split("/")[0] != uid:
                    continue
                a, b = contact.get("aabb_" + k), contact.get("aabb_" + m)
                if a and b:
                    for n in (0, 1):
                        for d in (b[n] - a[n + 3] - 0.012, b[n + 3] - a[n] + 0.012):
                            yield d * np.eye(2)[n], "contact"
    for eye in eyes:
        if np.all((eye >= lo - 0.04) & (eye <= hi + 0.04)):
            for n in (0, 1):
                for d in (eye[n] - hi[n] - 0.05, eye[n] - lo[n] + 0.05):
                    yield d * np.eye(2)[n], "path"


def _local(xy, eyes, limit):
    for r in (0.025, 0.065, 0.13, limit):
        for direction in product((-1, 0, 1), repeat=2):
            if any(direction):
                yield min(r, limit) * np.array(direction) / np.linalg.norm(direction), "local"
    for eye in eyes[:4]:
        away = xy - eye[:2]
        length = np.linalg.norm(away)
        if length > 0.05:
            for r in (0.10, limit):
                yield r * away / length, "away"


def proposals(session, saved, uid, frames):
    """Return up to 80 distinct translations, keeping template, size, turn and support height."""
    items = saved["items"]
    item = items.get(uid)
    doc = saved.get("doc", saved.get("structure", {}))
    if not item or uid in doc.get("support_witnesses", {}):
        return []
    mount = session.offers.get(item["asset"], {}).get("mounting", "any")
    if mount in ("ceiling", "counter-cutout"):
        return []
    shell = saved.get("shell") or getattr(session, "shell", {}) or {}
    walls = [
        (np.asarray(b[:3]), np.asarray(b[3:6]))
        for g in shell.get("objects", ())
        if g.get("role") == "wall"
        for b in g.get("boxes", ())
    ]
    window = _support_window(uid, items, mount, walls)
    if window is None:
        return []
    panes = [
        o
        for o in shell.get("openings", ())
        if o["kind"] in ("window", "glazing") or o.get("leaf") == "closed_glass"
    ]
    scan = session.scan
    available = {i for i in session.seen.intersection(frames) if 0 <= i < len(scan.eyes)}
    if not available:
        return []
    lo, hi = bounds(item)
    xy = np.asarray(item["position"][:2], float)
    marks = list(_marks(session, uid, available))
    refs = set(item.get("frames", ())) | {v["frame"] for v, _ in marks}
    chosen = sorted(available, key=lambda i: (i not in refs, np.linalg.norm(scan.eyes[i, :2] - xy), i))[
        :8
    ]
    eyes = scan.eyes[chosen]
    linked = any(uid in (e["source"], e["target"]) for e in saved.get("links", {}).get("edges", ()))
    local = min(0.16 if linked else 0.28, max(0.08, 0.65 * min(item["size"][:2])))
    paired = local if linked else min(0.65, max(local, 0.7 * max(item["size"][:2])))
    sources = (
        _pictured(scan, marks, panes, lo, hi),
        _surfaces(scan, chosen, panes, doc.get("edges", []), item),
        _clear(uid, saved.get("hard", saved.get("blocking", ())), lo, hi, eyes),
        _local(xy, eyes, local),
    )
    out = {}
    for group in zip_longest(*sources):
        for row in group:
            if row is None:
                continue
            d, basis = row
            limit = paired if basis.startswith("paired_box/") else local
            target = (xy + d).round(4)
            step = target - xy
            if not 0.003 <= np.linalg.norm(step) <= limit + 0.0001 or np.any(
                (step < window[0]) | (step > window[1])
            ):
                continue
            out.setdefault(
                tuple(target),
                dict(
                    position=[*target.tolist(), item["position"][2]],
                    size=list(item["size"]),
                    turn=item["turn"],
                    basis=basis,
                ),
            )
            if len(out) >= 80:
                return list(out.values())
    return list(out.values())


def _ground_sizes(session, saved, uid):
    """Only a continuous run of this same authored instance can supply its past dimensions."""
    item = saved["items"][uid]
    history = getattr(session, "saved", ())
    stop = next((i for i, row in enumerate(history) if row is saved), len(history))
    sizes = [tuple(item["size"])]
    for draft in reversed(history[:stop]):
        old = draft["items"].get(uid)
        if (
            not old
            or old.get("uid", uid) != uid
            or uid in draft.get("retired", {})
            or any(old.get(k) != item.get(k) for k in ("asset", "assembly", "anchors", "identity"))
            or abs(old["position"][2]) > 0.02
        ):
            break
        size = tuple(old["size"])
        if size not in sizes and len(size) == 3 and np.isfinite(size).all() and min(size) > 0:
            sizes.append(size)
    return sizes


def _ground_edge(scan, frame, box, z, panes):
    """Intersect a complete RGB lower edge with its independently observed floor."""
    left, top, right, bottom = box
    if not (15 <= left < right <= 985 and 15 <= top < bottom <= 970):
        return
    eye = scan.eyes[frame]
    x = (left + right) * scan.width / 2000
    y = bottom * scan.height / 1000
    inverse = scan.unproject[frame]
    ray = inverse @ [x, y, 1.0]
    if ray[2] >= -0.03 or eye[2] <= z:
        return
    foot = eye + ray * ((z - eye[2]) / ray[2])
    distance = np.linalg.norm(foot[:2] - eye[:2])
    if distance < 0.15 or np.linalg.norm(foot - eye) > 4 or _glass(eye, foot[None], panes)[0]:
        return
    # A box may end on an occluder. Require some real floor immediately below it.
    half = (right - left) * scan.width / 4000
    xx, yy = np.meshgrid(
        np.arange(int(x - half), int(x + half) + 1),
        np.arange(int(y) + 1, min(scan.height, int(y) + 1 + max(3, scan.height // 40))),
    )
    valid = scan.valid[frame, yy, xx] & (scan.z[frame, yy, xx] > 0.25)
    if getattr(scan, "dynamic", None) is not None:
        valid &= ~scan.dynamic[frame, yy, xx].astype(bool)
    rays = np.c_[xx[valid], yy[valid], np.ones(valid.sum())] @ inverse.T
    points = eye + rays * scan.z[frame, yy[valid], xx[valid], None]
    floor = (
        (np.abs(points[:, 2] - z) <= 0.06)
        & (np.linalg.norm(points - eye, axis=1) <= 4)
        & ~_glass(eye, points, panes)
    )
    if floor.sum() >= max(3, valid.size * 0.25):
        return foot[:2], (foot[:2] - eye[:2]) / distance


def ground_poses(session, saved, uid):
    """Bounded floor-based alternatives. Never infer dimensions or borrow another UID's pose."""
    item = saved["items"].get(uid)
    doc = saved.get("doc", saved.get("structure", {}))
    if (
        not item
        or item.get("uid", uid) != uid
        or uid in doc.get("support_witnesses", {})
        or session.offers.get(item["asset"], {}).get("mounting") != "floor"
        or abs(item["position"][2]) > 0.02
    ):
        return []
    # Moving a load-bearing host requires a separate joint proposal.
    window = _support_window(uid, saved["items"], "floor", ())
    if (
        window is None
        or np.isfinite(window[0]).any()
        or any(
            e["kind"] == "supported_by" and uid in (e["source"], e["target"])
            for e in saved.get("links", {}).get("edges", ())
        )
    ):
        return []
    shell = saved.get("shell") or getattr(session, "shell", {}) or {}
    z = item["position"][2]
    slabs = [
        b
        for g in shell.get("objects", ())
        if g.get("role") == "floor"
        for b in g.get("boxes", ())
        if abs(b[5] - z) <= 0.04
    ]
    if not slabs:
        return []
    entry = _receipt(session, "identity_inventory").get("answers", {}).get(uid, {})
    inventory = _photos(session)
    photo = inventory.get("items", {}).get(uid, {})
    if (
        entry.get("uid", uid) != uid
        or photo.get("uid", uid) != uid
        or entry.get("state", "present") != "present"
        or entry.get("mounting", "unknown") not in ("unknown", "floor")
        or any(
            e["source"] == uid and e["relation"] == "on" and e["photo"] in session.seen
            for e in inventory.get("links", ())
        )
    ):
        return []
    boxes = {int(i): b for i, b in photo.get("boxes", {}).items()}
    for v in entry.get("views", ()):
        if v.get("clipped"):
            boxes.pop(v["frame"], None)
        else:
            boxes[v["frame"]] = v["box"]
    panes = [
        o
        for o in shell.get("openings", ())
        if o["kind"] in ("window", "glazing") or o.get("leaf") == "closed_glass"
    ]
    edges = []
    for f in sorted(session.seen.intersection(boxes)):
        if 0 <= f < len(session.scan.eyes) and (
            edge := _ground_edge(session.scan, f, boxes[f], z, panes)
        ):
            edges.append((f, *edge))
    if not edges:
        return []
    sizes = _ground_sizes(session, saved, uid)
    turn = item["turn"]
    xy = np.asarray(item["position"][:2])
    limit = min(0.80, max(0.32, 1.65 * min(item["size"][:2])))
    out = {}
    for factor, size, (f, foot, direction) in product((1.0, 0.0, 0.5, 1.5), sizes, edges):
        target = (foot + direction * factor * min(size[:2]) / 2).round(4)
        if np.linalg.norm(target - xy) > limit or (
            tuple(item["size"]) == size and np.linalg.norm(target - xy) < 0.003
        ):
            continue
        pos = [*target.tolist(), z]
        if _glass(session.scan.eyes[f], np.asarray([pos]), panes)[0]:
            continue
        obj = dict(role="furniture", id=uid, items=[[item["asset"], *pos, *size, turn]])
        if support_warnings(dict(objects=[dict(role="floor", boxes=slabs), obj])):
            continue
        out.setdefault(
            (*pos, *size), dict(position=pos, size=list(size), turn=turn, basis=f"ground/{f}/{factor}")
        )
        if len(out) >= 32:
            break
    return list(out.values())
