"""Rank alternate whole shapes against observed parts. No selection or scene edit here."""

import numpy as np

from ..compiler import dump
from ..floors import support_warnings
from ..geometry import build
from ..raster import render
from .audit import Projection
from .contacts import _bodies
from .hybrid_evidence import separated_pair
from .item_surfaces import bounds
from .object_review import TOL, _valid
from .observation_coverage import BASELINE
from .part_poses import proposals
from .scene_budget import budget_for
from .surface_fit import _pixels


def templates(catalog, answer):
    query = answer["category"]
    mount = answer["mounting"]
    mount = "any" if mount == "unknown" else mount
    opts = {}
    for dims in (answer["size"], None):
        try:
            for offer in catalog.combined(query, size=dims, limit=2, mounting=mount):
                opts.setdefault(offer["name"], offer)
        except ValueError:
            continue
    return list(opts.values())[:4]


def _cameras(view, uid, views):
    scan = view.scan
    mesh = view.full
    mask = np.array([p["component"] == uid + "/items/0" for p in mesh.parts], dtype=bool)[mesh.ids]
    stride = max(1, scan.width // 160)
    for v in views:
        f = v["frame"]
        k = scan.K[f].copy()
        k[:2] /= stride
        ref = scan.z[f, ::stride, ::stride]
        valid = _valid(scan, f)[::stride, ::stride] & (ref <= 4)
        if getattr(scan, "dynamic", None) is not None:
            valid &= ~scan.dynamic[f, ::stride, ::stride]
        cam = scan.poses[f], k, ref.shape[1], ref.shape[0]
        bg = render(mesh.xyz[~mask], mesh.rgba[~mask], mesh.ids[~mask], *cam)[1]
        old = render(mesh.xyz[mask], mesh.rgba[mask], mesh.ids[mask], *cam)[1]
        y, x = np.indices(ref.shape)
        u = (x * stride + 0.5) * 1000 / scan.width
        w = (y * stride + 0.5) * 1000 / scan.height
        left, t, r, b = v["box"]
        a, h = v["touch"]
        inside = (left - 10 <= u) & (u <= r + 10) & (t - 10 <= w) & (w <= b + 10)
        touch = inside & (abs(u - a) <= 25) & (abs(w - h) <= 35)
        yield f, cam, ref, valid, bg, old, inside, touch


def _judge(cameras, mesh, pose, eyes):
    hits = []
    partial = []
    counts = np.zeros(10, dtype=np.int64)
    xyz = mesh.xyz + np.asarray(pose["position"])
    for f, cam, ref, valid, bg, old, inside, touch in cameras:
        depth = render(xyz, mesh.rgba, mesh.ids, *cam)[1]
        local = _pixels(ref, valid, bg, old, depth)
        counts += local
        seen = (depth < bg) & valid & inside
        good = seen & (abs(depth - np.where(valid, ref, 0)) <= TOL)
        if (good & touch).any() and good.sum() >= max(4, 0.5 * seen.sum()):
            partial.append(f)
            if local[6] >= 0.6 * local[9]:
                hits.append(f)
    gain, lost, early, hidden, blank, was, now, old_bad, bad, area = map(int, counts)
    score = gain - lost - 2 * early - 2 * hidden - blank
    return dict(
        pair=separated_pair(hits, eyes, BASELINE),
        touch=partial,
        score=score,
        gain=gain,
        lost=lost,
        early=early,
        hidden=hidden,
        matched=now,
        prior=was,
        early_before=old_bad,
        early_after=bad,
        area=area,
    )


def _room_overlap(pose, peers):
    lo, hi = bounds(pose)
    for uid, (a, b) in peers.items():
        intersect = np.maximum(0, np.minimum(hi, b) - np.maximum(lo, a))
        if np.prod(intersect) > 0.50 * min(np.prod(hi - lo), np.prod(b - a)):
            yield uid


def _supported(pose, host):
    lo, hi = bounds(host)
    x, y, z = pose["position"]
    return abs(z - hi[2]) <= 0.04 and lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]


def _rank(row):
    return (
        not row["overlap"],
        bool(row["pair"]),
        row["score"] > 0,
        len(row["touch"]),
        row["score"],
        row["matched"],
    )


def _fit_shell(pose, solids, limit=0.18):
    """Avoid cutting through the actual wall, glazing or walkable aperture.

    A small displacement is a new hypothesis. Always render it at its new location.
    The envelope is deliberately conservative for concave furniture. Rejected hints
    never veto the editor's own more detailed proposals.
    """
    lo, hi = bounds(pose)

    def collisions(shift):
        overlap = np.minimum(hi + shift, solids[:, 1]) - np.maximum(lo + shift, solids[:, 0])
        return solids[(overlap > 0.001).all(axis=1)]

    conflicts = collisions(np.zeros(3))
    if not len(conflicts):
        yield pose
        return
    options = [{0.0}, {0.0}]
    for a, b in conflicts:
        for axis in (0, 1):
            for d in (a[axis] - hi[axis] - 0.003, b[axis] - lo[axis] + 0.003):
                if abs(d) <= limit:
                    options[axis].add(round(float(d), 4))
    moves = sorted((x * x + y * y, x, y) for x in options[0] for y in options[1])
    for distance, x, y in moves:
        if not 0 < distance <= limit**2:
            continue
        shift = np.array([x, y, 0])
        if not len(collisions(shift)):
            yield dict(
                pose,
                position=(pose["position"] + shift).round(4).tolist(),
                basis=pose["basis"] + "/shell",
            )
            return


def _diverse(ranked):
    chosen = []
    for row in ranked:
        if not row["touch"] or row["overlap"]:
            continue
        if any(
            other["asset"] == row["asset"]
            and np.linalg.norm(np.subtract(other["position"], row["position"])) < 0.08
            and np.linalg.norm(np.subtract(other["size"], row["size"])) < 0.08
            for other in chosen
        ):
            continue
        chosen.append(row)
        if len(chosen) == 3:
            break
    return chosen


def search(view, answer, options, items, *, host=None, layers=None, measured_size=False):
    """Shape priors never reuse a retired item's pose, orientation or template."""
    uid = answer["uid"]
    levels = [bounds(host)[1][2]] if host else []
    peers = {u: bounds(item) for u, item in items.items() if u != uid}
    cameras = list(_cameras(view, uid, answer["views"]))
    solids = np.asarray(
        [
            b.bounds
            for b in _bodies(view.full, view.original.get("openings", ()))
            if b.role in {"wall", "glass", "door", "clearance"}
        ]
    ).reshape(-1, 2, 3)
    structure = [g for g in view.scene["objects"] if g["role"] != "furniture"]
    proposed = 0
    fitted = 0
    unique = set()
    rows = []
    rejected = []
    for offer in options:
        name = offer["name"]
        if layers is not None:
            from .paired_surfaces import hypotheses, scaled

            generate = scaled if measured_size else hypotheses
            poses = generate(view.scan, answer, offer, layers, levels)
        else:
            poses = proposals(
                view.scan, answer, offer, supports=levels, openings=view.original.get("openings", ())
            )
        cache = {}
        proposed += len(poses)
        for pose in (p for raw in poses for p in _fit_shell(raw, solids)):
            if host and not _supported(pose, host):
                continue
            key = (*pose["size"], pose["turn"])
            at = (name, *key, *pose["position"])
            if at in unique:
                continue
            unique.add(at)
            placed = dict(id="candidate", role="furniture", items=[[name, *pose["position"], *key]])
            if support_warnings({"objects": [*structure, placed]}):
                continue
            fitted += pose["basis"].endswith("/shell")
            if key not in cache:
                try:
                    group = dict(id="candidate", role="furniture", items=[[name, 0.0, 0.0, 0.0, *key]])
                    cache[key] = build({"objects": [group]}, view.assets)
                except ValueError as exc:
                    rejected.append(dict(asset=name, error=str(exc)[:125]))
                    cache[key] = None
            if cache[key] is None:
                continue
            stats = _judge(cameras, cache[key], pose, view.scan.eyes)
            rows.append(dict(asset=name, **pose, **stats, overlap=list(_room_overlap(pose, peers))))
    rows.sort(key=_rank, reverse=True)
    return dict(
        proposed=proposed,
        shifted=fitted,
        tested=len(rows),
        top=rows[:4],
        choices=_diverse(rows),
        errors=rejected,
        offers=[o["name"] for o in options],
    )


def _regions(layers):
    return [dict(frames=r["frames"], visible_xyz_m=r["point"]) for r in layers]


def suggest(session, answers, *, box_leads=None):
    """Return optional first-draft hints. Even supported alternatives require normal edit checks."""
    from .scene_items import compose

    scene, _ = compose(
        session.shell, session.current, session.catalog, session.offers, budget=budget_for(session)
    )
    view = Projection(session.scan, scene, session.assets, seen=session.seen)
    logs = {}
    result = {}
    parents = dict(session.current)
    foreground = None
    if getattr(session, "associate_views", False):
        from .paired_surfaces import Foreground

        foreground = Foreground(view)
    selected = [r for r in answers.values() if r["state"] == "present"]
    for r in sorted(selected, key=lambda a: a["mounting"] == "surface"):
        uid = r["uid"]
        options = templates(session.catalog, r)
        host = None
        if r["mounting"] == "surface" and r.get("host") != uid:
            host = parents.get(r.get("host"))
        if not options:
            issue = "lookup_needed"
        elif r["mounting"] == "surface" and not host:
            issue = "support_unresolved"
        elif r["mounting"] == "unknown" and r.get("host"):
            issue = "mount_unresolved"
        else:
            issue = None
        log = (
            {"tested": 0, "choices": [], "reason": issue}
            if issue
            else search(view, r, options, session.current, host=host)
        )
        logs[uid] = log
        choices = []
        candidates = log["choices"]
        if foreground and not issue and not any(x["pair"] and x["score"] > 0 for x in candidates):
            try:
                layers = foreground.layers({v["frame"]: v["box"] for v in r["views"]})
                log["layers"] = layers
                if layers:
                    extra = search(view, r, options, session.current, host=host, layers=layers)
                    log["paired"] = extra
                    candidates = extra["choices"]
                    if not host and not any(x["pair"] and x["score"] > 0 for x in candidates):
                        log["scale"] = search(
                            view, r, options, session.current, layers=layers, measured_size=True
                        )
                        candidates = log["scale"]["choices"]
            except Exception as exc:
                log["layer_error"] = type(exc).__name__
        for x in candidates:
            if not x["pair"] or x["score"] <= 0:
                continue
            offer = next(o for o in options if o["name"] == x["asset"])
            session.offers.setdefault(x["asset"], offer)
            choices.append({k: x[k] for k in ("asset", "position", "turn", "size", "pair")})
        if choices:
            parents[uid] = choices[0]
        result[uid] = dict(
            alternatives=choices,
            host=r.get("host") if host else None,
            **({} if choices else dict(pending=issue or "no_clear_pair")),
        )
        if not choices and len(log.get("layers", ())) > 1:
            result[uid]["check_visible_regions"] = _regions(log["layers"])
    if foreground:
        for uid, boxes in (box_leads or {}).items():
            if uid in logs:
                continue
            try:
                layers = foreground.layers(boxes)
                logs[uid] = dict(tested=0, choices=[], reason="box_only", layers=layers)
                if layers:
                    result[uid] = dict(
                        alternatives=[], pending="box_only", check_visible_regions=_regions(layers)
                    )
            except Exception as exc:
                logs[uid] = dict(tested=0, choices=[], reason="box_only", layer_error=type(exc).__name__)
    dump(session.out / "identity_trials.json", logs)
    return result
