"""Local proposals for free furniture blocking measured surfaces. Never apply an edit here."""

from itertools import product

import numpy as np

from ..geometry import build
from ..raster import render
from .hybrid_evidence import separated_pair
from .item_preflight import _size_problem
from .item_surfaces import bounds, measured_faces, observations
from .object_review import TOL, _evidence, _valid

MAX_TARGETS = 3
MAX_POSES = 32
MAX_VIEWS = 10


def _eligible(session, doc, state):
    """An elevated item, a supporting assembly or a fitted built-in needs its own solver."""
    candidates = []
    if not getattr(session, "offers", None) or "view" not in state:
        return []
    for uid, item in state["items"].items():
        r = state["rays"].get(uid, {})
        offer = session.offers.get(item["asset"], {})
        kind = offer.get("anchor_category")
        if (
            not r.get("severe")
            or kind not in {"bed", "desk", "sofa", "chair"}
            or offer.get("mounting") != "floor"
            or abs(item["position"][2]) > 0.04
            or uid in doc.get("support_witnesses", {})
            or not set(item["frames"]).issubset(session.seen)
            or not separated_pair(item["frames"], session.scan.eyes, 0.20)
        ):
            continue
        lo, hi = bounds(item)
        if any(
            key != uid
            and abs(other["position"][2] - hi[2]) <= 0.05
            and (lo[:2] <= other["position"][:2]).all()
            and (hi[:2] >= other["position"][:2]).all()
            for key, other in state["items"].items()
        ):
            continue
        candidates.append((kind != "bed", -r["early_pixels"], uid, kind))
    return [(uid, kind) for _, _, uid, kind in sorted(candidates)[:MAX_TARGETS]]


def _faces(scan, item, frames, samples, edges):
    """Restrict modes *before* ranking so a rear wall or foreground chair cannot crowd out a side."""
    lo, hi = bounds(item)
    selected = {}
    for i in frames:
        if i not in samples:
            samples[i] = observations(scan, i)
        p, axes = samples[i]
        value = p[np.arange(len(p)), axes]
        near = np.where(scan.eyes[i, axes] > value, hi[axes] - value, value - lo[axes])
        keep = (axes == 2) | ((near >= 0.02) & (near <= np.minimum(0.45, 0.90 * (hi - lo)[axes])))
        selected[i] = p[keep], axes[keep]
    faces = measured_faces(item, frames, selected, scan.eyes, edges)
    out = [[], []]
    tops = []
    for f in faces:
        if f.get("coincident_wall"):
            continue
        u = "XYZ".index(f["axis"])
        if u == 2:
            tops.append(f)
            continue
        a, b = np.array(f["extent"])
        t = 1 - u
        if min(hi[t], b[t]) - max(lo[t], a[t]) < min(0.18, 0.3 * (hi[t] - lo[t])):
            continue
        elevations = []
        for i in f["witness"]:
            p, axes = selected[i]
            band = (
                (axes == u)
                & (abs(p[:, u] - f["at"]) < 0.045)
                & (p[:, t] >= a[t])
                & (p[:, t] <= b[t])
                & (p[:, 2] >= a[2])
                & (p[:, 2] <= b[2])
            )
            if band.any():
                elevations.append(np.quantile(p[band, 2], [0.25, 0.50]))
        side = 1 if scan.eyes[f["witness"][0], u] > f["at"] else -1
        out[u].append(
            dict(f, side=side, heights=np.mean(elevations, axis=0) if len(elevations) == 2 else ())
        )
    return out, tops


def _height_options(kind, mesh, lo, hi, sides, tops):
    """The dominant horizontal bed surface can lie well below the headboard."""
    h = hi[2] - lo[2]
    yield h, None
    if kind == "bed" and tops:
        a, b, c = mesh.transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        z = (mesh[:, :, 2].mean(1) - lo[2]) / h
        keep = (z > 0.35) & (z < 0.95) & (normal[:, 2] > 0.95 * np.linalg.norm(normal, axis=1))
        if not keep.any():
            return
        weights = np.bincount(np.rint(z[keep] * 100).astype(int), weights=normal[keep, 2])
        fraction = weights.argmax() / 100
        for top in tops:
            height = (top["at"] - lo[2]) / fraction
            if 0.67 * h <= height <= 1.08 * h:
                yield height, top
                return
    if kind in ("desk", "chair"):
        for f in sides:
            a, b = np.array(f["extent"])[:, 2] - lo[2]
            if 0.65 * h <= b <= 0.95 * h:
                yield b, f
                if kind == "desk" and a > 0.4 * h:
                    for z in f["heights"]:
                        if z - lo[2] >= 0.65 * h:
                            yield z - lo[2], f


def _limit(a, b, faces, walls):
    """Meet only the visible face. An opposite solid bounds the unknown depth."""
    for f in faces:
        u = "XY".index(f["axis"])
        t = 1 - u
        for p, q in walls:
            if min(b[t], q[t]) - max(a[t], p[t]) <= 0.02 or min(b[2], q[2]) - max(a[2], p[2]) <= 0.02:
                continue
            if f["side"] == 1 and q[u] <= f["at"]:
                a[u] = max(a[u], q[u] + 0.01)
            if f["side"] == -1 and p[u] >= f["at"]:
                b[u] = min(b[u], p[u] - 0.01)
    return not any((np.minimum(b, q) - np.maximum(a, p) > 0.01).all() for p, q in walls)


def _poses(item, kind, mesh, axes, tops, walls):
    lo, hi = bounds(item)
    spans = hi - lo
    seen = set()
    for pair in product(*([*axis, None] for axis in axes)):
        faces = [f for f in pair if f]
        if not faces:
            continue
        for h, top in _height_options(kind, mesh, lo, hi, faces, tops):
            for mode in ("translate", "center", "contain", "trim"):
                size = spans.copy()
                size[2] = h
                if kind == "chair":
                    size[:2] *= h / spans[2]
                center = (lo + hi) * 0.5
                if mode in ("center", "contain") and len(faces) == 1:
                    f = faces[0]
                    t = 1 - "XY".index(f["axis"])
                    a, b = np.array(f["extent"])[:, t]
                    if mode == "contain" and b - a <= size[t]:
                        center[t] = np.clip(center[t], b - size[t] / 2, a + size[t] / 2)
                    elif b - a >= 0.35 * size[t] and abs((a + b) / 2 - center[t]) <= 0.35 * size[t]:
                        center[t] = (a + b) / 2
                a, b = center - size / 2, center + size / 2
                a[2], b[2] = lo[2], lo[2] + h
                for f in faces:
                    u = "XY".index(f["axis"])
                    if f["side"] > 0:
                        b[u] = f["at"]
                        if mode != "trim":
                            a[u] = b[u] - size[u]
                    else:
                        a[u] = f["at"]
                        if mode != "trim":
                            b[u] = a[u] + size[u]
                if not _limit(a, b, faces, walls) or np.any(b - a < 0.64 * spans):
                    continue
                delta = float(np.linalg.norm((a + b - lo - hi)[:2] / 2))
                if delta > 0.48:
                    continue
                local = b - a
                if item["turn"] % 2:
                    local[:2] = local[1::-1]
                pos = np.r_[(a + b)[:2] / 2, lo[2]].round(4).tolist()
                for turn in [item["turn"], (item["turn"] + 2) % 4] if kind == "bed" else [item["turn"]]:
                    key = (*pos, *local.round(4), turn)
                    if key in seen:
                        continue
                    seen.add(key)
                    proof = [*faces, *([top] if top and top not in faces else [])]
                    yield dict(position=pos, size=local.round(4).tolist(), turn=turn), proof
                    if len(seen) >= MAX_POSES:
                        return


def _pixels(ref, valid, background, before, after):
    """Compare whole first hits on identical rays, including newly revealed background."""
    ref = np.where(valid, ref, 0.0)
    a, b = np.minimum(before, background), np.minimum(after, background)
    old = valid & (abs(ref - a) <= TOL)
    new = valid & (abs(ref - b) <= TOL)
    was = valid & (a < ref - TOL)
    early = valid & (b < ref - TOL)
    visible = valid & (after < background)
    return np.array(
        [
            (new & ~old).sum(),
            (old & ~new).sum(),
            (early & ~was).sum(),
            (old & (before >= background) & visible).sum(),
            (was & ~np.isfinite(b)).sum(),
            (old & (before < background)).sum(),
            (new & visible).sum(),
            (was & (before < background)).sum(),
            (early & visible).sum(),
            visible.sum(),
        ]
    )


def _rank(view, mask, poses, frames):
    scan = view.scan
    m = view.full
    bg = m.xyz[~mask], m.rgba[~mask], m.ids[~mask]
    old = m.xyz[mask], m.rgba[mask], m.ids[mask]
    scale = max(1, scan.width // 160)
    for i in frames:
        k = scan.K[i].copy()
        k[:2] /= scale
        ref = scan.z[i, ::scale, ::scale]
        valid = _valid(scan, i)[::scale, ::scale] & (ref <= 4.0)
        cam = scan.poses[i], k, ref.shape[1], ref.shape[0]
        base = render(*bg, *cam)[1]
        before = render(*old, *cam)[1]
        for row in poses:
            after = render(*row["mesh"], *cam)[1]
            data = _pixels(ref, valid, base, before, after)
            row["counts"] += data
            matched, _, _, visible = data[-4:]
            if visible >= max(6, 64 // (scale * scale)) and matched >= 0.60 * visible:
                row["good"].append(i)
    best = None
    for row in poses:
        gain, lost, new_early, hidden, blank, old_good, good, old_bad, bad, area = map(
            int, row["counts"]
        )
        pair = separated_pair(row["good"], scan.eyes, 0.20)
        score = gain - lost - 2 * new_early - 2 * hidden - blank
        if not pair or score <= 0 or good <= old_good or bad >= old_bad or good < 0.25 * area:
            continue
        if best is None or score > best[0]:
            proof = row["proof"]
            evidence = dict(
                frames=list(dict.fromkeys(f for p in proof for f in p["witness"])),
                measured=[dict(axis=p["axis"], at=p["at"], frames=p["witness"]) for p in proof],
                sampled_pair=pair,
                sampled_stride=scale,
                room_gain=gain,
                room_loss=lost,
                new_early=new_early,
                covered_background=hidden,
                early_to_blank=blank,
                item_matches=[old_good, good],
                item_early=[old_bad, bad],
            )
            best = score, row["move"], evidence
    return best


def options(session, doc, state):
    """Offer at most one revision per observed identity. Full-room validation stays downstream."""
    targets = _eligible(session, doc, state)
    if not targets:
        return []
    view = state["view"]
    scan = view.scan
    ev = _evidence(view)
    walls = [
        np.asarray(b[:6]).reshape(2, 3)
        for g in view.scene["objects"]
        if g["role"] in ("wall", "glass", "door")
        for b in g.get("boxes", [])
    ]
    samples = {}
    result = []
    for uid, kind in targets:
        item = state["items"][uid]
        idx = ev.keys.index(uid + "/items/0")
        mask = ev.ids == idx
        lo, hi = bounds(item)
        near = np.linalg.norm(scan.eyes - np.clip(scan.eyes, lo, hi), axis=1) <= 4
        area = ev.counts[:, idx, 0]
        seen = [
            int(i)
            for i in np.argsort(-area, kind="stable")
            if i in session.seen and near[i] and area[i] >= 32
        ]
        frames = list(dict.fromkeys([*item["frames"], *seen]))[:MAX_VIEWS]
        axes, tops = _faces(scan, item, frames, samples, doc["edges"])
        proposals = []
        for move, proof in _poses(item, kind, view.full.xyz[mask], axes, tops, walls):
            if _size_problem(session.catalog, item["asset"], move["size"]):
                continue
            raw = [item["asset"], *move["position"], *move["size"], move["turn"]]
            mesh = build(dict(objects=[dict(id="trial", role="furniture", items=[raw])]), view.assets)
            proposals.append(
                dict(
                    move=move,
                    proof=proof,
                    mesh=(mesh.xyz, mesh.rgba, mesh.ids),
                    counts=np.zeros(10, dtype=np.int64),
                    good=[],
                )
            )
        if not proposals:
            continue
        witnesses = [i for q in proposals for p in q["proof"] for i in p["witness"]]
        critical = state["rays"][uid].get("conflict_pair", [])
        check = ev.frames(idx, session.seen, 3)["unseen_frames"]
        check.extend(int(i) for i in np.argsort(-area, kind="stable") if near[i] and area[i] >= 32)
        test = list(
            dict.fromkeys(
                [*critical, *witnesses, *item["frames"], *(i for i in check if near[i]), *frames]
            )
        )[:MAX_VIEWS]
        best = _rank(view, mask, proposals, test)
        if best:
            _, move, evidence = best
            evidence["inspect_only"] = [i for i in evidence["sampled_pair"] if i not in session.seen]
            result.append(
                dict(
                    kind="surface_fit",
                    uid=uid,
                    issues=["depth"],
                    doc=doc,
                    move=move,
                    automatic=False,
                    evidence=evidence,
                )
            )
    return result
