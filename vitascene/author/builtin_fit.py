"""Fit a measured cabinet front and a backed wall profile in the same trial.

The current object centre may already be inside the wall. Use the side seen
by the cited cameras and the catalogue facing instead. Never add a host,
guess a category, extend the exterior or grant acceptance from a plane fit.
"""

from copy import deepcopy
from itertools import combinations

import numpy as np

from .object_review import _valid
from .observation_coverage import BASELINE, PITCH, TOL
from .structure_compile import _edge, _floors
from .structure_floor import _route_hits
from .support_options import _enters, _footprint, _lower_level, _rect
from .wall_options import _height_band, _span

BACKING = 0.04  # Same minimum as structure_compile._profile_host.
GAP = 0.01


def _orientation(item, offer):
    if (
        offer.get("anchor_category") != "storage"
        or offer.get("mounting") != "floor"
        or not offer.get("parametric")
        or abs(item["position"][2]) > 0.04
    ):
        return
    directions = offer.get("directions_by_turn") or ()
    turn = item["turn"]
    if turn >= len(directions) or directions[turn] not in ("-Y", "+X", "+Y", "-X"):
        return
    direction = directions[turn]
    normal = "XY".index(direction[1])
    depth = (normal + turn) % 2
    w, d, h = item["size"][1 - depth], item["size"][depth], item["size"][2]
    if w >= max(0.4, d) and d >= 0.18 and h >= 0.6:
        return normal, 1 if direction[0] == "+" else -1, depth


def _vote(scan, frame, edge, side, span, z):
    """One robust depth mode per near camera, independent of pixel density."""
    u, n = edge.u, 1 - edge.u
    face = edge.at + side * edge.half
    eye = scan.eyes[frame]
    if not 0 < side * (eye[n] - face) <= 4:
        return
    stride = max(1, scan.width // 192)
    mask = _valid(scan, frame) & (scan.z[frame] <= 4)
    if getattr(scan, "dynamic", None) is not None:
        mask &= ~scan.dynamic[frame].astype(bool)
    y, x = np.nonzero(mask[::stride, ::stride])
    x, y = x * stride, y * stride
    rays = np.c_[x, y, np.ones(len(x))] @ scan.unproject[frame].T
    xyz = eye + rays * scan.z[frame, y, x, None]
    band = (
        (xyz[:, u] >= span[0])
        & (xyz[:, u] <= span[1])
        & (xyz[:, 2] > 0.1)
        & (xyz[:, 2] <= z)
        & (abs(xyz[:, n] - face) <= TOL)
    )
    pts = xyz[band]
    if len(pts) < 32:
        return
    values, counts = np.unique(np.rint(pts[:, n] / 0.02), return_counts=True)
    peak = values[counts.argmax()] * 0.02
    layer = pts[abs(pts[:, n] - peak) <= 0.04]
    if len(layer) < max(32, len(pts) * 0.4):
        return
    lo, hi = np.quantile(layer[:, u], [0.02, 0.98])
    bottom, top = np.quantile(layer[:, 2], [0.01, 0.99])
    if hi - lo < 0.15 or top - bottom < 0.25:
        return
    return dict(
        frame=int(frame),
        plane=round(float(np.median(layer[:, n])), 4),
        span=[float(lo), float(hi)],
        bottom=float(bottom),
        top=float(top),
    )


def _paired(votes, eyes):
    """Adjacent video frames and non-overlapping faces do not verify each other."""
    witnesses = []
    for a, b in combinations(votes, 2):
        i, j = a["frame"], b["frame"]
        width = min(a["span"][1], b["span"][1]) - max(a["span"][0], b["span"][0])
        height = min(a["top"], b["top"]) - max(a["bottom"], b["bottom"])
        if (
            width >= 0.12
            and height >= 0.20
            and abs(a["plane"] - b["plane"]) <= 0.04
            and np.linalg.norm(eyes[i, :2] - eyes[j, :2]) >= BASELINE
        ):
            witnesses.append((width * height, i, j, a["plane"], b["plane"]))
    if not witnesses:
        return
    _, i, j, p, q = max(witnesses)
    pair = [v for v in votes if v["frame"] in (i, j)]
    lo = max(v["span"][0] for v in pair)
    hi = min(v["span"][1] for v in pair)
    coherent = [
        v
        for v in votes
        if abs(v["plane"] - (p + q) / 2) <= 0.04
        and min(hi, v["span"][1]) - max(lo, v["span"][0]) >= 0.12
    ]
    return dict(
        frames=[i, j],
        shared_span=[round(lo, 4), round(hi, 4)],
        at=round(float(np.median([v["plane"] for v in coherent])), 4),
        top=round(float(np.median([v["top"] for v in coherent])), 4),
    )


def _interval(edge, box, boxes, item):
    """Keep full width, sliding only within the existing support at a joined end."""
    u, n = edge.u, 1 - edge.u
    a, b = max(edge.ends[0], box[u]), min(edge.ends[1], box[u + 3])
    rect = _footprint(item)
    width = rect[u + 2] - rect[u]
    center = item["position"][u]
    # A perpendicular end return can shorten the usable span on this side.
    for key, bounds in boxes.items():
        if key == edge.key:
            continue
        for other in bounds:
            if min(box[n + 3], other[n + 3]) <= max(box[n], other[n]) or other[2] >= item["size"][2]:
                continue
            if other[u] <= a < other[u + 3]:
                a = other[u + 3]
            if other[u] < b <= other[u + 3]:
                b = other[u]
    if b - a < width + 2 * GAP - 1e-6:
        return
    start = max(a + GAP, min(rect[u], b - GAP - width))
    if abs(start + width / 2 - center) > min(0.35, width * 0.25):
        return
    return [round(start, 6), round(start + width, 6)]


def _floor(survey, doc, footprint, edge, side):
    """Allow a supported plinth only inside material this profile already occupies."""
    slabs = _floors(doc["floors"])

    def covers(rect):
        area = sum(
            np.prod([max(0, min(b[i + 3], rect[i + 2]) - max(b[i], rect[i])) for i in (0, 1)])
            for b in slabs
        )
        return area >= (rect[2] - rect[0]) * (rect[3] - rect[1]) - 1e-6

    if covers(footprint):
        return []
    u, n = edge.u, 1 - edge.u
    face = edge.at + side * edge.half
    back = footprint[n if side > 0 else n + 2]
    span = footprint[u], footprint[u + 2]
    patch = _rect(u, *span, back, face)
    rim = _rect(u, *span, face, face + side * PITCH)
    if (
        not covers(rim)
        or side * (back - face) >= 0
        or side * (back - face) < BACKING - 2 * edge.half - 1e-6
        or len(doc["floors"]) >= 128
        or any(_enters(patch, b[:2] + b[3:5]) for b in slabs)
        or _lower_level(survey, doc, patch)
        or _route_hits(survey.static.eyes, patch)
    ):
        return None
    return patch


def _proposal(session, doc, edge, item, side, depth_axis, span, contact, votes):
    scan = session.scan
    uid = item["uid"]
    u, n = edge.u, 1 - edge.u
    z = item["size"][2]
    refs = sorted(set(item["frames"]))
    front = _paired([r for i in refs if (r := _vote(scan, i, edge, side, span, z))], scan.eyes)
    if not front:
        return
    depth = item["size"][depth_axis]
    if not contact and side * (item["position"][n] - front["at"]) + depth / 2 <= TOL:
        return
    # A real opposite-side observation constrains the backing. Its absence
    # never authorizes a deeper bay, a new room or deletion of the wall.
    reverse = _paired(
        [r for i in range(scan.n) if (r := _vote(scan, i, edge, -side, span, z))], scan.eyes
    )
    if reverse:
        lo, hi = front["shared_span"]
        a, b = reverse["shared_span"]
        if min(b, hi) - max(a, lo) < 0.12:
            reverse = None
    face = edge.at + side * edge.half
    limit = min(0.65, 2 * edge.half - BACKING)
    offset = side * (front["at"] - face)
    # Without reverse observations do not infer an inset behind the measured
    # boundary. Trial a flush installation, retain it for semantic review only.
    if not reverse:
        offset = max(0, offset)
    extent = min(depth, limit - GAP + offset)
    if extent < max(0.12, 0.5 * depth):
        return
    cut = round(min(limit, extent + GAP - offset), 6)
    if cut < 0.001:
        return
    fitted = deepcopy(item)
    fitted["position"] = list(item["position"])
    fitted["size"] = list(item["size"])
    fitted["size"][depth_axis] = round(extent, 6)
    fitted["position"][u] = round(sum(span) / 2, 6)
    fitted["position"][n] = round(face + side * (extent / 2 + GAP - cut), 6)
    if reverse and 0.55 * z <= front["top"] < z - TOL:
        fitted["size"][2] = front["top"]
    low, high = _height_band(edge, [uid], {uid: fitted})
    interval = _span(edge, [(*span, uid, cut)], False, low, high)
    if not interval:
        return
    footprint = _footprint(fitted)
    if _route_hits(scan.eyes, footprint):
        return
    patch = _floor(session.survey, doc, footprint, edge, side)
    if patch is None:
        return
    plan = deepcopy(doc)
    profile = dict(side=side, span=interval, depth=cut, bottom=low, top=high)
    next(e for e in plan["edges"] if e["id"] == edge.key)["recess"] = profile
    reasons = []
    if patch:
        plan["floors"].append(patch)
        reasons.append("inferred_plinth")
    if not reverse:
        reasons.append("unobserved_back")
    if not votes.get("cited_depth_pair"):
        reasons.append("unverified_identity")
    return dict(
        kind="builtin_fit",
        uid=uid,
        issues=["wall" if contact else "depth"],
        doc=plan,
        move=dict(position=fitted["position"], size=fitted["size"]),
        evidence=dict(
            wall=edge.key,
            members=[uid],
            frames=front["frames"],
            measured_front=front,
            measured_back=reverse,
            patch=patch,
            review=reasons,
            **profile,
        ),
        automatic=not reasons,
    )


def options(session, doc, state, walls):
    """Nominate at most one local host per obstructed, oriented storage asset."""
    if not getattr(session, "offers", None):
        return []
    contacts = {(row["wall"], uid) for row in walls for uid in row.get("contacts", ())}
    touching = {uid for _, uid in contacts}
    eligible = []
    for uid, item in state["items"].items():
        votes = state["rays"].get(uid, {})
        if not votes.get("severe") and uid not in touching:
            continue
        direction = _orientation(item, session.offers.get(item["asset"], {}))
        if (
            direction
            and uid not in doc.get("support_witnesses", {})
            and len(set(item["frames"])) >= 2
            and set(item["frames"]) <= session.seen
        ):
            eligible.append((uid, item, direction, votes))
    if not eligible:
        return []

    boxes = {g["id"]: g["boxes"] for g in state["view"].original["objects"] if g["role"] == "wall"}
    hosts = [
        _edge(e["id"], e, doc.get("height", 2.7))
        for e in doc["edges"]
        if e["kind"] == "wall"
        and not any(e.get(k) for k in ("recess", "transferred_to"))
        and len(boxes.get(e["id"], ())) == 1
    ]
    options = []
    for uid, item, (normal, side, depth_axis), votes in eligible:
        candidates = []
        back = item["position"][normal] - side * item["size"][depth_axis] / 2
        for edge in hosts:
            if normal == edge.u or edge.half * 2 <= BACKING + GAP or edge.height < item["size"][2]:
                continue
            contact = (edge.key, uid) in contacts
            if not contact and (not votes.get("severe") or abs(back - edge.at - side * edge.half) > TOL):
                continue
            span = _interval(edge, boxes[edge.key][0], boxes, item)
            if span:
                candidates.append((edge, span, contact))
        if len(candidates) == 1:
            edge, span, contact = candidates[0]
            option = _proposal(session, doc, edge, item, side, depth_axis, span, contact, votes)
            if option:
                options.append(option)
    return sorted(
        options, key=lambda x: (not x["automatic"], not x["evidence"]["measured_back"], x["uid"])
    )
