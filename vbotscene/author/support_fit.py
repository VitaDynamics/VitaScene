"""Use a witnessed elevated object to test the pose of its declared supporting table.

Search only within an existing assembly. Estimate the opposing sides of the support
from near, static RGB-D returns. Do not move the supported object to fit a weaker host.
"""

from itertools import combinations, product

import numpy as np

from .hybrid_evidence import separated_pair
from .item_surfaces import bounds


def _ridges(values, frames, eyes):
    """Local modes, weighted by distinct camera/strip hits rather than the number of pixels."""
    bins = np.rint(values / 0.04).astype(int)
    rows = np.unique(np.stack([bins, frames], axis=1), axis=0)
    centers, counts = np.unique(rows[:, 0], return_counts=True)
    found = []
    for i in np.argsort(-counts, kind="stable"):
        edge = centers[i] * 0.04
        if any(abs(edge - e[0]) < 0.115 for e in found):
            continue
        keep = np.abs(values - edge) <= 0.052
        witnessed = separated_pair(np.unique(frames[keep]).tolist(), eyes, 0.20)
        if keep.sum() >= 6 and witnessed:
            found.append((float(np.median(values[keep])), int(len(np.unique(frames[keep])))))
        if len(found) >= 9:
            break
    return sorted(found)


def _edges(p, frames, eyes, axis, center, length, above):
    groups = _ridges(p[:, axis], frames, eyes)
    for (a, n), (b, m) in combinations(groups, 2):
        reach = b - a
        if not 0.65 * length <= reach <= 1.55 * length:
            continue
        if not a + 0.015 <= above[axis] <= b - 0.015:
            continue
        if abs((a + b) * 0.5 - center) > min(0.7, 0.65 * length):
            continue
        yield a, b, min(n, m)


def rectangles(coverage, host, top):
    """Fit one rectangular worktop and keep the child's load point in its interior."""
    lo, hi = bounds(host)
    child = np.asarray(top["position"])
    p = coverage.points
    ok = (p[:, 2] > hi[2] - 0.11) & (p[:, 2] < hi[2] + 0.025) & (coverage.z <= 4.0)
    ok &= ((p[:, :2] >= lo[:2] - 0.75) & (p[:, :2] <= hi[:2] + 0.75)).all(axis=1)
    p = p[ok]
    if len(p) < 24:
        return []
    frames = coverage.frames[ok]
    eyes = coverage.scan.eyes
    center = (lo + hi) * 0.5
    length = hi - lo
    axes = [list(_edges(p, frames, eyes, u, center[u], length[u], child)) for u in (0, 1)]
    options = []
    for side_x, side_y in product(*axes):
        x1, x2, _ = side_x
        y1, y2, _ = side_y
        # The four supported corner regions should be seen by independent nearby views.
        # A single long edge or a bare wall must never infer a new support.
        corners = []
        proof = []
        for x, y in product((x1, x2), (y1, y2)):
            hits = (np.abs(p[:, 0] - x) < 0.10) & (np.abs(p[:, 1] - y) < 0.10)
            cameras = np.unique(frames[hits])
            pair = separated_pair(cameras.tolist(), eyes, 0.20)
            if pair and hits.sum() >= 5:
                proof.extend(pair)
                corners.append(len(cameras))
        if len(corners) < 3:
            continue
        span = np.array([x2 - x1, y2 - y1])
        near = ((p[:, :2] > [x1 - 0.08, y1 - 0.08]) & (p[:, :2] < [x2 + 0.08, y2 + 0.08])).all(axis=1)
        # Measure occupied edge bins; nearby objects may also be at tabletop height.
        offsets = np.abs(p[:, :2] - np.array([x1, y1]))
        residual = np.minimum(offsets, np.abs(p[:, :2] - np.array([x2, y2])))
        cells = 0
        for u in (0, 1):
            hits = near & (residual[:, u] < 0.07)
            cells += len(np.unique(np.floor(p[hits, 1 - u] / 0.1)))
        delta = float(np.linalg.norm(np.array([x1 + x2, y1 + y2]) * 0.5 - center[:2]))
        options.append(
            dict(
                corners=corners,
                cells=cells,
                position=[round((x1 + x2) / 2, 4), round((y1 + y2) / 2, 4), host["position"][2]],
                span=span.round(4).tolist(),
                frames=list(dict.fromkeys(proof)),
                delta_m=round(delta, 4),
            )
        )
    options.sort(key=lambda v: (-len(v["corners"]), -v["cells"], -min(v["corners"]), v["delta_m"]))
    return options[:3]


def options(session, doc, state):
    if not getattr(session, "offers", None) or "view" not in state:
        return
    items = state["items"]
    for reason in state["hard"]:
        if not isinstance(reason, str) or not reason.endswith(" needs supporting furniture"):
            continue
        uid = reason.split()[0]
        child = items[uid]
        vote = state["rays"][uid]
        if not vote["cited_depth_pair"] or vote["severe"]:
            continue
        if session.offers[child["asset"]].get("mounting") != "tabletop":
            continue
        if not child.get("assembly") or not set(child["frames"]) <= session.seen:
            continue
        candidates = []
        for key, item in items.items():
            if (
                key == uid
                or item["assembly"] != child["assembly"]
                or key in doc.get("support_witnesses", {})
            ):
                continue
            offer = session.offers[item["asset"]]
            if offer.get("anchor_category") not in ("desk", "table") or offer.get("mounting") != "floor":
                continue
            if not set(item["frames"]) <= session.seen or not separated_pair(
                item["frames"], session.scan.eyes, 0.2
            ):
                continue
            if state["rays"][key]["cited_depth_pair"]:
                continue
            lo, hi = bounds(item)
            if abs(hi[2] - child["position"][2]) > 0.04:
                continue
            x = np.array(child["position"][:2])
            if np.linalg.norm(x - np.clip(x, lo[:2], hi[:2])) > 0.50:
                continue
            candidates.append(key)
        if len(candidates) != 1:
            continue
        host = candidates[0]
        item = items[host]
        for row in rectangles(session.coverage, item, child)[:1]:
            move = dict(position=row["position"])
            # Only a fully parameterised support can change size. The outline ends
            # within the measured corner regions, with no extension of the slab.
            if session.offers[item["asset"]].get("parametric"):
                size = list(row["span"])
                if item["turn"] % 2:
                    size.reverse()
                move["size"] = [*size, item["size"][2]]
            yield dict(
                kind="support_fit",
                uid=host,
                issues=["support"],
                doc=doc,
                automatic=True,
                evidence=dict(**row, load=uid, load_views=vote["cited_depth_pair"]),
                move=move,
            )
            return
