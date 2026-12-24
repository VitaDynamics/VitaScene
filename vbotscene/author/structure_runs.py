"""Wall-run alternatives, kept separate from the proposal and semantic passes.

Resolve a face against every overlapping host, then try changes only on the indicated
layer. Extend to a measured joint, fit a local return, or bridge ABOVE a walked gap.
Unobserved perimeter and furniture are never seeds for wall construction.
"""

from copy import deepcopy

import numpy as np

from ..joinery import EPS
from . import structure_edges, wall_profile
from .envelope_metrics import _union
from .structure_compile import _edge
from .structure_local import VOID, _breaks, _overlap, _same, segment, view_votes
from .structure_survey import _crossings


def _bounds(u, span, low, high):
    a, b = segment(u, low, span)
    b[1 - u] = high
    return [*a, *b]


def _blocks(doc, u, span, low, high):
    rect = _bounds(u, span, low, high)
    for edge in doc["edges"]:
        if edge["kind"] in VOID:
            a, b = edge["a"], edge["b"]
            if all(
                max(a[i], b[i]) >= rect[i] - 0.001 and min(a[i], b[i]) <= rect[i + 2] + 0.001
                for i in range(2)
            ):
                return "declared_boundary"
    for row in doc.get("reserve", []):
        r = row["rect"]
        if all(min(r[j + 2], rect[j + 2]) - max(r[j], rect[j]) > 0.005 for j in range(2)):
            return "reserved_footprint"
    return None


def _hosts(edges, q):
    """Resolve even when a single marked interval straddles an authored seam."""
    u = int(q["axis"] == "y")
    return sorted(
        (
            p
            for p in edges
            if p.u == u
            and p.kind == "wall"
            and abs(p.at - q["at"]) <= p.half + 0.27
            and _overlap(q["span"], p.ends) > 0.01
        ),
        key=lambda p: (abs(abs(p.at - q["at"]) - p.half), -_overlap(q["span"], p.ends), p.key),
    )


def _registered(hosts, q):
    pieces = []
    for p in hosts:
        if abs(abs(p.at - q["at"]) - p.half) > 0.035:
            continue
        if any(_overlap(q["span"], sorted(h["span"])) > 0.005 for h in p.data.get("holes", [])):
            continue
        pieces.append(p.ends)
    return sum(_overlap(q["span"], x) for x in _union(pieces)) >= q["span"][1] - q["span"][0] - 0.01


def _joint(doc, q, hosts):
    """Intersect both wall footprints instead of squaring off an observed setback."""
    p, t = hosts[q["host"]], hosts[q["other"]]
    u = p.u
    lo, hi = q["span"]
    side = 1 if abs(p.ends[1] - lo) < abs(p.ends[0] - hi) else -1
    # The perpendicular end may land partway through the host thickness.
    near, far = p.at - p.half, p.at + p.half
    clip = (
        (max(near, t.ends[0]), min(far, t.ends[1]))
        if t.u != u
        else (max(near, t.at - t.half), min(far, t.at + t.half))
    )
    if clip[1] - clip[0] >= 0.04 - 1e-6 and clip[1] - clip[0] < 2 * p.half - 0.005:
        a, b = segment(u, round(sum(clip) / 2, 6), q["span"])
        patch = deepcopy(doc)
        patch["edges"].append(
            dict(
                id="JOINT_" + q["id"],
                kind="wall",
                a=a,
                b=b,
                height=min(p.height, t.height),
                thickness=round(clip[1] - clip[0], 6),
                frames=q["frames"],
            )
        )
        yield "joint_overlap", patch
    patch = deepcopy(doc)
    row = next(e for e in patch["edges"] if e["id"] == p.key)
    key = max(("a", "b"), key=lambda k: row[k][u] * side)
    row[key][u] = hi if side > 0 else lo
    row.pop("start_node" if key == "a" else "end_node", None)
    yield "extend_host", patch


def _evidence(survey, q):
    """Cross-section through the full gap. Preserve sightlines at every sampled head height."""
    u = int(q["axis"] == "y")
    lo, hi = q["span"]
    count = max(7, min(48, round((hi - lo) / 0.09)))
    ys = np.linspace(lo, hi, count, endpoint=False) + (hi - lo) / (2 * count)
    zs = np.arange(1.85, min(q["height"], 3.05) + 0.001, 0.05)
    if len(zs) < 2:
        return None
    grid = np.full((len(zs), count, 3), float(q["at"]))
    grid[:, :, 2] = zs[:, None]
    grid[:, :, u] = ys
    pts = grid.reshape(-1, 3)
    (hit, through), _ = wall_profile.sample(
        survey.static, pts, np.full(len(pts), 1 - u), np.zeros(len(pts), int), 1
    )
    center = slice(count // 5, count - count // 5)
    good = hit.reshape(-1, count)[:, center].mean(1)
    free = through.reshape(-1, count)[:, center].any(1)
    # Ignore a topmost single row. It can be the underside of an unrelated ceiling.
    first = next(
        (
            i
            for i in range(len(zs) - 1)
            if good[i] >= 0.55 and good[i + 1] >= 0.55 and not free[i:].any()
        ),
        None,
    )
    if first is None:
        return None
    head = round(float(zs[first]), 4)
    votes = view_votes(survey.static, q["axis"], q["at"], q["span"], (head, q["height"]))
    ids = [v["frame"] for v in votes if v["hit"] >= 5 and not v["through"]]
    return (head, ids) if len(ids) >= 2 else None


def _head(doc, q, bottom):
    a, b = segment(int(q["axis"] == "y"), q["at"], q["span"])
    out = deepcopy(doc)
    out.setdefault("lintels", []).append(
        dict(
            id="HEAD_" + q["id"],
            a=a,
            b=b,
            thickness=q["thickness"],
            bottom=bottom,
            height=q["height"],
            frames=q["frames"],
            supports=[q["host"], q["other"]],
        )
    )
    return out


def _face(doc, q, p, line):
    """Try a supported step on the front of a host, retaining its original back and side faces."""
    u = p.u
    a, b = q["span"]
    if min(b, p.ends[1]) - max(a, p.ends[0]) < b - a - 0.01:
        return None, "partial_host"
    if any(_overlap(q["span"], sorted(h["span"])) > 0.001 for h in p.data.get("holes", [])):
        return None, "opening_in_span"
    side = 1 if q["at"] >= p.at else -1
    outer = p.at + side * p.half
    offset = (q["at"] - outer) * side
    if not 0.035 < offset <= 0.27:
        return None, "different_layer"
    low, high = sorted((q["at"], outer))
    conflict = _blocks(doc, u, q["span"], low, high)
    if conflict:
        return None, conflict
    if line["z"][0] > 0.45 or line["z"][1] < 1.8 or b - a < max(0.27, offset * 2):
        return None, "partial_height"
    # A real layer change needs at least one physical return. An unsupported strip
    # in the middle of a long wall is also consistent with a cabinet.
    if min(abs(a - p.ends[0]), abs(b - p.ends[1])) > p.half + 0.09:
        return None, "no_return"
    patch = deepcopy(doc)
    x, y = segment(u, round((low + high) / 2, 6), q["span"])
    patch["edges"].append(
        dict(
            id="STEP_" + q["id"],
            kind="wall",
            a=x,
            b=y,
            frames=q["frames"],
            thickness=round(offset, 6),
            height=p.height,
            plane=q["plane"],
        )
    )
    return patch, None


def _head_intersects(box, claim):
    """A reserved observation may be a sampled plane or even a single height."""
    u = int(claim["axis"] == "y")
    n = 1 - u
    if _overlap((box[u], box[u + 3]), claim["span"]) <= EPS:
        return False
    at, half = claim["at"], claim.get("thickness", 0) / 2
    face = claim.get("face", at)
    if min(at - half, face) > box[n + 3] + EPS or max(at + half, face) < box[n] - EPS:
        return False
    bottom, top = claim.get("z", (0, claim.get("height", float("inf"))))
    if bottom == top:
        return box[2] - EPS <= bottom <= box[5] + EPS
    return _overlap((box[2], box[5]), (bottom, top)) > EPS


def _extra(survey, edges, voids, cases, *, height_claims=()):
    """Search beyond the semantic question budget. No anonymous solid closures."""
    seen = list(cases)
    for q in _breaks(edges, voids, survey.static, max_width=5):
        # A height band can coincide in plan but lie entirely above or below a
        # head. Defer only these comparisons until the actual head is measured.
        if any(
            _same(q, r) and not (q["kind"] == "threshold" and r["id"] in height_claims) for r in seen
        ):
            continue
        if q["kind"] != "threshold" and q["span"][1] - q["span"][0] > 0.45:
            continue
        views = view_votes(survey.static, q["axis"], q["at"], q["span"])
        q.update(
            id="G" + str(len(seen)),
            frames=[v["frame"] for v in views],
            solid_views=sum(v["hit"] >= 5 and v["hit"] >= 2 * v["through"] for v in views),
            clear_views=sum(v["through"] >= 5 and v["through"] >= 2 * v["hit"] for v in views),
        )
        seen.append(q)
        yield q


def _rim_proof(survey, u, face, span, height):
    """Test the inside face even if a low cabinet hides the ground band."""
    lo, hi = span
    count = max(5, round((hi - lo) / 0.09))
    z = np.arange(0.3, min(height - 0.03, 2.46), 0.1)
    if len(z) < 16:
        return None
    grid = np.full((len(z), count, 3), float(face))
    grid[:, :, u] = np.linspace(lo, hi, count, endpoint=False) + (hi - lo) / count / 2
    grid[:, :, 2] = z[:, None]
    pts = grid.reshape(-1, 3)
    (hit, clear), _ = wall_profile.sample(
        survey.static, pts, np.full(len(pts), 1 - u), np.zeros(len(pts), int), 1
    )
    if clear.any():
        return None
    strong = hit.reshape(len(z), count)
    upper = strong[z >= 1.55]
    if (upper.sum(0) >= 3).mean() < 0.8 or (upper[-3:].sum(0) > 0).mean() < 0.6:
        return None
    votes = view_votes(survey.static, "xy"[u], face, span, z=(1.35, float(z[-1])))
    frames = [v["frame"] for v in votes if v["hit"] >= 10 and not v["through"]]
    if len(frames) < 2:
        return None
    return frames, bool((strong[z < 1.25].sum(0) >= 2).mean() >= 0.65)


def _rim(survey, review, cases, hosts):
    """Grow an existing plane up to the observed floor turn. Never grow the slab to reach it."""
    doc = review["doc"]
    for j, line in enumerate(structure_edges.inspect(dict(levels=review["levels"]))["lines"]):
        if line["role"] != "unknown" or not 0.27 <= line["hi"] - line["lo"] <= 2.5:
            continue
        u = line["u"]
        for p in hosts.values():
            if p.kind != "wall" or p.u != u or abs(line["at"] - p.at) > 0.06:
                continue
            if abs(line["lo"] - p.ends[1]) <= p.half + 0.04:
                lo, hi = p.ends[1], line["hi"]
                end = max(("a", "b"), key=lambda k: p.data[k][u])
            elif abs(line["hi"] - p.ends[0]) <= p.half + 0.04:
                lo, hi = line["lo"], p.ends[0]
                end = min(("a", "b"), key=lambda k: p.data[k][u])
            else:
                continue
            if hi - lo < 0.27:
                continue
            key = f"R{j}_{p.key}"
            face = p.at - p.half * line["normal"]
            a, b = segment(u, p.at, [lo, hi])
            row = dict(id=key, kind="rim", wall=p.key, a=a, b=b, frames=[], choice="unasked")
            span = [lo, hi]
            block = _blocks(doc, u, span, p.at - p.half, p.at + p.half)
            if block or _crossings(survey.static, "xy"[u], p.at, lo, hi):
                yield row, [], block or "crossing"
                continue
            if any(
                q["axis"] == "xy"[u] and abs(q["at"] - p.at) < 0.18 and _overlap(span, q["span"]) > 0.02
                for q in cases
            ):
                yield row, [], "prior_observation"
                continue
            proof = _rim_proof(survey, u, face, span, p.height)
            if not proof:
                yield row, [], "no_continuous_face"
                continue
            frames, lower = proof
            row.update(frames=frames, lower_support=lower)
            # Upper-band-only continuation requires a *modeled* foreground occluder.
            occluded = _union(
                [
                    e.ends
                    for e in hosts.values()
                    if e.u == u
                    and e.kind == "low"
                    and 0.2 <= (face - e.at) * line["normal"] <= 1.4
                    and 0.45 <= e.height <= 1.45
                ]
            )
            if not lower and sum(_overlap(span, t) for t in occluded) < 0.8 * (hi - lo):
                yield row, [], "no_foreground_support"
                continue
            patch = deepcopy(doc)
            edge = next(e for e in patch["edges"] if e["id"] == p.key)
            edge[end][u] = float(hi if p.data[end][u] == p.ends[1] else lo)
            edge.pop("start_node" if end == "a" else "end_node", None)
            edge["frames"] = list(dict.fromkeys(edge.get("frames", []) + frames))
            yield row, [("rim_extension", patch)], None


def proposals(survey, review, cases, answers):
    """One list of hypotheses per interval. An empty list carries a concrete reason."""
    doc = review["doc"]
    edges = [_edge(e["id"], e, doc.get("height", 2.7)) for e in doc["edges"]]
    hosts = {p.key: p for p in edges if p.kind not in VOID}
    voids = [p for p in edges if p.kind in VOID]
    yield from _rim(survey, review, cases, hosts)
    votes = {q["id"]: answers.get(q["id"], "unknown") for q in cases}
    held = [q for q in cases if votes[q["id"]] == "unknown"]
    height_claims = {q["id"] for q in held if "z" in q}
    extra = _extra(survey, list(hosts.values()), voids, cases, height_claims=height_claims)
    for q in [*cases, *extra]:
        k = q["id"]
        choice = votes.get(k, "unasked")
        if choice not in ("wall", "passage", "unasked"):
            continue
        u = int(q["axis"] == "y")
        span = q["span"]
        a, b = segment(u, q["at"], span)
        item = dict(
            id=k,
            kind=q["kind"],
            wall=q.get("host"),
            frames=q["frames"],
            a=a,
            b=b,
            plane=q.get("plane"),
            choice=choice,
        )
        edits = []
        if q["kind"] in ("threshold", "connection"):
            host, other = hosts[q["host"]], hosts[q["other"]]
            if not any(abs(x - y) < 0.001 for x in host.ends for y in span):
                yield item, [], "changed_support"
                continue
            q = dict(q, height=min(host.height, other.height))
            lo, hi = q["at"] - host.half, q["at"] + host.half
            conflict = _blocks(doc, u, span, lo, hi)
            if conflict == "declared_boundary":
                reason = conflict
            elif q["kind"] == "threshold":
                proof = _evidence(survey, q)
                if proof:
                    head, frames = proof
                    item.update(bottom=head, frames=frames)
                    if head + 0.02 <= q["height"]:
                        if choice == "unasked":
                            box = host.box(*span, head, q["height"])
                            blocked = [r["id"] for r in held if _head_intersects(box, r)]
                            if blocked:
                                yield dict(item, held_by=blocked), [], "prior_observation"
                                continue
                        edits.append(("lintel", _head(doc, dict(q, frames=frames), head)))
                reason = "no_measured_head" if not proof else "head_above_wall"
            elif conflict:
                reason = conflict
            elif _crossings(survey.static, q["axis"], q["at"], *span):
                reason = "crossing"
            else:
                probe = survey.witnesses(a, b)
                supported = sum(y - x for x, y in probe["strong"]) >= 0.8 * (span[1] - span[0])
                if (
                    probe["unobstructed"]
                    or not supported
                    or q.get("clear_views")
                    or q.get("solid_views", 0) < 2
                ):
                    reason = "no_solid_support"
                elif choice != "wall":
                    reason = "unconfirmed_identity"
                else:
                    edits.extend(_joint(doc, q, hosts))
                    reason = "no_joint"
        elif q["kind"] == "surface":
            layers = _hosts(hosts.values(), q)
            item["hosts"] = [p.key for p in layers]
            conflict = _blocks(doc, u, span, q["at"] - 0.01, q["at"] + 0.01)
            if _registered(layers, q):
                reason = "behind_glass" if q.get("signal") == "glass" else "existing_wall"
            elif conflict:
                reason = conflict
            elif q["clear_views"] or q["walks"] or q["probe"]["unobstructed"] or q["solid_views"] < 2:
                reason = "conflicting_views"
            elif layers:
                patch, reason = _face(doc, q, layers[0], survey.lines[q["plane"]])
                if patch:
                    edits.append(("face_step", patch))
            else:
                reason = "no_supported_host"
        else:
            reason = "unsupported_kind"
        yield item, edits, reason
