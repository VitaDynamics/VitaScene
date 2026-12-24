"""Local, evidence-bound alternatives on a frozen structure. No text-to-coordinate dispatch."""

from copy import deepcopy
from math import ceil

import numpy as np

from ..section import _glazed, aperture
from .structure_compile import _edge, _group, _metric, _named, compile_draft
from .structure_survey import _crossings

VOID = {"open", "limit", "unknown"}
SHAPES = {"closed_glass", "closed_solid", "wall", "glass", "screen", "passage"}
MAX_CASES = 5


def compile_reviewed(doc):
    """The host still owns the opening. A door state never replaces an opening with a wall."""
    scene = compile_draft(doc)
    # A measured head over an open span is a solid above the walk, not a floor-plan barrier.
    for key, row in _named(doc.get("lintels", []), "lintels"):
        if any(g["id"] == key for g in scene["objects"]) or row.get("holes"):
            raise ValueError("Lintels must be unique uncut members")
        member = _edge(key, dict(row, kind="wall"), doc.get("height", 2.7))
        lower = _metric(row.get("bottom"), key + ".bottom", 1.8, member.height - 0.02)
        box = member.box(*member.ends, lower, member.height)
        scene["objects"].append(_group(key, "wall", [box]))
    for i, op in enumerate(scene["openings"]):
        if op["kind"] != "door":
            continue
        uid = op["wall"]
        spec = next(x for x in doc["edges"] if x["id"] == uid)
        u = int(op["axis"] == "y")
        at = op["center"][u]
        hole = next(
            h for h in spec["holes"] if h["kind"] == "door" and min(h["span"]) <= at <= max(h["span"])
        )
        state = hole.get("leaf")
        if state not in ("closed_glass", "closed_solid"):
            continue
        op["leaf"] = state
        # A 6 mm reveal per jamb and a 12 mm bottom clearance, separate from the host trim.
        box = aperture(op)
        box[u] += 0.006
        box[u + 3] -= 0.006
        box[2] += 0.012
        box[5] -= 0.006
        v = 1 - u
        half = min(0.02, op["depth"] * 0.4)
        box[v], box[v + 3] = op["center"][v] - half, op["center"][v] + half
        if any(box[j + 3] - box[j] < 0.01 for j in range(3)):
            raise ValueError("Leaf dimensions collapsed")
        if state == "closed_solid":
            parts = [("door", [box + ["#C0B6A4"]])]
        else:
            bars, glass = _glazed(box, u, "#D9D7CF")
            parts = [("door", bars), ("glass", [glass])]
        for role, boxes in parts:
            key = f"__leaf_{role}_{i}"
            if any(g["id"] == key for g in scene["objects"]):
                raise ValueError("Duplicate leaf id")
            scene["objects"].append(dict(_group(key, role, boxes), opening_indices=[i] * len(boxes)))
    if doc.get("fixed_profiles"):
        from .profile_compile import compile_profiles

        compile_profiles(doc, scene)
    if doc.get("points"):
        from .structure_points import check_points

        check_points(scene)
    return scene


def segment(u, at, span):
    return [[at, t] if u else [t, at] for t in span]


def _overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def view_votes(scan, axis, at, span, z=(0.25, 1.95)):
    """Observe the same physical patch. An occluded ray is neither free space nor a vote."""
    u = int(axis == "y")
    heights = np.linspace(*z, 8)
    t = np.linspace(*span, min(30, max(5, ceil((span[1] - span[0]) / 0.095))) + 2)[1:-1]
    xyz = np.array([[t0, at, h] if u == 0 else [at, t0, h] for t0 in t for h in heights])
    rows = []
    for i, eye in enumerate(scan.eyes):
        delta = xyz - eye
        cam = delta @ scan.poses[i, :3, :3]
        dist = np.linalg.norm(delta, axis=1)
        ok = (dist < 4.5) & (cam[:, 2] > 0.18) & (abs(delta[:, 1 - u]) > 0.32 * dist)
        if ok.sum() < 5:
            continue
        uv = (cam @ scan.K[i].T)[:, :2] / np.maximum(cam[:, 2:], 0.01)
        take = np.flatnonzero(ok & (uv >= 2).all(1) & (uv < [scan.width - 2, scan.height - 2]).all(1))
        if len(take) < 5:
            continue
        x, y = np.rint(uv[take]).astype(int).T
        depth = scan.z[i, y, x]
        val = scan.valid[i, y, x] & (depth > 0.2) & (depth <= 6)
        if getattr(scan, "dynamic", None) is not None:
            val &= ~scan.dynamic[i, y, x].astype(bool)
        d = depth - cam[take, 2]
        hits = int((val & (abs(d) <= 0.135)).sum())
        clear = int((val & (d > np.maximum(0.25, depth * 0.10))).sum())
        if hits + clear < 5:
            continue
        a, b = np.maximum(0, uv[take].min(0) - 6).astype(int)
        c, e = np.minimum([scan.width - 1, scan.height - 1], uv[take].max(0) + 6).astype(int)
        score = (hits + clear) / max(1.0, float(np.mean(dist[take])))
        rows.append(
            (score, dict(frame=int(i), hit=hits, through=clear, box=[int(a), int(b), int(c), int(e)]))
        )
    views = []
    for _, r in sorted(rows, key=lambda p: (-p[0], p[1]["frame"])):
        if all(
            np.linalg.norm(scan.eyes[r["frame"], :2] - scan.eyes[k["frame"], :2]) >= 0.50 for k in views
        ):
            views.append(r)
        if len(views) == 3:
            break
    return views


def _ports(edges):
    for wall in edges:
        for j, hole in enumerate(wall.data.get("holes", ())):
            if hole["kind"] in ("door", "passage"):
                yield wall, j, sorted(hole["span"])


def _breaks(edges, voids, scan, max_width=2.4):
    """Look both along the host and at perpendicular jambs. Do not cap a traced route."""
    for p in edges:
        if p.kind != "wall":
            continue
        u = p.u
        for i, x in enumerate(p.ends):
            sign = 2 * i - 1
            stops = []
            for q in edges:
                if q.key == p.key or q.kind != "wall":
                    continue
                if q.u == u:
                    if abs(p.at - q.at) > 0.035:
                        continue
                    stop = q.ends[1 - i]
                else:
                    if not q.ends[0] - 0.04 <= p.at <= q.ends[1] + 0.04:
                        continue
                    stop = q.at - sign * q.half
                width = (stop - x) * sign
                if width > 0.001:
                    stops.append((width, stop, q.key))
            if not stops:
                continue
            width, stop, other = min(stops)
            if not 0.04 < width <= max_width:
                continue
            span = sorted([x, stop])
            if any(
                q.u == u and abs(q.at - p.at) < q.half + p.half and _overlap(span, q.ends) > 0.025
                for q in edges
                if q.key not in (p.key, other)
            ):
                continue
            if any(
                q.u == u and abs(q.at - p.at) < 0.16 and _overlap(span, q.ends) > 0.02 for q in voids
            ):
                continue
            axis = "xy"[u]
            crosses = _crossings(scan, axis, p.at, *span)
            walked = any(span[0] < t < span[1] for _, t in crosses)
            if walked and width < 0.52:
                continue
            yield dict(
                kind="threshold" if walked else "connection",
                axis=axis,
                at=p.at,
                span=span,
                host=p.key,
                other=other,
                walks=crosses,
                plane=p.data.get("plane"),
                options=["passage", "clear", "unknown"] if walked else ["wall", "clear", "unknown"],
                height=p.height,
                thickness=2 * p.half,
            )


def _surface(gap, edges, survey):
    u = int(gap["axis"] == "y")
    span = gap["span"]
    at = gap["at"]
    matches = []
    for p in edges:
        if u != p.u or abs(p.at - at) > p.half + 0.135:
            continue
        cover = _overlap(span, p.ends)
        if cover < 0.03:
            continue
        matches.append((cover, -abs(p.at - at), p.key, p))
    host = max(matches)[-1] if matches else None
    row = dict(
        plane=gap["plane"],
        axis=gap["axis"],
        span=span,
        at=at,
        kind="surface",
        host=host.key if host else None,
        signal=gap["kind"],
        options=["wall", "furniture", "glass", "clear", "unknown"],
    )
    if host:
        for j, hole in enumerate(host.data.get("holes", ())):
            if _overlap(span, sorted(hole["span"])) < 0.05:
                continue
            if hole["kind"] in ("door", "passage"):
                return _portal(host, j, sorted(hole["span"]), gap["plane"])
            row.update(kind="glass", hole=j, options=["glass", "wall", "screen", "furniture", "unknown"])
            break
        if host.kind == "glass":
            row.update(kind="glass", options=["glass", "furniture", "unknown"])
    else:
        line = survey.lines.get(gap["plane"])
        if line:
            centre = line["a"][1 - u]
            # An observed plane may end at an existing return without sharing a parallel host.
            # Keep the offset, never extrapolate past the measured portion to find a jamb.
            if any(
                p.kind == "wall"
                and p.u != u
                and p.ends[0] - 0.04 <= centre <= p.ends[1] + 0.04
                and min(abs(p.at - t) for t in span) <= p.half + 0.04
                for p in edges
            ):
                row["return_at"] = centre
            # A gap may extend an evidenced host, never bootstrap an isolated remote wall.
            adj = [
                p
                for p in edges
                if p.kind == "wall"
                and p.u == u
                and abs(p.at - centre) <= 0.07
                and min(abs(p.ends[0] - span[1]), abs(p.ends[1] - span[0])) <= 0.12
            ]
            if len(adj) == 1:
                row.update(extension=adj[0].key)
    return row


def _portal(host, j, span, plane=None):
    return dict(
        plane=plane or host.data.get("plane"),
        axis="xy"[host.u],
        span=span,
        at=host.at,
        host=host.key,
        hole=j,
        kind="portal",
        options=["closed_solid", "closed_glass", "open_door", "unknown"],
    )


def _same(a, b):
    return (
        a["axis"] == b["axis"]
        and abs(a["at"] - b["at"]) < 0.18
        and _overlap(a["span"], b["span"]) > 0.4 * min(q["span"][1] - q["span"][0] for q in (a, b))
    )


def propose(survey, doc, review, witness, limit=MAX_CASES):
    """Generate alternatives before any model request. The longest contradiction has first claim."""
    solids = []
    voids = []
    for x in doc["edges"]:
        p = _edge(x["id"], x, doc.get("height", 2.7))
        (voids if p.kind in VOID else solids).append(p)
    rows = []

    def offer(q, priority):
        if any(_same(q, r) for r in rows):
            return
        u = int(q["axis"] == "y")
        q.setdefault("walks", _crossings(survey.static, q["axis"], q["at"], *q["span"]))
        views = view_votes(survey.static, q["axis"], q["at"], q["span"])
        if not views and not q.get("signal"):
            return
        q["views"] = views
        q["frames"] = [v["frame"] for v in views]
        if len(views) < 2:
            q["frames"] = list(dict.fromkeys(q["frames"] + q.get("gap_frames", [])))[:3]
        q["priority"] = round(priority, 4)
        solid = sum(v["hit"] >= 2 * v["through"] and v["hit"] >= 5 for v in views)
        clear = sum(v["through"] >= 2 * v["hit"] and v["through"] >= 5 for v in views)
        q.update(solid_views=solid, clear_views=clear)
        if q["kind"] == "portal":
            if q["walks"]:
                q["options"] = ["open_door", "unknown"]
            if not q.get("signal") and (solid < 2 or q["walks"]):
                return
        if q["kind"] == "connection":
            if solid < 2 or clear or q["walks"]:
                return
        if q["kind"] == "threshold" and len(views) < 2:
            return
        a, b = segment(u, q["at"], q["span"])
        q["probe"] = survey.witnesses(a, b)
        if q["kind"] == "connection" and q["span"][1] - q["span"][0] <= 0.45:
            q["automatic"] = bool(
                not q["probe"]["unobstructed"]
                and sum(y - x for x, y in q["probe"]["strong"]) >= 0.8 * (q["span"][1] - q["span"][0])
            )
        rows.append(q)

    for j, g in enumerate(sorted(witness["gaps"], key=lambda g: -g["length_m"])[:8]):
        if g["length_m"] < 0.27 - 1e-6 and j:
            continue
        q = _surface(g, solids, survey)
        q.update(signal=g["kind"], observed_span=g["span"], gap_m=g["length_m"], gap_frames=g["frames"])
        offer(q, 100 if j == 0 else 4 + g["length_m"])
    for p, j, span in _ports(solids):
        if p.data["holes"][j]["kind"] == "door":
            offer(_portal(p, j, span), 7.0)
    for q in _breaks(solids, voids, survey.static):
        offer(q, 8.0 if q["walks"] else 6.0)
    for risk in review["whole"]["risks"]:
        if risk["kind"] != "surface_gap" or risk["paired_m"] < 0.45:
            continue
        q = _surface(
            dict(
                plane=risk["plane"],
                at=risk["at_m"],
                axis=risk["axis"],
                span=risk["span_m"],
                kind="measured",
            ),
            solids,
            survey,
        )
        offer(q, 2 + min(1.8, risk["paired_m"]))
    for a in review["lines"][:8]:
        if a["kind"] != "unassigned" or a["length"] < 0.55:
            continue
        u = int(abs(a["a"][0] - a["b"][0]) < 0.01)
        q = dict(
            kind="perimeter",
            at=a["a"][1 - u],
            axis="xy"[u],
            plane=None,
            span=sorted([a["a"][u], a["b"][u]]),
            options=["clear", "limit", "wall", "glass", "unknown"],
        )
        offer(q, 1 + min(1.5, a["length"] / 3))
    ordered = sorted(rows, key=lambda q: (not q.get("automatic", False), -q["priority"]))
    chosen = []
    for q in ordered:
        if not q.get("automatic") and sum(not v.get("automatic") for v in chosen) >= limit:
            continue
        q["id"] = f"C{len(chosen) + 1:02d}"
        chosen.append(q)
    return chosen


def leaf_supported(probe, top, choice):
    """Do not attribute a clear transom or foreground desk to the leaf itself."""
    heights = [
        (z, h, c)
        for z, h, c in zip(probe["heights"], probe["measured"], probe["through"], strict=True)
        if 0.1 < z < top - 0.035
    ]
    columns = probe["columns"]
    if columns <= 0:
        return False
    if choice == "closed_solid" and any(c * 2 >= columns for _, _, c in heights):
        return False
    supported = [z for z, h, _ in heights if h * 2 >= columns]
    # Use votes from both the lower and upper parts, not two sightings of one thin strip.
    return any(z < top * 0.5 for z in supported) and any(z >= top * 0.5 for z in supported)


def variant(doc, q, choice):
    """Deterministic local patch. Return None for a classification without an evidenced 3D edit."""
    if choice not in q["options"]:
        raise ValueError("Choice not offered")
    if choice not in SHAPES:
        return None
    candidate = deepcopy(doc)
    by = {e["id"]: e for e in candidate["edges"]}
    host = by.get(q.get("host"))
    u = int(q["axis"] == "y")
    if q.get("walks") and choice not in ("passage",):
        return None
    if q["kind"] == "portal" and choice.startswith("closed_"):
        if q["solid_views"] < 2 or q["clear_views"]:
            return None
        if not host or not 0 <= q["hole"] < len(host.get("holes", ())):
            return None
        hole = host["holes"][q["hole"]]
        if hole["kind"] != "door" or sorted(hole["span"]) != q["span"]:
            return None
        top = hole.get("top", min(2.1, host.get("height", doc.get("height", 2.7))))
        if not leaf_supported(q["probe"], top, choice):
            return None
        hole["leaf"] = choice
    elif q["kind"] in ("connection", "threshold") and choice in ("wall", "passage"):
        if choice == "wall" and (q["solid_views"] < 2 or q["clear_views"] or q["probe"]["unobstructed"]):
            return None
        if choice == "passage" and not q["probe"]["upper"]:
            return None
        a, b = segment(u, q["at"], q["span"])
        candidate["edges"].append(
            dict(
                id="REVIEW_" + q["id"],
                a=a,
                b=b,
                kind=choice,
                thickness=q["thickness"],
                height=q["height"],
                frames=q["frames"],
            )
        )
    elif choice == "wall" and q.get("extension") and q["solid_views"] >= 2 and not q["clear_views"]:
        if q["probe"]["unobstructed"]:
            return None
        h = by[q["extension"]]
        i = min(("a", "b"), key=lambda k: min(abs(h[k][u] - t) for t in q["span"]))
        other = "a" if i == "b" else "b"
        val = max(q["span"], key=lambda t: abs(t - h[other][u]))
        if abs(val - h[other][u]) <= abs(h[i][u] - h[other][u]):
            return None
        # Measure the entire new strip, including the connector to the host.
        # A near-collinear offset in a different observation layer is not support.
        wall = _edge(h["id"], h, doc.get("height", 2.7))
        extra = sorted([val, h[i][u]])
        if (
            min(abs(wall.at + d * wall.half - q["at"]) for d in (-1, 1)) > 0.04
            or extra[1] - extra[0] - _overlap(extra, q["span"]) > 0.04
            or any(
                edge["kind"] in VOID
                and max(abs(edge[k][1 - u] - wall.at) for k in ("a", "b")) <= wall.half + 0.12
                and _overlap(extra, sorted(edge[k][u] for k in ("a", "b"))) > 0.001
                for edge in doc["edges"]
            )
        ):
            return None
        h[i][u] = val
        h.pop("start_node" if i == "a" else "end_node", None)
    elif choice == "wall" and "return_at" in q and q["solid_views"] >= 2 and not q["clear_views"]:
        if q["probe"]["unobstructed"] or q["span"][1] - q["span"][0] < 0.45:
            return None
        a, b = segment(u, q["return_at"], q["span"])
        if any(
            e.get("kind") in VOID
            and abs(e["a"][1 - u] - q["return_at"]) < 0.18
            and abs(e["b"][1 - u] - q["return_at"]) < 0.18
            and _overlap(sorted([e["a"][u], e["b"][u]]), q["span"]) > 0.02
            for e in doc["edges"]
        ):
            return None
        candidate["edges"].append(
            dict(id="REVIEW_" + q["id"], a=a, b=b, kind="wall", plane=q["plane"], frames=q["frames"])
        )
    elif q["kind"] == "glass" and choice == "wall" and "hole" in q:
        if q["solid_views"] < 2 or q["clear_views"] or q["probe"]["unobstructed"]:
            return None
        if not host or not 0 <= q["hole"] < len(host.get("holes", ())):
            return None
        target = host["holes"][q["hole"]]
        if _overlap(q["span"], sorted(target["span"])) < 0.8 * abs(
            target["span"][1] - target["span"][0]
        ):
            return None
        if target["kind"] not in ("glass", "window"):
            return None
        del host["holes"][q["hole"]]
    else:
        return None
    return candidate
