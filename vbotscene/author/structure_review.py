"""Physical and semantic closure are evaluated independently on every structural version."""

from collections import Counter
from itertools import combinations

import numpy as np

from ..floorplan import plan_levels
from ..geometry import build
from ..section import section
from . import envelope_metrics as em
from . import seam_sets, structure_access, structure_edges, structure_evidence
from .audit import Projection
from .contacts import audit_contacts
from .freespace import camera_path
from .structure_conflicts import path_conflicts, stair_conflicts
from .wall_runs import _islands
from .wallgraph import _connections

VOID = {"limit", "unknown", "open"}


def _xy(u, z, d):
    return [d, z] if not u else [z, d]


def exposed(levels, doc):
    raw = structure_edges.inspect(dict(levels=levels))
    lines = []
    for line in raw["lines"]:
        if line["role"] != "unknown":
            continue
        u, z = line["u"], line["at"]
        left = [[line["lo"], line["hi"]]]
        for edge in doc["edges"]:
            if edge["kind"] not in VOID:
                continue
            a, b = edge["a"], edge["b"]
            if max(abs(a[1 - u] - z), abs(b[1 - u] - z)) > 0.15:
                continue
            overlap = em._intersect(left, [sorted([a[u], b[u]])])
            for lo, hi in overlap:
                lines.append(
                    dict(
                        a=_xy(u, z, lo),
                        b=_xy(u, z, hi),
                        length=round(hi - lo, 3),
                        owner=edge["id"],
                        kind=edge["kind"],
                    )
                )
            left = em._subtract(left, overlap)
        for lo, hi in left:
            lines.append(
                dict(
                    a=_xy(u, z, lo),
                    b=_xy(u, z, hi),
                    length=round(hi - lo, 3),
                    owner=None,
                    kind="unassigned",
                )
            )
    return raw["meters"]["unknown"], sorted(lines, key=lambda x: -x["length"])


def _physical(scene):
    walls = {
        g["id"] + "/boxes/" + str(i): b[:6]
        for g in scene["objects"]
        if g["role"] == "wall"
        for i, b in enumerate(g["boxes"])
    }
    neighbors = _connections(walls)
    areas = {k: max(b[3] - b[0], b[4] - b[1]) * (b[5] - b[2]) for k, b in walls.items()}
    pending = set(neighbors)
    islands = []
    while pending:
        group = {min(pending)}
        frontier = set(group)
        while frontier:
            frontier = set().union(*(neighbors[i] for i in frontier)) - group
            group.update(frontier)
        pending -= group
        islands.append(group)
    largest = max((sum(areas[i] for i in group) for group in islands), default=0)
    return dict(
        components=len(islands),
        dominant=round(largest / max(sum(areas.values()), 1e-6), 4),
        single=[k for k, v in neighbors.items() if not v],
    )


def _reserved(scene, doc):
    out = []
    for r in doc.get("reserve", []):
        x, y, s, t = r["rect"]
        for g in scene["objects"]:
            if g["role"] != "wall":
                continue
            for a, b, z, c, d, h, *_ in g["boxes"]:
                if z >= 1.35 or h < 0.2:
                    continue
                dx = min(s, c) - max(a, x)
                dy = min(t, d) - max(b, y)
                if dx > 0.04 and dy > 0.04:
                    out.append([r["id"], g["id"], round(dx * dy, 3)])
    return out


def _regions(levels):
    return sorted(
        sorted(q["id"] for q in r["zones"]) for level in levels for r in level["spaces"] if r["zones"]
    )


def _joins(levels):
    return {pair for items in _regions(levels) for pair in combinations(items, 2)}


def room_change(previous, current, levels):
    """Track removed labels even when both old and new spaces are still connected."""
    old = {q["id"]: q for q in previous}
    ids = {q["id"] for q in current}
    removed = []
    for key in sorted(old.keys() - ids):
        x, y = old[key]["xy"]
        hits = [
            dict(space=s["id"], labels=[r["id"] for r in s["zones"]])
            for level in levels
            for s in level["spaces"]
            if any(a <= x < c and b <= y < d for a, b, c, d in s["rectangles_xy"])
        ]
        removed.append(dict(id=key, xy=[x, y], at_old_seed=hits))
    return dict(removed=removed, added=sorted(ids - old.keys()))


def _stair_conflicts(report):
    return [dict(test="stairs", reason=x) for x in report["items"] if x["blocking"]]


def _contact_issue(kind, row):
    """Keep both participants. For an object against a wall, only B is a wall slot."""
    a, b = row.get("a"), row.get("b")
    if row["kind"] == "wall":
        b = row.get("source_wall", b)
    elif row["kind"].startswith("wall_"):
        a = row.get("source_wall", a)
        b = row.get("other_wall", b)
    result = dict(test=kind, reason=row["kind"], a=a, b=b, point=row.get("point"))
    if "clear_a_m" in row:
        result["clear_a_m"] = row["clear_a_m"]
    return result


def _examples(issues):
    """Group repeated stair treads for display only. The blocking count remains exhaustive."""
    groups = {}
    samples = []
    for issue in issues:
        if not issue.get("a") or not issue.get("b"):
            samples.append(issue)
            continue
        key = (issue["test"], issue["reason"], issue["a"].split("/")[0], issue["b"].split("/")[0])
        if key not in groups:
            groups[key] = dict(issue)
            samples.append(groups[key])
        else:
            row = groups[key]
            row["contacts"] = row.get("contacts", 1) + 1
    return samples[:10]


def _reports(view):
    low, aliases, _ = section(view.scene, infer_portals=False)
    cut = build(low, None)
    path = view.path
    sources = {k: view.wall_sources.get(v, v) for k, v in aliases.items()}
    lowpath = camera_path(cut, view.scan.eyes, sources)
    lowchecks = audit_contacts(
        cut,
        view.original.get("openings", ()),
        sources,
    )
    issues = list(getattr(view, "oblique_stairs", ()))
    issues.extend(r for r in getattr(view, "access_conflicts", ()) if r["blocking"])
    for kind, r in [("full", view.contacts), ("low", lowchecks)]:
        for x in r["issues"]:
            if x["blocking"]:
                issues.append(_contact_issue(kind, x))
    for kind, r in [("full", path), ("low", lowpath)]:
        issues.extend(dict(test=kind, reason="track", **x) for x in r["inside"] + r["crossings"])
    # Camera_path excludes transparent surfaces. A glazing pane can still cut a walking route.
    for g in view.scene["objects"]:
        if g["role"] != "glass":
            continue
        p = view.scan.eyes
        delta = np.diff(p, axis=0)
        for b in g["boxes"]:
            u = int(b[3] - b[0] > b[4] - b[1])
            idx = np.flatnonzero((np.linalg.norm(delta, axis=1) <= 0.8) & (abs(delta[:, u]) > 1e-7))
            t = ((b[u] + b[u + 3]) / 2 - p[idx, u]) / delta[idx, u]
            pt = p[idx] + t[:, None] * delta[idx]
            hit = (
                (t >= 0)
                & (t < 1)
                & (pt[:, 2] > b[2])
                & (pt[:, 2] < b[5])
                & (pt[:, 1 - u] > b[1 - u])
                & (pt[:, 1 - u] < b[4 - u])
            )
            if hit.any():
                i = np.flatnonzero(hit)[0]
                issues.append(
                    dict(test="glass", reason="track", point=pt[i].round(3).tolist(), frame=int(idx[i]))
                )
    for x in view.network["issues"][: view.network["blockers"]]:
        issues.append(dict(test="network", reason=x))
    if ledger := view.original.get("structure_evidence"):
        issues.extend(structure_evidence.conflicts(ledger))
    issues.extend(_stair_conflicts(view.stairs))
    return issues


def _vis(view):
    s = view.scan
    counts = Counter()
    worst = []
    # Fixed scan denominator, independent of which photographs the model requested.
    for i, valid in enumerate(s.valid):
        _, depth, _ = view.render(i)
        z = s.z[i]
        ok = valid & (z > 0.25) & (z <= 4.0)
        matched = ok & (abs(depth - z) <= 0.135)
        early = ok & (depth > 0) & (depth < z - 0.135)
        a, b, c = int(ok.sum()), int(matched.sum()), int(early.sum())
        counts.update(total=a, match=b, early=c)
        if a > 2000:
            worst.append((c / a, i))
    n = max(1, counts["total"])
    return dict(
        matched=round(counts["match"] / n, 5),
        early=round(counts["early"] / n, 5),
        worst_frames=[[i, round(r, 4)] for r, i in sorted(worst, reverse=True)[:5]],
    )


def _cuts(doc):
    return {(e["id"], h["kind"], tuple(h["span"])) for e in doc["edges"] for h in e.get("holes", [])}


def audit(survey, doc, scene, seen, base=None):
    view = Projection(survey.static, scene, None, seen=seen)
    levels = plan_levels(scene, eyes=survey.scan.eyes)
    missing = [q["id"] for q in doc["rooms"] if not any(q["id"] in r for r in _regions(levels))]
    raw, lines = exposed(levels, doc)
    loose = [q for q in lines if q["kind"] == "unassigned"]
    whole = em.assess(scene, survey.planes, survey.profiles, ground=survey.xy)
    topology = seam_sets.analyze(scene, survey.scan.eyes)
    oblique = stair_conflicts(survey, doc, view, base)
    # Admission and later revision guards must see the same exhaustive blockers.
    view.oblique_stairs = oblique
    if ledger := scene.get("structure_evidence"):
        view.access_conflicts = structure_access.review(survey, doc, levels, ledger)
    issues = _reports(view)
    path = path_conflicts(survey, doc, issues)
    if not any(g["role"] == "wall" for g in scene["objects"]):
        issues.append(
            dict(test="empty", reason="No built structural edge. Review the actual measured space.")
        )
    if not any(level["spaces"] for level in levels):
        issues.append(dict(test="empty", reason="No usable indoor space left. Check slabs."))
    exterior = survey.boundary.measure(scene, survey.planes, {})
    weak = [
        e["id"]
        for e in doc["edges"]
        if e["kind"] not in VOID
        and (
            len(e.get("frames", [])) < 2
            or np.ptp(survey.scan.eyes[e["frames"], :2], axis=0).max() < 0.25
        )
    ]
    defects = [x for x in whole["risks"] if x["kind"] == "surface_gap"]
    outside = whole["floor"]["patches"]
    exterior_review = [
        dict(kind=o["kind"], axis=o["axis"], at=o["at_m"], span=o["span_m"], frames=o["frames"][:3])
        for o in exterior["edges"]
        if o["kind"] in ("crossing", "floor_beyond", "candidate", "through") and o["length_m"] >= 0.45
    ]
    detail = dict(
        blockers=len(issues),
        hard=_examples(issues),
        spaces=sum(len(level["spaces"]) for level in levels),
        regions=_regions(levels),
        physical=_physical(view.scene),
        unplaced=missing,
        weak_local_refs=weak,
        slab=whole["summary"],
        depth=_vis(view),
        unbuilt_perimeter_m=raw,
        undeclared_m=round(sum(q["length"] for q in loose), 3),
        edges_without_disposition=loose[:6],
        floor_conflicts=exterior_review[:5],
        outside_patches=outside[:3],
        reserve_intersections=_reserved(view.scene, doc)[:6],
        joints=view.network["joints"][:5],
        joint_alternatives=topology["combinations"][:3],
        wall_components_before_cuts=len(
            _islands({k: set(v) for k, v in view.network["adjacency"].items()})
        ),
        unclassified_faces=len(defects),
    )
    if ledger := scene.get("structure_evidence"):
        detail["evidence"] = structure_evidence.summary(ledger)
        if view.access_conflicts:
            detail["unreachable_rooms"] = [row["key"] for row in view.access_conflicts]
            hints = [row for row in view.access_conflicts if not row["blocking"]]
            if hints:
                detail["access_review"] = hints[:3]
        if slabs := [f for f in ledger["floors"] if f.get("ground_cells", 0)]:
            detail["horizontal_support"] = dict(
                fields=["floor_index", "measured_area_fraction", "cell_count_9cm"],
                slabs=[
                    [int(f["id"].split("_")[-1]), f["ground_fraction"], f["ground_cells"]]
                    for f in slabs[:32]
                ],
                note="A measured patch does not confirm the whole slab or certify access.",
            )
        detail["counterevidence"] = list(structure_evidence.conflicts(ledger, blocking_only=False))[:6]
    if oblique:
        detail["oblique_stairs"] = oblique
    if path:
        detail["path_conflicts"] = path
    if base:
        old = base["detail"]
        detail["change"] = dict(
            against=base["id"],
            room_labels=room_change(base["doc"].get("rooms", []), doc["rooms"], levels),
            newly_merged=sorted(_joins(levels) - _joins(base["levels"]))[:10],
            newly_split=sorted(_joins(base["levels"]) - _joins(levels))[:10],
            removed_openings=sorted(_cuts(base["doc"]) - _cuts(doc))[:6],
            losses=em.compare(base["whole"], whole)[:7],
            gains=em.compare(whole, base["whole"])[:7],
            component_delta=detail["physical"]["components"] - old["physical"]["components"],
            early_delta=round(detail["depth"]["early"] - old["depth"]["early"], 5),
        )
    return dict(
        detail=detail,
        whole=whole,
        lines=lines,
        topology=topology,
        levels=levels,
        perimeter=exterior,
        doc=doc,
    ), view


def questions(result, survey, asked, seen, count=2):
    """Address physical intervals. A question retires unless geometry or evidence changes."""
    if count <= 0:
        return []
    todo = []
    for x in result["whole"]["risks"]:
        if x["kind"] != "surface_gap":
            continue
        u = int(x["axis"] == "y")
        a, b = [_xy(u, x["at_m"], v) for v in x["span_m"]]
        todo.append((1.8 * x["paired_m"] + x["length_m"], a, b, x["plane"], x["frames"]))
    for x in result["lines"]:
        if x["length"] >= 0.55 and x["kind"] == "unassigned":
            todo.append((x["length"], x["a"], x["b"], "edge", []))
    for a in result["detail"]["joints"]:
        if a.get("splits_plan"):
            a["review"] = "Verify joint against RGB; leave real passages open."
    out = []
    detail = result["detail"]
    probes = [p for r in detail.get("hard", []) for p in r.get("passages_to_check", [])]
    probes.extend(
        dict(edge=r["key"], **p)
        for r in detail.get("counterevidence", [])
        for p in r.get("intervals", [])
    )
    for p in probes:
        key = ("crossing", p["edge"], tuple(p["span_m"]), tuple(p["height_m"]))
        if key in asked or not p["frames"]:
            continue
        asked.add(key)
        out.append(
            dict(
                target=p["edge"],
                probe=p,
                additional=[i for i in p["frames"] if i not in seen],
            )
        )
        if len(out) >= count:
            return out
    for _, a, b, name, refs in sorted(todo, key=lambda x: -x[0])[:35]:
        key = tuple(round(v / 0.18) for v in a + b)
        if key in asked or any(t["target"] == name and name != "edge" for t in out):
            continue
        prof = survey.witnesses(a, b)
        # A completely unobserved limit should not displace a witnessed boundary.
        if not refs and not prof["frames"] and not prof["walk_frame_along"]:
            continue
        ids = list(dict.fromkeys(prof["frames"] + refs))
        out.append(
            dict(target=name, a=a, b=b, probe=prof, additional=[i for i in ids if i not in seen][:2])
        )
        asked.add(key)
        if len(out) >= count:
            break
    return out
