"""Boundary evidence, branch-local junctions and bounded wall-only alternatives.

A measured plane is not a wall. Never generate a new wall group, seal an opening
or infer a barrier from room names. Corrections extend existing wall ends only.
"""

from collections import Counter
from copy import copy, deepcopy
from itertools import chain, combinations

import numpy as np

from ..section import aperture
from . import wall_runs
from .audit import Projection
from .grounded_topology import _plan
from .hosted import resolve_glazing
from .protocol import validate_openings, validate_scene
from .wall_review import _axis, _boxes, _omissions, _stable, _votes
from .wallgraph import MAX_SEAM, _connections, _occupied
from .windows import validate_glazing

AXES = ("xmin", "ymin", "zmin", "xmax", "ymax", "zmax")
CHECKS = ("contacts", "path", "network", "stairs", "fronts")
# Extra reach is only for recovering a known parent junction, or continuing
# a classified plane with column-by-column support, never for generic snapping.
RESTORE_M = 0.30
CONTINUE_M = 2.0


def shell(scene):
    return dict(_boxes(scene, {"wall"}))


def _joints(walls):
    """World-space junction footprints, independent of IDs, order and box splits."""
    edges = _connections(walls)
    rows = []
    for k, neighbors in edges.items():
        for j in sorted(neighbors):
            if j >= k:
                continue
            a, b = walls[k], walls[j]
            lo = [max(a[i], b[i]) for i in range(3)]
            hi = [min(a[i + 3], b[i + 3]) for i in range(3)]
            rows.append(
                dict(
                    keys=[k, j],
                    xyz=[(x + y) / 2 for x, y in zip(lo, hi, strict=True)],
                    axes=sorted((_axis(a), _axis(b))),
                    height=[lo[2], hi[2]],
                )
            )
    return rows


def lost_joints(before, after):
    """A renamed corner or a single run replacing two collinear boxes is still intact."""
    prior = _joints(before)
    current = _joints(after)
    missing = []
    for j in prior:
        x, y, z = j["xyz"]
        if any(
            c["axes"] == j["axes"]
            and min(j["height"][1], c["height"][1]) > max(j["height"][0], c["height"][0])
            and max(abs(x - c["xyz"][0]), abs(y - c["xyz"][1])) <= 0.09
            for c in current
        ):
            continue
        u, v = j["axes"]
        if u == v and any(
            _axis(b) == u
            and b[u] < j["xyz"][u] < b[u + 3]
            and b[1 - u] <= j["xyz"][1 - u] <= b[4 - u]
            and b[2] <= z <= b[5]
            for b in after.values()
        ):
            continue
        missing.append(dict(keys=j["keys"], xy=[round(x, 3), round(y, 3)]))
    return missing


def _zones(scene, eyes=None):
    return _groups(_plan(scene, eyes=eyes))


def _groups(levels):
    return sorted(
        sorted(z["id"] for z in space["zones"])
        for level in levels
        for space in level["spaces"]
        if space["zones"]
    )


def _pairs(zones):
    return {pair for group in zones for pair in combinations(group, 2)}


def _prior_spans(prior, scene):
    """Where did substantial former wall runs vanish during a room merge?

    Check physical spans independently of current plane labels and object names.
    A deletion and a merge can coincide without one causing the other.
    """
    solids = list(shell(scene).values())
    solids.extend(
        aperture(o)
        for s in (prior, scene)
        for o in s.get("openings", ())
        if o["kind"] in ("door", "passage")
    )
    for key, box in shell(prior).items():
        if box[5] - box[2] < 1.6 - 1e-6:
            continue
        u = _axis(box)
        n = 1 - u
        at = (box[n] + box[n + 3]) / 2
        spans = [(box[u], box[u + 3])]
        for b in solids:
            if (
                _axis(b) != u
                or not b[n] - 0.135 <= at <= b[n + 3] + 0.135
                or min(b[5], box[5]) - max(b[2], box[2]) < 1.15
            ):
                continue
            keep = []
            for lo, hi in spans:
                if b[u + 3] <= lo or b[u] >= hi:
                    keep.append((lo, hi))
                else:
                    keep.extend(((lo, b[u]), (b[u + 3], hi)))
            spans = keep
        for lo, hi in spans:
            if hi - lo >= 0.32 - 1e-6:
                yield dict(
                    previous=key, axis="xy"[u], at_m=at, span_m=[lo, hi], bottom=box[2], top=box[5]
                )


def _opening_signature(scene):
    return sorted(
        (o["kind"], o["axis"], *o["center"], o["width"], o["height"]) for o in scene.get("openings", ())
    )


def _missing(scene, planes, labels):
    """Keep height exceptions and non-wall explanations visible in the receipt."""
    gaps = []
    _omissions(scene, [], list(planes.values()), gaps)
    walls = shell(scene)
    rows = []
    for issue in gaps:
        k = issue["key"]
        p = planes[k]
        u = int(p["axis"] == "y")
        n = 1 - u
        d = p["start"][n]
        lo, hi = issue["span_m"]
        label = labels.get(k, {})
        kind = label.get("kind", "unknown")
        partial = [
            dict(key=key, z=[b[2], b[5]], span=[max(lo, b[u]), min(hi, b[u + 3])])
            for key, b in walls.items()
            if _axis(b) == u
            and b[n] - 0.135 <= d <= b[n + 3] + 0.135
            and min(hi, b[u + 3]) - max(lo, b[u]) > 0.25
            and b[5] - b[2] < 1.15
        ]
        openings = p.get("openings", ())
        mixed = any(
            lo < p["start"][u] + g["end_m"] and hi > p["start"][u] + g["start_m"] for g in openings
        )
        state = (
            "non_wall"
            if kind not in ("wall", "unknown")
            else "partial_height"
            if partial
            else "check_opening"
            if mixed
            else "wall_gap"
            if kind == "wall"
            else "unclassified"
        )
        rows.append(
            dict(
                plane=k,
                axis=p["axis"],
                at_m=d,
                span_m=[lo, hi],
                frames=issue["frames"],
                label=kind,
                cited=sorted(
                    set(label.get("frames", ()))
                    & (set(p["reference_frames"]) | set(p.get("alternate_frames", [])))
                ),
                state=state,
                partial=partial,
                support=p["height_support"],
                clear=p["height_clear"],
            )
        )
    return sorted(
        rows,
        key=lambda r: (
            r["state"] != "wall_gap",
            r["state"] != "unclassified",
            r["span_m"][0] - r["span_m"][1],
        ),
    )


def _local_votes(scan, gaps):
    """Project only the disputed subspan. Whole-plane references can miss it."""
    from .planes import HEIGHTS

    if not gaps:
        return
    xyz, axes = [], []
    for row in gaps:
        u = int(row["axis"] == "y")
        lo, hi = row["span_m"]
        steps = min(64, max(1, int(np.ceil((hi - lo) / scan.pitch))))
        bottom = row.get("bottom", 0)
        levels = [t + bottom for t in HEIGHTS if t + bottom <= row.get("top", np.inf)]
        grid = np.zeros((steps, len(levels), 3))
        grid[:, :, u] = (lo + (np.arange(steps) + 0.5) * (hi - lo) / steps)[:, None]
        grid[:, :, 1 - u] = row["at_m"]
        grid[:, :, 2] = levels
        xyz.append(grid.reshape(-1, 3))
        axes.extend([1 - u] * len(xyz[-1]))
    air, hit = _votes(scan, np.concatenate(xyz), np.asarray(axes), np.zeros(len(axes)))
    offset = 0
    for row, points in zip(gaps, xyz, strict=True):
        sl = slice(offset, offset + len(points))
        offset += len(points)
        a, h = air[:, sl], hit[:, sl]
        support = _stable(h, scan.eyes) & ~_stable(a, scan.eyes)
        clear = _stable(a, scan.eyes) & ~_stable(h, scan.eyes)
        row["local"] = dict(
            hit=int(support.sum()),
            free=int(clear.sum()),
            unknown=int(len(points) - support.sum() - clear.sum()),
        )
        # Rank actual in-frustum, near, agreement-bearing views. Never count
        # a second copy of the same camera as independent support.
        visible = (h & support) | (a & clear)
        score = visible.sum(1).astype(float)
        score[np.linalg.norm(scan.eyes - points.mean(0), axis=1) > 4.0] = 0
        refs = []
        for _ in range(2):
            frame = int(score.argmax())
            if not score[frame]:
                break
            refs.append(frame)
            score[np.linalg.norm(scan.eyes - scan.eyes[frame], axis=1) < 0.2] = 0
        row["witnesses"] = refs


def diagnosis(scene, parent, planes, labels, *, ancestors=(), eyes=None):
    walls = shell(scene)
    graph = _connections(walls)
    levels = _plan(scene, eyes=eyes)
    groups = _groups(levels)
    seams = [s for level in levels for s in level.get("plan_edge_bridges", ())]
    unnamed = [
        dict(
            id=r["id"],
            area_m2=r["area_m2"],
            rect=max(r["rectangles_xy"], key=lambda a: (a[2] - a[0]) * (a[3] - a[1])),
        )
        for level in levels
        for r in level["spaces"]
        if not r["zones"]
    ]
    current = _pairs(groups)
    old_ids, merged, missing = set(), set(), []
    spans = {}
    for prior in [parent, *ancestors] if parent is not None else []:
        partition = _zones(prior, eyes)
        shared = {k for g in partition for k in g}
        old_ids.update(shared)
        joined = {(a, b) for a, b in current - _pairs(partition) if {a, b} <= shared}
        merged.update(joined)
        if joined:
            for row in _prior_spans(prior, scene):
                k = (row["axis"], row["at_m"], row["bottom"], row["top"], *row["span_m"])
                spans.setdefault(k, row)
        for j in lost_joints(shell(prior), walls):
            if not any(np.linalg.norm(np.subtract(r["xy"], j["xy"])) < 0.05 for r in missing):
                missing.append(j)
    assigned = {k for g in groups for k in g}
    return dict(
        walls=len(graph),
        runs=wall_runs.describe(scene, walls, graph),
        isolated=sorted(k for k, near in graph.items() if not near),
        joints=_joints(walls),
        lost=missing,
        groups=groups,
        plan_only=seams,
        unmarked=unnamed,
        merged=[list(pair) for pair in sorted(merged)],
        prior_spans=sorted(spans.values(), key=lambda s: s["span_m"][0] - s["span_m"][1])[:8],
        unplaced=[r["id"] for r in scene.get("rooms", []) if r["id"] not in assigned],
        removed_seeds=sorted(old_ids - {r["id"] for r in scene.get("rooms", [])}),
        gaps=_missing(scene, planes, labels),
    )


def brief(report):
    """Small, actionable model response. All remaining spans stay in the local ledger."""
    d = report["after"]
    gaps = [g for g in d["gaps"] if g["state"] != "non_wall"]
    return dict(
        connected_labels=[z for z in d["groups"] if len(z) > 1][:5],
        joined_since_base=d["merged"][:4],
        **({"prior_spans": d["prior_spans"][:4]} if d.get("prior_spans") else {}),
        missing_seeds=d["unplaced"] + d["removed_seeds"],
        lost_junctions=d["lost"][:4],
        isolated=len(d["isolated"]),
        components=len(d["runs"]["components"]),
        elevated_check=d["runs"]["raised"][:4],
        parallel_check=d["runs"]["parallel"][:3],
        joint_trials=report.get("joint_trials", [])[:4],
        **({"plan_only": d["plan_only"][:4]} if d.get("plan_only") else {}),
        **({"unmarked": d["unmarked"][:3]} if d.get("unmarked") else {}),
        applied=report["applied"],
        unresolved_spans=len(gaps),
        vetoes=[
            [e["wall"], e["endpoint"], e["reject"], e.get("conflict", {}).get("frame")]
            for e in report["evidence"]
            if e["reject"] in ("opening_or_path", "free_space", "weak_continuation", "pixel_occlusion")
        ][:4],
        inspect_planes=[
            dict(
                plane=g["plane"],
                state=g["state"],
                axis=g["axis"],
                at_m=g["at_m"],
                span_m=g["span_m"],
                frames=g.get("witnesses", []),
                local=g.get("local", {}),
            )
            for g in gaps[:4]
        ],
        next=(
            "Use observe(ids=frames) for local witnesses, inspect_planes(planes=[...]) for unique plane IDs. Check connectivity against "
            "actual doors, visible corners, ceiling and skirting. Keep open areas open. "
            "Use wall_edits on confirmed endpoints. Inspect ungrounded panels for lintels vs cropped "
            "measurements. Verify paired faces before modeling a second parallel wall. "
            "Keep cuts and update "
            "plane_labels. For mislabels cite the observed class. Do not fill unknown space."
        ),
    )


def _candidate(key, b, end, target, reason, neighbor=None):
    u = end % 3
    lo, hi = sorted((b[end], target))
    extension = b.copy()
    extension[u], extension[u + 3] = lo, hi
    return dict(
        wall=key,
        endpoint=AXES[end],
        old_m=b[end],
        shared_m=target,
        extension=extension,
        source=reason,
        neighbor=neighbor,
    )


def _targets(scene, parent, info, network):
    """Work on endpoint coordinates, never translate a room or bulk-edit an object group."""
    boxes = shell(scene)
    for j in network["joints"]:
        b = boxes[j["wall"]]
        end = AXES.index(j["endpoint"])
        if abs(b[end] - j["shared_m"]) <= MAX_SEAM + 1e-6:
            yield _candidate(j["wall"], b, end, j["shared_m"], "seam", j["neighbor"])
    if parent:
        old = shell(parent)
        for lost in info["lost"]:
            for key, other in (lost["keys"], lost["keys"][::-1]):
                if key not in boxes or other not in boxes or key not in old or other not in old:
                    continue
                a, b = old[key], boxes[key]
                u = _axis(b)
                if _axis(a) != u or any(a[i] != b[i] for i in (1 - u, 4 - u, 2, 5)):
                    continue
                for end, sign in ((u, -1), (u + 3, 1)):
                    if 0 < sign * (a[end] - b[end]) <= RESTORE_M and abs(a[end] - lost["xy"][u]) <= 0.30:
                        yield _candidate(key, b, end, a[end], "parent_joint", other)
    for g in info["gaps"]:
        if g["state"] != "wall_gap" or len(g["cited"]) < 2:
            continue
        u = int(g["axis"] == "y")
        n = 1 - u
        lo, hi = g["span_m"]
        for key, b in boxes.items():
            if (
                _axis(b) != u
                or b[5] - b[2] < 1.15
                or min(abs(b[j] - g["at_m"]) for j in (n, n + 3)) > 0.09
            ):
                continue
            for end, a, target in ((u, hi, lo), (u + 3, lo, hi)):
                if abs(a - b[end]) <= 0.09:
                    stop = wall_runs.continuation_end(boxes, key, end, target)
                    if 0 < (stop - b[end]) * (-1 if end < 3 else 1) <= CONTINUE_M:
                        yield _candidate(key, b, end, stop, "supported_run", g["plane"])


def _evidence(scan, change, b, holes):
    """Vote only inside the added volume and at the original wall's thickness."""
    ext = change["extension"]
    if _occupied(ext, holes, scan.eyes):
        return "opening_or_path"
    # A thin extension's own long axis could be the normal of the host.
    u = _axis(b)
    n = 1 - u
    span = ext[u + 3] - ext[u]
    cols = max(1, int(np.ceil(span / 0.09)))
    rows = min(48, max(1, int(np.ceil((b[5] - b[2]) / 0.18))))
    pts = np.empty((cols, rows, 3))
    pts[:, :, u] = (ext[u] + (np.arange(cols) + 0.5) * span / cols)[:, None]
    pts[:, :, n] = (b[n] + b[n + 3]) / 2
    pts[:, :, 2] = b[2] + (np.arange(rows) + 0.5) * (b[5] - b[2]) / rows
    pts = pts.reshape(-1, 3)
    air, hit = _votes(scan, pts, np.full(len(pts), n), np.full(len(pts), (b[n + 3] - b[n]) / 2))
    votes = air.sum(0) + hit.sum(0)
    support = _stable(hit, scan.eyes) & (hit.sum(0) >= 0.7 * votes)
    clear = _stable(air, scan.eyes) & (air.sum(0) >= 0.7 * votes)
    strength = support.reshape(cols, rows).sum(1)
    change.update(supported=int(support.sum()), through=int(clear.sum()), columns=cols)
    if clear.any():
        return "free_space"
    if strength.min() < 3:
        return "unknown"
    if change["source"] in ("supported_run", "long_joint"):
        if not support[pts[:, 2] >= b[2] + 1.5].any() or _stable(air, scan.eyes).any():
            return "weak_continuation"
    return None


def extend(scene, changes):
    """Rebase local window offsets so that all world-space openings stay fixed."""
    edited = deepcopy(scene)
    groups = {g["id"]: g for g in edited["objects"]}
    for row in changes:
        k, _, j = row["wall"].split("/")
        b = groups[k]["boxes"][int(j)]
        end = AXES.index(row["endpoint"])
        if b[end] != row["old_m"] or end % 3 != _axis(b):
            raise ValueError("Stale wall endpoint")
        if (row["shared_m"] - b[end]) * (-1 if end < 3 else 1) <= 0:
            raise ValueError("Wall edits can only extend endpoints")
        if end < 3:
            for pane in edited.get("glazing", []):
                if pane["wall"] == k and pane["box"] == int(j):
                    pane["along"] += b[end] - row["shared_m"]
        b[end] = row["shared_m"]
    if edited.get("glazing"):
        panes = iter(resolve_glazing(edited, edited["glazing"]))
        for i, op in enumerate(edited["openings"]):
            if op["kind"] in ("window", "glazing"):
                edited["openings"][i] = next(panes)
    for a, b in zip(_opening_signature(scene), _opening_signature(edited), strict=True):
        if a[:2] != b[:2] or not np.allclose(a[2:], b[2:], rtol=0, atol=1e-7):
            raise ValueError("Opening moved")
    return edited


def _projection(st, scene):
    pr = Projection(st.scan, scene, st.assets, seen=st.seen)
    if not pr.contacts["blockers"]:
        st._variant_checks(pr)
    return pr


def _preserves_checks(st, original, candidate):
    # A blocked draft can benefit from a safe edit elsewhere. Never let one
    # contact pay for another, even if the total blocker count falls.
    if any(getattr(candidate, k)["blockers"] for k in CHECKS[1:]):
        return False
    if not candidate.contacts["blockers"]:
        return True

    def contacts(view):
        return Counter(
            (r["kind"], r["a"], r["b"], tuple(r["point"]))
            for r in view.contacts["issues"]
            if r["blocking"]
        )

    if not contacts(candidate) <= contacts(original):
        return False

    def extra(view):
        # Studio would normally skip variant checks on a blocked full model.
        # Never mutate its network, otherwise the same blocker is counted twice.
        clone = copy(view)
        clone.network = deepcopy(view.network)
        st._variant_checks(clone)
        return Counter(clone.network["issues"][: clone.network["blockers"]])

    return extra(candidate) <= extra(original)


def _compare(st, grid, original, candidate, before, after):
    """No score compensation for a new blocker, lost item or merged room."""
    bad = []
    if not _preserves_checks(st, original, candidate):
        bad.append("blocked")
    if before["groups"] != after["groups"]:
        bad.append("requires_room_review")
    if lost_joints(shell(original.original), shell(candidate.original)):
        bad.append("lost_joint")
    if len(after["runs"]["components"]) > len(before["runs"]["components"]):
        bad.append("fragmented")
    if len(after["isolated"]) > len(before["isolated"]):
        bad.append("isolation")
    if len(after["gaps"]) > len(before["gaps"]):
        bad.append("new_gap")
    # A changed partition always needs human/model review. Still measure that
    # alternative so the reviewer can distinguish lost items from shared cells.
    if bad and bad != ["requires_room_review"]:
        return bad, {}
    old = original.__dict__.get("_guard_measure")
    if old is None:
        old = grid.measure(original.original, original.full, track_hits=True)
        original._guard_measure = old
    new = grid.measure(candidate.original, candidate.full, track_hits=True)
    a, b = old.report, new.report
    delta = dict(
        matched=b["matched"] - a["matched"],
        near=b["near"]["matched"] - a["near"]["matched"],
        early=b["cells_early"] - a["cells_early"],
        template=b["template"] - a["template"],
    )
    if min(delta["matched"], delta["near"], delta["template"]) < 0 or delta["early"] > 0:
        bad.append("coverage_loss")
    if set(b["severe_views"]["frames"]) - set(a["severe_views"]["frames"]):
        bad.append("new_severe_view")
    items = new.lost_item_support(old)
    if items:
        bad.append("item_loss")
        delta["items"] = items
    if not (
        len(after["isolated"]) < len(before["isolated"])
        or len(after["lost"]) < len(before["lost"])
        or len(after["gaps"]) < len(before["gaps"])
        or len(after["joints"]) > len(before["joints"])
    ):
        bad.append("no_structural_gain")
    return bad, delta


def _reviewable(reasons, delta):
    """A review hint never overrides the automatic acceptance checks."""
    if "requires_room_review" not in reasons:
        return False
    if set(reasons) - {"requires_room_review", "coverage_loss", "item_loss"}:
        return False
    if min(delta["matched"], delta["near"]) < 0 or delta["early"] > 0:
        return False
    return all(
        not p["lost_matched_rays"] and p["lost_cells"] == p["now_ambiguous"]
        for p in delta.get("items", ())
    )


def protect(st, grid, scene, parent, planes, labels, *, ancestors=()):
    """Shared entry point for the submit transaction and historical replay.

    Test one bundle first. When blocked, allow a bounded set of smaller trials.
    No destructive in-place edits, no photo requests and no unbounded search.
    """
    before = diagnosis(scene, parent, planes, labels, ancestors=ancestors, eyes=st.scan.eyes)
    _local_votes(st.scan, before["gaps"] + before["prior_spans"])
    result = dict(before=before, after=before, applied=[], evidence=[], attempts=[])
    original = _projection(st, scene)
    boxes = shell(scene)
    holes = [aperture(o) for o in scene.get("openings", ())]
    disabled = wall_runs.exclusions(boxes, planes, labels)
    packages = []
    used = set()
    singles = ([row] for row in _targets(scene, parent, before, original.network))
    slabs = [b for _, b in _boxes(scene, {"floor"})]
    corners = wall_runs.corner_edits(boxes, planes, labels, slabs)

    def pairs():
        for edits in corners:
            yield [
                _candidate(
                    key,
                    boxes[key],
                    j,
                    pos,
                    "corner" if abs(boxes[key][j] - pos) <= 0.08 + 1e-6 else "long_joint",
                    other,
                )
                for key, j, pos, other in edits
            ]

    trials = []
    accepted_pairs = set()
    for package in chain(singles, pairs()):
        if len(result["evidence"]) + len(package) > 40:
            break
        keys = {(r["wall"], r["endpoint"]) for r in package}
        pair = frozenset((package[0]["wall"], package[0]["neighbor"]))
        if keys & used or pair in accepted_pairs:
            continue
        reserved = list(chain.from_iterable(packages))
        for row in package:
            key = row["wall"]
            if key in disabled:
                row["reject"] = "other_class"
            elif wall_runs.overlaps_run(boxes, row, reserved):
                row["reject"] = "duplicate_volume"
            else:
                row["reject"] = _evidence(st.scan, row, boxes[key], holes)
            reserved.append(row)
        if not any(r["reject"] for r in package):
            problem = wall_runs.occlusion(original, package)
            if problem:
                for r in package:
                    r.update(reject="pixel_occlusion", conflict=problem)
        result["evidence"].extend(package)
        if any(r["reject"] for r in package):
            continue
        used.update(keys)
        accepted_pairs.add(pair)
        packages.append(package)

    if not packages:
        return original, result
    local = copy(grid)
    local.ray_monitor = None
    # A paired corner must pass every check together, including fallback trials.
    batches = []
    for trial in [
        packages,
        [q for q in packages if q[0]["source"] == "seam"],
        [q for q in packages if q[0]["source"] != "seam"],
        *([q] for q in packages),
    ]:
        rows = [r for q in trial for r in q]
        if rows and rows not in batches:
            batches.append(rows)
        if len(batches) >= 6:
            break
    result["joint_trials"] = []
    for batch in batches:
        edits = [{k: r[k] for k in ("wall", "endpoint", "shared_m", "source")} for r in batch]
        try:
            proposal = extend(scene, batch)
            validate_scene(proposal, st.catalog)
            validate_openings(proposal)
            validate_glazing(proposal, st.scan, st.seen)
            cand = _projection(st, proposal)
            after = diagnosis(proposal, parent, planes, labels, ancestors=ancestors, eyes=st.scan.eyes)
            reasons, delta = _compare(st, local, original, cand, before, after)
        except ValueError as exc:
            result["attempts"].append(
                dict(changes=edits, reject=["invalid_geometry"], error=str(exc)[:180])
            )
            continue
        result["attempts"].append(dict(changes=edits, reject=reasons, delta=delta))
        if len(edits) <= 4 and _reviewable(reasons, delta):
            trials.append((batch, after, delta))
        if not reasons:
            _local_votes(st.scan, after["gaps"] + after["prior_spans"])
            result.update(after=after, applied=edits)
            break
    else:
        cand = original
    # A successful fallback changes the base. A superset of that fallback
    # is still a valid alternative, but its incremental evidence must be recomputed.
    for rows, target, score in sorted(trials, key=lambda t: len(t[0])):
        if result["applied"]:
            if any(row not in rows for row in batch):
                continue
            alternate = _projection(st, extend(scene, rows))
            why, score = _compare(st, local, cand, alternate, result["after"], target)
            if not _reviewable(why, score):
                continue
            rows = [r for r in rows if r not in batch]
        result["joint_trials"].append(
            dict(
                edits=[dict(key=e["wall"], endpoint=e["endpoint"], to_m=e["shared_m"]) for e in rows],
                regions=target["groups"][:5],
                delta=score,
                check="Review split and backing wall in RGB. Ambiguous cells can retain item hits.",
            )
        )
    return cand, result


def pending(d):
    return bool(
        d["lost"]
        or d["merged"]
        or d["removed_seeds"]
        or d["unplaced"]
        or any(r["state"] == "wall_gap" for r in d["gaps"])
    )


def inspect_fit(scan, scene, authored, planes, labels, ancestors):
    report = diagnosis(scene, authored, planes, labels, ancestors=ancestors, eyes=scan.eyes)
    _local_votes(scan, report["gaps"] + report["prior_spans"])
    return report


def check_fit(authored, fitted, *, eyes=None):
    """A deterministic layout fit is not permission to remove an observed divider."""
    if (
        lost_joints(shell(authored), shell(fitted))
        or _zones(authored, eyes) != _zones(fitted, eyes)
        or {r["id"] for r in authored.get("rooms", [])} != {r["id"] for r in fitted.get("rooms", [])}
        or _opening_signature(authored) != _opening_signature(fitted)
    ):
        raise ValueError(
            "Automatic fit changes wall junctions, room groups or openings. Review authored layout."
        )


def continuations(planes, eyes):
    """Share likely alignment without filling unseen spans. Door evidence takes precedence."""
    from .grounded_topology import _crossings

    pairs = []
    for a, b in combinations(planes.values(), 2):
        if a["axis"] != b["axis"]:
            continue
        u = int(a["axis"] == "y")
        n = 1 - u
        if a["start"][u] > b["start"][u]:
            a, b = b, a
        lo, hi = a["end"][u], b["start"][u]
        d = (a["start"][n] + b["start"][n]) / 2
        if not 0 < hi - lo <= CONTINUE_M or abs(a["start"][n] - b["start"][n]) > 0.09:
            continue
        if min(a["z_range_m"][1], b["z_range_m"][1]) - max(a["z_range_m"][0], b["z_range_m"][0]) < 0.7:
            continue
        crossing = next(_crossings(eyes, u, d, lo, hi), None)
        pairs.append(
            dict(
                planes=[a["id"], b["id"]],
                span_m=[lo, hi],
                axis=a["axis"],
                at_m=round(d, 3),
                path=crossing,
                frames=[p["reference_frames"][0] for p in (a, b)],
            )
        )
    pairs.sort(key=lambda p: (not p["path"], p["span_m"][1] - p["span_m"][0]))
    return dict(
        aligned_intervals=pairs[:8],
        guide="Check jambs and ceiling edges in RGB. Aligned surfaces may "
        "be furniture. Preserve paths and unknowns; never bridge solely from alignment.",
    )
