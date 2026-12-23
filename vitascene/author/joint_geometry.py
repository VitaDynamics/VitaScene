"""Bounded sibling trials for a furnished room. Never change an identity to fit a wall."""

import json
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import pairwise

import numpy as np

from ..joinery import _overlap
from ..raster import render
from ..section import prepare
from .boundary_exchange import guarded_shell, transfer_coverage
from .hybrid_evidence import separated_pair
from .object_review import _evidence, _interior, _masks, _valid
from .relations import review_relations
from .structure_compile import _edge, opening_clearance
from .structure_local import compile_reviewed
from .structure_revise import digest, evaluate, guard, summary
from .structure_witness import Witness
from .surface_delta import compare_views, protect_surface
from .wall_corners import corner_options
from .wall_evidence import inspect_walls
from .wall_options import options as wall_options
from .wallgraph import _connections

# The search uses small renders, but promotion always measures the original scan and both meshes.
MAX_TRIALS = 4
MAX_TARGETS = 3


def _contacts(state):
    for issue in state["view"].contacts["issues"]:
        if issue.get("blocking"):
            yield issue


def targets(state):
    """Prioritize structural conflicts. Repeated mesh parts are not independent objects."""
    out = defaultdict(set)
    for r in state["hard"]:
        if not isinstance(r, dict):
            continue
        if "covered_fraction" in r:
            out[r["key"].split("/")[0]].add("floor")
        if r.get("check") == "front":
            for issue in r["examples"]:
                out[issue["key"].split("/")[0]].add("front")
        if r.get("check") == "projection":
            out[r["uid"]].add("depth")
    for x in _contacts(state):
        for key in ("a", "b"):
            uid = x[key].split("/")[0]
            if uid in state["items"]:
                out[uid].add("wall" if x["kind"] == "wall" else "collision")

    def priority(uid):
        issues = out[uid]
        return (
            -int("front" in issues),
            -int("floor" in issues),
            -len(issues),
            -int("wall" in issues),
            -state["rays"][uid]["early_pixels"],
            uid,
        )

    return [(k, sorted(out[k])) for k in sorted(set(out) & state["items"].keys(), key=priority)]


def _failures(state, hosts=()):
    """Compare participants, not contact serial numbers, sample counts or truncated feedback."""
    result = Counter()
    for issue in state["hard"]:
        if not isinstance(issue, dict):
            result[("evidence", str(issue))] += 1
            continue
        k = issue.get("check")
        if k in ("full", "low"):
            for x in issue["examples"]:
                if x["blocking"]:
                    # A profile can split a single host into several renderer
                    # slots. Compare physical item/host pairs for those walls.
                    host = x.get("source_wall", x["b"]).split("/")[0]
                    if x.get("kind") == "wall" and host in hosts:
                        result[k, "wall", x["a"], host] = 1
                    else:
                        result[(k, *sorted([x["a"], x["b"]]))] += 1
        elif k == "projection":
            result[(k, issue["uid"])] += 1
        elif k == "front":
            for x in issue["examples"]:
                host = x["wall"].split("/")[0]
                if host in hosts:
                    result[k, x["key"], host] = 1
                else:
                    result[(k, x["key"], x["wall"])] += 1
        elif k in ("full_walk", "low_walk", "door"):
            result[(k, json.dumps(issue, sort_keys=True))] += 1
        elif "covered_fraction" in issue:
            result[("floor", issue["key"])] += 1
        else:
            result[("check", json.dumps(issue, sort_keys=True))] += 1
    return result


def _relations(state):
    view = state["view"]
    rows = review_relations(view.scene, view.contacts, view.assets, mesh=view.full)["issues"]
    return {(x["kind"], x.get("key"), x.get("partner")) for x in rows}


def _stats(state, uid):
    r = state["rays"][uid]
    return dict(
        blockers=sum(_failures(state).values()),
        template=state["measure"].report["template"],
        **{
            k: r[k]
            for k in (
                "matched_pixels",
                "near_pixels",
                "early_pixels",
                "positive_pair",
                "cited_depth_pair",
            )
        },
    )


def rejection_reasons(before, after, *, same_pose=False):
    reasons = []
    if after["blockers"] >= before["blockers"]:
        reasons.append("no_resolved_conflict")
    if not after["positive_pair"]:
        reasons.append("missing_two_view_support")
    if after["near_pixels"] < 0.8 * before["near_pixels"]:
        reasons.append("visibility_loss")
    if after["matched_pixels"] < before["matched_pixels"] or (
        not same_pose and after["early_pixels"] > before["early_pixels"]
    ):
        reasons.append("depth_regression")
    if after["template"] < before["template"]:
        reasons.append("template_support_loss")
    return reasons


def _ray_change(ref, valid, old, new):
    """Distinguish a newly obstructed ray from an earlier wall revealing a real item."""
    z0, k0 = old
    z1, k1 = new
    known = valid & (k0 >= 0) & _interior(k0)
    _, supported = _masks(ref, z0, known)
    early, _ = _masks(ref, z1, valid & (k1 >= 0) & _interior(k1))
    delta = np.subtract(z1, z0, out=np.zeros_like(z0), where=supported)
    lost = supported & ((k1 != k0) | (abs(delta) > 0.001))
    exposed = early & (k1 != k0)
    return dict(
        previous_hits=int(supported.sum()),
        lost_hits=int(lost.sum()),
        revealed_early=int(exposed.sum()),
        new_obstructions=int((early & (z1 + 0.001 < z0)).sum()),
    )


def _shared_rays(parent, trial):
    # Changing a wall can renumber renderer slots, so align the item UIDs first.
    keys = {uid + "/items/0": j for j, uid in enumerate(parent["items"])}
    buffers = []
    scan = parent["view"].scan
    for state in (parent, trial):
        view = state["view"]
        ev = _evidence(view)
        ids = np.asarray([keys.get(k, -1) for k in ev.keys] + [-1], dtype="i4")
        buffers.append((view.full.xyz, view.full.rgba, ids[ev.ids]))
    total = Counter()
    for i in range(scan.n):
        valid = _valid(scan, i)
        if not valid.any():
            continue
        old, new = [render(*b, scan.poses[i], scan.K[i], scan.width, scan.height)[1:] for b in buffers]
        total.update(_ray_change(scan.z[i], valid, old, new))
    return dict(total)


def _review(parent, trial, doc, uid, moved):
    before, after = _stats(parent, uid), _stats(trial, uid)
    hosts = {e["id"] for e in doc["edges"] if e.get("recess")}
    old, new = _failures(parent, hosts), _failures(trial, hosts)
    before["blockers"], after["blockers"] = sum(old.values()), sum(new.values())
    reasons = rejection_reasons(before, after, same_pose=not moved)
    if new - old:
        reasons.append("new_failure")
    if _relations(trial) - _relations(parent):
        reasons.append("new_relation_conflict")
    if moved and not after["cited_depth_pair"]:
        reasons.append("unverified_refit")
    if uid in dict(targets(trial)):
        reasons.append("target_still_conflicted")
    losses = trial["measure"].lost_item_support(parent["measure"])
    if any(
        x["key"] != uid + "/items/0"
        and (moved or x["lost_matched_rays"] or x["lost_cells"] > x["now_ambiguous"])
        for x in losses
    ):
        reasons.append("other_object_lost_support")
    for key, row in parent["rays"].items():
        if key == uid:
            continue
        new = trial["rays"][key]
        if (
            new["matched_pixels"] < row["matched_pixels"]
            or (moved and new["early_pixels"] > row["early_pixels"])
            or row["positive_pair"]
            and not new["positive_pair"]
        ):
            reasons.append("other_view_regression")
            break
    for e in doc["edges"]:
        if owners := e.get("transferred_to"):
            if transfer_coverage(e, trial["items"], owners, trial["rays"])[0] < 0.8:
                reasons.append("lost_replacement")
    shared = None
    if not moved and not reasons:
        shared = _shared_rays(parent, trial)
        if shared.get("lost_hits") or shared.get("new_obstructions"):
            reasons.append("shared_ray_regression")
    return dict(before=before, after=after, reasons=reasons, losses=losses, shared_rays=shared)


def _offsets(state, uid):
    """Clear a contact in either horizontal direction. Also test small local displacements."""
    item = state["items"][uid]
    limit = min(0.30, 0.5 * min(item["size"][:2]))
    offsets = [(0.0, 0.0)]
    for c in _contacts(state):
        if "aabb_a" not in c or "aabb_b" not in c:
            continue
        for a, b in (("a", "b"), ("b", "a")):
            if c[a].split("/")[0] != uid:
                continue
            obj, other = c["aabb_" + a], c["aabb_" + b]
            for u in (0, 1):
                for step in [other[u] - obj[u + 3] - 0.012, other[u + 3] - obj[u] + 0.012]:
                    if abs(step) <= limit:
                        offsets.append((round(step, 4), 0.0) if u == 0 else (0.0, round(step, 4)))
    for r in (0.06, 0.13, 0.24, limit):
        for x, y in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            if 0 < r * np.hypot(x, y) <= limit + 1e-8:
                offsets.append((round(x * r, 4), round(y * r, 4)))
    return list(dict.fromkeys(offsets))


def _moves(state, uid):
    """Rank translations using the same measured rays and the other objects as occluders."""
    view = state["view"]
    item = state["items"][uid]
    if abs(item["position"][2]) > 0.04:
        return []
    ev = _evidence(view)
    idx = ev.keys.index(uid + "/items/0")
    scan = view.scan
    m = view.full
    mask = ev.ids == idx
    if not mask.any():
        return []
    rays = state["rays"][uid]
    ranked = ev.frames(idx, set(item["frames"]), 4)
    frames = list(
        dict.fromkeys(
            rays["conflict_pair"]
            + rays["positive_pair"]
            + ranked["seen_frames"]
            + ranked["unseen_frames"]
        )
    )[:8]
    if len(frames) < 2:
        return []
    offsets = _offsets(state, uid)
    scores = np.zeros((len(offsets), 3), int)
    obj = m.xyz[mask]
    attrs = m.rgba[mask], ev.ids[mask]
    background = m.xyz[~mask], m.rgba[~mask], ev.ids[~mask]
    factor = max(1, scan.width // 160)
    for i in frames:
        ref = scan.z[i, ::factor, ::factor]
        valid = _valid(scan, i)[::factor, ::factor]
        k = scan.K[i].copy()
        k[:2] /= factor
        cam = scan.poses[i], k, ref.shape[1], ref.shape[0]
        bg = render(*background, *cam)[1]
        for j, (dx, dy) in enumerate(offsets):
            z = render(obj + [dx, dy, 0], *attrs, *cam)[1]
            visible = valid & (z < bg)
            early, good = _masks(ref, z, visible)
            scores[j] += [visible.sum(), early.sum(), good.sum()]
    n, bad, hit = scores[0]
    result = []
    for (dx, dy), (size, early, good) in zip(offsets[1:], scores[1:], strict=True):
        if size < max(16, 0.65 * n) or good <= hit or early > bad or good < 0.25 * size:
            continue
        gain = int((good - hit) + (bad - early))
        pos = [
            round(item["position"][0] + dx, 4),
            round(item["position"][1] + dy, 4),
            item["position"][2],
        ]
        result.append(
            dict(
                position=pos, frames=frames, approx_gain=gain, delta_m=round(float(np.hypot(dx, dy)), 4)
            )
        )
    return sorted(result, key=lambda v: (-v["approx_gain"], v["delta_m"]))


def _edits(parent, doc, uid, move):
    """Minimal executable edit against the named parent, with no inferred asset identity."""
    patch = {}
    if move:
        patch["position"] = move["position"]
        patch.update({k: move[k] for k in ("size", "turn") if k in move})
    if doc != parent:
        old = {e["id"]: e for e in parent["edges"]}
        patch["edges"] = [e for e in doc["edges"] if old.get(e["id"]) != e]
        patch["remove_edges"] = sorted(old.keys() - {e["id"] for e in doc["edges"]})
        for k in ("floors", "nodes"):
            if doc.get(k) != parent.get(k):
                patch[k] = doc.get(k)
    return dict(uid=uid, **patch)


def _binding(item):
    return {k: item[k] for k in ("asset", "position", "turn", "size")}


def check_bindings(doc, items):
    """An inferred hidden footprint cannot survive deletion or displacement of its witness."""
    return [
        dict(
            check="loss",
            uid=uid,
            action="Restore the supporting pose or return to the preceding version.",
            required=pose,
        )
        for uid, pose in doc.get("support_witnesses", {}).items()
        if uid not in items or _binding(items[uid]) != pose
    ]


def restore_parent(doc, shell, items, history):
    """Undo a stale inference only on its exact child. Never undo a later authored edit."""
    undone = []
    while check_bindings(doc, items):
        record = history.get(digest(doc))
        if not record:
            break
        undone.extend(
            sorted(doc["support_witnesses"].keys() - record[0].get("support_witnesses", {}).keys())
        )
        doc, shell = record
    return doc, shell, undone


def _proposals(session, doc, state, walls):
    from .support_options import support_options

    busy = []
    flags = []
    for uid, kinds in targets(state)[:MAX_TARGETS]:
        if uid in doc.get("support_witnesses", {}):
            continue
        item = state["items"][uid]
        frames = sorted(set(item["frames"]))
        if not set(frames) <= session.seen or not separated_pair(frames, session.scan.eyes, 0.20):
            continue
        changes = []
        if set(kinds) & {"floor", "wall", "front"}:
            changes = support_options(session.survey, doc, item)
        # Keep floor/wall edits bound to the measured pose. Do not drag a floor
        # patch computed for one footprint under a translated item.
        for change in changes[:3]:
            flags.append(dict(**change, uid=uid, issues=kinds))
        busy.append((uid, kinds))
    flags.sort(key=lambda f: not f["automatic"])
    profiles, groups = wall_options(session, doc, state, walls)
    # Prefer the original slab checks, one local wall and one grouped move. Do not let
    # several views of one wall crowd out the other geometric explanations.
    corners = corner_options(doc, state, walls)
    flags = flags[:2]
    if corners:
        flags.append(corners[0])
    # Preserve one trial for an independently observed physical wall and one
    # for a grouped move. Never evict a verified edit merely to fill a quota.
    quota = max(1, MAX_TRIALS - 1 - len(flags) - bool(groups)) if len(flags) < 3 else 0
    # Avoid spending two slots on one family while an independent shallow
    # wall edit has not been tested. Leave the last slot for a joint check.
    if groups and any(
        set(groups[0]["evidence"]["members"]) & set(q["evidence"]["members"]) for q in profiles[:quota]
    ):
        if len(profiles) > quota and profiles[quota]["kind"] == "wall_face":
            quota = min(quota + 1, MAX_TRIALS - 1 - len(flags))
    flags.extend(profiles[: max(0, quota)])
    if groups:
        flags.extend(groups[:1])
    yield from flags[:MAX_TRIALS]
    if len(flags) >= MAX_TRIALS:
        return
    ranked = []
    for uid, kinds in busy:
        for move in _moves(state, uid)[:2]:
            ranked.append(
                dict(
                    uid=uid,
                    kind="refit",
                    issues=kinds,
                    doc=doc,
                    automatic=True,
                    evidence=move,
                    move=move,
                )
            )
    yield from sorted(ranked, key=lambda x: -x["move"]["approx_gain"])[: MAX_TRIALS - len(flags)]


def _protect_surface(delta):
    return protect_surface(delta)


def _junctions(scene):
    """Keep each vertical interval of a joint, even if the walls still meet at the top."""
    solids = {
        (g["id"], i): b
        for g in prepare(scene)["objects"]
        if g["role"] == "wall"
        for i, b in enumerate(g["boxes"])
    }
    connections = defaultdict(list)
    for k, neighbors in _connections(solids).items():
        box = solids[k]
        for j in neighbors:
            if k[0] >= j[0]:
                continue
            other = solids[j]
            connections[k[0], j[0]].append((max(box[2], other[2]), min(box[5], other[5])))
    return connections


def _covers_joint(joints, a, b, spans):
    intervals = sorted(joints.get(tuple(sorted((a, b))), ()))
    for start, end in spans:
        for lo, hi in intervals:
            if lo > start + 1e-6:
                break
            start = max(start, hi)
        if start < end - 1e-6:
            return False
    return True


def _split_terminal(doc, trial, joints, host, peer, spans):
    """Prove a terminal was inherited by a new segment of one measured wall.

    A run ID alone is insufficient. The children must tile the original span
    and remain physically joined at full height, including any new returns.
    Only an unchanged end on an unchanged neighbour can inherit the joint.
    """
    old = {e["id"]: e for e in doc["edges"]}
    new = {e["id"]: e for e in trial["edges"]}
    run = old.get(host, {}).get("run")
    if not run or sum(e.get("run") == run for e in old.values()) != 1:
        return False
    if peer not in old or old[peer] != new.get(peer) or new.get(host, {}).get("run") != run:
        return False

    def plain(row):
        return (
            row["kind"] == "wall"
            and not row.get("holes")
            and not row.get("recess")
            and not row.get("transferred_to")
            and (row["a"][0] == row["b"][0] or row["a"][1] == row["b"][1])
        )

    source = old[host]
    children = [e for e in new.values() if e.get("run") == run]
    if len(children) < 2 or not all(map(plain, [source, old[peer], *children])):
        return False
    if any(e["id"] != host and e["id"] in old for e in children):
        return False
    height = doc.get("height", 2.7)
    parent = _edge(host, source, height)
    other = _edge(peer, old[peer], height)
    if trial.get("height", 2.7) != height or parent.u == other.u:
        return False
    if other.at not in parent.ends or not other.ends[0] <= parent.at <= other.ends[1]:
        return False
    parts = sorted((_edge(e["id"], e, height) for e in children), key=lambda p: p.ends)
    if any((p.u, p.half, p.height) != (parent.u, parent.half, parent.height) for p in parts):
        return False
    if [parts[0].ends[0], parts[-1].ends[1]] != parent.ends:
        return False
    tip = parts[0] if other.at == parent.ends[0] else parts[-1]
    if tip.key == host or tip.at != parent.at or not _covers_joint(joints, tip.key, peer, spans):
        return False

    full = [(0, parent.height)]
    for left, right in pairwise(parts):
        if left.ends[1] != right.ends[0]:
            return False
        if left.at == right.at:
            if not _covers_joint(joints, left.key, right.key, full):
                return False
            continue
        # A setback requires a new transverse wall at this exact seam.
        bridges = [
            p.key
            for key, row in new.items()
            if key not in old and plain(row) and not row.get("run")
            for p in [_edge(key, row, height)]
            if p.u != parent.u
            and p.at == left.ends[1]
            and p.ends == sorted((left.at, right.at))
            and p.height == parent.height
            and p.half == parent.half
        ]
        if len(bridges) != 1 or not all(
            _covers_joint(joints, arm.key, bridges[0], full) for arm in (left, right)
        ):
            return False
    return True


def _joint_loss(before, after, *, doc=None, trial_doc=None):
    old, new = _junctions(before), _junctions(after)
    for ids, spans in old.items():
        if _covers_joint(new, *ids, spans):
            continue
        if (
            doc is None
            or trial_doc is None
            or before["openings"] != after["openings"]
            or not any(_split_terminal(doc, trial_doc, new, *order, spans) for order in (ids, ids[::-1]))
        ):
            return True
    return False


def _obstructed(scene):
    return {
        (g["id"], i) if part == 0 else (g["id"], i, part)
        for i, op in enumerate(scene["openings"])
        for part, bounds in enumerate(opening_clearance(op))
        for g in scene["objects"]
        if g["role"] == "wall" and g["id"] != op["wall"] and any(_overlap(b, bounds) for b in g["boxes"])
    }


def _structure_check(survey, doc, trial_doc, cache):
    if not cache:
        witness = Witness(survey)
        cache.update(witness=witness, base=evaluate(survey, witness, doc))
    base = cache["base"]
    trial = evaluate(survey, cache["witness"], trial_doc, base)
    reasons = guard(base, trial, "object_review")["violations"]
    if _joint_loss(base["scene"], trial["scene"], doc=doc, trial_doc=trial_doc):
        reasons.append("lost_junction")
    if _obstructed(trial["scene"]) - _obstructed(base["scene"]):
        reasons.append("obstructed_aperture")
    if base["detail"]["regions"] != trial["detail"]["regions"]:
        reasons.append("regions")
    if trial["detail"]["blockers"]:
        reasons.append("structural_blockers")
    if trial["detail"]["physical"]["single"] and set(trial["detail"]["physical"]["single"]) - set(
        base["detail"]["physical"]["single"]
    ):
        reasons.append("new_isolated_wall")

    def metrics(rec):
        v = summary(rec)
        return {
            k: v[k]
            for k in (
                "spaces",
                "components",
                "openings",
                "regions",
                "outside_m2",
                "blockers",
                "long_pct",
                "near_early_pct",
            )
        }

    return dict(before=metrics(base), after=metrics(trial), reasons=reasons)


def _review_members(before, after, members, shifted):
    issues = []
    remaining = dict(targets(after))
    for uid in members:
        if uid in remaining:
            issues.append("group_still_conflicted")
        if not after["rays"][uid]["cited_depth_pair"]:
            issues.append("unverified_member")
        if shifted:
            issues.extend(rejection_reasons(_stats(before, uid), _stats(after, uid)))
    return list(dict.fromkeys(issues))


def _combine(doc, accepted):
    """Only disjoint, already validated, stationary faces with no acquired hits.

    An alternative that gained evidence needs its own judgement. The combined
    geometry is evaluated from scratch, with the source document as parent.
    """
    profiles = {}
    members = []
    refs = []
    for _, row, _, _, _ in accepted:
        if row["kind"] != "wall_face" or any(
            row["delta"][k] for k in ("gained", "lost", "new_early", "reassigned_item", "early_to_blank")
        ):
            continue
        ev = row["evidence"]
        if ev["wall"] in profiles or set(ev["members"]).intersection(members):
            continue
        edges = row["edit"].get("edges", [])
        if len(edges) != 1 or edges[0]["id"] != ev["wall"] or "recess" not in edges[0]:
            continue
        profiles[ev["wall"]] = edges[0]
        members.extend(ev["members"])
        refs.extend(ev["frames"])
    if len(profiles) < 2:
        return
    trial = deepcopy(doc)
    trial["edges"] = [deepcopy(profiles.get(e["id"], e)) for e in trial["edges"]]
    return dict(
        kind="wall_set",
        uid=members[0],
        issues=["wall"],
        automatic=True,
        doc=trial,
        evidence=dict(
            wall=next(iter(profiles)),
            walls=list(profiles),
            members=members,
            frames=list(dict.fromkeys(refs)),
            profiles=[dict(wall=k, **e["recess"]) for k, e in profiles.items()],
        ),
    )


def _trials(options, doc, accepted):
    """The last slot can verify compatible alternatives together, never cascade."""
    options = iter(options)
    for _ in range(MAX_TRIALS - 1):
        option = next(options, None)
        if option is None:
            break
        yield option
    group = _combine(doc, accepted)
    if group:
        yield group
    elif (option := next(options, None)) is not None:
        yield option


def solve(session, doc, shell, state, previous):
    """Evaluate every finalist against one parent. No cascading locally greedy edits."""
    from itertools import chain, islice

    from . import occupant_boundary, structure_evidence
    from .builtin_fit import options as builtin_options
    from .support_fit import options as support_options
    from .surface_fit import options as surface_options

    rows = []
    accepted = []
    cache = {}
    parent = digest(dict(structure=doc, items=state["items"]))
    walls = inspect_walls(state, session.seen) if "view" in state else []
    challenges, prior_trials = [], ()
    if "view" in state and shell and shell.get("structure_evidence"):
        challenges = occupant_boundary.challenges(doc, state["items"], state["hard"], state["rays"])
        prior_trials = occupant_boundary.options(
            session.survey, doc, state["items"], challenges, shell["structure_evidence"]
        )
    geometry = _trials(_proposals(session, doc, state, walls), doc, accepted)
    refinements = []
    # Fit at most one measured co-planar storage front. It does not take a slot
    # from simpler alternatives and cannot be combined with a competing edit.
    for option in chain(
        islice(prior_trials, 1),
        geometry,
        builtin_options(session, doc, state, walls)[:1],
        support_options(session, doc, state),
        surface_options(session, doc, state)[:2] if "view" in state else (),
        refinements,
    ):
        uid = option["uid"]
        trial_doc = option["doc"]
        move = option.get("move")
        positions = option.get("positions", {})
        members = option["evidence"].get("members", [uid])
        profile = option["kind"] in {
            "occupant_boundary",
            "builtin_fit",
            "wall_set",
            "wall_corner",
            "wall_face",
            "wall_recess",
            "wall_recess_floor",
            "wall_offset",
            "trim_end",
            "trim_end_floor",
            "floor_support",
        }
        edited = deepcopy(state["items"])
        for key, pos in positions.items():
            edited[key]["position"] = pos
        if move:
            edited[uid]["position"] = move["position"]
            edited[uid].update({k: move[k] for k in ("size", "turn") if k in move})
        proposal = dict(
            kind=option["kind"],
            target=uid,
            issues=option["issues"],
            evidence=option["evidence"],
            edit=_edits(doc, trial_doc, uid, move),
            status="rejected",
            reasons=[],
        )
        rows.append(proposal)
        if positions:
            proposal["edit"]["positions"] = positions
        try:
            if profile:
                alternative = compile_reviewed(trial_doc)
                if "support_review" in trial_doc and trial_doc != doc:
                    structure_evidence.review(session.survey, trial_doc, alternative)
            elif doc != trial_doc:
                alternative = guarded_shell(session.survey, doc, trial_doc)
            else:
                alternative = shell
            trial = session.assess(alternative, edited, previous)
            proposal.update(_review(state, trial, trial_doc, uid, move or positions))
            if option["kind"] == "support_fit":
                load = option["evidence"]["load"]
                if (
                    not trial["rays"][load]["cited_depth_pair"]
                    or f"{load} needs supporting furniture" in trial["hard"]
                ):
                    proposal["reasons"].append("unverified_support")
            if (
                profile
                or positions
                or (move and not proposal["reasons"])
                or option["kind"] in {"support_fit", "surface_fit"}
            ):
                delta = compare_views(
                    state["view"], trial["view"], moving=members if (positions or move) else ()
                )
                proposal["delta"] = delta
                reasons = proposal["reasons"]
                if len(members) > 1 or option["evidence"].get("hidden"):
                    reasons.extend(_review_members(state, trial, members, bool(positions)))
                if (positions or move) and (delta["lost_stationary_item"] or delta["lost_structure"]):
                    reasons.append("other_surface_lost")
                if profile:
                    reasons.extend(_protect_surface(delta))
                    check = _structure_check(session.survey, doc, trial_doc, cache)
                    proposal["structure_check"] = check
                    reasons.extend(check["reasons"])
                # Never confuse projecting into a hole with explaining a surface.
                if (positions or move) and (
                    delta["lost"] > delta["gained"] or delta["new_early"] or delta["early_to_blank"]
                ):
                    reasons.append("group_view_regression" if positions else "refit_view_regression")
                proposal["reasons"] = list(dict.fromkeys(reasons))
        except ValueError as exc:
            proposal["reasons"].append(str(exc)[:360])
            continue
        if option["kind"] == "surface_fit":
            proposal["reasons"].append("confirm_pose_in_rgb")
        elif not option["automatic"]:
            proposal["reasons"].append("evidence_insufficient")
        if check_bindings(trial_doc, edited):
            proposal["reasons"].append("support_witness_changed")
        if (
            getattr(session, "refine_wall_faces", False)
            and option["kind"] == "wall_face"
            and option["automatic"]
            and not (positions or move)
            and "precision" not in option["evidence"]
            and proposal["reasons"] == ["measured_surface_lost"]
        ):
            from .wall_precision import refine

            sibling = refine(state["view"], trial["view"], option, proposal)
            if sibling is not None:
                refinements.append(sibling)
        if proposal["reasons"]:
            continue
        proposal["status"] = "alternate"
        if doc != trial_doc:
            trial_doc = deepcopy(trial_doc)
            for member in members:
                trial_doc.setdefault("support_witnesses", {})[member] = _binding(edited[member])
        # Compare all candidates using the same set of physical hosts. A split
        # into two render slots must not be rewarded as two resolved conflicts.
        physical = {w["wall"] for w in walls}
        rank = (
            sum(_failures(trial, physical).values()) if physical else proposal["after"]["blockers"],
            -trial["measure"].report["template"],
            len(rows),
        )
        accepted.append((rank, proposal, trial_doc, alternative, trial))
    audit = dict(parent=parent, proposals=rows, applied=None, walls=walls)
    if challenges:
        audit["boundary_review"] = challenges
    if accepted:
        _, winner, doc, shell, state = min(accepted, key=lambda entry: entry[0])
        winner["status"] = "applied"
        audit["applied"] = winner["edit"]
    return doc, shell, state, audit


def _confirmable(row):
    """Only surface proposals whose remaining risks concern the same item can be offered."""
    if row["kind"] != "surface_fit":
        return False
    d = row.get("delta", {})
    after = row.get("after", {})
    return bool(
        d.get("gained", 0) > d.get("lost", 0)
        and all(d.get(k) == 0 for k in ("new_early", "lost_stationary_item", "lost_structure"))
        and after.get("cited_depth_pair")
        and after.get("matched_pixels", 0) > row["before"]["matched_pixels"]
        and after.get("early_pixels", 0) < row["before"]["early_pixels"]
        and after["blockers"] < row["before"]["blockers"]
        and not set(row["reasons"])
        - {"visibility_loss", "other_view_regression", "refit_view_regression", "confirm_pose_in_rgb"}
    )


def brief(audit):
    """Bound tool feedback while preserving the applied patch and rejection causes."""
    return dict(
        applied=audit["applied"],
        **({"boundary_review": audit["boundary_review"][:4]} if audit.get("boundary_review") else {}),
        wall_review=[
            dict(
                wall=x["wall"],
                members=x["members"][:6],
                hidden=list(x["hidden"])[:4],
                frames=x["frames"][:6],
            )
            for x in audit.get("walls", [])
            if x["hidden"] or len(x["members"]) > 1
        ][:3],
        trials=[
            dict(
                uid=q["target"],
                kind=q["kind"],
                status=q["status"],
                reasons=q["reasons"][:3],
                wall=q["evidence"].get("wall"),
                **(
                    {
                        "fit": {k: v for k, v in q["edit"].items() if k in ("position", "size", "turn")},
                        "measurements": q["evidence"],
                        **({"confirm_pair": q["after"]["cited_depth_pair"]} if _confirmable(q) else {}),
                        "impact": {
                            k: q["delta"][k]
                            for k in (
                                "new_early",
                                "early_to_blank",
                                "lost_stationary_item",
                                "lost_structure",
                            )
                            if k in q.get("delta", {})
                        },
                    }
                    if q["kind"] in {"support_fit", "builtin_fit", "surface_fit"}
                    else {}
                ),
                **({"walls": q["evidence"]["walls"]} if "walls" in q["evidence"] else {}),
                **(
                    {
                        "losses": {
                            k: v for k, v in q["delta"]["classification"]["lost_by_cause"].items() if v
                        }
                    }
                    if q.get("delta", {}).get("classification") and q["delta"]["lost"]
                    else {}
                ),
                **(
                    {"frames": q["evidence"]["frames"][:6]}
                    if q["evidence"].get("wall") and q["evidence"].get("frames")
                    else {}
                ),
                **(
                    {"changes": [q["delta"][k] for k in ("gained", "lost", "early_to_blank")]}
                    if "delta" in q
                    else {}
                ),
            )
            for q in audit["proposals"]
        ],
    )
