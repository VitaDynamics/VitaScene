"""Test earlier measured poses in the *current* furnished room, never a copy of the old room.

Historical votes only rank possible trials. A reference, an identity, a wall, a colour and a
retirement are never borrowed from another version. Only a previously cited, independently
remeasured placement can be retained. Publication and the final scene audit remain separate.
"""

from copy import deepcopy
from math import dist

from . import doorway_items, item_observations, relation_history
from .item_surfaces import bounds
from .object_review import TOL, _evidence
from .revision_guard import review_delta
from .surface_delta import compare_views

_GEOMETRY = ("position", "size", "turn")


def _pose(item):
    return tuple(item["position"]), tuple(item["size"]), item["turn"]


def _overlaps(a, b):
    low, high = bounds(a)
    other, top = bounds(b)
    return bool((high > other).all() and (top > low).all())


def _identity(a, b):
    return all(a.get(k) == b.get(k) for k in ("asset", "assembly", "anchors"))


def _components(nodes, edges):
    """An assembly name alone does not connect chairs, lamps and storage across a room."""
    neighbors = {key: set() for key in nodes}
    for a, b in edges:
        if a in nodes and b in nodes:
            neighbors[a].add(b)
            neighbors[b].add(a)
    while neighbors:
        queue = [min(neighbors)]
        group = set()
        while queue:
            uid = queue.pop()
            if uid not in group:
                group.add(uid)
                queue.extend(neighbors.pop(uid))
        yield sorted(group)


def _edges(row):
    for e in row["links"]["edges"]:
        yield e["source"], e["target"]
    for e in row.get("observed_instances", ()):
        if e.get("target"):
            yield e["uid"], e["target"]


def candidates(history, current):
    """Rank earlier positions, including the changed parts of both ends of a link."""
    live = set(current["items"])
    seen = set()
    rows = []
    for i in reversed(range(len(history))):
        prior = history[i]
        live = {
            uid
            for uid in live
            if uid in prior["items"] and _identity(prior["items"][uid], current["items"][uid])
        }
        changed = {uid for uid in live if _pose(current["items"][uid]) != _pose(prior["items"][uid])}
        if not changed:
            continue
        edges = [*_edges(prior), *_edges(current)]
        for group in _components(changed, edges):
            signature = tuple((k, _pose(prior["items"][k])) for k in group)
            if signature in seen:
                continue
            seen.add(signature)
            votes = [(prior["rays"][k], current["rays"][k]) for k in group]
            if any(old["severe"] or not old["positive_pair"] for old, _ in votes):
                continue
            weak = sum(not new["positive_pair"] or new["severe"] for _, new in votes)
            better = sum(
                old["matched_pixels"] > new["matched_pixels"]
                and old["early_pixels"] <= new["early_pixels"]
                for old, new in votes
            )
            lost = sum(
                bool(old["cited_depth_pair"]) and not new["cited_depth_pair"] for old, new in votes
            )
            if not (weak or better or lost):
                continue
            intent = []
            for k in group:
                a, b = prior["items"][k], current["items"][k]
                if not _overlaps(a, b):
                    intent.append(k + " disjoint poses")
                if set(a["frames"]) != set(b["frames"]):
                    intent.append(k + " changed witnesses")
            score = sum(
                old["matched_pixels"] - new["matched_pixels"] + new["early_pixels"] - old["early_pixels"]
                for old, new in votes
            )
            rank = (lost, weak, better, score, i)
            rows.append((rank, dict(source=i, moving=group, verify_identity=intent)))
    return [r for _, r in sorted(rows, key=lambda e: e[0], reverse=True)]


def compose(items, prior, moving):
    """Retain the current evidence and scene semantics, even for a restored transform."""
    updated = deepcopy(items)
    for uid in moving:
        for key in _GEOMETRY:
            updated[uid][key] = deepcopy(prior["items"][uid][key])
    return updated


def measured(state, offers, registry, retired):
    view = state["view"]
    items = state["items"]
    registered = (
        item_observations.audit(registry, items, retired, offers, _evidence(view)) if registry else []
    )
    return dict(
        items=items,
        hard=state["hard"],
        rays=state["rays"],
        links=relation_history.snapshot(view, items, offers),
        observed_instances=registered,
        access=doorway_items.inspect_approaches(view.full, view.original.get("openings", [])),
    )


def _access(report):
    for group in ("doors", "passages"):
        for row in report[group]:
            for side, width in row["sides_m"].items():
                yield (group, row["index"], side), width


def _surfaces(before, after, moving, pending):
    delta = compare_views(before, after, moving=moving, trace_reveals=pending)
    reasons = []
    if delta["lost_stationary_item"]:
        reasons.append("matched neighbour obscured or displaced")
    if delta["matched_to_blank"]:
        reasons.append("previous match became empty")
    if delta["gained"] <= delta["lost"] + delta["new_early"]:
        reasons.append("insufficient full-frame gain")
    if delta["after_early"] > delta["before_early"]:
        reasons.append("more early obstruction")
    return {k: v for k, v in delta.items() if k != "by_frame"}, reasons


def inspect(before, after, original, revised):
    """Keep failure detail to distinguish plausible pose recovery from a publishable edit."""
    record = review_delta(original, revised)
    reasons = record["reasons"]
    if not record["gains"]:
        reasons.append("no measured improvement")
    widths = dict(_access(revised["access"]))
    for key, width in _access(original["access"]):
        if widths.get(key, -1) < width - 1e-6:
            reasons.append("approach narrowed " + str(key))
    moving = record["moved"]
    for uid in moving:
        old, new = before["rays"][uid], after["rays"][uid]
        if new["matched_pixels"] <= old["matched_pixels"]:
            reasons.append(uid + " no object match gain")
        if new["early_pixels"] > old["early_pixels"]:
            reasons.append(uid + " more early pixels")
    pending = record["exposure_checks"]
    if moving and not set(reasons).difference(pending.values()):
        record["surface"], why = _surfaces(before["view"], after["view"], moving, pending)
        for uid, row in record["surface"].get("reveals", {}).items():
            if row["behind_mover"] and not row["unexplained"]:
                reasons.remove(pending[uid])
        reasons.extend(why)
    record["safe"] = bool(moving and not reasons)
    return record


def _trial(history, current, before, option, assess, *, offers, registry, retired):
    """The caller supplies a side-effect-free assessment on the current, unchanged shell."""
    prior = history[option["source"]]
    items = compose(current["items"], prior, option["moving"])
    after = assess(deepcopy(items))
    if items != after["items"]:
        raise ValueError("Pose review requires an unmodified trial")
    revised = measured(after, offers, registry, retired)
    check = inspect(before, after, current, revised)
    return after, dict(
        **option,
        **check,
        poses={k: {p: items[k][p] for p in _GEOMETRY} for k in option["moving"]},
        votes={k: dict(before=before["rays"][k], after=after["rays"][k]) for k in option["moving"]},
        near_cells=[s["measure"].report["near"]["template"] for s in (before, after)],
        hard=[len(s["hard"]) for s in (before, after)],
    )


def trial(history, current, before, option, assess, *, offers, registry, retired):
    """Inspect the receipt only, discarding the alternative state in offline experiments."""
    return _trial(
        history, current, before, option, assess, offers=offers, registry=registry, retired=retired
    )[1]


def _touching(snapshot, members):
    return {
        (e["kind"], e["source"], e["target"])
        for e in snapshot["edges"]
        if e["source"] in members or e["target"] in members
    }


def _eligible(previous, current, seen):
    """Only a loss of previously cited evidence on this revision can trigger extra renders."""
    options = candidates([previous], current)
    for option in sorted(options, key=lambda row: not _touching(previous["links"], row["moving"])):
        moving = option["moving"]
        if not any(not current["rays"][k]["cited_depth_pair"] for k in moving):
            continue
        if any(
            not previous["rays"][k]["cited_depth_pair"]
            or set(previous["items"][k]["frames"]) != set(current["items"][k]["frames"])
            or not set(current["items"][k]["frames"]) <= seen
            for k in moving
        ):
            continue
        yield option


def _hold(previous, current, check, before, after):
    """Stricter than showing a counterfactual. Never promote a net gain over a new obstruction."""
    moving = check["moving"]
    delta = check["surface"]
    for key in ("lost_structure", "new_early", "early_to_blank", "reassigned_item"):
        if delta[key]:
            yield key
    if not check["resolved"]:
        yield "no blocker resolved"
    if check["near_cells"][1] < check["near_cells"][0]:
        yield "near occupancy fell"
    if any(not row["after"]["cited_depth_pair"] for row in check["votes"].values()):
        yield "reference pair missing"
    for loss in after["measure"].lost_item_support(before["measure"]):
        if loss["key"].split("/")[0] not in moving and (
            loss["lost_matched_rays"] or loss["lost_cells"] != loss["now_ambiguous"]
        ):
            yield "lost neighbour evidence " + loss["key"]
    links = _touching(previous["links"], moving)
    endpoints = {u for _, a, b in links for u in (a, b)}
    if not set(moving) <= endpoints or links != _touching(current["links"], moving):
        yield "verify pairing"
    for uid in sorted(endpoints):
        a, b = previous["items"][uid], current["items"].get(uid)
        if not b or not _identity(a, b):
            yield "changed partner " + uid
            continue
        if uid not in moving and (_pose(a) != _pose(b) or set(a["frames"]) != set(b["frames"])):
            yield "partner moved separately " + uid
        # A thin panel may no longer intersect after a small normal displacement.
        if not _overlaps(a, b) and (
            a["size"] != b["size"] or a["turn"] != b["turn"] or dist(a["position"], b["position"]) > TOL
        ):
            yield "verify identity " + uid
        for votes in (previous["rays"][uid], after["rays"][uid]):
            if not votes["cited_depth_pair"] or votes["severe"]:
                yield "verify endpoint " + uid
                break


def recover(previous, before, assess, *, seen, offers, registry, retired):
    """Compare at most two alternatives on the same input. Never chain partial verdicts."""
    if not previous.get("links") or not before.get("view"):
        return before, []
    if not any(
        old.get("cited_depth_pair") and not before["rays"][uid].get("cited_depth_pair")
        for uid, old in previous["rays"].items()
        if uid in before["rays"]
    ):
        return before, []
    current = measured(before, offers, registry, retired)
    reports = []
    for choice in _eligible(previous, current, seen):
        if len(reports) >= 2:
            break
        after, r = _trial(
            [previous],
            current,
            before,
            choice,
            assess,
            offers=offers,
            registry=registry,
            retired=retired,
        )
        reports.append(r)
        r["status"] = "rejected"
        if not r["safe"]:
            continue
        r["proposed"] = {k: {p: before["items"][k][p] for p in _GEOMETRY} for k in r["moving"]}
        r["hold"] = list(_hold(previous, current, r, before, after))
        if r["hold"]:
            r["status"] = "inspect"
            continue
        r["status"] = "retained"
        return after, reports
    return before, reports


def for_review(reports, items, seen):
    """Carry a measured, non-automatic alternative for this exact room into local review."""
    for r in reports:
        if r["status"] != "inspect" or len(r["moving"]) != 1 or not r["resolved"]:
            continue
        uid = r["moving"][0]
        item = items.get(uid)
        if not item or any(item[k] != r["proposed"][uid][k] for k in _GEOMETRY):
            continue
        votes = r["votes"][uid]["after"]
        pair = votes["cited_depth_pair"]
        if votes["severe"] or len(set(pair)) != 2 or not set(pair) <= set(item["frames"]) & seen:
            continue
        d = r["surface"]
        yield dict(
            uid=uid,
            fit=deepcopy(r["poses"][uid]),
            pair=pair,
            evidence=dict(
                resolved=r["resolved"][:5],
                inspect=r["hold"],
                **{
                    k: d[k] for k in ("gained", "lost", "new_early", "early_to_blank", "reassigned_item")
                },
            ),
        )


def summary(reports):
    return [
        dict(
            status=r["status"],
            prior_pose=r["poses"],
            check=r["hold"],
            cited={k: o["after"]["cited_depth_pair"] for k, o in r["votes"].items()},
        )
        for r in reports
        if r["status"] != "rejected"
    ]
