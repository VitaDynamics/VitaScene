"""Re-test an authenticated support height on a colliding local restoration."""

import numpy as np

from .item_review import involved
from .item_surfaces import bounds
from .surface_delta import compare_views


def _collider(hard, uid):
    """Require the same pair in the full and cutaway audits, with no unrelated failure."""
    pair = set()
    checks = set()
    for issue in hard:
        if issue == f"{uid} needs supporting furniture":
            continue
        if not isinstance(issue, dict) or issue.get("check") not in ("low", "full"):
            return None
        contacts = [row for row in issue["examples"] if row.get("blocking")]
        if len(contacts) != issue["count"] or not contacts:
            return None
        for row in contacts:
            keys = {row["a"], row["b"]}
            if row["kind"] != "furniture" or uid + "/items/0" not in keys:
                return None
            pair.update(keys)
        checks.add(issue["check"])
    if len(pair) == 2 and checks == {"low", "full"}:
        pair.remove(uid + "/items/0")
        key = pair.pop()
        if key.endswith("/items/0"):
            return key.removesuffix("/items/0")
    return None


def _clear(votes):
    return votes.get("cited_depth_pair") and not votes["severe"] and not votes["conflict_pair"]


def _proposal(history, state, uid, host, seen):
    source = history[-1]["protected"][uid]
    old = source["item"]
    item, top = state["items"][uid], state["items"][host]
    if not old.get("assembly") or old["assembly"] != top.get("assembly"):
        return
    if any(old.get(k) != item.get(k) for k in ("asset", "turn", "assembly", "anchors")):
        return
    if old["position"][:2] != item["position"][:2] or old["size"][:2] != item["size"][:2]:
        return
    lift = old["position"][2] - item["position"][2]
    if not 0 < lift <= min(item["size"][2], old["size"][2]) / 2:
        return
    lo, hi = bounds(top)
    a, b = bounds(item)
    if abs(old["position"][2] - hi[2]) > 1e-5 or lo[2] >= item["position"][2]:
        return
    overlap = np.minimum(hi[:2], b[:2]) - np.maximum(lo[:2], a[:2])
    if (overlap <= (b - a)[:2] / 2).any() or np.prod(overlap) < np.prod((b - a)[:2]) / 2:
        return
    # Old references must be actual same-object citations, already seen in both contexts.
    votes = source["votes"]
    if not _clear(votes) or not set(item["frames"]) <= set(old["frames"]):
        return
    frames = list(dict.fromkeys([*item["frames"], *votes["cited_depth_pair"]]))
    if len(frames) > 8 or not set(frames) <= seen or not set(frames) <= set(old["frames"]):
        return
    for i in reversed(range(len(history) - 1)):
        prior = history[i]
        if prior["items"].get(uid) != old or prior["rays"].get(uid) != votes:
            continue
        if prior["doc"] != history[-1]["doc"] or prior["items"].get(host) != top:
            return
        if {uid, host} & involved(prior["hard"]):
            return
        if not set(frames) <= prior["seen"] or not _clear(prior["rays"][host]):
            return
        return i, dict(item, position=old["position"].copy(), frames=frames)


def _safe(before, after, uid, host, report):
    if after["hard"]:
        return False
    for key in (uid, host):
        vote = after["rays"][key]
        old = before["rays"][key]
        if (
            not _clear(vote)
            or vote["matched_pixels"] < old["matched_pixels"]
            or vote["early_pixels"] > old["early_pixels"]
        ):
            return False
    for key, old in before["rays"].items():
        vote = after["rays"][key]
        if any(old[p] and not vote[p] for p in ("positive_pair", "cited_depth_pair")):
            return False
    m, n = before["measure"], after["measure"]
    losses = report["cell_losses"] = n.lost_item_support(m)
    if n.report["near"]["template"] < m.report["near"]["template"] or any(
        row["key"] != uid + "/items/0" or row["now_ambiguous"] != row["lost_cells"] for row in losses
    ):
        return False
    delta = compare_views(before["view"], after["view"], moving=[uid])
    report["delta"] = {k: v for k, v in delta.items() if k != "by_frame"}
    causes = delta["classification"]["lost_by_cause"]
    return (
        not delta["lost_stationary_item"]
        and not delta["matched_to_blank"]
        and causes["structure_occluded"] == delta["lost_structure"]
        and delta["gained"] > delta["lost"] + delta["new_early"]
    )


def recover(history, state, refits, seen, assess):
    """Try just one vertical translation. Preserve the proposed identity, dimensions and all other edits."""
    protected = history[-1]["protected"]
    for uid in sorted(protected.keys() & refits.keys() & state["items"].keys()):
        host = _collider(state["hard"], uid)
        if not host or host not in state["items"] or host in refits or uid in history[-1]["items"]:
            continue
        candidate = _proposal(history, state, uid, host, seen)
        if not candidate:
            continue
        version, new = candidate
        old = state["items"][uid]
        report = dict(
            uid=uid,
            host=host,
            source_version=version,
            original=old,
            candidate=new,
            inherited_frames=sorted(set(new["frames"]) - set(old["frames"])),
            blockers=state["hard"],
        )
        trial = assess({**state["items"], uid: new})
        report["accepted"] = _safe(state, trial, uid, host, report)
        return (trial if report["accepted"] else state), report
    return state, None
