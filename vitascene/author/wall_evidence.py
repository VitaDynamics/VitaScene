"""Associate independently observed items with the surface actually hiding them.

Object-only projection is a diagnostic. It never counts as a visible hit in
the assembled scene, and can only nominate a host for a new full render.
"""

from collections import defaultdict

import numpy as np

from ..raster import render
from .hybrid_evidence import separated_pair
from .object_review import TOL


def _hidden(scan, frame, depth, owner, isolated, threshold):
    z = scan.z[frame]
    support = scan.valid[frame] & (z > 0.25) & (z <= 4.0) & (abs(isolated - z) <= TOL)
    usable = int(support.sum())
    if usable < threshold:
        return
    # Only a demonstrably early first hit contradicts this item. A closer
    # measured surface or two equally plausible surfaces do not vote.
    blocked = support & (depth < z - TOL) & (owner >= 0)
    for idx, hits in zip(*np.unique(owner[blocked], return_counts=True), strict=True):
        if hits >= max(threshold, 0.20 * usable):
            yield int(idx), int(hits)


def _occluders(state, seen, walls):
    view = state["view"]
    scan = view.scan
    indices = {g["id"]: j for j, g in enumerate(view.scene["objects"])}
    hosts = {indices[w]: w for w in walls if w in indices}
    if not hosts:
        return
    frames = defaultdict(list)
    for uid, item in state["items"].items():
        r = state["rays"][uid]
        # A well-observed object is already covered by the physical contact check.
        if r["cited_depth_pair"] or uid not in indices:
            continue
        refs = sorted(set(item["frames"]))
        if not set(refs) <= seen or not separated_pair(refs, scan.eyes, 0.20):
            continue
        for i in refs:
            if np.linalg.norm(scan.eyes[i, :2] - item["position"][:2]) <= 4.5:
                frames[i].append(uid)
    isolated = {}
    for i, keys in frames.items():
        _, depth, owner = view.render(i)
        for uid in keys:
            if uid not in isolated:
                mask = view.mesh[2] == indices[uid]
                isolated[uid] = tuple(v[mask] for v in view.mesh)
            if not len(isolated[uid][0]):
                continue
            solo = render(*isolated[uid], scan.poses[i], scan.K[i], scan.width, scan.height)[1]
            threshold = max(32, round(64 * scan.width * scan.height / (480 * 270)))
            for slot, count in _hidden(scan, i, depth, owner, solo, threshold):
                if slot in hosts:
                    yield hosts[slot], uid, i, count


def inspect_walls(state, seen):
    """Stable physical host ids, spatially separated citations, no scene-specific labels."""
    view = state["view"]
    hosts = {g["id"] for g in view.original["objects"] if g["role"] == "wall"}
    contacts = defaultdict(set)
    access = defaultdict(set)
    votes = defaultdict(dict)
    for hit in view.contacts["issues"]:
        if hit["kind"] == "wall" and hit["blocking"]:
            k = hit.get("source_wall", hit["b"]).split("/")[0]
            uid = hit["a"].split("/")[0]
            if k in hosts and uid in state["items"]:
                contacts[k].add(uid)
    for hit in view.fronts.get("issues", []):
        k = hit["wall"].split("/")[0]
        uid = hit["key"].split("/")[0]
        if k in hosts and uid in state["items"]:
            access[k].add(uid)
    for k, uid, i, count in _occluders(state, seen, hosts):
        votes[k, uid][i] = count
    obstructed = defaultdict(dict)
    for (key, uid), frames in votes.items():
        ranked = sorted(frames, key=lambda i: (-frames[i], i))
        pair = separated_pair(ranked, view.scan.eyes, 0.20)
        if pair:
            obstructed[key][uid] = dict(
                pair=pair, pixels=sum(frames.values()), by_frame=[[i, frames[i]] for i in ranked]
            )
    rows = []
    for key in sorted(contacts.keys() | access.keys() | obstructed.keys()):
        hidden = obstructed[key]
        members = sorted(contacts[key] | access[key] | hidden.keys())
        pairs = {}
        for uid in members:
            refs = state["items"][uid]["frames"]
            pair = state["rays"][uid]["cited_depth_pair"] or hidden.get(uid, {}).get("pair")
            if pair and set(refs) <= seen and set(pair) <= set(refs):
                pairs[uid] = pair
        frames = list(dict.fromkeys(i for uid in [*hidden, *members] for i in pairs.get(uid, [])))
        rows.append(
            dict(
                wall=key,
                members=members,
                contacts=sorted(contacts[key]),
                front=sorted(access[key]),
                hidden=hidden,
                pairs=pairs,
                frames=frames,
            )
        )
    return sorted(
        rows, key=lambda r: (-bool(r["hidden"]), -len(r["pairs"]), -len(r["members"]), r["wall"])
    )
