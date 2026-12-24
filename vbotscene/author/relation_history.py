"""Track previously observed furniture pairings across drafts, without adjudicating identity."""

from collections import Counter

from ..facing import facing_items
from .item_surfaces import bounds
from .relations import seat_pairs


def _support_candidates(items, offers, boxes):
    """Same bottom-centre and top tolerance as scene_items._support, not proof of contact."""
    for uid, item in items.items():
        x, y, z = item["position"]
        mount = offers.get(item["asset"], {}).get("mounting", "any")
        if z <= 0.04 or mount not in ("any", "tabletop", "surface"):
            continue
        hosts = [
            key
            for key, (a, b, _, c, d, top) in boxes.items()
            if uid != key and abs(top - z) <= 0.04 and a <= x <= c and b <= y <= d
        ]
        if len(hosts) == 1:
            yield uid, hosts[0]


def snapshot(view, items, offers):
    """Capture only directed, unique, same-assembly candidates with two editable endpoints."""
    faces = list(facing_items(view.scene, view.assets))
    keys = {f"{uid}/items/0": uid for uid in items}
    roles = {keys[obj.key]: obj.kind for obj in faces if obj.key in keys}
    boxes = {uid: [float(x) for point in bounds(item) for x in point] for uid, item in items.items()}
    nodes = {
        uid: dict(
            assembly=item.get("assembly"),
            asset=item["asset"],
            role=roles.get(uid, "unknown"),
            box=boxes[uid],
        )
        for uid, item in items.items()
    }
    edges = []

    def add(kind, source, target):
        assembly = nodes[source]["assembly"]
        if assembly and assembly.strip() and assembly == nodes[target]["assembly"]:
            edges.append(dict(kind=kind, source=source, target=target, assembly=assembly))

    _, pairs = seat_pairs(view.scene, faces, unique_target=True)
    for seat, _, partner in pairs:
        if seat.key in keys and partner in keys:
            add("seat_target", keys[seat.key], keys[partner])
    for uid, host in _support_candidates(items, offers, boxes):
        add("supported_by", uid, host)
    return dict(items=nodes, edges=sorted(edges, key=lambda e: (e["kind"], e["source"])))


def pair_evidence(snapshot, observations, votes):
    """Check both endpoints against their own depth votes, independently of the pairing.

    Neither the assembly nor a valid relative pose can lend one item the other
    item's evidence. No extra views are opened and no coordinates are inferred.
    """
    pairs = {(e["source"], e["target"]): dict(geometry=e["kind"]) for e in snapshot["edges"]}
    nodes = snapshot["items"]
    for row in observations:
        a, b = row["uid"], row.get("target")
        if a in nodes and b in nodes:
            pairs.setdefault((a, b), {}).update(declared=row["relation"], check=row["link"])

    def endpoint(uid):
        v = votes.get(uid, {})
        return dict(
            uid=uid,
            near_pair=bool(v.get("positive_pair")),
            cited_pair=bool(v.get("cited_depth_pair")),
            severe=bool(v.get("severe")),
        )

    return [
        dict(**info, source=endpoint(a), target=endpoint(b)) for (a, b), info in sorted(pairs.items())
    ]


def contested(pairs, items, seen, previous=()):
    """Show the complete relationship for severe or contradictory cases, once per pose."""

    def priority(pair):
        return (
            -sum(pair[k]["severe"] for k in ("source", "target")),
            "declared" not in pair,
        )

    selected = []
    used = set()
    for pair in sorted(pairs, key=priority):
        if not (
            pair["source"]["severe"]
            or pair["target"]["severe"]
            or pair.get("check", "").startswith("check_")
        ):
            continue
        ids = {pair[k]["uid"] for k in ("source", "target")}
        if ids & used:
            continue
        hint = pair.copy()
        for role in ("source", "target"):
            member = pair[role]
            item = items[member["uid"]]
            hint[role] = dict(
                member,
                position=item["position"],
                size=item["size"],
                turn=item["turn"],
                asset=item["asset"],
                frames=[i for i in item["frames"] if i in seen],
            )
        if hint not in previous:
            selected.append(hint)
            used.update(ids)
        if len(selected) == 2:
            break
    return selected


def _same_slot(a, b):
    """Conservative candidate only. Similar seats/tables can change template in the same slot."""
    if a["assembly"] != b["assembly"]:
        return False
    if a["asset"] != b["asset"] and not (
        a["role"] == b["role"] and a["role"] in {"chair", "sofa", "table"}
    ):
        return False
    x, y = a["box"], b["box"]
    if abs(x[2] - y[2]) > 0.08:
        return False
    # Require substantial reciprocal overlap on every axis, including the height.
    return all(
        min(x[i + 3], y[i + 3]) - max(x[i], y[i]) >= 0.65 * max(x[i + 3] - x[i], y[i + 3] - y[i])
        for i in range(3)
    )


def _candidates(before, after):
    matches = [
        (a, b)
        for a in before.keys() - after.keys()
        for b in after.keys() - before.keys()
        if _same_slot(before[a], after[b])
    ]
    left = Counter(a for a, _ in matches)
    right = Counter(b for _, b in matches)
    return {a: b for a, b in matches if left[a] == right[b] == 1}


def _expanded_hosts(old, current):
    """Distinguish possible stack consolidation from disappearance; do not assign identity."""
    parents = {e["source"]: e["target"] for e in old["edges"] if e["kind"] == "supported_by"}
    previous = old["items"]
    result = {}
    for uid in parents.keys() - current.keys():
        host = parents[uid]
        visited = {uid}
        while host not in current and host in parents and host not in visited:
            visited.add(host)
            host = parents[host]
        if host not in current:
            continue
        base, now = previous[host], current[host]
        if base["asset"] != now["asset"] or base["assembly"] != now["assembly"]:
            continue
        x, y, z = previous[uid]["box"], now["box"], base["box"]
        if abs(y[2] - z[2]) > 0.04 or y[5] <= z[5] + 0.04:
            continue
        # The enlarged base must cover most of both original slots in all three axes.
        if all(
            min(y[i + 3], box[i + 3]) - max(y[i], box[i]) >= 0.8 * (box[i + 3] - box[i])
            for box in (x, z)
            for i in range(3)
        ):
            result[uid] = host
    return result


def compare(old_snapshot, new_snapshot):
    """Describe edge changes only. No inferred missing asset, automatic merge or blocker."""
    if old_snapshot is None:
        return []
    current = new_snapshot["items"]
    candidates = _candidates(old_snapshot["items"], current)
    remaining = {(e["kind"], e["source"]): e for e in new_snapshot["edges"]}
    expanded = _expanded_hosts(old_snapshot, current)
    changes = []
    for old in old_snapshot["edges"]:
        kind, source, target = old["kind"], old["source"], old["target"]
        key = kind, candidates.get(source, source)
        new = remaining.get(key)
        removed = [uid for uid in (source, target) if uid not in current]
        if new and new["target"] == target and not removed:
            remaining.pop(key)
            continue
        if new and new["target"] == candidates.get(target, target):
            status = "replacement_candidate"
        elif source not in current:
            # A nearby new seat with a different partner is a separate new edge.
            new = None
            status = "both_removed" if target not in current else "source_removed"
        elif new:
            status = "retargeted"
        else:
            status = "target_removed" if target not in current else "unpaired"
        if new:
            remaining.pop(key)
        change = dict(kind=kind, status=status, before=old, after=new, removed=removed)
        if hosts := {uid: expanded[uid] for uid in removed if uid in expanded}:
            change["expanded_hosts"] = hosts
        changes.append(change)
    for edge in remaining.values():
        changes.append(dict(kind=edge["kind"], status="added", before=None, after=edge, removed=[]))
    return changes
