"""Allow a local, image-confirmed revision of a structural host during furnishing.

The reviewed plan is immutable per version. A vocabulary match or a contact alone
cannot mutate a physical boundary. Recheck both the empty shell and its occupants.
"""

from copy import deepcopy

from .hybrid_evidence import separated_pair
from .structure_local import segment
from .structure_revise import evaluate, guard
from .structure_witness import Witness


def _host_notes(edges):
    """Bounded excerpts from the selected document only. Never authorize citations."""
    notes = [
        edge
        for edge in edges
        if edge["kind"] in {"wall", "low", "screen", "glass", "passage"}
        and edge.get("frames")
        and edge.get("note", "").strip()
    ]
    if not notes:
        return []
    # Share the character budget across hosts, independent of keywords or language.
    budget = min(120, 2400 // min(40, len(notes)))
    return [
        [e["id"], " ".join(e["note"].split())[:budget], list(dict.fromkeys(e["frames"]))[:4]]
        for e in notes[:40]
    ]


def placement_layout(doc, shell):
    """Use compiled, joined host extents. Holes and virtual boundaries have distinct semantics."""
    kinds = {e["id"]: e["kind"] for e in doc["edges"]}
    kinds.update({e["id"]: "lintel" for e in doc.get("lintels", [])})
    bounds = [
        [g["id"], kinds[g["id"]], *[round(c, 4) for c in b[:6]]]
        for g in shell["objects"]
        if g["role"] == "wall" and g["id"] in kinds
        for b in g["boxes"]
    ]
    return dict(
        hosts_id_kind_xyzXYZ=bounds,
        host_notes_inspect_only=_host_notes(doc["edges"]),
        boundary_observations=[
            dict(edge=e["id"], observation=e["note"][:300], inspect_only=e["frames"][:4])
            for e in doc["edges"]
            if e["kind"] == "unknown" and e.get("note") and e.get("frames")
        ][:8],
        virtual_id_kind_ab=[
            [e["id"], e["kind"], e["a"], e["b"]]
            for e in doc["edges"]
            if e["kind"] in {"open", "limit", "unknown"}
        ],
        openings=[
            {k: o[k] for k in ("wall", "kind", "center", "width", "axis", "height") if k in o}
            for o in shell["openings"]
        ],
    )


def paired_additions(pairs, seen, capacity):
    """Only spend a frame slot when doing so completes a pair in this context."""
    chosen = []
    opened = set(seen)
    for pair in pairs:
        if len(set(pair)) != 2:
            continue
        extra = [i for i in dict.fromkeys(pair) if i not in opened]
        if len(chosen) + len(extra) <= capacity:
            opened.update(extra)
            chosen.extend(extra)
    return chosen


def carry_labels(questions, previous):
    """IDs are rank-based and may change after a wall edit. Require identical evidence."""

    def key(q):
        return (
            q["edge_id"],
            q["axis"],
            q["at"],
            tuple(q["span"]),
            q["kind"],
            tuple(q["frames"]),
            tuple(q["z"]),
            q.get("trigger"),
        )

    votes = {key(q): q["prior_label"] for q in previous if "prior_label" in q}
    return [dict(q, prior_label=votes[key(q)]) if key(q) in votes else q for q in questions]


def section_options(doc, questions):
    """Give the editor local constraints, never fit dimensions from a semantic vote."""
    hosts = {e["id"]: e for e in doc["edges"]}
    height = doc.get("height", 2.7)
    candidates = []
    for q in questions:
        host = hosts.get(q["edge_id"])
        vote = q.get("prior_label")
        action = None
        top = height
        if host and host["kind"] == "wall":
            top = host.get("height", height)
            if vote == "glass" and q["z"][0] < top:
                action = "window"
            if vote == "low" and not host.get("holes"):
                action = "low"
        elif q["edge_id"] is None and vote == "lintel" and max(1.8, q["z"][0]) < height:
            action = "lintel"
        if action:
            candidates.append(
                dict(
                    action=action,
                    target=q["id"],
                    frames=q["frames"],
                    observed_z=q["z"],
                    host_top_m=top,
                    needs=["top"] if action == "low" else ["bottom", "top"],
                )
            )
    return candidates


def transfer_coverage(edge, items, uids, rays):
    """Fraction of host length occupied by co-located replacements with two cited first-hit views."""
    a, b = edge["a"], edge["b"]
    u = int(abs(a[1] - b[1]) > abs(a[0] - b[0]))
    lo, hi = sorted((a[u], b[u]))
    h = edge.get("height", 1.05)
    intervals = []
    for uid in uids:
        if uid not in items or not rays.get(uid, {}).get("cited_depth_pair"):
            continue
        item = items[uid]
        dims = item["size"][:2][::-1] if item["turn"] % 2 else item["size"][:2]
        p = item["position"]
        if abs(p[1 - u] - (a[1 - u] + b[1 - u]) * 0.5) > (dims[1 - u] + edge.get("thickness", 0.12)) / 2:
            continue
        if min(h, p[2] + item["size"][2]) - max(p[2], 0) < 0.70 * h:
            continue
        left, right = max(lo, p[u] - dims[u] / 2), min(hi, p[u] + dims[u] / 2)
        if right > left:
            intervals.append((left, right, uid))
    covered = 0.0
    end = lo
    for left, right, _ in sorted(intervals):
        covered += max(0.0, right - max(end, left))
        end = max(end, right)
    return covered / max(1e-6, hi - lo), sorted({uid for _, _, uid in intervals})


def conflicts(doc, view, items, rays):
    """Group every furniture/wall conflict by original structural host, before any display cap."""
    owners = {e["id"]: e for e in doc["edges"]}
    grouped = {}
    for issue in view.contacts["issues"]:
        if not issue["blocking"] or issue["kind"] != "wall":
            continue
        key = issue.get("source_wall", issue["b"]).split("/")[0]
        uid = issue["a"].split("/")[0]
        if key not in owners or uid not in items:
            continue
        e = owners[key]
        q = grouped.setdefault(
            key,
            dict(
                edge_id=key,
                kind=e["kind"],
                a=e["a"],
                b=e["b"],
                height=e.get("height", doc.get("height", 2.7)),
                item_ids=[],
                frames=[],
                structure_frames=e.get("frames", [])[:4],
                transfer=e["kind"] == "low" and not e.get("holes"),
            ),
        )
        if uid not in q["item_ids"]:
            q["item_ids"].append(uid)
            q["frames"] = list(dict.fromkeys(q["frames"] + items[uid]["frames"]))[:6]
    for key, q in grouped.items():
        if q["transfer"]:
            coverage, members = transfer_coverage(owners[key], items, q["item_ids"], rays)
            q.update(
                transfer=coverage >= 0.8, verified_fraction=round(coverage, 4), replacements=members
            )
    return sorted(grouped.values(), key=lambda q: (not q["transfer"], -len(q["item_ids"]), q["edge_id"]))


def revise_document(doc, change, conflicts, questions, items, opened, eyes):
    """Accept only the scope of a measured conflict. Never retarget a stale question."""
    action = change["action"]
    ids = set(change["frames"])
    if not ids <= opened or not separated_pair(sorted(ids), eyes, 0.20):
        raise ValueError("Inspect two separated original views before a boundary correction")
    d = deepcopy(doc)
    table = {e["id"]: e for e in d["edges"]}
    key = change["target"]
    frames = sorted(ids)
    if action == "transfer":
        q = next((q for q in conflicts if q["edge_id"] == key and q["transfer"]), None)
        if not q or key not in table or table[key]["kind"] != "low" or table[key].get("holes"):
            raise ValueError("Only an uncut low host overlapping an identified item can transfer")
        objects = q["replacements"]
        if (
            not objects
            or not set(objects) <= items.keys()
            or any(
                not separated_pair(sorted(ids & set(items[uid]["frames"])), eyes, 0.20)
                for uid in objects
            )
        ):
            raise ValueError("Each replacement must cite two opened views of the same conflict")
        # Keep the host as an auditable virtual boundary, never duplicate its physical volume.
        e = table[key]
        e.update(kind="unknown", transferred_to=list(objects), frames=frames)
        return d
    q = next((q for q in questions if q["id"] == key), None)
    if q is None or not set(q["frames"]) <= ids:
        raise ValueError("Use a current section ID and its opened supporting pair")
    if (
        action == "window"
        and "glass" not in q["options"]
        or action != "window"
        and action not in q["options"]
    ):
        raise ValueError("Requested action has no supporting section hypothesis")
    span = q["span"]
    if action == "lintel":
        lower = change.get("bottom", 0)
        top = change.get("top", 0)
        if (
            q["edge_id"]
            or lower < 1.8
            or lower >= top
            or lower > max(q["z"])
            or top < min(q["z"])
            or top > d.get("height", 2.7)
        ):
            raise ValueError(
                "A measured unhosted overhead member requires bottom and top within the storey"
            )
        a, b = segment(int(q["axis"] == "y"), q["at"], span)
        d.setdefault("lintels", []).append(
            dict(id="head_" + q["id"], a=a, b=b, bottom=lower, height=top, frames=frames)
        )
        return d
    host = table.get(q["edge_id"])
    if not host or host["kind"] != "wall":
        raise ValueError("Requires an existing opaque host")
    u = int(q["axis"] == "y")
    ends = sorted([host["a"][u], host["b"][u]])
    if span[0] < ends[0] - 0.01 or span[1] > ends[1] + 0.01 or abs(host["a"][1 - u] - q["at"]) > 0.02:
        raise ValueError("Host moved. Review the current section first.")
    top = host.get("height", d.get("height", 2.7))
    if action == "window":
        sill = change.get("bottom", -1)
        head = change.get("top", 0)
        if not 0 <= sill < head <= top or min(q["z"]) > head or max(q["z"]) < sill:
            raise ValueError("Supply a measured sill and head intersecting the section")
        host.setdefault("holes", []).append(
            dict(kind="window", span=list(span), sill=sill, top=head, frames=frames)
        )
    elif action == "low":
        h = change.get("top", 0)
        if host.get("holes") or not 0.05 <= h < top or h > max(q["z"]):
            raise ValueError("Cannot lower an opening host or use an unsupported height")
        # Do not lower the rest of a long wall when only one interval is contradicted.
        for k, (lo, hi) in enumerate(((ends[0], span[0]), (span[1], ends[1]))):
            if hi - lo < 0.02:
                continue
            a, b = segment(u, q["at"], [lo, hi])
            d["edges"].append({**host, "id": host["id"] + "_return_" + str(k), "a": a, "b": b})
        host["a"], host["b"] = segment(u, q["at"], span)
        host.update(kind="low", height=h, frames=frames)
        for e in d["edges"]:
            if e is host or e["id"].startswith(host["id"] + "_return_"):
                for f in ["start_node", "end_node", "run", "plane"]:
                    e.pop(f, None)
    else:
        raise ValueError("Unsupported boundary change")
    return d


def guarded_shell(survey, parent, candidate):
    witness = Witness(survey)
    before = evaluate(survey, witness, parent)
    after = evaluate(survey, witness, candidate, before)
    result = guard(before, after, "object_review")
    if before["detail"]["regions"] != after["detail"]["regions"]:
        result["violations"].append("regions")
    if after["detail"]["blockers"]:
        result["violations"].append("structural_blockers")
    if result["violations"]:
        raise ValueError("Boundary unchanged. " + ", ".join(result["violations"]))
    return after["scene"]
