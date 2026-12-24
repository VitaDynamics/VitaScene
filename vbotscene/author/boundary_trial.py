"""Describe a possible return to an existing wall. Never install it on a draft."""

from .wall_review import _axis
from .wallgraph import _connections


def suggest(edge, walls, planes, labels):
    """Match geometry to a declared observation, with no generation from the slab alone."""
    if edge["kind"] != "candidate":
        return {}
    u = int(edge["axis"] == "y")
    n = 1 - u
    a, b = edge["span_m"]
    matches = [
        p
        for p in planes
        if p["axis"] == edge["axis"]
        and abs(p["start"][n] - edge["at_m"]) <= 0.135
        and min(p["end"][u], b) - max(p["start"][u], a) >= 0.8 * (b - a)
    ]
    if len(matches) != 1:
        return dict(trial="veto", reason="ambiguous_plane")
    p = matches[0]
    label = labels.get(p["id"], {})
    result = dict(
        plane=p["id"],
        plane_kind=label.get("kind", "unknown"),
        trial="veto",
        cited=sorted(
            set(label.get("frames", ()))
            & set(p.get("reference_frames", []) + p.get("alternate_frames", []))
        ),
    )
    if result["plane_kind"] != "wall":
        return dict(result, reason="check_class")
    a, b = max(a, p["start"][u]), min(b, p["end"][u])
    proposals = []
    for key, w in walls.items():
        if _axis(w) != u or key.split("/")[0] not in label.get("groups", ()):
            continue
        if w[5] - w[2] < 1.6 or not 0.04 <= w[n + 3] - w[n] <= 0.32:
            continue
        if min(abs(w[j] - p["start"][n]) for j in (n, n + 3)) > 0.02:
            continue
        # Transfer only thickness and height from a nearby observed segment.
        if max(w[u] - b, a - w[u + 3], 0) > 0.32:
            continue
        box = list(w[:6])
        box[u], box[u + 3] = a, b
        for part in walls.values():
            if any(min(box[i + 3], part[i + 3]) <= max(box[i], part[i]) for i in (n, 2)):
                continue
            if part[u] <= a < part[u + 3]:
                box[u] = max(box[u], part[u + 3])
            elif part[u] < b <= part[u + 3]:
                box[u + 3] = min(box[u + 3], part[u])
            elif a < part[u] < b:
                box[u + 3] = a
        if box[u + 3] - box[u] < 0.36 or _axis(box) != u:
            continue
        if _connections({**walls, "__probe__": box})["__probe__"]:
            proposals.append((key, box))
    if len(proposals) != 1:
        return dict(result, reason="no_unique_join")
    template, box = proposals[0]
    return dict(
        result,
        trial="review",
        template=template,
        box=box,
        reason="confirm_views" if len(result["cited"]) < 2 else "verify_geometry",
    )
