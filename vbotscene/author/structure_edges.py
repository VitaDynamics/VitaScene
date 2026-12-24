"""Deterministic free-space contour audit. Room boundary incidence in the uncut floor plan."""

from collections import Counter, defaultdict

EPS = 1e-6
ROLES = ("host", "portal", "divider", "unknown")


def edges(room):
    # Direction is the outward normal of an indoor tile. Cancel all internal splits.
    groups = defaultdict(Counter)
    for rect in room["rectangles_xy"]:
        r = [round(t, 7) for t in rect]
        for u in (0, 1):
            n = 1 - u
            for end, sign in [(n, -1), (n + 2, 1)]:
                row = groups[u, r[end]]
                row[r[u]] += sign
                row[r[u + 2]] -= sign
    for (u, z), row in sorted(groups.items()):
        score = 0
        start = 0.0
        for t, f in sorted(row.items()):
            if score and t - start > EPS:
                yield u, z, score, start, t
            score += f
            assert abs(score) <= 1
            start = t
        assert not score


def parts(level):
    for op in level["openings"]:
        if op["hosted"]:
            raw = op.get("numeric_bounds", op["bounds"])
            yield "portal", op.get("plan_bridge", {}).get("barrier_bounds", raw)
    for d in level.get("boundary_parts", []):
        yield "divider", d["bounds"]
    for w in level["walls"]:
        yield "host", w


def label(edge, items):
    u, z, normal, x, y = edge
    n = 1 - u
    span = {x, y}
    matches = []
    for kind, b in items:
        if b[n] - EPS <= z <= b[n + 2] + EPS and (b[n + 2] - z if normal == 1 else z - b[n]) > EPS:
            a, c = max(x, b[u]), min(y, b[u + 2])
            if c - a > EPS:
                matches.append((kind, a, c))
                span.update((a, c))
    cuts = sorted(span)
    for a, c in zip(cuts, cuts[1:], strict=False):
        tag = next((k for k, lo, h in matches if lo < (a + c) / 2 < h), "unknown")
        yield dict(u=u, at=z, normal=normal, lo=a, hi=c, role=tag)


def inspect(rooms):
    lines = []
    meters = Counter()
    for level in rooms["levels"]:
        items = list(parts(level))
        for room in level["spaces"]:
            for edge in edges(room):
                for s in label(edge, items):
                    s.update(space=room["id"], level=level["level"])
                    meters[s["role"]] += s["hi"] - s["lo"]
                    if (
                        lines
                        and all(
                            lines[-1][k] == s[k] for k in ("u", "at", "normal", "role", "space", "level")
                        )
                        and abs(lines[-1]["hi"] - s["lo"]) < EPS
                    ):
                        lines[-1]["hi"] = s["hi"]
                    else:
                        lines.append(s)
    return dict(
        meters={k: round(meters[k], 5) for k in ROLES},
        total=round(sum(meters.values()), 5),
        longest_unknown=round(
            max((s["hi"] - s["lo"] for s in lines if s["role"] == "unknown"), default=0),
            5,
        ),
        lines=lines,
    )
