"""Resolve coincident structural solids on a copy of the submitted layout.

Only shared volumes, frame rebates, small terminal returns and small overhangs
of matched closed leaves are resolved here. A wall through a door centre, a
second wall layer or an ambiguous leaf must survive for the blocking audit.
"""

EPS = 1e-6


def _subtract(box, cut):
    """Partition A minus B into at most six disjoint rectangular solids."""
    b = box.copy()
    if any(min(b[j + 3], cut[j + 3]) - max(b[j], cut[j]) <= 1e-6 for j in range(3)):
        return [box]
    out = []
    for j in range(3):
        if cut[j] > b[j] + 1e-6:
            side = b.copy()
            side[j + 3] = cut[j]
            out.append(side)
            b[j] = cut[j]
        if cut[j + 3] < b[j + 3] - 1e-6:
            side = b.copy()
            side[j] = cut[j + 3]
            out.append(side)
            b[j + 3] = cut[j + 3]
    return out


def _overlap(a, b):
    return all(min(a[i + 3], b[i + 3]) > max(a[i], b[i]) + EPS for i in range(3))


def _without(box, occupied):
    parts = [box]
    for solid in occupied:
        if _overlap(box, solid):
            parts = [piece for b in parts for piece in _subtract(b, solid)]
            if not parts:
                break
    return parts


def _fit_leaves(groups, doors):
    """Trim a closed leaf only when a single matching jamb pair identifies it."""
    edits = []
    for g in groups:
        if g["role"] != "door":
            continue
        for j, b in enumerate(g.get("boxes", ())):
            u = int(b[4] - b[1] > b[3] - b[0])
            n = 1 - u
            matches = []
            for i, axis, cut in doors:
                if u != axis or not _overlap(b, cut):
                    continue
                if b[n] < cut[n] - EPS or b[n + 3] > cut[n + 3] + EPS:
                    continue
                # No more than 3 cm of joinery tolerance, at most 4% of clear width.
                tol = min(0.03, 0.04 * (cut[u + 3] - cut[u]))
                if all(abs(b[k] - cut[k]) <= tol + EPS for k in (u, u + 3, 2, 5)):
                    matches.append((i, cut))
            if len(matches) == 1:
                i, cut = matches[0]
                before = b[:6]
                for k in (u, 2):
                    b[k] = max(b[k], cut[k])
                    b[k + 3] = min(b[k + 3], cut[k + 3])
                if before != b[:6]:
                    edits.append(
                        dict(leaf=f"{g['id']}/boxes/{j}", opening=i, before=before, after=b[:6])
                    )
    return edits


def _jamb_return(b, cut, u):
    """Only the tip of a transverse wall touching the edge of the clear width."""
    if not _overlap(b, cut):
        return False
    n = 1 - u
    thickness = b[u + 3] - b[u]
    length = b[n + 3] - b[n]
    if length < 1.5 * thickness or thickness > 0.45:
        return False
    # The wall ends in the opening slab. Never sever a wall running through it.
    terminal = b[n] < cut[n] + EPS and b[n + 3] <= cut[n + 3] + EPS
    terminal |= b[n] >= cut[n] - EPS and b[n + 3] > cut[n + 3] - EPS
    if not terminal:
        return False
    limit = min(thickness / 2, 0.2 * (cut[u + 3] - cut[u])) + EPS
    left = b[u] <= cut[u] + EPS and b[u + 3] - cut[u] <= limit
    right = b[u + 3] >= cut[u + 3] - EPS and cut[u + 3] - b[u] <= limit
    return left or right


def join_solids(groups, openings, cuts, fragments, trims, sources, report, floor_at):
    """Partition wall junctions once, retaining the original group and box index."""
    doors = [
        (i, int(op["axis"] == "y"), cuts[i]) for i, op in enumerate(openings) if op["kind"] == "door"
    ]
    portals = [
        (i, int(op["axis"] == "y"), cuts[i])
        for i, op in enumerate(openings)
        if op["kind"] in ("door", "passage")
    ]
    leaf_edits = _fit_leaves(groups, doors)
    # Adjacent doors can share one post. A casing never owns the neighbouring
    # clear opening. Keep indices aligned when a bar is split into several solids.
    bars, owners, frames = [], [], []
    for b, i in zip(trims, sources, strict=True):
        if openings[i]["kind"] == "door":
            avoid = [c for j, _, c in portals if i != j]
            parts = _without(b, [*avoid, *frames])
            frames.extend(parts)
        else:
            parts = [b]
        bars.extend(parts)
        owners.extend([i] * len(parts))
    trims[:] = bars
    sources[:] = owners

    def order(record):
        key, j, b = record
        # Preserve the taller cut at split levels. Prefer the uninterrupted
        # run at a T junction, using the source ID as a stable tie breaker.
        x, y = b[3] - b[0], b[4] - b[1]
        return (-floor_at(b), -max(x, y), -x * y * (b[5] - b[2]), key, j)

    original = {g["id"]: g.get("boxes", ()) for g in groups if g["role"] == "wall"}
    records = [
        (key, j, box) for key, spans in fragments.items() for j, span in enumerate(spans) for box in span
    ]
    occupied, returns = [], []
    result = {key: [[] for _ in spans] for key, spans in fragments.items()}
    junctions = rebates = 0
    for key, j, box in sorted(records, key=order):
        edges = []
        for i, u, cut in portals:
            if _overlap(box, cut) and _jamb_return(original[key][j], cut, u):
                edges.append(cut)
                returns.append(dict(wall=f"{key}/boxes/{j}", opening=i))
        # Replace the volume embedded in a wall by the visible door casing.
        # This preserves the union, including the lintel and both side posts.
        rebates += any(_overlap(box, t) for t in frames)
        parts = _without(box, [*edges, *frames])
        for part in parts:
            pieces = _without(part, occupied)
            junctions += pieces != [part]
            result[key][j].extend(pieces)
        # The complete previous union can be used as cutter, without scanning
        # the (potentially far more numerous) already partitioned pieces.
        occupied.extend(parts)
    fragments.update(result)
    if report is not None:
        report.update(
            junctions=junctions, rebated_pieces=rebates, returns=returns, fitted_leaves=leaf_edits
        )
