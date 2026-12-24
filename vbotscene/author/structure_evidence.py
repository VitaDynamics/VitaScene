"""Evidence attached to real geometry, independent of the tool's confidence claim.

Blind returns are legal. Only positive contradictory observations veto a prior.
The sampling grid is diagnostic, never a builder or a navigation certificate.
"""

from collections import Counter
from hashlib import sha256
from json import dumps
from math import ceil

import numpy as np

from .structure_observations import ground_support, patches
from .wall_profile import sample

TIERS = ("inferred", "partial", "observed")
VIRTUAL = {"open", "limit", "unknown"}


def _signature(kind, data):
    return sha256(dumps([kind, data], sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _parts(doc):
    for e in doc["edges"]:
        if e["kind"] in VIRTUAL:
            continue
        info = {k: v for k, v in e.items() if k != "note"}
        yield "edges", _signature(doc.get("height", 2.7), info), e, e.get("evidence")
    # Bind claims by rectangle, even if a deterministic wall operation later
    # replaces a strip or changes the order of the floor list.
    tags = doc.get("floor_evidence", [])
    binding = doc.get("_floor_binding", doc["floors"])
    by_rect = dict(zip(map(tuple, binding), tags, strict=False))
    for i, r in enumerate(doc["floors"]):
        tag = by_rect.get(tuple(r))
        yield "floors", _signature("floor", [r, tag]), {"id": f"floor_{i}", "rect": r}, tag


def _grid(a, b, pitch, maximum):
    n = min(maximum, max(1, ceil(abs(b - a) / pitch)))
    return a + (np.arange(n) + 0.5) * (b - a) / n


def _probes(row, height):
    if "rect" in row:
        a, b, x, y = row["rect"]
        xx, yy = np.meshgrid(_grid(a, x, 0.30, 36), _grid(b, y, 0.30, 36))
        return np.stack((xx, yy, np.zeros_like(xx)), -1), 2, np.ones_like(xx, bool)
    a, b = np.array(row["a"]), np.array(row["b"])
    u = int(abs(b[1] - a[1]) > abs(b[0] - a[0]))
    lo, hi = sorted((a[u], b[u]))
    h = row.get("height", 1.05 if row["kind"] == "low" else height)
    s, z = np.meshgrid(_grid(lo, hi, 0.18, 100), _grid(0, h, 0.36, 9))
    q = np.empty((*s.shape, 3))
    q[..., u], q[..., 1 - u], q[..., 2] = s, (a[1 - u] + b[1 - u]) / 2, z
    valid = np.ones_like(s, bool)
    for cut in row.get("holes", []):
        start, stop = sorted(cut["span"])
        base = cut.get("sill", 0.85 if cut["kind"] == "window" else 0)
        top = cut.get("top", h if cut["kind"] in ("glass", "glazing") else min(2.1, h))
        valid &= ~((s >= start - 0.05) & (s <= stop + 0.05) & (z >= base - 0.05) & (z <= top + 0.05))
    if row["kind"] == "passage":
        valid &= z > row.get("top", 2.1)
    return q, 1 - u, valid


def _measure(survey, batch, height):
    grids = [_probes(row, height) for _, row in batch]
    xyz = np.vstack([q.reshape(-1, 3) for q, _, _ in grids])
    owners = np.repeat(np.arange(len(batch)), [mask.size for _, _, mask in grids])
    normals = np.array([n for _, n, _ in grids])[owners]
    (hits, through), _ = sample(survey.static, xyz, normals, owners, len(batch))
    offset = 0
    for (key, row), (points, normal, valid) in zip(batch, grids, strict=True):
        sl = slice(offset, offset + valid.size)
        offset += valid.size
        matched = hits[sl].reshape(valid.shape) & valid
        clear = through[sl].reshape(valid.shape) & valid
        # Several *adjacent* through probes, each already confirmed by three
        # independent near camera cells. A lone bad pixel cannot veto a corner.
        window = clear[1:, 1:] & clear[:-1, 1:] & clear[1:, :-1] & clear[:-1, :-1]
        witness = None
        if window.any() and row.get("kind", "floor") in ("wall", "low", "floor"):
            y, x = np.argwhere(window)[0]
            witness = points[y : y + 2, x : x + 2].mean((0, 1)).round(3).tolist()
        extra = {}
        if "rect" in row:
            extra = ground_support(survey, row["rect"], valid.shape)
        elif row["kind"] in ("wall", "low"):
            if witness is not None:
                extra["intervals"] = patches(survey.static, points, clear, 1 - normal)
            elif clear.any():
                # A single column cannot veto the edge. It can guide a bounded
                # second pass if a room on the other side has no access.
                j = int(clear.sum(0).argmax())
                extra["probe_at_m"] = round(float(points[0, j, 1 - normal]), 4)
        yield (
            key,
            dict(
                probes=int(valid.sum()),
                hit=int(matched.sum()),
                through=int(clear.sum()),
                contradiction=witness,
                **extra,
            ),
        )


def _tier(row, declared, votes):
    # A visual citation alone cannot turn a guessed return into a measured wall.
    clear = votes["hit"] >= 0.50 * votes["probes"] and votes["hit"] >= 2
    if "rect" in row:
        clear |= votes.get("ground_cells", 0) >= 4 and votes.get("ground_fraction", 0) >= 0.50
    visual = len(set(row.get("frames", [])))
    if clear and not votes["contradiction"] and (visual >= 2 or "rect" in row):
        level = 2
    elif votes["hit"] or visual or votes.get("ground_cells", 0) >= 3:
        level = 1
    else:
        level = 0
    if declared:
        level = min(level, TIERS.index(declared))
    return TIERS[level]


def _ledger(doc, measurements):
    result = {"edges": [], "floors": []}
    for group, key, row, declared in _parts(doc):
        values = measurements.get(key)
        # A stale grade must not be reused for moved or split geometry.
        grade = _tier(row, declared, values) if values else "inferred"
        record = dict(
            id=row["id"],
            evidence=grade,
            declared=declared,
            **{k: row[k] for k in ("a", "b", "rect", "kind", "frames") if k in row},
        )
        if values:
            record.update(values)
        else:
            record["pending_recheck"] = True
        result[group].append(record)
    return result


def attach(doc, scene):
    """Pure compilation and export must work without access to the source scan."""
    if "support_review" in doc:
        scene["structure_evidence"] = _ledger(doc, doc["support_review"])


def review(survey, doc, scene):
    """Recheck a private proposal. The cache is isolated to this calibrated survey."""
    if not hasattr(survey.static, "poses"):
        return
    cache = getattr(survey, "_structure_probes", None)
    if cache is None:
        cache = survey._structure_probes = {}
    parts = {key: row for _, key, row, _ in _parts(doc)}
    new = [(key, row) for key, row in parts.items() if key not in cache]
    for start in range(0, len(new), 24):
        cache.update(_measure(survey, new[start : start + 24], doc.get("height", 2.7)))
    doc["support_review"] = {key: cache[key] for key in parts}
    attach(doc, scene)


def conflicts(ledger, *, blocking_only=True):
    for group in ("edges", "floors"):
        for row in ledger[group]:
            if row.get("contradiction") is None:
                continue
            # An interior glass or door not yet cut into a well supported long
            # wall can also explain local through rays. Flag the interval to the model
            # instead of throwing out the entire host. Existing path and
            # opening checks remain independent of this vote.
            wall = group == "edges"
            veto = row["evidence"] == "inferred" or not wall or row["through"] > row["hit"]
            intervals = row.get("intervals", [])
            # A strong, continuous low-to-high contradiction merits repair
            # even if the rest of a long wall has ample support. A narrow
            # slit or an upper-only window remains an inspection lead.
            if (
                wall
                and row.get("kind") == "wall"
                and any(
                    len(p["frames"]) >= 2
                    and p["span_m"][1] - p["span_m"][0] >= 0.36
                    and p["height_m"][0] <= 0.55
                    and p["height_m"][1] >= 1.45
                    and p["through"] >= 12
                    for p in intervals
                )
            ):
                veto = True
            if blocking_only and not veto:
                continue
            yield dict(
                test="counterevidence",
                key=row["id"],
                xyz=row["contradiction"],
                blocking=veto,
                through=row["through"],
                matched=row["hit"],
                **({"intervals": intervals} if intervals else {}),
                reason="Near rays cross this patch. Check opening, glass or drop. Ray spans are not door widths.",
                next="inspect_structure at these frames, then revise_structure on this interval only."
                if wall
                else "revise_structure: trim this floor patch around the measured drop.",
            )


def summary(ledger):
    return {k: dict(Counter(r["evidence"] for r in rows)) for k, rows in ledger.items()}
