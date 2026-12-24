"""Shortlist unresolved near observations without spending additional RGB slots."""

import numpy as np

from .item_surfaces import bounds
from .object_witness import _visible_in


def _distance(point, edge):
    a, b = np.asarray([edge["a"], edge["b"]], float)
    v = b - a
    closest = a + v * np.clip((point[:2] - a) @ v / max(v @ v, 1.0e-9), 0.0, 1.0)
    return float(np.linalg.norm(point[:2] - closest))


def _context(row, edges, envelopes):
    p = np.asarray(row["center_m"])
    inside = sorted(
        k for k, (a, b) in envelopes.items() if np.all(p >= a - 0.05) and np.all(p <= b + 0.05)
    )
    close = [(_distance(p, e), e) for e in edges if "a" in e and "b" in e]
    hosts = [
        e["id"]
        for d, e in close
        if e["kind"] not in ("unknown", "open", "limit")
        and d <= 0.12 + 0.5 * e.get("thickness", 0.12)
        and p[2] <= e.get("height", 2.7) + 0.1
    ]
    unknown = [e["id"] for d, e in close if d <= 0.45 and e["kind"] == "unknown"]
    return dict(inside=inside[:4], near_host=hosts[:3], near_unknown=unknown[:3])


def _novelty(row, prior_checks, seen):
    """Cool repeated questions about the same place while allowing new evidence immediately."""
    for age, checks in enumerate(reversed(prior_checks), 1):
        for old in checks:
            if old["id"] != row["id"] or old["reason"] == "template_lost":
                continue
            if np.linalg.norm(np.subtract(old["center_m"], row["center_m"])) >= 0.60:
                continue
            if old["missing_frames"] and set(row["pair"]) <= seen:
                return 1.0
            if set(old["pair"]) != set(row["pair"]) and row["cells"] > old["cells"]:
                return 1.0
            # Use the earlier count as an upper bound on repeated evidence.
            # Half the discount expires over ten edits (one normal session budget).
            repeated = min(1.0, old["cells"] / row["cells"])
            return 1.0 - repeated * 2 ** (-age / 10)
    return 1.0


def choose(ledger, doc, items, seen, remaining, history=(), *, prior_checks=None, persistent=None):
    """Share two slots between losses and omissions, keeping the same joint photo budget.

    The main editor can supply earlier check lists in order and the current prefix's
    never_matched candidates. Independent reviews leave these arguments unset.
    """
    rows = {r["id"]: r for r in ledger["candidates"] if len(set(r["pair"]) - seen) <= remaining}
    rows.update((r["id"], r) for r in ledger.get("opened_candidates", ()) if set(r["pair"]) <= seen)
    if persistent is not None:
        for row in persistent:
            current = rows.get(row["id"])
            if current and current["reason"] == "template_lost":
                continue
            if row["reason"] == "never_matched" and set(row["pair"]) <= seen:
                rows[row["id"]] = row
    envelopes = {k: bounds(v) for k, v in items.items()}
    candidates = []
    for row in rows.values():
        ctx = _context(row, doc["edges"], envelopes)
        p = np.asarray(row["center_m"])
        loss = row["reason"] == "template_lost"
        score = float(row["cells"])
        if not loss:
            # A dense plane can be a wall, floor or part of an existing item.
            if ctx["near_host"]:
                score *= 0.25
            if ctx["inside"]:
                score *= 0.4
            if p[2] < 0.16 or p[2] > 2.25:
                score *= 0.3
            if persistent is not None and row["reason"] != "never_matched":
                score *= 0.5
        if not loss and prior_checks is not None:
            score *= _novelty(row, prior_checks, seen)
        elif row["id"] in history:
            score *= 0.4
        if not set(row["pair"]).issubset(seen):
            score *= 0.6
        missing = [i for i in row["pair"] if i not in seen]
        views = [dict(v, opened=v["frame"] in seen) for v in row["views"]]
        candidates.append((loss, score, dict(row, **ctx, views=views, missing_frames=missing)))

    def priority(candidate):
        loss, score, row = candidate
        # A large unopened face must not monopolise the omission slot while
        # there are actionable pairs in the conversation. Losses stay first.
        wait = prior_checks is not None and not loss and bool(row["missing_frames"])
        return not loss, wait, -score, row["id"]

    candidates.sort(key=priority)
    selected = []
    required = set()

    def append(row):
        missing = required.union(row["missing_frames"])
        if len(missing) > remaining or any(
            np.linalg.norm(np.subtract(row["center_m"], other["center_m"])) < 0.60 for other in selected
        ):
            return False
        selected.append(row)
        required.update(missing)
        return True

    for loss in (True, False):
        for prev, _, row in candidates:
            if prev == loss and append(row):
                break
    for _, _, row in candidates:
        if len(selected) >= 2:
            break
        append(row)
    return selected


def mark(obs, row, seen):
    """Project a measured sample shared by the two already delivered photos, not a box centre."""
    i, j = row["pair"]
    if not {i, j}.issubset(seen):
        return None
    grid = obs.coverage
    samples = obs.sample_indices(row["id"], i)
    # The centre is an actual shared cell. Other parts of the anchor may be explained.
    distances = np.linalg.norm(grid.centers[grid.ids[samples]] - row["center_m"], axis=1)
    samples = samples[distances < 0.001]
    if not len(samples):
        return None
    xyz = grid.points[samples]
    good, uv = _visible_in(obs.scan, j, xyz)
    if not len(good):
        return None
    pick = np.linalg.norm(xyz[good] - row["center_m"], axis=1).argmin()
    sample = samples[good[pick]]
    return dict(
        frames=[i, j],
        pixels=[(grid.uv[sample] * grid.step).tolist(), uv[pick].tolist()],
        xyz=grid.points[sample].round(4).tolist(),
    )
