"""Allocate complete, in-scope RGB pairs to outstanding furniture questions."""

from collections import Counter
from itertools import combinations

import numpy as np

from .observation_coverage import BASELINE
from .structure_protocol import PHOTOS


def pairs(frames, eyes):
    return [
        (i, j)
        for i, j in combinations(frames, 2)
        if np.linalg.norm(eyes[i, :2] - eyes[j, :2]) >= BASELINE
    ]


def _fits(new, seen, photos):
    need = set(new) - seen
    return not need or len(seen) + len(need) <= photos


def alternate_context(rows, view, seen, *, photos=PHOTOS):
    """A visible hypothesis can be inspected without inventing a positive or a citation."""
    if view is None:
        return
    from .object_review import _evidence

    ev = _evidence(view)
    s = ev.scan
    minimum = max(32, round(64 * s.width * s.height / (480 * 270)))
    slots = {key: i for i, key in enumerate(ev.keys)}
    for uid, row in rows.items():
        if row["retired"] or any(_fits(p, seen, photos) for p in pairs(row["allowed"], s.eyes)):
            continue
        slot = slots.get(uid + "/items/0")
        if slot is None:
            continue
        item = row["item"]
        center = np.array(item["position"], dtype=float)
        center[2] += item["size"][2] / 2
        area, _, aligned = ev.counts[:, slot].T
        eligible = [
            i for i in sorted(seen) if area[i] >= minimum and np.linalg.norm(s.eyes[i] - center) <= 4.0
        ]
        options = pairs(eligible, s.eyes)
        if options:
            pair = max(
                options,
                key=lambda q: (
                    sum(aligned[i] >= area[i] * 0.60 for i in q),
                    len(set(q) & set(item["frames"])),
                    min(int(area[i]) for i in q),
                ),
            )
            row["context_pair"] = list(pair)
            row["allowed"] = list(dict.fromkeys([*pair, *row["allowed"]]))


def _constraints(last, rows):
    urgent = set(last["protected"])
    edges = []
    for issue in last["hard"]:
        if not isinstance(issue, dict):
            continue
        for hit in issue.get("hits", ()):
            urgent.add(hit.get("key", "").split("/")[0])
        for contact in issue.get("examples", ()):
            if isinstance(contact, dict) and contact.get("blocking", True):
                edges.append(tuple(contact.get(k, "").split("/")[0] for k in ("a", "b")))
    for e in (last.get("links") or {}).get("edges", ()):
        edges.append((e["source"], e["target"]))
    for uid, row in rows.items():
        for key in ("linked_table", "supports"):
            if key in row:
                edges.append((uid, row[key]))
    return urgent, {tuple(sorted([a, b])) for a, b in edges if a in rows and b in rows and a != b}


def _complete(options, selected):
    return {
        uid
        for uid, choices in options.items()
        if any(i in selected and j in selected for i, j in choices)
    }


def allocate(rows, eyes, seen, reserved, limit, last, history, *, photos=PHOTOS):
    """Keep reserved evidence. Greedily cover new endpoints per slot before alternate cameras."""
    frames = list(reserved)
    shown = Counter(uid for step in history for uid in step["targets"])
    urgent, links = _constraints(last, rows)
    all_pairs = {k: pairs(row["allowed"], eyes) for k, row in rows.items()}
    occupied = seen | set(frames)
    possible = {uid: [p for p in ps if _fits(p, occupied, photos)] for uid, ps in all_pairs.items()}
    # Preserve the prior camera order when every target already gets a real pair.
    initial = frames.copy()
    for extras in (False, True):
        for row in rows.values():
            for f in row["allowed"]:
                if len(initial) == limit:
                    break
                if not extras and len(set(initial).intersection(row["allowed"])) >= 2:
                    break
                if f not in initial and _fits([f], seen | set(initial), photos):
                    initial.append(f)
    if _complete(possible, set(initial)) == rows.keys():
        return initial, {}
    # Preserve full opposing pairs which already fit in the original panel.
    for row in rows.values():
        opposing = row["votes"].get("conflict_pair")
        if opposing and set(opposing) <= set(initial) and set(opposing) <= set(row["allowed"]):
            frames.extend(i for i in opposing if i not in frames)
    important = {
        uid: [
            set(pair)
            for pair in (
                r.get("confirm_pair"),
                r.get("inspect_pair"),
                r["votes"].get("conflict_pair"),
                r["votes"].get("positive_pair"),
                r.get("context_pair"),
            )
            if pair
        ]
        for uid, r in rows.items()
    }
    while len(frames) < limit:
        active = set(frames)
        covered = _complete(possible, active)
        candidates = {}
        for uid, choices in possible.items():
            if uid in covered:
                continue
            for pair in choices:
                extra = tuple(i for i in pair if i not in active)
                if len(extra) + len(frames) > limit or not _fits(extra, seen | active, photos):
                    continue
                key = frozenset(extra)
                if key in candidates:
                    continue
                selected = active | key
                unlocked = _complete(possible, selected) - covered
                visible = unlocked | covered
                together = sum(
                    a in visible and b in visible and (a in unlocked or b in unlocked) for a, b in links
                )
                fresh = sum(not shown[k] for k in unlocked)
                priority = len(unlocked) + fresh + len(unlocked & urgent) + together
                evidence = sum(any(p <= selected for p in important[k]) for k in unlocked)
                score = (
                    int(bool(unlocked & urgent)),
                    int(bool(fresh)),
                    priority / len(key),
                    len(unlocked & urgent),
                    together,
                    -len(key),
                    evidence,
                    -sum(shown[k] for k in unlocked),
                    -len(key - seen),
                )
                candidates[key] = score, extra
        if not candidates:
            break
        frames.extend(max(candidates.values(), key=lambda c: c[0])[1])

    covered = _complete(possible, set(frames))
    for k, row in rows.items():
        if k not in covered:
            continue
        for f in row["allowed"]:
            if len(frames) < limit and f not in frames and _fits([f], seen | set(frames), photos):
                frames.append(f)
    skipped = {}
    for uid in rows.keys() - covered:
        if not all_pairs[uid]:
            skipped[uid] = "baseline"
        elif not possible[uid] or not any(_fits(p, seen | set(frames), photos) for p in possible[uid]):
            skipped[uid] = "photo_budget"
        else:
            skipped[uid] = "panel_limit"
    return frames, dict(sorted(skipped.items()))
