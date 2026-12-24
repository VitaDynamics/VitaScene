"""Read-only accounting for observed surfaces. A missing match never establishes free space."""

from collections import Counter

import numpy as np

from .observation_coverage import AMBIGUOUS, CLASSES, TEMPLATE, UNMATCHED
from .spatial_observations import _MIN_SHARED


def _templates(result, ids):
    slots, counts = np.unique(result._owners[ids], return_counts=True)
    owners = Counter()
    for slot, count in zip(slots, counts, strict=True):
        if not 0 <= slot < len(result._keys):
            raise ValueError("Template cell without a component owner")
        owners[result._keys[slot].split("/")[0]] += int(count)
    return dict(sorted(owners.items()))


def _counts(result, previous, cells):
    """Compare fixed cells. A change of renderer slot or UID alone is not a lost surface."""
    ids = np.fromiter(cells, dtype=np.intp, count=len(cells))
    current = result._classes[ids]
    bins = np.bincount(current, minlength=len(CLASSES))
    row = {key: int(n) for key, n in zip(CLASSES, bins, strict=True)}
    row.update(
        cells=len(ids),
        templates=_templates(result, ids[current == TEMPLATE]),
        template_lost=None,
    )
    if previous is not None:
        lost = (previous._classes[ids] == TEMPLATE) & (current != TEMPLATE)
        row["template_lost"] = int(lost.sum())
        if lost.any():
            row["lost_templates"] = _templates(previous, ids[lost])
            row["lost_to"] = dict(Counter(CLASSES[i] for i in current[lost]))
    return row


def _focus(obs, aid, pair, target, seen):
    """Report only measured cells shared by this pair. Pixel boxes are half-open."""
    coverage = obs.coverage
    ids = sorted(target)
    xyz = coverage.centers[ids]
    center = xyz[np.square(xyz - np.median(xyz, axis=0)).sum(axis=1).argmin()]
    views = []
    for frame in pair:
        rows = obs.sample_indices(aid, frame)
        uv = coverage.uv[rows[np.isin(coverage.ids[rows], ids)]] * coverage.step
        pad = max(1, coverage.step // 2)
        lo = np.maximum(0, uv.min(axis=0) - pad)
        hi = np.minimum([obs.scan.width, obs.scan.height], uv.max(axis=0) + pad + 1)
        views.append(dict(frame=frame, opened=frame in seen, box=np.r_[lo, hi].tolist()))
    return dict(
        id=aid,
        cells=len(ids),
        center_m=center.round(4).tolist(),
        pair=list(pair),
        missing_frames=[i for i in pair if i not in seen],
        views=views,
    )


def _evidence(obs, aid, cells, pending, lost, seen):
    """Use previously visibility-tested pairs, never extrapolate to an entire planar patch."""
    frames = {}
    paired, opened = set(), set()
    best = best_open = None
    for pair in obs._pairs[aid]:
        i, j = pair
        for frame in pair:
            if frame not in frames:
                rows = obs.sample_indices(aid, frame)
                frames[frame] = cells.intersection(obs.coverage.ids[rows].tolist())
        shared = frames[i] & frames[j]
        if len(shared) < _MIN_SHARED:
            raise ValueError("Near pair does not cover its recorded anchor")
        paired.update(shared)
        new_views = int(i not in seen) + int(j not in seen)
        if not new_views:
            opened.update(shared)
        reverted = shared & lost
        unknown = shared & pending
        # The same near pair must witness the specific region worth revisiting.
        # A few isolated residuals on an otherwise explained face do not qualify.
        if len(reverted) >= _MIN_SHARED:
            reason, target = "template_lost", reverted
        elif len(unknown) >= max(_MIN_SHARED, 0.15 * len(shared)):
            reason, target = "unresolved", unknown
        else:
            continue
        score = (reason == "template_lost", len(target), -new_views)
        if best is None or score > best[0]:
            best = score, reason, pair, target
        if not new_views and (best_open is None or score > best_open[0]):
            best_open = score, reason, pair, target
    return paired, opened, best, best_open


def _candidates(options, obs, measure, previous, seen):
    candidates, covered = [], set()
    for aid, _, reason, pair, target in sorted(options, key=lambda x: x[1], reverse=True):
        if len(target - covered) < _MIN_SHARED:
            continue
        covered.update(target)
        row = _focus(obs, aid, pair, target, seen)
        row.update(reason=reason, **_counts(measure, previous, target))
        row["unresolved"] = row["unmatched"] + row["ambiguous"]
        candidates.append(row)
    return candidates


def _check_grid(grid, result):
    if (
        result._index is not grid._index
        or len(result._classes) != len(grid.centers)
        or len(result._owners) != len(grid.centers)
    ):
        raise ValueError("Use observations and measurements from the same fixed coverage grid")


def never_matched(obs, measure, history, seen):
    """Advisory only. Each target cell must be unclaimed in every compiled draft.

    Use an actual, already delivered pair seeing that shared subset. The pair
    may have been opened at different times. No future views are inferred.
    """
    grid = obs.coverage
    _check_grid(grid, measure)
    unknown = measure._classes == UNMATCHED
    for prior in history:
        _check_grid(grid, prior)
        unknown &= prior._classes == UNMATCHED
    seen = set(seen)
    options = []
    for aid in obs.records:
        ids = obs.indices[aid]
        target = set(ids[unknown[ids]].tolist())
        if len(target) < _MIN_SHARED or not obs.pair(aid, seen):
            continue
        *_, choice = _evidence(obs, aid, set(ids.tolist()), target, set(), seen)
        if choice:
            score, _, pair, shared = choice
            options.append((aid, score, "never_matched", pair, shared))
    return _candidates(options, obs, measure, None, seen)


def build(obs, measure, seen, previous=None, *, include_open=False):
    """Summarize the union of near-pair cells, with an optional earlier Result on the same grid.

    Anchor counts describe the entire measured patch. The nested paired counts
    restrict it to shared, independent near observations. Only that subset can
    generate review suggestions. Geometry matches cannot establish a semantic label.
    """
    grid = obs.coverage
    for result in (measure, previous):
        if result is not None:
            _check_grid(grid, result)
    pending = np.isin(measure._classes, (UNMATCHED, AMBIGUOUS))
    lost = None if previous is None else (previous._classes == TEMPLATE) & (measure._classes != TEMPLATE)
    seen = set(seen)
    anchors, options, ready = {}, [], []
    observed, paired, opened = set(), set(), set()
    for aid, rec in obs.records.items():
        ids = obs.indices[aid]
        cells = set(ids.tolist())
        shared, visible, choice, opened_choice = _evidence(
            obs,
            aid,
            cells,
            set(ids[pending[ids]].tolist()),
            set(ids[lost[ids]].tolist()) if lost is not None else set(),
            seen,
        )
        observed.update(cells)
        paired.update(shared)
        opened.update(visible)
        row = _counts(measure, previous, cells)
        near = _counts(measure, previous, shared)
        near["unresolved"] = near["unmatched"] + near["ambiguous"]
        row.update(
            status=rec["status"],
            pair=obs.pair(aid),
            opened_pair=obs.pair(aid, seen),
            opened_frames=[v["frame"] for v in rec["views"] if v["frame"] in seen],
            paired=near,
            opened_cells=len(visible),
            unpaired_cells=len(cells - shared),
        )
        anchors[aid] = row
        if choice:
            options.append((aid, *choice))
        if include_open and opened_choice:
            ready.append((aid, *opened_choice))
    candidates = _candidates(options, obs, measure, previous, seen)
    summary = _counts(measure, previous, paired)
    summary.update(
        scope="shared_near_cells",
        stable_cells=len(grid.centers),
        outside_anchors=len(grid.centers) - len(observed),
        anchors=len(anchors),
        paired=sum(bool(r["pair"]) for r in anchors.values()),
        opened_pairs=sum(bool(r["opened_pair"]) for r in anchors.values()),
        no_pair=sum(not r["pair"] for r in anchors.values()),
        anchor_cells=len(observed),
        unpaired_cells=len(observed - paired),
        opened_cells=len(opened),
        unresolved=summary["unmatched"] + summary["ambiguous"],
        candidates=len(candidates),
    )
    result = dict(summary=summary, anchors=anchors, candidates=candidates)
    if include_open:
        result["opened_candidates"] = _candidates(ready, obs, measure, previous, seen)
    return result
