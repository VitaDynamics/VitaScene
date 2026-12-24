"""Revisit uncertain identities without inheriting their rejected geometry."""

from itertools import combinations

import numpy as np

from .item_surfaces import bounds
from .observation_coverage import BASELINE, PITCH, TOL, UNMATCHED, _glass
from .spatial_observations import CONTEXT_M

PART_MODES = ("parts", "repair")
MODES = ("off", "retired", "early", *PART_MODES)


def _unexplained(grid, result, panes, seen, item):
    """Find directly observed residuals, not projected samples from the old mesh."""
    lo, hi = bounds(item)
    for f in sorted(seen):
        eye = grid.scan.eyes[f]
        if np.linalg.norm(eye - np.clip(eye, lo - TOL, hi + TOL)) > CONTEXT_M:
            continue
        span = grid.slices[f]
        points = grid.points[span]
        mask = ((points >= lo - TOL) & (points <= hi + TOL)).all(axis=1)
        mask &= (points[:, 2] > 0.12) & (result._classes[grid.ids[span]] == UNMATCHED)
        mask &= result._matched_rays[span] < 0
        ids = span.start + np.flatnonzero(mask)
        ids = ids[np.linalg.norm(grid.points[ids] - eye, axis=1) <= CONTEXT_M]
        if len(ids) and panes:
            ids = ids[~_glass(eye, grid.points[ids], panes)]
        cells, first = np.unique(grid.ids[ids], return_index=True)
        if len(cells) >= 3:
            yield f, dict(zip(cells, ids[first], strict=True))


def _patch(grid, cells):
    """Use a measured cell with at least two adjacent shared cells, never a box centre."""
    ids = np.array(sorted(cells))
    positions = grid.centers[ids]
    center = np.median(positions, axis=0)
    for k in np.argsort(np.linalg.norm(positions - center, axis=1), kind="stable"):
        near = np.max(np.abs(positions - positions[k]), axis=1) <= PITCH + 1e-6
        if near.sum() >= 3:
            return ids[k]
    return None


def _lead(grid, result, panes, seen, item):
    cited = set(item["frames"]) & seen
    if not cited:
        return
    views = dict(_unexplained(grid, result, panes, seen, item))
    pairs = []
    for a, b in combinations(views, 2):
        refs = len(cited.intersection((a, b)))
        if not refs or np.linalg.norm(grid.scan.eyes[a, :2] - grid.scan.eyes[b, :2]) < BASELINE:
            continue
        common = views[a].keys() & views[b].keys()
        if len(common) >= 3:
            pairs.append((-refs, -len(common), a, b))
    for neg_refs, neg_count, a, b in sorted(pairs):
        cell = _patch(grid, views[a].keys() & views[b].keys())
        if cell is None:
            continue
        samples = []
        for f in (a, b):
            ray = views[f][cell]
            samples.append(
                dict(
                    frame=int(f),
                    uv=(grid.uv[ray] * grid.step).tolist(),
                    xyz_m=grid.points[ray].round(3).tolist(),
                )
            )
        return (neg_refs, neg_count), dict(samples=samples, shared_unmatched_cells=-neg_count)


def _panes(scene):
    openings = scene.get("openings", ())
    yield from (o for o in openings if o["kind"] in {"glazing", "window"})
    # A glazed leaf is still a door. Trace its inset pane, not the entire doorway.
    for group in scene.get("objects", ()):
        if group.get("role") != "glass" or not group.get("opening_indices"):
            continue
        for i, box in zip(group["opening_indices"], group["boxes"], strict=True):
            if i is None or openings[i].get("leaf") != "closed_glass":
                continue
            axis = openings[i]["axis"]
            u = int(axis == "y")
            center = [(box[j] + box[j + 3]) * 0.5 for j in (0, 1)] + [box[2]]
            yield dict(axis=axis, center=center, width=box[u + 3] - box[u], height=box[5] - box[2])


def _contested(previous, current):
    # A failed fit is a reason to inspect the neighborhood, never to discard the item.
    return (
        bool(previous and current)
        and (previous["severe"] or current["severe"])
        and all(
            v["severe"] or not (v["positive_pair"] or v["cited_depth_pair"]) for v in (previous, current)
        )
    )


def question(grid, result, scene, seen, retired, protected, history, *, active=None, rays=None):
    """One optional question per edit, at most two per room. Never grant evidence."""
    asked = {draft["lead_uid"] for draft in history if draft.get("lead_uid")}
    if not history or len(asked) >= 2:
        return
    candidates = {}
    for uid, row in retired.items():
        if uid in asked or uid in protected or not row["confirmed"] or row["reason"] != "unresolved":
            continue
        if not any(uid in draft["items"] for draft in history):
            continue
        candidates[uid] = row["item"]
    for uid, item in (active or {}).items():
        if uid in asked or uid in protected or uid in retired:
            continue
        if _contested(history[-1].get("rays", {}).get(uid), (rays or {}).get(uid)):
            candidates[uid] = item
    if not candidates or result._index is not grid._index or result._matched_rays is None:
        return
    panes = list(_panes(scene))
    leads = []
    for uid, item in candidates.items():
        if lead := _lead(grid, result, panes, seen, item):
            rank, data = lead
            leads.append((rank, uid, data))
    if leads:
        _, uid, data = min(leads)
        return dict(
            uid=uid,
            state="retired" if uid in retired else "contested_pose",
            **data,
            action="Optional RGB check. Both pixels sample the same unexplained region, not proof "
            "of this identity. Compare a distinct item with a neighbor, occluder or background. "
            "Only if independently visible, refit the same UID from measured faces and support. "
            "Otherwise keep pending. Do not remove or restore from these samples alone.",
        )
