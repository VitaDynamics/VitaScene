"""Generate choices at the point of failure, with a measured no-change control.

All cameras available to the renderer are usable for testing. New photographs
are only citable once sent and explicitly confirmed by the model.
"""

from copy import copy

import numpy as np

from ..geometry import build
from ..raster import render
from . import item_review, pose_review, revision_guard
from .hybrid_evidence import separated_pair
from .object_review import _evidence, _valid
from .observation_coverage import BASELINE
from .scene_budget import budget_for
from .surface_fit import _pixels

FIELDS = ("position", "size", "turn")
MAX_TARGETS = 12
MAX_TRIALS = 2


def _same(a, b):
    return all(a[k] == b[k] for k in FIELDS)


def _select_frames(view, uid, item, votes, limit=14):
    """Keep positive and negative views, then spread remaining views along the path."""
    ev = _evidence(view)
    area, early, matched = ev.counts[:, ev.keys.index(uid + "/items/0")].T
    scan = view.scan
    center = np.asarray(item["position"], float)
    center[2] += item["size"][2] / 2
    valid = (np.linalg.norm(scan.eyes - center, axis=1) <= 4.5) & (area >= 16)
    priority = [*votes["positive_pair"], *votes["conflict_pair"], *item["frames"]]
    result = list(dict.fromkeys(priority))[:limit]
    remaining = set(np.flatnonzero(valid).tolist()) - set(result)
    while remaining and len(result) < limit:

        def benefit(i):
            d = min((np.linalg.norm(scan.eyes[i] - scan.eyes[j]) for j in result), default=1.0)
            return ((min(d, 0.8) + 0.05) * np.sqrt(area[i] + matched[i] + early[i]), -i)

        i = max(remaining, key=benefit)
        result.append(i)
        remaining.remove(i)
    return result


def _samples(view, uid, frames):
    m = view.full
    s = view.scan
    mask = np.array([p["component"] == uid + "/items/0" for p in m.parts])[m.ids]
    old = m.xyz[mask], m.rgba[mask], m.ids[mask]
    background = m.xyz[~mask], m.rgba[~mask], m.ids[~mask]
    step = max(1, s.width // 160)
    for i in frames:
        k = s.K[i].copy()
        k[:2] /= step
        ref = s.z[i, ::step, ::step]
        valid = _valid(s, i)[::step, ::step] & (ref <= 4)
        if getattr(s, "dynamic", None) is not None:
            valid &= ~s.dynamic[i, ::step, ::step].astype(bool)
        cam = s.poses[i], k, ref.shape[1], ref.shape[0]
        yield i, cam, ref, valid, render(*background, *cam)[1], render(*old, *cam)[1]


def rank(view, uid, item, poses, frames):
    """Cheap preselection only. Never authorize a move from this score."""
    if not poses:
        return []
    cameras = list(_samples(view, uid, frames))
    cache = {}
    rows = []
    for pose in poses:
        if _same(pose, item):
            continue
        key = (*pose["size"], pose["turn"])
        if key not in cache:
            group = dict(id="candidate", role="furniture", items=[[item["asset"], 0.0, 0.0, 0.0, *key]])
            cache[key] = build(dict(objects=[group]), view.assets)
        mesh = cache[key]
        xyz = mesh.xyz + np.array(pose["position"])
        counts = np.zeros(10, dtype=np.int64)
        hits = []
        for i, cam, ref, valid, bg, old in cameras:
            z = render(xyz, mesh.rgba, mesh.ids, *cam)[1]
            data = _pixels(ref, valid, bg, old, z)
            counts += data
            if data[6] >= max(5, data[9] * 0.6):
                hits.append((int(data[6]), i))
        gain, lost, early, hidden, blank, old_hit, hit, old_bad, bad, area = map(int, counts)
        separated = separated_pair([i for _, i in sorted(hits, reverse=True)], view.scan.eyes, BASELINE)
        score = gain - lost - early - 2 * hidden - blank
        rows.append(
            dict(
                pose=pose,
                score=score,
                positive=separated,
                matched=hit,
                gain=hit - old_hit,
                early_delta=bad - old_bad,
                visible=area,
                hidden=hidden,
            )
        )
    return sorted(
        rows, key=lambda r: (bool(r["positive"]), r["score"] > 0, r["score"], r["gain"]), reverse=True
    )


def shortlist(rows, limit=MAX_TRIALS, *, rescue=False):
    if limit < 1:
        return []
    chosen = []
    for row in rows:
        pose = row["pose"]
        if not row["positive"] or row["matched"] < 10:
            continue
        if any(
            np.linalg.norm(np.subtract(c["pose"]["position"], pose["position"])) < 0.04
            and np.linalg.norm(np.subtract(c["pose"]["size"], pose["size"])) < 0.04
            and c["pose"]["turn"] == pose["turn"]
            for c in chosen
        ):
            continue
        chosen.append(row)
        if len(chosen) >= limit:
            break
    # Thin surfaces can disappear at preview resolution. At most one full-resolution
    # recheck for a severe conflict, only if the preview predicts fewer early hits
    # and a net room gain. A full positive pair remains mandatory for admission.
    if not chosen and rescue:
        for row in rows:
            if row["matched"] >= 10 and row["score"] > 0 and row["early_delta"] < 0:
                return [row]
    return chosen


def targets(saved, limit=MAX_TARGETS):
    active = saved["items"]
    involved = item_review.involved(saved["hard"]) & active.keys()

    def priority(uid):
        r = saved["rays"][uid]
        return (not bool(r["positive_pair"]), not r["severe"], -r["early_pixels"], uid)

    return sorted(involved, key=priority)[:limit]


def _state(session, base, items, frames):
    probe = copy(session)
    probe.seen = session.seen.union(frames)
    state = probe.assess(base["shell"], items, base["measure"])
    return state, pose_review.measured(state, session.offers, session.observed, session.retired)


def _quality(before, after, old, new, *uids):
    """Protect room relationships and reject improvements obtained by hiding a neighbour."""
    if all(_same(old["items"][uid], new["items"][uid]) for uid in uids):
        report = revision_guard.review_delta(old, new)
    else:
        report = pose_review.inspect(before, after, old, new)
    if not report["resolved"]:
        report["reasons"].append("no resolved conflict")
    for uid in uids:
        if not after["rays"][uid]["cited_depth_pair"] or after["rays"][uid]["severe"]:
            report["reasons"].append(uid + " missing direct evidence")
    surface = report.get("surface")
    if surface and surface["lost_structure"]:
        report["reasons"].append("lost matched structure")
    for path in [("near", "template"), ("template",)]:
        a, b = before["measure"].report, after["measure"].report
        for field in path:
            a, b = a[field], b[field]
        if b < a:
            report["reasons"].append("reduced " + " ".join(path))
    report["safe"] = not report["reasons"]
    return report


def placement(item, pose, pair):
    """Only add corroboration. Keep earlier references within the edit schema."""
    frames = list(dict.fromkeys([*pair, *item["frames"]]))
    if len(frames) > 8:
        raise ValueError("No room for new citations without displacing earlier references")
    return {**item, **{k: pose[k] for k in FIELDS}, "frames": frames}


def _test(session, before, original, uid, pose, initial):
    """A proposed citation is temporary and never added to the real session here."""
    base = session.saved[-1]
    item = base["items"][uid]
    candidate = placement(item, pose, initial)
    items = {**base["items"], uid: candidate}
    after, changed = _state(session, base, items, initial)
    votes = after["rays"][uid]
    pair = votes["positive_pair"]
    if pair and not votes["severe"] and set(pair) != set(initial):
        candidate["frames"] = placement(item, pose, pair)["frames"]
        after, changed = _state(session, base, items, pair)
        votes = after["rays"][uid]
    check = _quality(before, after, original, changed, uid)
    return dict(
        pose=pose,
        pair=list(pair),
        votes=votes,
        check=check,
        near_cells=[s["measure"].report["near"]["template"] for s in (before, after)],
    )


def generate(session, *, limit=MAX_TRIALS):
    """Produce immutable review options for this draft, never silently remove an item."""
    from .repair_poses import ground_poses, proposals

    if not session.saved or any(map(item_review.eligible, session.saved)):
        return {}
    base = session.saved[-1]
    if base["items"] != session.current or base["shell"] != session.shell:
        raise ValueError("Refresh the draft before computing repairs")
    before, original = _state(session, base, base["items"], [])
    result = {}
    for uid in targets(base, MAX_TARGETS * budget_for(session).factor):
        item = base["items"][uid]
        vote = base["rays"][uid]
        row = result[uid] = dict(trials=[], proposed=0, ranked=[])
        if (
            vote["positive_pair"]
            and not vote["severe"]
            and not vote["cited_depth_pair"]
            and any(
                isinstance(e, dict) and e.get("uid") == uid and "inspect_pair" in e for e in base["hard"]
            )
        ):
            pose = dict(basis="same_geometry", **{k: item[k] for k in FIELDS})
            try:
                trial = _test(session, before, original, uid, pose, vote["positive_pair"])
                row["trials"].append(trial)
                if trial["check"]["safe"]:
                    continue
            except ValueError as exc:
                row.setdefault("errors", []).append(str(exc)[:160])
        frames = _select_frames(before["view"], uid, item, vote)
        poses = proposals(session, base, uid, sorted(session.seen))
        poses.extend(ground_poses(session, base, uid))
        row["proposed"] = len(poses)
        ranked = rank(before["view"], uid, item, poses, frames)
        row["ranked"] = ranked[:3]
        for proposal in shortlist(ranked, limit, rescue=vote["severe"]):
            try:
                trial = _test(session, before, original, uid, proposal["pose"], proposal["positive"])
            except ValueError as exc:
                row.setdefault("errors", []).append(str(exc)[:160])
                continue
            row["trials"].append(trial)
    return result
