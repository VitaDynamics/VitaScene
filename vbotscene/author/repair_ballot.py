"""Optional, bounded semantic review of measured furniture alternatives after a blocked draft."""

from copy import deepcopy
from tempfile import TemporaryDirectory

import numpy as np

from ..compiler import dump
from ..raster import render
from . import doorway_items, identity_review, identity_trials, item_review, refit_guard, repair_trials
from .audit import Projection
from .hybrid_evidence import view_evidence
from .object_review import TOL, _evidence, _valid
from .scene_budget import budget_for
from .structure_budget import DEFAULT

MAX_OPTIONS = 4


def choices(report, *, seen=(), budget=DEFAULT):
    """Offer one choice per identity before spending a second pair on any identity."""
    occupied = set(seen)
    valid = {}
    for uid, row in report.items():
        safe = [
            t
            for t in row["trials"]
            if t["check"]["safe"]
            and len(set(t["pair"])) == 2
            and not t["votes"]["severe"]
            and t["votes"]["cited_depth_pair"]
            and t["pair"] == t["votes"]["positive_pair"]
        ]
        if safe:
            valid[uid] = safe
    out = {}
    for index in range(repair_trials.MAX_TRIALS):
        for uid, options in valid.items():
            if index < len(options):
                t = options[index]
                missing = set(t["pair"]) - occupied
                if missing and len(occupied) + len(missing) > budget.photos:
                    continue
                occupied.update(missing)
                out[f"P{len(out) + 1}"] = dict(uid=uid, pose=t["pose"], pair=t["pair"])
                if len(out) == MAX_OPTIONS * budget.factor:
                    return out
    return out


def plan(session, options):
    """Withhold geometry and hints about screen position. Reuse the visible-part protocol."""
    if not 1 <= len(options) <= MAX_OPTIONS * budget_for(session).factor:
        raise ValueError("Expected one small batch")
    groups = {}
    for option in options.values():
        groups.setdefault(option["uid"], set()).update(option["pair"])
    frames = sorted(set.union(*groups.values()))
    questions = [
        dict(uid=uid, hint=session.current[uid]["asset"], frames=sorted(pair), state="contested")
        for uid, pair in groups.items()
    ]
    peers = {
        uid: item["asset"]
        for uid, item in session.current.items()
        if uid not in groups and set(frames).intersection(item["frames"])
    }
    return dict(questions=questions, existing=peers, frames=frames)


def _hits(view, uid, mark):
    """The touched part must be visible in the furnished room and have matching measured depth."""
    scan, mesh = view.scan, view.full
    labels = np.array([p["component"] == uid + "/items/0" for p in mesh.parts], dtype=np.int32)[mesh.ids]
    f = mark["frame"]
    _, z, owner = render(mesh.xyz, mesh.rgba, labels, scan.poses[f], scan.K[f], scan.width, scan.height)
    visible = owner == 1
    valid = _valid(scan, f) & (scan.z[f] <= 4)
    if getattr(scan, "dynamic", None) is not None:
        valid &= ~scan.dynamic[f].astype(bool)
    y, x = np.nonzero(visible & valid)
    u, v = (x + 0.5) * 1000 / scan.width, (y + 0.5) * 1000 / scan.height
    left, top, right, bottom = mark["box"]
    inside = (u >= left) & (u <= right) & (v >= top) & (v <= bottom)
    a, b = mark["touch"]
    touch = (abs(u - a) <= 25) & (abs(v - b) <= 35)
    matched = inside & (np.abs(z[y, x] - scan.z[f, y, x]) <= TOL)
    near = int((matched & touch).sum())
    return dict(
        frame=f,
        visible=len(x),
        inside=int(inside.sum()),
        matched=int(matched.sum()),
        touch=near,
        supported=bool(near and matched.sum() >= max(4, 0.5 * inside.sum())),
    )


def verify(session, options, answers):
    from .scene_items import compose

    eligible, records = {}, {}
    for key, option in options.items():
        uid, pair = option["uid"], option["pair"]
        answer = answers.get(uid, {})
        marks = {v["frame"]: v for v in answer.get("views", [])}
        if answer.get("state") != "present" or not set(pair) <= marks.keys():
            records[key] = dict(held="no independent identification in both photographs")
            continue
        item = session.current[uid]
        proposed = repair_trials.placement(item, option["pose"], pair)
        scene, _ = compose(
            session.shell,
            {**session.current, uid: proposed},
            session.catalog,
            session.offers,
            budget=budget_for(session),
        )
        view = Projection(session.scan, scene, session.assets)
        hits = [_hits(view, uid, marks[f]) for f in pair]
        records[key] = dict(hits=hits)
        if not all(r["supported"] for r in hits):
            records[key]["held"] = "visible part does not match proposed placement"
            continue
        offer = session.offers[item["asset"]]
        if not any(
            o["name"] == item["asset"] or (o.get("family") and o["family"] == offer.get("family"))
            for o in identity_trials.templates(session.catalog, answer)
        ):
            records[key]["held"] = "category or mount requires a new template review"
            continue
        eligible.setdefault(uid, []).append(key)
    selected = {}
    for uid, keys in eligible.items():
        if len(keys) == 1:
            selected[uid] = options[keys[0]]
        else:
            for k in keys:
                records[k]["held"] = "ambiguous alternatives"
    return selected, records


def apply(session, selected, answers):
    """Run the ordinary editor on a private branch. Commit only the exact, jointly checked edit."""
    base = session.saved[-1]
    if base["items"] != session.current or base["shell"] != session.shell or base["doc"] != session.doc:
        raise ValueError("Stale draft")
    if not selected:
        return dict(applied=[])
    expected = deepcopy(session.current)
    before = session.assess(session.shell, session.current, base["measure"])
    with TemporaryDirectory(dir=session.out) as folder:
        probe = refit_guard.fork(session, folder)
        for uid, option in selected.items():
            if uid != option["uid"]:
                raise ValueError("Wrong option owner")
            expected[uid] = repair_trials.placement(expected[uid], option["pose"], option["pair"])
            probe.seen.update(option["pair"])
        args = dict(upsert=[deepcopy(expected[uid]) for uid in selected])
        previous = {uid: base["rays"][uid] for uid in selected}
        probe.call("edit_items", args, [], refits=previous)
        if (
            len(probe.saved) != len(session.saved) + 1
            or probe.current != expected
            or probe.retired != session.retired
            or probe.unmatched != session.unmatched
            or probe.shell != session.shell
            or probe.doc != session.doc
        ):
            raise ValueError("Unexpected edit, retirement or structure change")
        after = probe.assess(probe.shell, probe.current, base["measure"])
        # A previously cited good frame cannot stand in for a failed member of this ballot.
        pairs = {k: {**expected[k], "frames": row["pair"]} for k, row in selected.items()}
        votes = view_evidence(_evidence(after["view"]), pairs)
        for uid, option in selected.items():
            if set(votes[uid]["cited_depth_pair"]) != set(option["pair"]):
                raise ValueError(uid + " lost selected pair in combined edit")
            marks = {v["frame"]: v for v in answers[uid]["views"]}
            if not all(_hits(after["view"], uid, marks[f])["supported"] for f in option["pair"]):
                raise ValueError(uid + " lost visible part in combined edit")
        updated = probe.saved[-1]

        def snapshot(state, saved):
            view = state["view"]
            access = doorway_items.inspect_approaches(view.full, view.original.get("openings", ()))
            return dict(saved, access=access)

        check = repair_trials._quality(
            before, after, snapshot(before, base), snapshot(after, updated), *selected
        )
        if not check["safe"]:
            return dict(applied=[], check=check)
        refit_guard.adopt(session, probe)
        return dict(applied=list(selected), version=len(session.saved) - 1, check=check)


def review(session, complete):
    if not session.saved or any(map(item_review.eligible, session.saved)):
        return
    report = repair_trials.generate(session)
    budget = budget_for(session)
    options = choices(report, seen=getattr(session, "seen", ()), budget=budget)
    path = session.out / "placement_review.json"
    log = dict(base=len(session.saved) - 1, report=report, options=options, applied=[])
    dump(path, log)
    if options:
        packet = log["packet"] = plan(session, options)
        log["review_budget"] = dict(
            regular=budget.photos,
            before=len(session.seen),
            new=sorted(set(packet["frames"]) - session.seen),
        )
        messages, spec = identity_review.request(packet, lambda f: session.scan.photo(f)[1])
        calls = complete(messages, spec)
        try:
            if getattr(calls, "receipt", {}).get("output_error"):
                raise ValueError("Incomplete placement review")
            answers, issues = identity_review.decode(packet, calls)
            log.update(answers=answers, issues=issues)
            selected, log["alignment"] = verify(session, options, answers)
            log.update(apply(session, selected, answers))
        except ValueError as exc:
            log["held"] = str(exc)[:400]
        dump(path, log)
    return log
