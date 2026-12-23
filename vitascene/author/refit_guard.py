"""Fork the editor for local refits. A failed trial must not become the next working draft."""

from collections import Counter
from copy import copy, deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from . import revision_guard


def fork(session, folder):
    probe = copy(session)
    probe.out = Path(folder)
    probe.saved = list(session.saved)
    probe.seen = set(session.seen)
    probe.support_history = dict(session.support_history)
    probe.offers = dict(session.offers)
    return probe


def adopt(session, probe):
    index = len(session.saved)
    if len(probe.saved) != index + 1:
        raise ValueError("Expected one isolated draft")
    files = list(probe.out.iterdir())
    if {f.name for f in files} != {f"v{index}.json", f"surfaces_v{index}.json"}:
        raise ValueError("Incomplete draft files")
    if any(not f.is_file() or (session.out / f.name).exists() for f in files):
        raise ValueError("Refusing to overwrite a saved draft")
    moved = []
    try:
        for f in files:
            moved.append((f, f.replace(session.out / f.name)))
    except OSError:
        for src, dst in reversed(moved):
            dst.replace(src)
        raise
    for name in (
        "saved",
        "current",
        "seen",
        "retired",
        "conflicts",
        "sections",
        "unmatched",
        "support_history",
        "shell",
        "doc",
        "preview_rows",
        "uid_repairs",
    ):
        setattr(session, name, getattr(probe, name))


def compare(previous, current):
    """A resolved blocker on one object cannot pay for a new blocker on another."""
    incomplete = set()
    old, new = [Counter(revision_guard._checks(s["hard"], incomplete)) for s in (previous, current)]
    added = sorted((new - old).elements())
    fixed = sorted((old - new).elements())
    reasons = [*sorted(incomplete), *added]
    # Decisions to restore or retire an identity keep their own handoff and protection checks.
    # Do not reject them solely because the roster changed.
    retained = previous["items"].keys() & current["items"].keys()
    for uid in sorted(retained):
        a, b = previous["rays"][uid], current["rays"][uid]
        if a["positive_pair"] and not a["severe"] and not b["positive_pair"]:
            reasons.append(uid + " lost independent pair")
        if a["cited_depth_pair"] and not a["severe"] and not b["cited_depth_pair"]:
            reasons.append(uid + " lost verified pair")
    if previous["items"].keys() == current["items"].keys() and previous["retired"] == current["retired"]:
        a, b = previous["measure"].report, current["measure"].report
        if b["near"]["template"] < a["near"]["template"] or b["template"] < a["template"]:
            reasons.append("reduced observed coverage")
        if not fixed:
            delta = revision_guard.review_delta(previous, current)
            if not delta["gains"] or delta["reasons"]:
                reasons.append("no verified net progress")
    return dict(reasons=reasons, resolved=fixed, added=added)


def independent_groups(saved, edit):
    """Split only plain refits, preserving common assemblies and observed/physical relationships."""
    from . import pose_review

    uids = {i["uid"] for i in edit["upsert"]}
    if len(uids) < 2 or edit.get("remove") or edit.get("retired") or not uids <= saved["items"].keys():
        return []
    edges = list(pose_review._edges(saved))
    by_assembly = {}
    for uid in uids:
        assembly = saved["items"][uid].get("assembly")
        if assembly:
            edges.append((uid, by_assembly.setdefault(assembly, uid)))
    return list(pose_review._components(uids, edges))


def guarded_call(session, edit, refs, entry):
    """Try the whole batch first. Give independent changes one bounded salvage pass."""
    previous = session.saved[-1]
    trials = entry["refit_trials"] = []
    groups = [] if entry.get("joint_choices") else independent_groups(previous, edit)

    # Never let exploratory component edits mutate the active draft. Joint recompile is mandatory.
    def trial(args, *, commit):
        keys = {v["uid"] for v in args["upsert"]}
        with TemporaryDirectory(dir=session.out) as folder:
            probe = fork(session, folder)
            result = probe.call(
                "edit_items", deepcopy(args), [], refits={k: v for k, v in refs.items() if k in keys}
            )
            check = compare(previous, probe.saved[-1])
            trials.append(dict(uids=sorted(keys), **check))
            if check["reasons"]:
                return
            if commit:
                adopt(session, probe)
            return result

    if result := trial(edit, commit=True):
        return result
    if 2 <= len(groups) <= 4:
        keep = []
        for group in groups:
            items = [row for row in edit["upsert"] if row["uid"] in group]
            try:
                result = trial(dict(edit, upsert=items), commit=False)
            except ValueError as exc:
                trials.append(dict(uids=group, reasons=[str(exc)[:160]]))
                continue
            if result:
                keep.extend(items)
        if keep and len(keep) < len(edit["upsert"]):
            if result := trial(dict(edit, upsert=keep), commit=True):
                entry["deferred_refits"] = sorted(set(refs) - {r["uid"] for r in keep})
                return result
    raise ValueError(
        "Draft retained. Recheck affected objects and neighbours: "
        + " | ".join(trials[0]["reasons"][:5])
    )
