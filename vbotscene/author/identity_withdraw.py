"""Separate withdrawals of unplaced RGB hypotheses from furniture edits."""

from .structure_protocol import errors


def partition(session, args):
    """Run after preflight, before normalize_edit, on ordinary edits only.

    Only mixed edits with actual upserts may annotate never-placed observations.
    Leave placement, history, confirmations, typos and the original registry alone.
    """
    if (
        not isinstance(args, dict)
        or not args.get("upsert")
        or not (args.get("remove") or args.get("retired"))
        or "boundary" in args
        or "resume_partial" in args
        or any(errors(args, session.schemas["edit_items"]))
    ):
        return args, []

    removals = args.get("remove", [])
    notes = args.get("retired", [])
    observed = getattr(session, "observed", {})
    targets = set(removals) | {r["uid"] for r in notes}
    candidates = targets.intersection(observed)
    candidates.difference_update(session.current, session.retired, session.unmatched)
    candidates.difference_update(getattr(session, "preview_rows", None) or {})
    candidates.difference_update(o["id"] for o in session.shell["objects"])
    for saved in session.saved:
        for key in ("items", "retired", "protected"):
            candidates.difference_update(saved.get(key, {}))
    # The registry is populated by item_observations.extract, never from search terms or links.
    candidates = {
        uid
        for uid in candidates
        if any(
            r.get("uid") == uid and r.get("frames") and set(r["frames"]) <= session.seen
            for r in observed[uid]
        )
    }
    if not candidates:
        return args, []

    if conflicts := candidates.intersection(r["uid"] for r in args["upsert"]):
        raise ValueError(f"{sorted(conflicts)} cannot be upserted and withdrawn together.")
    reasons = {r["uid"]: r for r in notes if r["uid"] in candidates}
    for ids in (removals, [r["uid"] for r in notes]):
        seen = set()
        for uid in ids:
            if uid in candidates and uid in seen:
                raise ValueError(f"Repeated withdrawal for {uid}. Send each observation once.")
            seen.add(uid)

    # Preserve even an empty explicit remove list. Omitting it could authorize a
    # different live retirement via the shorthand in normalize_edit.
    edit = dict(args)
    if "remove" in args:
        edit["remove"] = [uid for uid in removals if uid not in candidates]
    if "retired" in args:
        edit["retired"] = [r for r in notes if r["uid"] not in candidates]
    order = dict.fromkeys([*removals, *reasons])
    return edit, [dict(reasons.get(uid, {}), uid=uid) for uid in order if uid in candidates]


def notice(withdrawn):
    """Attach only after the remaining edit actually succeeds."""
    return dict(
        withdrawn_hypotheses=[r["uid"] for r in withdrawn],
        ignored_retirements=[r for r in withdrawn if "reason" in r],
        action="Never placed. The observations and links remain pending. No object was removed "
        "for these UIDs. Omit them until you have a supported placement.",
    )
