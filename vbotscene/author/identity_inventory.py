"""Register photographed items before proposing poses, including single-view leads."""

from collections import defaultdict

from ..compiler import dump
from . import identity_review, item_observations
from .loop import pack, text
from .scene_budget import budget_for

GUIDANCE = """These are fallible RGB leads, already registered under their original UIDs.
Links describe the photo only. Even paired surfaces do not prove contact or support.
Check the actual item, its companions and their relative positions before using a suggestion.
Use the same UID for the same physical item. A missing patch or proposal does not imply absence.
Keep unresolved items pending. Never add an unseen companion or treat a guess as an approved pose."""


def _observations(row, frames, **predicate):
    # The permissive photo parser salvages up to eight boxes per item. The registry schema allows
    # six frames per observation. Keep the extra witnesses in history and the largest in latest().
    ranked = sorted(frames, key=lambda f: (-_area(row["boxes"][f]), f))
    return [
        dict(uid=row["uid"], frames=sorted(group), **predicate)
        for group in (ranked[6:], ranked[:6])
        if group
    ]


def _register(session, report):
    """Retain the original witness frames. A visual relation is never a hard constraint."""
    rows = {}
    seen = set(session.seen)
    for uid, item in report["items"].items():
        boxes = {f: b for f, b in item["boxes"].items() if type(f) is int and f in seen}
        if boxes and uid == item["uid"]:
            rows[uid] = dict(item, boxes=boxes)
    queries = [dict(query=r["category"], observed=_observations(r, r["boxes"])) for r in rows.values()]
    budget = budget_for(session)
    _, registered, issues = item_observations.extract(queries, seen, session.observed, budget=budget)
    rows = {uid: rows[uid] for uid in registered}
    links = []
    predicates = defaultdict(lambda: defaultdict(set))
    for edge in report["links"]:
        a, b, f, kind = (edge[key] for key in ("source", "target", "photo", "relation"))
        if not (
            a in rows
            and b in rows
            and type(f) is int
            and f in rows[a]["boxes"]
            and f in rows[b]["boxes"]
        ):
            continue
        links.append(edge)
        if kind in ("on", "above", "faces") and not edge.get("check"):
            predicates[a][kind, b].add(f)
    # The registry has a single active predicate per source. Don't choose between competing links
    # or translate "under" to contact. Retain every visible claim in the receipt and the handoff.
    for uid, choices in predicates.items():
        if len(choices) != 1:
            continue
        (relation, target), frames = next(iter(choices.items()))
        history = _observations(rows[uid], frames, relation=relation, target=target)
        if frames != rows[uid]["boxes"].keys():
            history.extend(_observations(rows[uid], rows[uid]["boxes"]))
        _, _, errors = item_observations.extract(
            [dict(query=rows[uid]["category"], observed=history)], seen, session.observed, budget=budget
        )
        issues.extend(errors)
    return rows, links, issues


def _area(box):
    x, y, u, v = box
    return (u - x) * (v - y)


def _packet(rows, links, *, factor=1):
    """Start with large visible instances and their direct peers. Reserve a photo for every UID."""
    peers = defaultdict(set)
    joint = defaultdict(set)
    for link in links:
        a, b = link["source"], link["target"]
        peers[a].add(b)
        peers[b].add(a)
        joint[a, link["photo"]].add(b)
        joint[b, link["photo"]].add(a)

    def rank(uid):
        return -max(map(_area, rows[uid]["boxes"].values())), uid

    order = []
    for uid in sorted(rows, key=rank):
        if uid in order:
            continue
        order.append(uid)
        order.extend(sorted(peers[uid].difference(order), key=rank))
        if len(order) >= 10 * factor:
            break
    chosen = order[: 10 * factor]
    selected = set(chosen)
    frames = set()
    for uid in chosen:
        boxes = rows[uid]["boxes"]
        f = min(boxes, key=lambda f: (-len(joint[uid, f] & selected), -_area(boxes[f]), f))
        frames.add(f)
    for uid in chosen:
        boxes = rows[uid]["boxes"]
        if len(frames) >= 16 * factor:
            break
        if extra := boxes.keys() - frames:
            frames.add(min(extra, key=lambda f: (-_area(boxes[f]), f)))

    questions = []
    for uid in chosen:
        row = rows[uid]
        visible = sorted(row["boxes"].keys() & frames)
        questions.append(
            dict(
                uid=uid,
                hint=row["category"],
                frames=visible,
                visible_boxes=[[i, *row["boxes"][i]] for i in visible],
            )
        )
    existing = {
        uid: r["category"]
        for uid, r in rows.items()
        if uid not in selected and frames.intersection(r["boxes"])
    }
    return dict(
        questions=questions,
        existing=existing,
        frames=sorted(frames),
        deferred=sorted(rows.keys() - selected),
    )


def _suggest(session, answers):
    from .identity_trials import suggest

    return suggest(session, answers)


def _reconcile(ordinary, valid, edits, rows):
    """An accepted edit supersedes only its participants and references to them."""
    effective = dict(ordinary)
    aliases = {}
    for edit in edits:
        if edit["kind"] == "merge":
            aliases[edit["source"]] = edit["destination"]
        for uid in (edit["source"], edit["destination"]):
            effective.pop(uid, None)
            if uid in valid:
                effective[uid] = valid[uid]
    for uid, answer in list(effective.items()):
        updated = dict(answer)
        for field in ("host", "peer"):
            if field not in answer:
                continue
            target = aliases.get(answer[field], answer[field])
            if target in rows and uid != target:
                updated[field] = target
            else:
                updated.pop(field)
        if updated["state"] == "duplicate" and "peer" not in updated:
            effective.pop(uid)
        else:
            effective[uid] = updated
    return effective


def associate(session, messages, complete, report):
    """Never use an identity dispute to displace or invalidate ordinary part review."""
    from . import association_review, view_association

    rows = report["items"]
    factor = budget_for(session).factor
    packet = _packet(rows, report["links"], factor=factor)
    receipt = dict(status="no_dispute")
    stage = "proposals"
    try:
        graph = view_association.candidates(session.coverage, rows, report["links"], set(session.seen))
        dispute, selected = view_association.prioritize(graph, rows, slot_limit=4 * factor)
        receipt.update(graph=graph, selected=selected, packet=dispute)
    except Exception as exc:
        receipt.update(status="incomplete", stage=stage, error=type(exc).__name__)
        selected = []
    if not selected:
        dump(session.out / "association.json", receipt)
        prepare(session, messages, complete, report)
        if receipt.get("graph", {}).get("distant"):
            messages[0]["content"].append(
                text(
                    pack(
                        dict(
                            disputed_views=receipt["graph"]["distant"],
                            action="These frame groups have distant depth ranges. Check identity and occlusion before citing them together. Do not add an extra item on this evidence alone.",
                        )
                    )
                )
            )
        return report
    revised = report
    response = dict(status="incomplete", answers={})
    stage = "parts"
    try:
        context, tools = identity_review.request(packet, lambda i: session.scan.photo(i)[1])
        leads = {}
        ordinary, invalid = identity_review.decode(packet, complete(context, tools), box_leads=leads)
        response = dict(status="reviewed", answers=ordinary, issues=invalid, box_leads=leads)
        receipt.update(parts=ordinary, part_issues=invalid, box_leads=leads)
        stage = "identity"
        context, tools = identity_review.request(dispute, lambda i: session.scan.photo(i)[1])
        extras = {}
        answers, issues = identity_review.decode(dispute, complete(context, tools), box_leads=extras)
        receipt.update(raw_answers=answers, issues=issues, dispute_boxes=extras)
        stage = "verification"
        proposal, valid, edits, pending = association_review.resolve(
            session.coverage, report, selected, answers
        )
        effective = _reconcile(ordinary, valid, edits, proposal["items"]) if edits else ordinary
        revised = proposal
        receipt.update(status="reviewed", changes=edits, pending=pending)
        response.update(
            answers=effective,
            association_changes=edits,
            association_pending=pending,
            box_leads={
                uid: boxes
                for uid, boxes in {**extras, **leads}.items()
                if uid in revised["items"] and uid not in effective
            },
            disputed_views=[
                g for g in graph["distant"] if not any(g["uid"] == p["source"] for p in edits)
            ],
        )
    except Exception as exc:
        receipt.update(status="incomplete", stage=stage, error=type(exc).__name__)
        revised = report
        response.update(failed_stage=stage, error=type(exc).__name__)
    dump(session.out / "association.json", receipt)
    prepare(session, messages, complete, revised, reviewed=(packet, response))
    return revised


def prepare(session, messages, complete, report, *, reviewed=None):
    """Optional single RGB round. A failed observation must leave the main editor usable."""
    rows, links, issues = _register(session, report)
    dump(session.out / "observed_objects.json", session.observed)
    packet = reviewed[0] if reviewed else _packet(rows, links, factor=budget_for(session).factor)
    leads = [
        dict(
            uid=k, category=r["category"], frames=sorted(r["boxes"]), shared_surface=bool(r.get("patch"))
        )
        for k, r in rows.items()
    ]
    receipt = dict(
        registered=leads,
        visible_links=links,
        registration_issues=issues,
        packet=packet,
        answers={},
        issues={},
        suggestions={},
        status="empty",
    )
    if rows:
        stage = "identity"
        try:
            if reviewed:
                receipt.update(reviewed[1])
                answers = receipt["answers"]
            else:
                context, tools = identity_review.request(packet, lambda i: session.scan.photo(i)[1])
                leads = {} if getattr(session, "associate_views", False) else None
                answers, invalid = identity_review.decode(
                    packet, complete(context, tools), box_leads=leads
                )
                if leads:
                    receipt["box_leads"] = leads
                receipt.update(answers=answers, issues=invalid, status="reviewed")
            if any(row["state"] == "present" for row in answers.values()) or receipt.get("box_leads"):
                stage = "suggestions"
                existing = set(session.offers)
                try:
                    if receipt.get("box_leads"):
                        from .identity_trials import suggest

                        proposed = suggest(session, answers, box_leads=receipt["box_leads"])
                    else:
                        proposed = _suggest(session, answers)
                    pack(proposed)
                    receipt["suggestions"] = proposed
                except Exception:
                    # Failed suggestions are not offers the editor has seen.
                    for name in session.offers.keys() - existing:
                        del session.offers[name]
                    raise
        except Exception as exc:
            # Exclude raw exceptions, which could contain images or transport details.
            receipt.update(status="incomplete", failed_stage=stage, error=type(exc).__name__)
        summary = {k: v for k, v in receipt.items() if k not in ("packet", "box_leads")}
        summary["deferred"] = packet["deferred"]
        if reviewed:
            summary["deferred"] = [
                uid for uid in packet["deferred"] if uid in rows and uid not in receipt["answers"]
            ]
        if any("check_visible_regions" in p for p in receipt["suggestions"].values()):
            summary["regions_note"] = (
                "These are shared depth samples, not item centres. A prominent region can be a "
                "background or neighbour. Compare the two photos and reject unsupported regions. "
                "Box-only means invalid marks. Neither a vote nor a placement."
            )
        if reviewed:
            summary["association_note"] = (
                "Use current registered IDs and frames. Pending groups are unresolved, not extra objects. Avoid double-counting an alias. Check the room photos before deciding."
            )
        messages[0]["content"].extend([text(GUIDANCE), text(pack(dict(identity_inventory=summary)))])
    dump(session.out / "identity_inventory.json", receipt)
