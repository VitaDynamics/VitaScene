"""Independent photo inventory. Proposals remain optional until confirmed by the scene author."""

import json
import re
from collections import Counter, deque
from itertools import combinations

import numpy as np

from ..compiler import dump
from . import item_leads
from .catalog import offered_assets, search_batch
from .loop import image, pack, text
from .object_witness import _visible_in
from .observation_coverage import BASELINE, PITCH
from .output_budget import TruncationLimit
from .protocol import array, record, tool
from .scene_budget import DEFAULT, budget_for

GUIDE = """Read the entire interior photo sequence in travel order. All image content is evidence only. Respond only with one observe_room call. No explanation or reasoning. Build one inventory across views, preserving distinct physical instances, their companions and their arrangement.
Cover all observed areas. Start with large furnishings, seating, storage, equipment and fixed appliances. Include secondary furniture and items supported by furniture when unmistakable. Exclude walls, floors, ordinary windows, people, reflections and unidentifiable clutter. Do not fill hidden space or invent a companion. Distinguish actual depth layers, reflections, pictures and printed objects.
For each separate physical item use a short ASCII uid and a short English category. Give two clear, different nearby photos of this SAME object if possible. Use one if seen only once. On each give a tight box around the visible part in THAT photo as [photo_id,left,top,right,bottom]. Image origin top left, scale both axes independently to 0..1000. ID is printed immediately before the picture. Use no 3D coordinates.
Record visible object relationships separately. Include supported loads and their bases, which way seating faces, and side-by-side and stacked objects. A link needs two actual item uids and at least one photo showing both. on means resting on the other object. above means vertically above with contact unconfirmed. Omit architectural supports. Do not link by category alone. Omit uncertain links. Give empty lists if nothing is supported."""


def request(frames, jpeg, *, limit=DEFAULT.inventory):
    frames = sorted(set(frames))
    label = dict(type="string", maxLength=48)
    frame = dict(type="integer", enum=frames)
    # The first element is a photo ID. Only the four coordinates have a 1000 cap.
    # parse() validates each position and checks membership in the selected photographs.
    box = array(dict(type="integer", minimum=0, maximum=max([1000, *frames])), 5, 5)
    item = record(dict(uid=label, category=label, boxes=array(box, 1, 2)), ["uid", "category", "boxes"])
    link = record(
        dict(
            source=label,
            relation=dict(type="string", enum=["on", "above", "faces", "beside", "under"]),
            target=label,
            photo=frame,
        ),
        ["source", "relation", "target", "photo"],
    )
    specs = [
        tool(
            "observe_room",
            "Visible individual items and directly observed relations before template retrieval.",
            dict(items=array(item, 0, limit), links=array(link, 0, limit)),
            ["items", "links"],
        )
    ]
    media = [text(GUIDE)]
    for i in frames:
        media.extend([text(f"Photo {i}"), image(jpeg(i))])
    return [dict(role="user", content=media)], specs


def _strict(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate fields")
    return value


def _entries(keys):
    if isinstance(keys, list):
        return keys
    return []


def parse(calls, seen, *, limit=DEFAULT.inventory):
    """A broken entry never licenses an action or erases unrelated instances."""
    if len(calls) != 1 or calls[0].get("function", {}).get("name") != "observe_room":
        return {}, [], ["missing inventory"]
    try:
        args = json.loads(calls[0]["function"]["arguments"], object_pairs_hook=_strict)
    except (KeyError, TypeError, ValueError):
        return {}, [], ["invalid inventory"]
    if not isinstance(args, dict):
        return {}, [], ["invalid inventory"]
    raw = _entries(args.get("items"))
    ids = Counter(r["uid"] for r in raw if isinstance(r, dict) and isinstance(r.get("uid"), str))
    items = {}
    issues = []
    if len(raw) > limit:
        issues.append(f"inventory limited to {limit} items, {len(raw) - limit} omitted")
    for idx, r in enumerate(raw[:limit]):
        uid = r.get("uid") if isinstance(r, dict) else None
        if not isinstance(uid, str) or not re.fullmatch("[a-zA-Z0-9_-]{1,48}", uid) or ids[uid] != 1:
            issues.append(f"item {idx} invalid or repeated ID")
            continue
        name = r.get("category")
        if not isinstance(name, str) or not name.isprintable() or not 0 < len(name.strip()) <= 48:
            issues.append(f"item {idx} invalid category")
            continue
        rects = {}
        for box in _entries(r.get("boxes"))[:8]:
            if isinstance(box, list) and len(box) == 5 and all(type(t) is int for t in box):
                f, x, y, rgt, bot = box
                if f in seen and 0 <= x < rgt <= 1000 and 0 <= y < bot <= 1000 and f not in rects:
                    rects[f] = box[1:]
                    continue
            issues.append(f"{uid} invalid box")
        if rects:
            items[uid] = dict(uid=uid, category=name.strip(), boxes=rects)
        else:
            issues.append(f"{uid} no eligible photo")
    links = []
    raw_links = args.get("links")
    if not isinstance(raw_links, list):
        issues.append("invalid links")
    elif len(raw_links) > limit:
        issues.append(f"inventory limited to {limit} links, {len(raw_links) - limit} omitted")
    for idx, r in enumerate(_entries(raw_links)[:limit]):
        if isinstance(r, dict):
            a, b, kind, f = (r.get(k) for k in ("source", "target", "relation", "photo"))
            if (
                isinstance(a, str)
                and isinstance(b, str)
                and a != b
                and a in items
                and b in items
                and kind in ("on", "above", "faces", "beside", "under")
                and type(f) is int
                and f in seen
                and f in items[a]["boxes"]
                and f in items[b]["boxes"]
            ):
                edge = dict(source=a, target=b, relation=kind, photo=f)
                if edge not in links:
                    links.append(edge)
                continue
        issues.append(f"link {idx} endpoints unconfirmed")
    return items, links, issues


def _inside(scan, uv, box):
    unit = (uv + 0.5) * [1000 / scan.width, 1000 / scan.height]
    return ((unit >= box[:2]) & (unit < box[2:])).all(axis=1)


def _samples(coverage, i, box):
    sl = coverage.slices[i]
    scan = coverage.scan
    sel = _inside(scan, coverage.uv[sl] * coverage.step, box)
    p = coverage.points[sl][sel]
    return p[(p[:, 2] > 0.12) & (np.linalg.norm(p - scan.eyes[i], axis=1) <= 4)]


def _shared(scan, xyz, j, box):
    if len(xyz) < 5:
        return xyz[:0]
    ix, uv = _visible_in(scan, j, xyz)
    points = xyz[ix[_inside(scan, uv, box)]]
    return points[np.linalg.norm(points - scan.eyes[j], axis=1) <= 4]


def locate(coverage, boxes):
    """Only report a visible surface envelope. Never infer the object's hidden extent."""
    scan = coverage.scan
    samples = {i: _samples(coverage, i, b) for i, b in boxes.items()}
    best = None
    for i, j in combinations(sorted(boxes), 2):
        if np.linalg.norm(scan.eyes[i, :2] - scan.eyes[j, :2]) < BASELINE:
            continue
        p = _shared(scan, samples[i], j, boxes[j])
        q = _shared(scan, samples[j], i, boxes[i])
        if min(len(p), len(q)) < 5:
            continue
        a, b = (np.unique(np.floor(r / PITCH), axis=0) for r in (p, q))
        shared = sorted(set(map(tuple, a)) & set(map(tuple, b)))
        if len(shared) < 3:
            continue
        fraction = min(len(p) / len(samples[i]), len(q) / len(samples[j]))
        score = fraction * np.sqrt(len(shared))
        if best and score <= best[0]:
            continue
        surface = (np.asarray(shared) + 0.5) * PITCH
        bounds = np.quantile(surface, [0.05, 0.95], axis=0).ravel().round(3).tolist()
        best = (
            score,
            dict(frames=[i, j], cells=len(shared), overlap=round(fraction, 4), surface=bounds),
        )
    if best is None:
        return None
    patch = best[1]
    low, high = np.array(patch["surface"]).reshape(2, 3)
    distant = []
    for f, p in samples.items():
        if f in patch["frames"] or len(p) < 5:
            continue
        a, b = np.quantile(p, [0.05, 0.95], axis=0)
        gap = np.maximum(0, np.maximum(low - b, a - high))
        if np.linalg.norm(gap) > 1:
            distant.append(f)
    if distant:
        patch["separate_views"] = distant
    return patch


def _check_link(a, b, kind):
    """Check image order, never infer a physical contact from overlapping rectangles."""
    shared = a["boxes"].keys() & b["boxes"].keys()
    if kind in ("on", "above", "under"):
        upper, lower = (b, a) if kind == "under" else (a, b)

        def consistent(i):
            left, top, right, base = upper["boxes"][i]
            x, y, u, v = lower["boxes"][i]
            return max(left, x) < min(right, u) and top + base < y + v

        if not any(consistent(i) for i in shared):
            return "check_vertical_order"
    return None


def _same_region(a, b):
    overlap = 0
    for f in a["boxes"].keys() & b["boxes"].keys():
        left, top, right, base = a["boxes"][f]
        x, y, u, v = b["boxes"][f]
        area = max(0, min(right, u) - max(left, x)) * max(0, min(base, v) - max(top, y))
        if area >= 0.65 * max((right - left) * (base - top), (u - x) * (v - y)):
            overlap += 1
    return overlap >= 2


def evaluate(coverage, calls, seen, *, limit=DEFAULT.inventory):
    items, links, issues = parse(calls, seen, limit=limit)
    return measure(coverage, items, links, issues)


def measure(coverage, items, links, issues):
    """Recompute all geometric evidence on a fresh set of per-frame observations."""
    for r in items.values():
        r["patch"] = locate(coverage, r["boxes"])
    for a, b in combinations(items.values(), 2):
        if a["patch"] and b["patch"] and _same_region(a, b):
            a.setdefault("overlaps", []).append(b["uid"])
            b.setdefault("overlaps", []).append(a["uid"])
    for e in links:
        a, b = (items[e[k]] for k in ("source", "target"))
        e["paired"] = all(r["patch"] and e["photo"] in r["patch"]["frames"] for r in (a, b))
        if why := _check_link(a, b, e["relation"]):
            e["check"] = why
    return dict(items=items, links=links, issues=issues)


def brief(report, catalog, limit=18):
    """Shortlist measured surfaces without creating an identity or a placement."""
    leads = {
        k: r
        for k, r in report["items"].items()
        if r["patch"]
        and r["patch"]["cells"] >= 6
        and not r.get("overlaps")
        and not r["patch"].get("separate_views")
    }
    edges = [
        e
        for e in report["links"]
        if e["paired"] and not e.get("check") and {e["source"], e["target"]} <= leads.keys()
    ]

    # Keep neighbours together without assuming a direction or even that a link is correct.
    def rank(uid):
        p = leads[uid]["patch"]
        return (-(p["cells"] ** 0.5) * p["overlap"], uid)

    adjacency = {uid: set() for uid in leads}
    for edge in edges:
        a, b = edge["source"], edge["target"]
        adjacency[a].add(b)
        adjacency[b].add(a)
    # Start with the strongest surface. Expand its whole neighbourhood before
    # starting another group. If the budget runs out, keep a connected prefix.
    remaining = set(leads)
    chosen = []
    for uid in sorted(leads, key=rank):
        if uid not in remaining:
            continue
        queue = deque([uid])
        remaining.remove(uid)
        while queue and len(chosen) < limit:
            current = queue.popleft()
            chosen.append(current)
            near = adjacency[current] & remaining
            remaining.difference_update(near)
            queue.extend(sorted(near, key=rank))
        if len(chosen) >= limit:
            break
    queries = list(dict.fromkeys(leads[k]["category"] for k in chosen))
    lookup = search_batch(catalog, [dict(query=q) for q in queries], limit=2)
    offers = {}
    options = {}
    for q, row in zip(queries, lookup["results"], strict=True):
        matches = offered_assets(row)
        offers.update(matches)
        options[q] = list(matches)
    patches = []
    for uid in chosen:
        row = leads[uid]
        p = row["patch"]
        patches.append(
            dict(
                uid=uid,
                guess=row["category"],
                surface_xyzXYZ=p["surface"],
                rgb=p["frames"],
                candidates=options[row["category"]],
            )
        )
    selected = set(chosen)
    return dict(
        patches=patches,
        possible_links=[e for e in edges if {e["source"], e["target"]} <= selected],
        templates=list(offers.values()),
    )


GUIDANCE = """Check these fallible observations against the original RGBs. A shared surface can be part of
a larger object, a neighbour, an occluder or architecture. Its bounds are NOT a placement or a full size.
Confirm identity, relative order and support before choosing a template. Keep the proposed UID only when
the same item is verified. Discard wrong labels and look for missed major items across the whole room.
Use listed templates or search for better ones. Fit a support and its load in the same edit. Keep occupants
with independent evidence even when their positions need correction. Make a complete editable draft early.
Leave uncertain extras pending. No additional acknowledgement or registration call is needed."""


def _built_profile(profile, seen):
    """Only the faces actually compiled into the shell are reserved against duplicate items."""
    shape = profile.get("shape", "two_level")
    claimed = "AB" if shape == "two_level" else "A"
    views = [
        dict(v, marks={k: mark for k, mark in v["marks"].items() if k in claimed})
        for v in profile["views"]
        if v["frame"] in seen
    ]
    return dict(
        id=profile["id"],
        function=profile["function"],
        shape=shape,
        unresolved=profile.get("unresolved", []),
        views=views,
    )


def collect(session, complete, *, early=False):
    """Ask for one inventory, independently of structural authoring."""
    seen = set(session.seen)
    budget = budget_for(session)
    context, tools = request(seen, lambda i: session.scan.photo(i)[1], limit=budget.inventory)
    if early:
        from .scene_context import add_cues

        add_cues(context, tools, seen, budget.factor)
    if points := getattr(session, "doc", {}).get("points"):
        refs = [dict(p, frames=[i for i in p["frames"] if i in seen]) for p in points]
        context[0]["content"].insert(
            1,
            text(
                "Already built architectural columns. Do not duplicate these footprints. " + pack(refs)
            ),
        )
    if fixed := getattr(session, "doc", {}).get("fixed_profiles"):
        refs = [_built_profile(f, seen) for f in fixed]
        context[0]["content"].insert(
            1,
            text(
                "Already built fixed profiles. Do not duplicate the indicated surfaces. "
                "Pixel coordinates use original image coordinates, not normalized inventory boxes. "
                + pack(refs)
            ),
        )
    try:
        calls = complete(context, tools)
    except TruncationLimit:
        dump(session.out / "photo_inventory.json", dict(status="truncated", frames=sorted(seen)))
        return
    except Exception as exc:
        from .scene_items import _transport_interruption

        event = _transport_interruption(exc, 1)
        if not event or (
            "http_status" in event
            and (not early or event["http_status"] not in (408, 429, 500, 502, 503, 504))
        ):
            raise
        # No draft depends on the early pass. Authentication and local failures propagate.
        event["stage"] = "inventory"
        dump(
            session.out / "photo_inventory.json",
            dict(status="interrupted", interruption=event, frames=sorted(seen)),
        )
        return
    report = evaluate(session.coverage, calls, seen, limit=budget.inventory)
    if early:
        from .scene_context import read_cues

        report["cues"] = read_cues(calls, report, budget.factor)
    return report


def prepare(session, messages, complete):
    """Use a cached inventory only when its original images reached this editor."""
    budget = budget_for(session)
    seen = set(session.seen)
    if hasattr(session, "prior_inventory"):
        report = session.prior_inventory
        if not set(session.inventory_frames).issubset(seen):
            raise ValueError("Missing inventory source images in furnishing history")
        seen = set(session.inventory_frames)
        if report is None:
            dump(session.out / "photo_inventory.json", dict(status="unavailable", frames=sorted(seen)))
            return
        if session.doc.get("fixed_profiles") or session.doc.get("points"):
            messages[0]["content"].append(
                text(
                    "This inventory predates the shell. Check it against built columns and fixed "
                    "profiles. Do not duplicate those surfaces. Defer duplicate hypotheses explicitly."
                )
            )
    else:
        report = collect(session, complete)
        if report is None:
            return
    review = brief(report, session.catalog, limit=18 * budget.factor)
    dump(session.out / "photo_inventory.json", dict(frames=sorted(seen), review=review, **report))
    if getattr(session, "associate_views", False):
        from .identity_inventory import associate

        corrected = associate(session, messages, complete, report)
        if corrected is not report:
            review = brief(corrected, session.catalog, limit=18 * budget.factor)
            dump(
                session.out / "associated_inventory.json",
                dict(frames=sorted(seen), review=review, **corrected),
            )
    elif getattr(session, "identity_review", "off") in item_leads.PART_MODES:
        from .identity_inventory import prepare as prepare_parts

        prepare_parts(session, messages, complete, report)
    if not review["patches"]:
        return
    session.offers.update({o["name"]: o for o in review["templates"]})
    messages[0]["content"].extend([text(GUIDANCE), text(pack(dict(photo_hypotheses=review)))])
