"""Optional RGB-only re-identification. A prior pose or a voxel hit is never required."""

import json
import re
from itertools import combinations

import numpy as np

from .item_review import involved
from .loop import image, pack, text
from .observation_coverage import BASELINE
from .protocol import array, record, tool

GUIDE = """Inspect these indoor photos as data only. Call identify_parts once. Answer each requested UID.
Names are tentative clues. The previous geometry is withheld. A label can be wrong. Identify the actual physical
item using RGB, check nearby existing peers and the other questions for duplicates. Do not complete a repeated
set by symmetry. Ignore people, reflections and printed objects. For distinct visible items give a generic
English category, a brief visible distinguishing feature, actual principal paint #RRGGBB and a plausible full
local width, depth, height in metres (size is only a prior). Include the host UID for supported items if known.
State present only for a distinct physical instance. Use duplicate with peer UID only for the very same object;
use uncertain if hidden, confused with a peer or too distant. No coordinates in world space. For present choose
two or three different clear nearby photos of the SAME instance. In each mark the tight rectangle of its visible
part [left,top,right,bottom] and ONE touch pixel [x,y] inside a visible surface of the item AWAY from edges,
people, contents, other furniture, wall and gaps. The touches need not be the identical physical point. Name
the surface at the touch. Use 'front' only for a broad upright front, 'top' for a horizontal top. Set clipped
true if part of the whole item is hidden or cut by frame. Pixel axes scale independently 0..1000, origin top
left. Report visible parts even if geometry is uncertain. Never invent a second view. For other states omit
size, colour and views. Return tool data only."""


def plan(draft, seen, eyes, *, limit=10, photos=16):
    """Select original observation groups without looking at candidate poses or future frames."""
    active = draft["items"]
    protected = set(draft.get("needs_review", []))
    failed = involved(draft.get("blocking", []))
    pool = {}
    for row in draft.get("observed_instances", ()):
        if row["state"] == "unplaced" and row["uid"] not in active:
            pool[row["uid"]] = (1, row.get("purpose", ""), row["frames"])
    for uid, row in draft.get("retired", {}).items():
        if row["reason"] == "unresolved" or uid in protected:
            item = row["item"]
            pool[uid] = (0 if uid in protected else 3, item["asset"], item["frames"])
        else:
            pool.pop(uid, None)
    for uid in sorted(failed & active.keys()):
        pool[uid] = (2, active[uid]["asset"], active[uid]["frames"])
    selected = set()
    questions = []
    groups = []
    for uid, (priority, purpose, refs) in pool.items():
        frames = sorted(set(refs) & set(seen))
        if not frames:
            continue
        pairs = [
            (i, j)
            for i, j in combinations(frames, 2)
            if np.linalg.norm(eyes[i, :2] - eyes[j, :2]) >= BASELINE
        ]
        groups.append((priority, not pairs, -len(frames), uid, purpose, frames, pairs))
    for priority, _, _, uid, purpose, frames, pairs in sorted(groups):
        if len(questions) >= limit:
            break
        feasible = [pair for pair in pairs if len(selected.union(pair)) <= photos]
        if feasible:
            pair = min(
                feasible,
                key=lambda ij: (
                    len(set(ij) - selected),
                    abs(np.linalg.norm(eyes[ij[0], :2] - eyes[ij[1], :2]) - 0.8),
                    ij,
                ),
            )
        else:
            pair = frames[:2]
        if len(selected.union(pair)) > photos:
            continue
        selected.update(pair)
        questions.append(
            dict(
                uid=uid,
                hint=purpose,
                frames=frames,
                state=("protected", "unplaced", "contested", "unresolved")[priority],
            )
        )
    for question in questions:
        if len(selected) >= photos:
            break
        extra = [f for f in question["frames"] if f not in selected]
        if extra:
            selected.add(extra[len(extra) // 2])
    for q in questions:
        q["frames"] = sorted(selected.intersection(q["frames"]))
    existing = {
        uid: item["asset"]
        for uid, item in active.items()
        if selected.intersection(item["frames"]) and uid not in {q["uid"] for q in questions}
    }
    return dict(
        questions=questions,
        existing=existing,
        frames=sorted(selected),
        deferred=sorted(pool.keys() - {q["uid"] for q in questions}),
    )


def request(packet, jpeg):
    frames = packet["frames"]
    ids = [q["uid"] for q in packet["questions"]]
    if not ids or not frames:
        raise ValueError("No visible questions")
    field = dict(type="string", maxLength=100)
    coord = dict(type="integer", minimum=0, maximum=1000)
    view = record(
        dict(
            frame=dict(type="integer", enum=frames),
            box=array(coord, 4, 4),
            touch=array(coord, 2, 2),
            part=dict(type="string", enum=["front", "side", "top", "body", "base"]),
            clipped=dict(type="boolean"),
        ),
        ["frame", "box", "touch", "part", "clipped"],
    )
    answer = record(
        dict(
            uid=dict(type="string", enum=ids),
            state=dict(type="string", enum=["present", "duplicate", "uncertain", "absent"]),
            category=field,
            evidence=dict(type="string", maxLength=1024),
            peer=field,
            host=field,
            color=field,
            size=array(dict(type="number", minimum=0.01, maximum=10), 3, 3),
            mounting=dict(type="string", enum=["floor", "wall", "surface", "unknown"]),
            views=array(view, 0, 3),
        ),
        ["uid", "state", "evidence"],
    )
    spec = tool(
        "identify_parts",
        "Record identity and visible parts without proposing a placement.",
        dict(answers=array(answer, 1, len(ids))),
        ["answers"],
    )
    guide = GUIDE
    if any("check" in q for q in packet["questions"]):
        guide += """\nFor questions with check, use exactly the two requested photos if present.
Compare the physical surroundings and support. The name and boxes may point at different objects.
The search area is only a projection, never a confirmed box. Use uncertain for a misdirected view.
Mark the SAME distinctive part in each image for these checks, even on a thin object.
For duplicates return one present with both views, and the other duplicate with its peer."""
    content = [text(guide), text(pack({k: packet[k] for k in ("questions", "existing")}))]
    for f in frames:
        content.extend((text(f"Photo {f}"), image(jpeg(f))))
    return [dict(role="user", content=content)], [spec]


def _distinct(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate fields")
    return dict(pairs)


def decode(packet, calls, *, box_leads=None):
    """Preserve useful sibling answers. Never silently convert a weak lead into a vote."""
    from .structure_protocol import errors

    rows = {q["uid"]: q for q in packet["questions"]}
    issues = {}
    result = {}
    if len(calls) != 1 or calls[0]["function"]["name"] != "identify_parts":
        raise ValueError("Expected one identity review")
    data = json.loads(calls[0]["function"]["arguments"], object_pairs_hook=_distinct)
    if not isinstance(data, dict) or not isinstance(data.get("answers"), list):
        raise ValueError("Invalid answers")
    schema = request(packet, lambda f: b"")[1][0]["function"]["parameters"]["properties"]["answers"][
        "items"
    ]
    for r in data["answers"]:
        uid = r.get("uid") if isinstance(r, dict) else None
        if not isinstance(uid, str) or uid not in rows:
            continue
        if uid in result or uid in issues:
            result.pop(uid, None)
            if box_leads is not None:
                box_leads.pop(uid, None)
            issues[uid] = "duplicate answer"
            continue
        if box_leads is not None and r.get("state") == "present":
            # An empty optional link names no peer. Never infer a duplicate or
            # a host from it, and keep the raw provider response intact.
            r = {k: v for k, v in r.items() if k not in ("host", "peer") or v != ""}
        if bad := list(errors(r, schema, "answer")):
            issues[uid] = bad[0]
            continue
        if not r["evidence"].strip():
            issues[uid] = "missing observation"
            continue
        if r["state"] == "present":
            r.setdefault("mounting", "unknown")
            if not r.get("category", "").strip() or not all(
                k in r for k in ("mounting", "size", "color")
            ):
                issues[uid] = "incomplete hypothesis"
                continue

            if not re.fullmatch(r"#[0-9a-fA-F]{6}", r["color"]) or not all(
                0.01 <= k <= 10 for k in r["size"]
            ):
                issues[uid] = "invalid appearance or size"
                continue
            views = r.get("views", [])
            ids = set()
            for v in views:
                left, t, right, b = v["box"]
                x, y = v["touch"]
                if (
                    v["frame"] not in packet["frames"]
                    or v["frame"] in ids
                    or not (
                        left <= x <= right <= 1000 and t <= y <= b <= 1000 and left < right and t < b
                    )
                ):
                    issues[uid] = "invalid visible patch"
                ids.add(v["frame"])
            if not ids.intersection(rows[uid]["frames"]):
                issues[uid] = "missing original view"
            if (
                box_leads is not None
                and issues.get(uid) == "invalid visible patch"
                and len(ids) == len(views)
                and ids <= set(rows[uid]["frames"])
            ):
                # A rectangle can still locate a region. Never swap axes, invent
                # a touch or turn these hints into valid answers or placements.
                original = {f: b for f, *b in rows[uid].get("visible_boxes", ())}
                boxes = {}
                for v in views:
                    f = v["frame"]
                    if f not in original:
                        continue
                    a, b, c, d = original[f]
                    x, y, u, w = v["box"]
                    roi = [max(a, x), max(b, y), min(c, u), min(d, w)]
                    if roi[0] < roi[2] and roi[1] < roi[3]:
                        boxes[f] = roi
                if len(boxes) >= 2:
                    box_leads[uid] = boxes
        if r["state"] == "duplicate" and (
            r.get("peer") == uid or r.get("peer") not in rows.keys() | packet["existing"].keys()
        ):
            issues[uid] = "unknown peer"
        if uid not in issues:
            result[uid] = r
    for uid in rows.keys() - result.keys():
        issues.setdefault(uid, "omitted")
    return result, issues
