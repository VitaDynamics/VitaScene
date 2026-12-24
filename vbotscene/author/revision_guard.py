"""Compare measured furniture revisions on a fixed inventory, without editing either draft.

This is a local trial filter. A pass still needs a real gain, a calibrated whole-frame
comparison and the ordinary full-scene checks. No failure here authorizes removing an item.
"""

import json
from collections import Counter


def _contact(row):
    # Renderer slots on cut walls can change. Keep the observed host and both
    # participants, including the second wall in a wall-wall contact.
    kind = row.get("kind", "contact")
    a, b = row["a"], row["b"]
    if kind.startswith("wall_"):
        a, b = row.get("source_wall", a), row.get("other_wall", b)
    else:
        b = row.get("source_wall", b)
    return " ".join([kind, *sorted([a, b])])


def _checks(rows, incomplete):
    """Compare concrete causes. Advice, contact serial numbers and suggested cameras can change."""
    for row in rows:
        if isinstance(row, str):
            yield row
            continue
        kind = row.get("check")
        if kind in ("full", "low", "front", "door"):
            examples = row.get("examples", [])
            count = row["count"]
            if kind == "door":
                # Projection.network places advisory messages after its blockers.
                examples = examples[:count]
            else:
                examples = [r for r in examples if r.get("blocking", True)]
            if count != len(examples):
                incomplete.add(f"incomplete {kind} blockers")
            for r in examples:
                if kind == "door":
                    yield f"door {r}"
                elif kind == "front":
                    yield f"front {r['key']} {r['wall']}"
                else:
                    yield f"{kind} {_contact(r)}"
        elif kind in ("full_walk", "low_walk"):
            # _checks retains at most six hits, camera_path retains eight inside frames.
            hits = row["hits"]
            if len(hits) >= 6:
                incomplete.add(f"incomplete {kind} hits")
            for hit in hits:
                frames = hit["frames"]
                if "count" in hit:
                    if hit["count"] != len(frames):
                        incomplete.add(f"incomplete {kind} frames {hit['key']}")
                    for frame in frames:
                        yield f"{kind} inside {hit['key']} {frame}"
                else:
                    yield f"{kind} crossing {hit['key']} {frames}"
        elif kind == "projection":
            yield f"projection {row['uid']}"
        elif "inspect_pair" in row:
            yield f"citation {row['uid']}"
        elif "covered_fraction" in row:
            yield f"floor {row['key']}"
        elif "mounting" in row:
            yield f"mount {row['key']} {kind}"
        elif kind == "loss" and "uids" in row:
            for uid in row["uids"]:
                yield f"loss {row.get('edge', '')} {uid}"
        elif kind == "unoffered":
            for uid, asset in row["items"].items():
                yield f"unoffered {uid} {asset}"
        elif kind == "refit":
            yield f"refit {row['uid']} {row['reason']}"
        else:
            # Preserve unknown checks in full. Equal totals cannot identify the same failure.
            yield json.dumps(row, sort_keys=True, ensure_ascii=False)


def _item_delta(uid, moved, old, new, reasons, gains, exposure_checks):
    """Evaluate each endpoint and each untouched neighbour against its own previous evidence."""
    if moved and (not new["positive_pair"] or new["severe"]):
        reasons.append(f"{uid} refit lacks independent support")
    elif old["severe"] and not new["severe"] and not new["positive_pair"]:
        reasons.append(f"{uid} conflict disappeared without independent support")
    if new["severe"] and not old["severe"]:
        reasons.append(f"{uid} new severe conflict")
    for key in ("positive_pair", "cited_depth_pair"):
        if old[key] and not new[key]:
            reasons.append(f"{uid} lost {key}")
        if new[key] and not old[key] and not new["severe"]:
            gains.append(f"{uid} gained {key}")

    # Allow a few raster edge pixels, never a percentage large enough to hide
    # another whole near-view footprint (64 px at the reference resolution).
    for key in ("matched_pixels", "early_pixels"):
        prior, current = old[key], new[key]
        tolerance = min(63, max(4, int(prior * 0.005)))
        improvement = current - prior if key == "matched_pixels" else prior - current
        if improvement < -tolerance:
            reason = f"{uid} {key} {prior}->{current}"
            reasons.append(reason)
            if (
                not moved
                and key == "early_pixels"
                and new["matched_pixels"] > old["matched_pixels"]
                and new.get("near_pixels", 0) > old.get("near_pixels", 0)
            ):
                # Still a failure until a ray-by-ray comparison proves it was newly exposed.
                exposure_checks[uid] = reason
        # Disappearing from view is not a repair of an early hit.
        if improvement > tolerance and new["positive_pair"] and not new["severe"]:
            gains.append(f"{uid} {key} {prior}->{current}")


def _observed(draft):
    """Saved JSON drafts also contain the independent registration cameras."""
    facts = set()
    for row in draft.get("observed_instances", ()):
        uid = row["uid"]
        if row["state"] in ("local_support", "mixed_views"):
            facts.add(f"{uid} registration {sorted(row['frames'])}")
        if row.get("link") == "no_contradiction":
            facts.add(f"{uid} {row['relation']} {row['target']}")
    return facts


def _edges(draft):
    return {(e["kind"], e["source"], e["target"]) for e in draft["links"]["edges"]}


def review_delta(before, after):
    """Return a JSON-friendly comparison of saved session rows or their full vN.json forms.

    A no-op can be safe with no gains. Truncated checks are indeterminate, never a gain.
    This function cannot approve a change of identity or a retirement.
    """
    reasons, gains = [], []
    exposure_checks = {}
    incomplete = set()

    def failures(draft):
        rows = draft.get("blocking", draft.get("hard"))
        if rows is None:
            incomplete.add("missing blockers")
            return Counter()
        return Counter(_checks(rows, incomplete))

    prior, current = failures(before), failures(after)
    added = sorted((current - prior).elements())
    resolved = [] if incomplete else sorted((prior - current).elements())
    reasons.extend(f"new {item}" for item in added)
    gains.extend(f"resolved {item}" for item in resolved)
    items, trial = before["items"], after["items"]
    if items.keys() != trial.keys():
        reasons.append("inventory changed")
    pending = set(before.get("needs_review", before.get("protected", ())))
    for uid in sorted(set(after.get("needs_review", after.get("protected", ()))) - pending):
        reasons.append(f"{uid} newly pending")

    old = before.get("raw_views", before.get("rays", {}))
    new = after.get("raw_views", after.get("rays", {}))
    moved = []
    vote_fields = {"positive_pair", "cited_depth_pair", "severe", "matched_pixels", "early_pixels"}
    for uid in sorted(items.keys() & trial.keys()):
        changed = any(
            items[uid].get(k) != trial[uid].get(k) for k in ("asset", "position", "size", "turn")
        )
        if changed:
            moved.append(uid)
        if not all(vote_fields <= rays.get(uid, {}).keys() for rays in (old, new)):
            incomplete.add(f"{uid} missing depth votes")
            continue
        _item_delta(uid, changed, old[uid], new[uid], reasons, gains, exposure_checks)

    if any("edges" not in (r.get("links") or {}) for r in (before, after)):
        incomplete.add("missing relation snapshot")
    else:
        previous, candidate = _edges(before), _edges(after)
        for kind, a, b in sorted(previous - candidate):
            reasons.append(f"lost {kind} {a} {b}")
        for kind, a, b in sorted(candidate - previous):
            if all(
                new.get(i, {}).get("positive_pair") and new[i].get("severe") is False for i in (a, b)
            ):
                gains.append(f"gained {kind} {a} {b}")

    for fact in sorted(_observed(before) - _observed(after)):
        reasons.append(f"lost {fact}")
    reasons.extend(sorted(incomplete))
    return dict(
        safe=not reasons,
        reasons=reasons,
        gains=gains,
        added=added,
        resolved=resolved,
        moved=moved,
        exposure_checks=exposure_checks,
    )
