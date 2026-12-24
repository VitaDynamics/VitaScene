"""Keep photographed instances independent of template search and draft membership.

A search term is never an instance. Declared observations remain hypotheses.
This module reports omissions and contradictions without changing the scene.
"""

import re

from .item_surfaces import bounds
from .protocol import array
from .protocol import record as object_schema
from .scene_budget import DEFAULT
from .structure_protocol import errors

_NAME = dict(type="string", maxLength=90)
_OBS = object_schema(
    dict(
        uid=_NAME,
        frames=array(dict(type="integer", minimum=0), 1, 6),
        relation=dict(
            type="string",
            enum=["on", "above", "faces", "clear"],
            description="Omit to keep a prior relation. Use clear without target to withdraw it.",
        ),
        target=dict(**_NAME, description="Another object UID. Omit structural supports."),
    ),
    ["uid", "frames"],
)
OBSERVED = array(_OBS, 0, 12)


def observed_schema(budget):
    """Instance count per search term. Camera citations per instance stay unchanged."""
    return array(_OBS, 0, OBSERVED["maxItems"] * budget.factor)


def extract(queries, seen, registry, *, budget=DEFAULT):
    """Split independent lookups and collect only explicit, already delivered RGB leads."""
    clean, accepted, issues = [], [], []
    limit = observed_schema(budget)["maxItems"]
    for i, query in enumerate(queries):
        if not isinstance(query, dict) or "observed" not in query:
            clean.append(query)
            continue
        lookup = query.copy()
        entries = lookup.pop("observed")
        clean.append(lookup)
        label = lookup.get("query")
        if not isinstance(label, str) or not label.strip() or not label.isprintable() or len(label) > 90:
            issues.append(f"queries[{i}] invalid purpose")
            continue
        if not isinstance(entries, list) or len(entries) > limit:
            issues.append(f"queries[{i}].observed expects up to {limit} instances")
            continue
        for j, entry in enumerate(entries):
            path = f"queries[{i}].observed[{j}]"
            bad = list(errors(entry, _OBS, path))
            if bad:
                issues.extend(bad)
                continue
            uid = entry["uid"]
            target = entry.get("target")
            if not re.fullmatch("[A-Za-z0-9_-]+", uid):
                issues.append(f"{path} invalid uid")
                continue
            needs_target = entry.get("relation") not in (None, "clear")
            if needs_target != (target is not None) or (
                target is not None and (target == uid or not re.fullmatch("[A-Za-z0-9_-]+", target))
            ):
                issues.append(f"{path} use a different target UID for on/above/faces, none for clear")
                continue
            if missing := sorted(set(entry["frames"]) - seen):
                issues.append(f"{path} open frames {missing} before registering")
                continue
            if uid not in registry and len(registry) >= budget.assets:
                issues.append(f"{path} instance limit reached ({budget.assets})")
                continue
            row = dict(purpose=label, **entry)
            row["frames"] = list(dict.fromkeys(entry["frames"]))
            history = registry.setdefault(uid, [])
            if not history or row != history[-1]:
                history.append(row)
            if uid not in accepted:
                accepted.append(uid)
    return clean, accepted, issues


def latest(registry):
    """Lookup refinements and changes of relationship have independent lifetimes."""
    result = []
    for entries in registry.values():
        record = entries[-1].copy()
        link = next((e for e in reversed(entries) if "relation" in e), None)
        if link and link["relation"] != "clear":
            record.update(relation=link["relation"], target=link["target"])
            if record["frames"] != link["frames"]:
                record["relation_frames"] = link["frames"]
        else:
            record.pop("relation", None)
        result.append(record)
    return result


def _relation(record, source, target, offers):
    """Only check the predicates which can be tested without semantic inference."""
    kind = record["relation"]
    lo, hi = bounds(target)
    x, y, z = source["position"]
    if kind == "on":
        if abs(z - hi[2]) > 0.04 or not (lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]):
            return "check_support"
    elif kind == "above":
        if z + source["size"][2] * 0.5 <= (lo[2] + hi[2]) * 0.5:
            return "check_vertical_order"
    elif kind == "faces":
        turns = offers.get(source["asset"], {}).get("directions_by_turn")
        front = turns[source["turn"]] if turns else None
        if front not in ("+X", "-X", "+Y", "-Y"):
            return "direction_unknown"
        axis = int(front[-1] == "Y")
        sign = 1 if front[0] == "+" else -1
        if sign * ((hi[axis] + lo[axis]) * 0.5 - source["position"][axis]) < 0:
            return "check_facing"
    return "no_contradiction"


def audit(registry, items, retired, offers, evidence):
    """Check the exact declared UID and its original witnesses, irrespective of later citations."""
    subjects = []
    columns = {k: i for i, k in enumerate(evidence.keys)} if registry else {}
    for record in latest(registry):
        uid = record["uid"]
        subject = dict(record)
        subjects.append(subject)
        if target := record.get("target"):
            # An unbound name may denote architecture, a typo or an object that
            # has not been declared yet. It is not evidence of a missing asset.
            if target in items:
                subject["target_state"] = "placed"
                if uid in items:
                    subject["link"] = _relation(record, items[uid], items[target], offers)
            elif target in retired or target in registry:
                subject["target_state"] = "retired" if target in retired else "unplaced"
                subject["link"] = "missing_target"
            else:
                subject["target_state"] = "unresolved_reference"
                subject["link"] = "unresolved_reference"
        if uid not in items:
            old = retired.get(uid)
            subject["state"] = "retired" if old else "unplaced"
            if old:
                subject["reason"] = old["reason"]
            continue
        col = columns.get(uid + "/items/0")
        status = "untested"
        if col is not None:
            counts = evidence.counts[record["frames"], col]
            subject["interior_early_matched"] = counts.tolist()
            area, early, matched = counts.T
            usable = area >= evidence.minimum
            good = usable & (matched >= 0.60 * area)
            bad = usable & (early >= 0.60 * area)
            if good.any():
                status = "mixed_views" if bad.any() else "local_support"
            elif bad.any():
                status = "early_hit"
            else:
                status = "weak_support" if usable.any() else "not_visible_enough"
        subject["state"] = status
    return subjects


def feedback(subjects, changes, previous=(), *, pairs=(), factor=1):
    """Give missing leads precedence. Never propose a deletion or choose a new ID."""
    paired = {p[k]["uid"] for p in pairs for k in ("source", "target")}
    pending = []
    for entry in subjects:
        if (
            "original_views" not in entry
            and entry["uid"] in paired
            and entry.get("link")
            not in {
                "missing_target",
                "unresolved_reference",
            }
        ):
            continue
        link = entry.get("link")
        if entry["state"] == "retired" or (
            "original_views" not in entry
            and entry["state"] in {"local_support", "not_visible_enough", "weak_support"}
            and link in {None, "no_contradiction", "direction_unknown"}
        ):
            continue
        pending.append({k: v for k, v in entry.items() if k != "interior_early_matched"})
    pending = [q for q in pending if q not in previous]

    def order(q):
        if "original_views" in q:
            return 0
        if q.get("link") == "missing_target" or (
            q["state"] == "unplaced" and q.get("target_state") == "placed"
        ):
            return 0
        if q.get("link") == "unresolved_reference":
            return 3
        return 1 if q["state"] == "unplaced" else 2

    pending.sort(key=order)

    def priority(c):
        return (
            bool(c.get("expanded_hosts")) or c["status"] == "replacement_candidate",
            c["status"] not in {"source_removed", "target_removed"},
        )

    lost = []
    covered = set()
    for entry in sorted([c for c in changes if c["before"]], key=priority):
        hosts = set(entry.get("expanded_hosts", {}).values())
        if hosts and hosts <= covered:
            continue
        covered.update(hosts)
        lost.append(entry)
    if not (pending or lost or pairs):
        return {}
    return dict(
        review_instances=pending[: max(0, 5 * factor - len(pairs))],
        **(
            dict(
                review_pairs=pairs,
                pair_action="A plausible relation can still be misplaced. Check each member separately against RGB and depth. For stacks verify the host top before positioning the upper item. Do not move a whole group on one vote.",
            )
            if pairs
            else {}
        ),
        changed_links=lost[: 3 * factor],
        action="Check both endpoints in RGB. For original_views check the occluder or whether the UID moved to another object. An unresolved_reference is only an unbound name. Keep uncertainties pending. Never infer companions from a group or erase on one conflict.",
    )


_SOFT = re.compile(
    r"\b(bedding|bed ?linen|duvets?|quilts?|blankets?|bed ?covers?|bedspreads?|"
    r"(?:draped|sofa|seat|chair) covers?|pillows?|cushions?|headboards?|throws?|"
    r"plush(?: toys?)?|cloth|clothing|coats?)\b|"
    r"床品|被褥|被子|床单|床罩|床头软包|床头板|枕头|靠垫|抱枕|毯子|毛绒玩具|沙发套|衣物",
    re.I,
)
_CONTAINER = re.compile(
    r"\b(box(?:es)?|bins?|baskets?|containers?|organizers?|crates?|hampers?|"
    r"trunks?|cartons?|suitcases?)\b|箱|收纳盒|筐|篮",
    re.I,
)


def incompatible_substitutes(registry, proposals, offers):
    """A generic container cannot stand in for a declared fabric or upholstery observation.

    Use the first observation, never a UID substring, spatial proximity or the template search
    alone. A later reidentification as an actual box needs a fresh pair of cited observations.
    """
    rejected = []
    for item in proposals:
        uid, asset = item["uid"], item["asset"]
        offer = offers.get(asset, {})
        entries = registry.get(uid)
        if not entries or (
            offer.get("family") != "box" and asset not in ("cardboardBoxClosed", "cardboardBoxOpen")
        ):
            continue
        purpose = entries[0].get("purpose", "")
        if not _SOFT.search(purpose) or _CONTAINER.search(purpose):
            continue
        latest = entries[-1]
        cited = set(latest.get("frames", ())).intersection(item.get("frames", ()))
        if (
            _CONTAINER.search(latest.get("purpose", ""))
            and len(cited) >= 2
            and cited.difference(entries[0]["frames"])
        ):
            continue
        rejected.append(
            dict(
                uid=uid,
                observed=purpose,
                rejected_asset=asset,
                action="Container template incompatible. Keep the host and leave this UID pending "
                "unless an exact template fits or new RGB evidence identifies a real container.",
            )
        )
    return rejected


def group_review(items, issues):
    """Point out repeated citations on failed siblings. Do not infer object counts from a group."""
    failed = {
        row["uid"]: row
        for row in issues
        if isinstance(row, dict) and ("inspect_pair" in row or row.get("check") == "projection")
    }
    groups = {}
    for uid, item in items.items():
        if not item.get("assembly") or not item.get("frames"):
            continue
        key = item["assembly"], item["asset"], tuple(sorted(set(item["frames"])))
        groups.setdefault(key, []).append(uid)
    result = []
    for (assembly, asset, frames), members in groups.items():
        weak = [uid for uid in members if uid in failed]
        if len(weak) >= 2:
            result.append(
                dict(
                    assembly=assembly,
                    asset=asset,
                    shared_frames=list(frames),
                    members=len(members),
                    failed=len(weak),
                    inspect_separately=weak[:12],
                    action="Check count, spacing and each UID against its own close views. "
                    "Do not copy one pose or citation across the group.",
                )
            )
    return sorted(result, key=lambda row: -row["failed"])[:3]
