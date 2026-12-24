"""Branch-local instance identities. Scene array indices are addresses for one version only."""

import re
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
from itertools import combinations
from math import dist

from .anchor_evidence import _requirements
from .fixed_assets import _bounds, _kind

# A local edit may keep its receipt. Larger changes need a fresh observation, even
# if the object is the only item of that kind left in the room.
_MAX_STEP = 0.50
_MARGIN = 0.09


def _family(asset):
    if kind := _kind(asset):
        return kind
    for category, stems in (
        ("screen", ("computerScreen", "laptop")),
        ("chair", ("loungeDesignChair", "stool")),
        ("shelf", ("bookcaseOpen", "coatRack")),
        ("storage", ("kitchenCabinet", "cabinetBed", "bathroomCabinet")),
        ("appliance", ("kitchen", "hood", "dryer", "toaster")),
    ):
        if asset.startswith(stems):
            return category
    return asset


def _inventory(scene, catalog=None):
    must = _requirements(scene, catalog)
    for group in scene["objects"]:
        if group["role"] not in ("furniture", "other") or "flight" in group:
            continue
        for field in ("items", "boxes", "cylinders"):
            for j, geometry in enumerate(group.get(field, ())):
                key = f"{group['id']}/{field}/{j}"
                kind = _family(geometry[0]) if field == "items" else field
                yield (
                    key,
                    dict(
                        key=key,
                        family=must.get(key, kind),
                        required=key in must,
                        geometry=deepcopy(geometry),
                    ),
                )


# These optional kit meshes serve more than one function. Keep the geometric
# family unchanged so a bedside cabinet never inherits an unrelated wardrobe.
_OPTIONAL_ROLES = {
    "sideTable": ("desk",),
    "sideTableDrawers": ("storage",),
    "cardboardBoxOpen": ("storage",),
    "cardboardBoxClosed": ("storage",),
    "stairs": ("stairs",),
}


def _part_categories(part):
    if "anchor_category" in part:
        return (part["anchor_category"],)
    kind = part["family"]
    if part["required"]:
        return (kind,)
    if kind in ("storage", "shelf"):
        return ("storage", "shelf", "other")
    stem = part["geometry"][0]
    # Unknown stems remain useful as geometry families but are not protocol enums.
    known = (kind,) if kind != stem or _kind(stem) else ()
    return (*known, *_OPTIONAL_ROLES.get(stem, ()), "other")


def _accept(part, category):
    if part["family"] == "boxes" and not part["required"]:
        return True
    return category in _part_categories(part)


def template_categories(asset, catalog=None):
    """Use the same item inventory as submit, including fixed-item exceptions."""
    return _native_categories(asset)


@lru_cache(maxsize=256)
def _native_categories(asset):
    group = dict(id="item", role="furniture", items=[[asset]])
    _, part = next(_inventory(dict(objects=[group])))
    return _part_categories(part)


def category_conflict(key, uid, asset, category, registered_asset, appearance, catalog=None):
    allowed = template_categories(asset, catalog)
    if category not in allowed:
        return dict(
            key=key,
            uid=uid,
            asset=asset,
            category=category,
            allowed_categories=list(allowed),
            registered_asset=registered_asset,
            appearance=appearance,
        )


def category_message(conflicts):
    return "Template/category mismatch. " + " | ".join(
        f"{c['key']} ({c['uid']}), template {c['asset']}, registered "
        f"{c['registered_asset'] or 'unspecified'}, category {c['category']}, "
        f"allowed {'/'.join(c['allowed_categories'])}, color {c['appearance'] or 'missing'}"
        for c in conflicts
    )


def _position(part):
    geom = part["geometry"]
    if len(geom) == 6:  # cylinder
        x, y, z, radius, height = geom[:5]
        return (x, y, z + height / 2), (radius * 2, radius * 2, height)
    lo, hi = _bounds(geom)
    return tuple((lo + hi) / 2), (*sorted((hi - lo)[:2]), hi[2] - lo[2])


def _matches(old, new):
    """Prefer a unique exact match across any permutation, including a group rename."""
    signatures = defaultdict(lambda: ([], []))
    for side, parts in enumerate((old, new)):
        for key, part in parts.items():
            geom = part["geometry"]
            token = part["family"], tuple(geom if len(geom) == 8 else geom[:-1])
            signatures[token][side].append(key)
    origin, target = {}, {}
    for prior, current in signatures.values():
        if prior and current:
            if len(prior) == len(current) == 1:
                yield prior[0], current[0], "exact"
            # Multiple indistinguishable parts cannot inherit by list order.
        elif prior:
            origin.update((k, _position(old[k])) for k in prior)
        else:
            target.update((k, _position(new[k])) for k in current)

    # Residual edits must be mutually unambiguous in the same family and group.
    forward, reverse = defaultdict(list), defaultdict(list)
    for uid, (start, sizes) in origin.items():
        source = old[uid]
        for key, (end, dims) in target.items():
            if source["family"] != new[key]["family"]:
                continue
            if source["key"].rsplit("/", 1)[0] != key.rsplit("/", 1)[0]:
                continue
            delta = dist(start, end)
            if delta > _MAX_STEP or any(
                max(a, b) > 2 * min(a, b) for a, b in zip(sizes, dims, strict=True)
            ):
                continue
            forward[uid].append((delta, key))
            reverse[key].append((delta, uid))

    def best(options):
        options.sort()
        if len(options) == 1 or options[1][0] - options[0][0] >= _MARGIN:
            return options[0][1]

    for uid, options in forward.items():
        key = best(options)
        if key and best(reverse[key]) == uid:
            yield uid, key, "local"


def _distinct(a, b):
    """One shared view must actually distinguish the two tight image regions."""
    for frame, x, y, u, v in a:
        for other, i, j, p, q in b:
            if frame == other:
                overlap = max(0, min(p, u) - max(x, i)) * max(0, min(q, v) - max(y, j))
                if 2 * overlap < min((u - x) * (v - y), (p - i) * (q - j)):
                    return True
    return False


def _conflicts(instances, warnings, unresolved, needs=None):
    """Reject duplicate fixed-object claims, preserving legitimate assemblies and crops."""
    issues = defaultdict(dict)
    review = defaultdict(dict)
    claims = [p for p in instances.values() if p["evidence"]]
    # Two patches may be inside identical crops. Compare the measured samples
    # rather than pretending that every pixel of the rectangle was claimed.
    samples = {
        p["uid"]: {
            f: set(values)
            for f, values in p["evidence"].get("sample_pixels", {}).items()
            if len(values) >= 3
        }
        for p in claims
    }
    for a, b in combinations(claims, 2):
        left, right = a["evidence"], b["evidence"]
        ra, rb = left["rectangles"], right["rectangles"]
        shared = a["anchor_ids"] and set(a["anchor_ids"]) == set(b["anchor_ids"])
        same = ra and sorted(ra) == sorted(rb)
        sa, sb = samples[a["uid"]], samples[b["uid"]]
        overlap = [len(sa[f] & sb[f]) / min(len(sa[f]), len(sb[f])) for f in sa.keys() & sb.keys()]
        repeated = sum(x >= 0.7 for x in overlap) >= 2
        coincident = (
            left.get("center_m") is not None
            and right.get("center_m") is not None
            and dist(left["center_m"], right["center_m"]) < _MARGIN
        )
        if not (shared or same or coincident or repeated):
            continue
        if shared:
            reason = tuple(sorted(a["anchor_ids"]))
        elif same:
            reason = tuple(tuple(r) for r in sorted(ra))
        elif coincident:
            reason = tuple(left["center_m"])
        else:
            reason = ("samples", a["uid"])
        # Related components can share the view of a larger unit. Keep them
        # reviewable until each component has its own distinguishable support.
        assembly = a["assembly"] == b["assembly"] and a["category"] != b["category"]
        independent = (shared and _distinct(ra, rb)) or (
            same and not shared and overlap and max(overlap) < 0.10
        )
        reject = (shared or same) and not (assembly or independent) and a["required"] and b["required"]
        if reject and needs is not None:
            needs.update((a["key"], b["key"]))
        if not independent and not reject:
            unresolved.update((a["uid"], b["uid"]))
        # A reused desktop row can contain dozens of components. Report each
        # affected member once per evidence group, not once per pair.
        group = (issues if reject else review)[reason]
        for obj in (a, b):
            group[obj["uid"]] = f"{obj['key']}={obj['category']} ({obj['uid']})"

    hint = "Use locate_asset with distinct anchors or disjoint tight boxes in a common near view."
    for group in review.values():
        warnings.append("Check shared evidence for " + ", ".join(group.values()) + ". " + hint)
    if not issues:
        return []
    sets = " | ".join(", ".join(group.values()) for group in issues.values())
    return ["Duplicate instance evidence in " + sets + ". " + hint]


def _diagnose(snapshot, needs=None):
    """Recompute evidence distances for the actual candidate being reviewed."""
    instances = snapshot["instances"]
    unresolved = set()
    displaced, weak, warnings = [], [], []
    for uid, item in instances.items():
        row = item["evidence"]
        label = f"{item['key']}={item['category']} ({uid})"
        if item["status"] != "measured_surface":
            unresolved.add(uid)
            if row:
                weak.append(
                    f"{label} {row['status']}. Use locate_asset with a second independent near view."
                )
        if row and row.get("center_m") is not None:
            lo, hi = _bounds(item["geometry"])
            center = row["center_m"]
            error = dist(center, [max(a, min(b, x)) for a, b, x in zip(lo, hi, center, strict=True)])
            item["outside_m"] = round(error, 4)
            if error > _MAX_STEP:
                unresolved.add(uid)
                displaced.append(
                    (
                        error,
                        f"{label} measured point {center} is {error:.2f}m outside the box. Recheck the anchor or move this item.",
                    )
                )
    for claim in snapshot["detached"]:
        if claim["reason"] == "category_changed" and claim["version"] == snapshot["version"]:
            key = claim["key"]
            if key not in snapshot["by_key"]:
                continue  # missing mandatory identity is already a hard error
            current = instances[snapshot["by_key"][key]]
            warnings.append(
                f"{key} is {current['family']}, ignored {claim['category']} ({claim['uid']}). Use locate_asset for the actual item if it needs evidence."
            )
    problems = _conflicts(instances, warnings, unresolved, needs)
    snapshot["warnings"] = [msg for _, msg in sorted(displaced, reverse=True)] + warnings + weak
    snapshot["unresolved"] = sorted(unresolved)
    return problems


class IdentityError(ValueError):
    """Evidence binding failed for these slots. Do not infer slots from prose."""

    def __init__(self, issues, keys, category_conflicts=()):
        super().__init__(" ".join(issues))
        self.keys = sorted(set(keys))
        self.category_conflicts = list(category_conflicts)


class IdentityLedger:
    """Register observations, stage a candidate, commit only after native checks succeed."""

    def __init__(self, *, require_instance_rgb=False, catalog=None):
        self.catalog = catalog
        self.require_instance_rgb = require_instance_rgb
        self._versions = {}
        self._pending = {}
        self._replaced = []
        self._draft = None

    def register(self, uid, row, anchor_ids, appearance=None, facing=None, *, asset=None):
        """A new measurement supersedes any pending claim for this uid or address."""
        if not isinstance(uid, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", uid):
            raise ValueError("Use a stable uid of 1–96 letters, digits, underscores or hyphens")
        if not isinstance(anchor_ids, (list, tuple)) or not all(
            isinstance(a, str) and a for a in anchor_ids
        ):
            raise ValueError("Give anchor_ids as an array of spatial anchor IDs")
        key = row["key"]
        claim = dict(
            uid=uid,
            key=key,
            category=row["category"],
            assembly=row["assembly"],
            evidence=deepcopy(row),
            anchor_ids=list(dict.fromkeys(anchor_ids)),
            appearance=appearance if appearance is not None else row.get("appearance"),
            facing=facing if facing is not None else row.get("facing"),
        )
        if asset is not None:
            claim["registered_asset"] = asset
        for other, old in list(self._pending.items()):
            if other == uid or old["key"] == key:
                if other == uid and old["category"] == claim["category"]:
                    for field in ("appearance", "facing"):
                        if claim[field] is None:
                            claim[field] = old[field]
                self._replaced.append(dict(old, reason="superseded"))
                del self._pending[other]
        self._pending[uid] = claim
        self._draft = None
        return deepcopy(row)

    def correct_category(self, uid, key, assembly, category, asset):
        """Only explicit relabelling of a pending, measured, optional item."""
        claim = self._pending.get(uid)
        allowed = template_categories(asset, self.catalog) if asset else ()
        if not (
            claim
            and claim["key"] == key
            and claim["assembly"] == assembly
            and "/items/" in key
            and claim.get("registered_asset") == asset
            and "other" in allowed
            and category in allowed
            and claim["category"] not in allowed
            and claim["evidence"]["status"] == "measured_surface"
        ):
            raise ValueError(
                "Use locate_asset with RGB evidence for fixed assets, weak observations, "
                "or a changed identity, template, assembly or slot."
            )
        row = dict(
            claim["evidence"], category=category, appearance=claim["appearance"], facing=claim["facing"]
        )
        return self.register(uid, row, claim["anchor_ids"], asset=asset)

    def bind(self, scene, base, version):
        """Resolve this proposal against its stated parent. Failed edits can be retried."""
        self._draft = None
        if version in self._versions or (base is not None and base not in self._versions):
            raise ValueError("Use a new version and an accepted parent")
        parts = dict(_inventory(scene, self.catalog))
        parent = self._versions.get(base, {})
        old = parent.get("instances", {})
        detached = list(parent.get("detached", [])) + self._replaced
        instances, by_key = {}, {}
        conflicts = {}

        def add(part, identity, source):
            key, uid = part["key"], identity["uid"]
            item = deepcopy({**identity, **part, "source": source})
            row = item["evidence"]
            item["status"] = row["status"] if row else "unobserved"
            if row:
                row["key"] = key
                for field in ("uid", "appearance", "facing", "anchor_ids"):
                    if field in row:
                        row[field] = item[field]
            instances[uid] = item
            by_key[key] = uid

        for uid, claim in self._pending.items():
            key = claim["key"]
            if key not in parts or not _accept(parts[key], claim["category"]):
                reason = "absent" if key not in parts else "category_changed"
                detached.append(dict(claim, version=version, reason=reason))
                if self.require_instance_rgb and key in parts and "/items/" in key:
                    conflicts[key] = category_conflict(
                        key,
                        uid,
                        parts[key]["geometry"][0],
                        claim["category"],
                        claim.get("registered_asset"),
                        claim["appearance"],
                        self.catalog,
                    )
                continue
            current = claim.copy()
            if uid in old and old[uid]["category"] == claim["category"]:
                for field in ("appearance", "facing"):
                    if current[field] is None:
                        current[field] = old[uid][field]
            add(parts[key], current, "registered")

        matches = list(_matches(old, parts))
        # A pending measurement can still point at its old index after a group
        # permutation. If both prior objects survive exactly, keep their own
        # evidence and warn about the detached claim. Never silently discard
        # a new category or color for the same object.
        exact = {uid: key for uid, key, source in matches if source == "exact"}
        for uid, key, source in matches:
            identity = old[uid]
            if uid in instances or key in by_key:
                continue
            if parts[key]["required"] and not identity["evidence"]:
                continue
            if identity["evidence"] and not _accept(parts[key], identity["category"]):
                continue
            if key in conflicts:
                pending = conflicts[key]["uid"]
                claim = self._pending[pending]
                if (
                    source != "exact"
                    or pending == uid
                    or pending not in exact
                    or by_key.get(exact[pending], pending) != pending
                    or any(
                        claim[field] not in (None, old[pending][field])
                        for field in ("category", "appearance", "facing", "assembly", "anchor_ids")
                    )
                ):
                    continue
                del conflicts[key]
            add(parts[key], identity, source)

        absent = []
        for i, (key, part) in enumerate(parts.items()):
            if key in by_key or key in conflicts:
                continue
            if part["required"]:
                absent.append(f"{key}={part.get('anchor_category', part['family'])}")
                continue
            uid = f"auto_v{version}_{i}"
            while uid in instances or uid in self._pending or uid in old:
                uid += "_"
            add(
                part,
                dict(
                    uid=uid,
                    category=part.get("anchor_category", part["family"]),
                    assembly=None,
                    anchor_ids=[],
                    appearance=None,
                    facing=None,
                    evidence=None,
                ),
                "unobserved",
            )
        for uid, identity in old.items():
            if uid not in instances:
                detached.append(dict(identity, version=version, reason="no_current_binding"))
        draft = dict(
            version=version,
            base=base,
            instances=instances,
            by_key=by_key,
            detached=detached,
        )
        needs = set(parts) - by_key.keys()
        issues = _diagnose(draft, needs)
        if conflicts:
            issues.append(category_message(conflicts.values()))
        if self.require_instance_rgb:
            missing = [
                f"{p['key']} ({p['geometry'][0]})"
                for p in instances.values()
                if "/items/" in p["key"] and not p.get("appearance")
            ]
            if missing:
                needs.update(
                    p["key"]
                    for p in instances.values()
                    if "/items/" in p["key"] and not p.get("appearance")
                )
                issues.append(
                    "Call locate_asset with #RRGGBB appearance and distinct original RGB evidence "
                    "for each template below (category other for unmatched kinds). Reuse the UID "
                    "on a move. Omit speculative clutter if unconfirmed. Then submit with "
                    "retry_returned=true. Missing: " + ", ".join(missing)
                )
        if absent:
            issues.insert(
                0,
                "Call locate_asset for each unresolved identity using its current key and fresh evidence: "
                + ", ".join(absent),
            )
        if issues:
            raise IdentityError(issues, needs, conflicts.values())
        self._draft = draft
        return {
            k: deepcopy(instances[u]["evidence"]) for k, u in by_key.items() if instances[u]["evidence"]
        }

    def receipts(self, keys):
        """Return the pending observations relevant to a failed binding only."""
        return {p["key"]: p for p in self._pending.values() if p["key"] in keys}

    def commit(self, version):
        if not self._draft or self._draft["version"] != version:
            raise ValueError("No staged bindings for this version")
        self._versions[version] = self._draft
        self._pending.clear()
        self._replaced.clear()
        self._draft = None

    def report(self, version, scene=None):
        """A reviewed fit edits geometry in place. It cannot acquire or swap identities."""
        if version not in self._versions:
            raise ValueError("Unknown committed identity version")
        snapshot = deepcopy(self._versions[version])
        if scene is None:
            return snapshot
        parts = dict(_inventory(scene, self.catalog))
        by_key = snapshot["by_key"]
        if parts.keys() != by_key.keys():
            raise ValueError("Reviewed fit changed instance keys")
        instances = snapshot["instances"]
        for uid, key, match in _matches(instances, parts):
            if match == "exact" and uid != by_key[key]:
                raise ValueError(f"Reviewed fit moved {uid} into another instance slot {key}")
        for key, part in parts.items():
            item = instances[by_key[key]]
            if item["family"] != part["family"]:
                raise ValueError(
                    f"Reviewed fit changed the category of {key} from {item['family']} to {part['family']}"
                )
            if item["geometry"] != part["geometry"]:
                item["fit_shift_m"] = round(dist(_position(item)[0], _position(part)[0]), 4)
                item["geometry"] = part["geometry"]
        _diagnose(snapshot)
        return snapshot
