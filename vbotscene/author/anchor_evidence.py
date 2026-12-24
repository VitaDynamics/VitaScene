"""Bind measured asset identities to a submitted scene and its chosen parent."""

import re
from copy import deepcopy

from ..stairs import _flights
from .fixed_assets import _anchors, _kind

# A label is shared by every part in a group. Only dedicated proxies have a
# sufficiently specific identity to request a rectangle for an individual box.
_BOX_NAMES = {
    "console": r"\b(?:tv|television) (?:cabinet|console|stand|unit)\b|电视柜",
    "tv": r"\b(?:tv|television)\b|电视机?",
    "bed": r"\bbeds?\b|双人床|单人床|上下床|\b床\b",
    "storage": r"\b(?:wardrobes?|closets?|cabinets?|cupboards?|storage)\b|衣柜|橱柜|储物柜",
    "fridge": r"\b(?:fridge|refrigerator)\b|冰箱",
    "washer": r"\b(?:washer|washing machine)\b|洗衣机",
    "desk": r"\b(?:desk|table)\b|餐桌|书桌|办公桌|桌子",
    "sofa": r"\b(?:sofa|couch)\b|沙发",
}


def _name(group):
    return re.sub(r"[_\d-]+", " ", group["id"] + " " + group.get("label", "")).lower().strip()


def _box_kind(group):
    name = _name(group)
    if re.search(
        r"\b(?:and|chair|lamp|decor|bedside|nightstand|headboard|panel|wall|stool)\b"
        r"|[,/&+、，]|床头|台灯|椅|和|与|装饰",
        name,
    ):
        return None
    kinds = {kind for kind, pattern in _BOX_NAMES.items() if re.search(pattern, name)}
    if "console" in kinds:
        kinds -= {"tv", "storage"}
    return kinds.pop() if len(kinds) == 1 else None


def _tv_pair(group):
    """Two named proxies: a thin screen over a wider, deeper console."""
    name = _name(group)
    if not re.search(_BOX_NAMES["tv"], name) or not re.search(
        r"\b(?:console|cabinet|stand)\b|电视柜", name
    ):
        return
    (i, base), (j, screen) = sorted(enumerate(group["boxes"]), key=lambda pair: pair[1][2])
    axis = 0 if screen[3] - screen[0] >= screen[4] - screen[1] else 1
    depth = 1 - axis
    if (
        base[5] <= screen[2] + 0.03
        and screen[depth + 3] - screen[depth] <= 0.18
        and base[depth + 3] - base[depth] > screen[depth + 3] - screen[depth]
        and base[axis] <= (screen[axis] + screen[axis + 3]) / 2 <= base[axis + 3]
        and base[depth] <= screen[depth + 3]
        and screen[depth] <= base[depth + 3]
    ):
        yield f"{group['id']}/boxes/{i}", "console"
        yield f"{group['id']}/boxes/{j}", "tv"


def _requirements(scene, catalog=None):
    """Inventory templates even when joint placement skips a desk with a monitor."""
    required = {}
    tv_units = {}
    for group in scene["objects"]:
        if group["role"] not in ("furniture", "other") or "flight" in group:
            continue
        for i, row in enumerate(group.get("items", ())):
            name = row[0]
            kind = _kind(name)
            if kind and kind != "chair" and name != "loungeSofaOttoman":
                required[f"{group['id']}/items/{i}"] = kind
                if kind == "tv" and group.get("boxes"):
                    tv_units[group["id"]] = {"label": "", **group}
        if len(group.get("boxes", ())) == 1 and not group.get("items"):
            kind = _box_kind(group)
            if kind:
                required[f"{group['id']}/boxes/0"] = kind
        elif len(group.get("boxes", ())) == 2 and not group.get("items"):
            required.update(_tv_pair(group))

    # Reuse the geometric pairing for a TV plus its uniquely identifiable
    # supporting box. Keep coverage independent of any claimed category.
    for kind, keys, _ in _anchors({"objects": tv_units.values()}, {}):
        if kind == "tv" and len(keys) == 2:
            required[keys[1]] = "console"
    return required


def bind_evidence(scene, prior, pending, catalog=None):
    """Snapshot the current branch. Retain evidence of objects removed in this draft."""
    anchors = deepcopy({**prior, **pending})
    missing = []
    for key, category in _requirements(scene, catalog).items():
        row = anchors.get(key)
        if not row or row.get("key") != key or row.get("category") != category:
            missing.append(f"{key}={category}")
    if missing:
        raise ValueError("Call locate_asset before submit for each key=category: " + ", ".join(missing))
    return anchors


def stair_measurements(scene, assets, regions):
    """Match each run to an earlier measurement of its region, even when the scan is inconclusive."""
    matched = {}
    for key, bounds, _, _ in _flights(scene, assets):
        center = bounds.mean(axis=0)
        for region in reversed(regions):
            if all(region[i] <= center[i] <= region[i + 3] for i in range(3)):
                matched[key] = region
                break
        else:
            raise ValueError(
                f"Call stair_profile around {key}, including the first riser, before submit"
            )
    return matched


def _has_cabinet(group, anchors):
    if group["role"] not in ("furniture", "other") or "flight" in group:
        return False
    for row in group.get("items", ()):
        if _kind(row[0]) in ("storage", "shelf", "console", "fridge") or row[0].startswith(
            ("kitchenCabinet", "bathroomCabinet", "bookcaseOpen")
        ):
            return True
    boxes = group.get("boxes", ())
    if not boxes:
        return False
    # A plane links to the group, so "cabinets and racks" is sufficient here
    # even if individual proxies cannot be identified by their shared label.
    if any(re.search(_BOX_NAMES[k], _name(group)) for k in ("console", "storage", "fridge")):
        return True
    return any(
        anchors.get(f"{group['id']}/boxes/{i}", {}).get("category") in ("storage", "console", "fridge")
        for i in range(len(boxes))
    )


def unresolved_keys(scene, anchors, visibility, labels):
    """Report weak measurements, lost projections and unrepresented cabinet faces."""
    present = {
        f"{g['id']}/{field}/{i}"
        for g in scene["objects"]
        if g["role"] in ("furniture", "other")
        for field in ("items", "boxes")
        for i in range(len(g.get(field, ())))
    }
    unresolved = {
        key
        for key, row in anchors.items()
        if key not in present
        or row.get("status") != "measured_surface"
        or visibility.get(key, {}).get("status") != "supported"
    }
    cabinets = {group["id"] for group in scene["objects"] if _has_cabinet(group, anchors)}
    for key, row in labels.items():
        if row["kind"] == "cabinet" and cabinets.isdisjoint(row.get("groups", ())):
            unresolved.add(key)
    return sorted(unresolved)
