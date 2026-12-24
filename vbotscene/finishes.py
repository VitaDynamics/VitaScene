"""Material-slot rules shared by colour transfer and every glTF export."""

import re

# glTF metallicFactor, roughnessFactor. These are surface presets, independent
# of the scene palette. Values for displays describe unlit cover glass.
PBR = {
    "display": (0.0, 0.12),
    "glass": (0.0, 0.085),
    "metal": (0.9, 0.31),
    "plastic": (0.0, 0.42),
    "ceramic": (0.0, 0.28),
    "wood": (0.0, 0.54),
    "floor": (0.0, 0.49),
    "foliage": (0.0, 0.63),
    "rubber": (0.0, 0.77),
    "fabric": (0.0, 0.92),
    "paint": (0.0, 0.86),
    "matte": (0.0, 0.8),
}

# Kenney reuses colour names across unrelated shapes. In these four assets
# only the "metal" primitive is the screen. The frame, stand and keyboard
# have separate slots. Never match on group labels such as "TV and stand".
_DISPLAYS = {"televisionModern", "televisionVintage", "computerScreen", "laptop"}
_PLANTS = {"pottedPlant", "plantSmall1", "plantSmall2", "plantSmall3"}

# Only these native metal slots isolate a paintable casing. The fridge handles
# and TV mounting rail are metalMedium. computerScreen shares its frame slot
# with the stand, so its original finish must remain intact.
_CASINGS = {
    "kitchenFridgeLarge": "metalLight",
    "televisionWallMounted": "metalDark",
    "televisionPedestal": "metalBezel",
}

# Only apply the game-style metallic overlay to hard surfaces. In particular
# Kenney's television "metal" slot is display glass, resolved by surface().
_HARD_SURFACES = {"metal", "wood", "plastic", "ceramic", "matte"}
_INTERACTIONS = {
    "television": (
        "televisionModern",
        "televisionVintage",
        "televisionWallMounted",
        "televisionPedestal",
    ),
    "tv_cabinet": ("cabinetTelevision",),
    "bed": ("bedDouble", "bedSingle", "bedBunk"),
    "cabinet": (
        "officePedestal",
        "glazedDisplayCabinet",
        "cabinetEntryLouvered",
        "cabinetSideboardRun",
        "bookcaseClosed",
        "kitchenCabinet",
        "bathroomCabinet",
        "cabinetBed",
    ),
    "wardrobe": ("wardrobe",),
    "shelving": ("bookcaseRack", "workbenchTopRack"),
    "water_dispenser": ("waterDispenser",),
    "refrigerator": ("kitchenFridge", "refrigerator"),
    "washer": ("washer", "washingMachine"),
    "dryer": ("dryer",),
    "chair": ("officeChairMesh",),
    "copier": ("officeCopier",),
    "fan": ("towerFan",),
    "air_conditioner": ("towerAirConditioner",),
    "dehumidifier": ("dehumidifierPortable",),
    "robot": ("officeQuadrupedParked",),
    "luggage": ("suitcaseRolling",),
    "basket": ("laundryBasket",),
    "clothes_rack": ("clothesRackDouble", "dryingRackWinged"),
    "ironing_board": ("ironingBoard",),
    "step_ladder": ("stepLadderFolding",),
    "cart": ("officeUtilityCart",),
    "table": (
        "officeWorkstationPair",
        "desk",
        "table",
        "paramTable",
        "sideTable",
        "serviceCounterDraped",
    ),
    "stairs": ("stairs",),
    "sofa": ("paramSofa", "loungeSofa", "loungeDesignSofa"),
}


_PROXY_KINDS = {
    "tv": "television",
    "console": "tv_cabinet",
    "bed": "bed",
    "desk": "table",
    "fridge": "refrigerator",
    "storage": "cabinet",
    "washer": "washer",
    "sofa": "sofa",
    "stairs": "stairs",
}


def interaction_kind(part, source, category=None):
    """Prefer an item's asset ID over a label shared with neighbouring objects."""
    if part["role"] not in {"furniture", "other"}:
        return None
    asset = part["asset"]
    if asset != "box":
        return next((k for k, names in _INTERACTIONS.items() if asset.startswith(names)), None)
    # Legacy proxy groups have no template ID. Only use specific names here:
    # "dining set and display cabinet" cannot identify an individual box.
    group = source.split("/")[0].lower()
    label = part["label"].lower()
    if category in _PROXY_KINDS:
        if category == "storage" and any(
            t in group + " " + label for t in ("wardrobe", "closet", "衣柜")
        ):
            return "wardrobe"
        return _PROXY_KINDS[category]
    if re.match(r"^(stairs?\d*|steps?)(_|$)", group) and (
        re.search(r"flight|run|stairs?|steps?|楼梯|台阶", label)
        and not re.search(r"panel|rail|side|landing|trim|栏杆|侧板", label)
    ):
        return "stairs"
    if re.match(r"^(wardrobe|closet)(_|$)", group) or label.startswith(("wardrobe", "衣柜")):
        return "wardrobe"
    if re.match(r"^(cab|cabinet|kitchen_run|kitchen_counters)(_|$)", group):
        return "cabinet"
    if re.match(r"^(tv_cab|tv_console)(_|$)", group):
        return "tv_cabinet"
    if re.match(r"^(fridge|refrigerator)\d*(_|$)", group):
        return "refrigerator"
    if re.match(r"^washer\d*(_|$)", group):
        return "washer"
    return None


def interaction_finish(mat, boost):
    """Keep both the native factor and applied increment for a reversible overlay."""
    pbr = mat["pbrMetallicRoughness"]
    base = pbr["metallicFactor"]
    eligible = mat["extras"]["finish"] in _HARD_SURFACES
    increment = min(1.0 - base, boost) if eligible else 0.0
    pbr["metallicFactor"] = base + increment
    mat["extras"].update(base_metallic=base, metallic_boost=increment, metallic_eligible=eligible)


def surface(part):
    role, asset, slot = part["role"], part["asset"], part["material"]
    if role == "glass" or slot == "glass":
        return "glass"
    if role == "floor":
        return "floor"
    if role in {"ceiling", "wall"}:
        return "paint"
    if role == "curtain":
        return "fabric"
    if asset in _PLANTS:
        # Kenney's "wood" is the pot, "woodDark" is the soil.
        return {"wood": "ceramic", "woodDark": "matte"}.get(slot, "foliage")
    if slot in {"leaf", "leaves", "foliage", "stem", "flower", "petal"}:
        return "foliage"
    if (asset in _DISPLAYS and slot == "metal") or slot == "display":
        return "display"
    if asset in {"books", "bear"}:
        return "matte"
    if slot in {"plastic", "plasticDark", "accent"} or asset in {"computerKeyboard", "computerMouse"}:
        return "plastic"
    if slot == "metalLight" and asset.startswith(("bathroom", "toilet", "bathtub")):
        return "ceramic"
    if slot in {"metal", "metalDark", "metalLight", "metalMedium", "metalBezel"}:
        return "metal"
    if slot.startswith("carpet") or slot in {"fabric", "upholstery", "fur"}:
        return "fabric"
    if slot in {"wood", "woodDark", "frame", "legs", "top"} or role == "door":
        return "wood"
    if slot == "rubber":
        return "rubber"
    return "matte"


def instance_swatch(part, anchor):
    """Use an explicit instance colour without changing the physical finish."""
    color = anchor.get("appearance")
    if (
        not anchor.get("uid")
        or not isinstance(color, str)
        or not re.fullmatch("#[a-fA-F0-9]{6}", color)
        or part["role"] not in {"furniture", "other"}
        or part.get("alpha", 255) != 255
    ):
        return None
    casing = _CASINGS.get(part["asset"])
    if casing is not None:
        if part["material"] != casing:
            return None
    elif surface(part) not in {"wood", "fabric", "matte", "plastic", "ceramic"}:
        return None
    return dict(mode="instance_rgb", rgb=list(bytes.fromhex(color[1:])))


def fixed_swatch(part):
    """Return a prescribed swatch or None if multiview transfer is allowed."""
    asset, slot = part["asset"], part["material"]
    finish = surface(part)
    if (
        part["role"] in {"floor", "glass", "trim", "curtain"}
        or part.get("alpha", 255) != 255
        or finish in {"foliage", "glass"}
        or (asset in _PLANTS and slot != "wood")
        or slot == "accent"
    ):
        return dict(mode="original", rgb=part["color"])
    if finish == "display":
        # Keep the dark substrate independent of a reflected room or TV content.
        return dict(mode="display", rgb=[21, 27, 34])
    return None
