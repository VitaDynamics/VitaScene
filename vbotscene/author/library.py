"""Local catalogue search by type, shape and scale, with actual geometry previews."""

import re
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from .. import exhibition, industrial
from ..casework import RUN_PITCH, TABLETOP_TVS, door_count
from ..forms import EQUIPMENT, PARAMETRIC, SOFAS, TABLES
from ..geometry import build
from ..interiors import ALIASES as INTERIOR_ALIASES
from ..interiors import TEMPLATES
from ..raster import render
from .scan import jpeg

# Local +X points right in the front view. These footprints were checked on the kit mesh.
PROFILES = {
    "loungeSofa": "straight",
    "loungeDesignSofa": "straight",
    "loungeSofaLong": "chaise_right",
    "loungeSofaCorner": "corner_right",
    "loungeDesignSofaCorner": "corner_right",
    "loungeSofaOttoman": "ottoman",
    "paramRobotVacuum": "round",
}
# Search by visible cues. A floor cleaner and a service bot are distinct
# candidates for "robot" and neither should be chosen on that word alone.
EQUIPMENT_CUES = {
    "paramChairDining": "wood frame, open slatted back and fabric cushion",
    "paramStandingFan": "pedestal floor fan with circular guard and blades",
    "paramRobotVacuum": "low round robotic floor cleaner with lidar turret",
    "paramServiceRobot": "upright delivery robot with trays and face screen",
    "paramTreadmill": "running machine with belt, rails and console facing -Y, runner faces +Y",
}
ALIASES = {
    "couch": "sofa",
    "settee": "sofa",
    "tv": "television",
    "tvset": "television",
    "standless": "wall",
    "display": "screen",
    "sideboards": "sideboard",
    "credenza": "sideboard",
    "buffet": "sideboard",
    "cabinets": "cabinet",
    "cupboards": "cabinet",
    "overhead": "upper",
    "mounted": "mount",
    "mounting": "mount",
    "wallmounted": "wall",
    "hanging": "floating",
    "suspended": "floating",
    "freestanding": "floor",
    "shelf": "rack",
    "shelving": "rack",
    "racks": "rack",
    "cooler": "dispenser",
    "dispensers": "dispenser",
    "loading": "load",
    "monitor": "screen",
    "tabletop": "pedestal",
    "slidingdoor": "sliding",
    "hinge": "hinged",
    "hinges": "hinged",
    "drawers": "drawer",
    "doors": "door",
    "wardrobes": "wardrobe",
    "cupboard": "cabinet",
    "closet": "wardrobe",
    "closets": "wardrobe",
    "refrigerator": "fridge",
    "washing": "washer",
    "carpet": "rug",
    "circular": "round",
    "armchair": "chair",
    "sectional": "sofa",
    "loveseat": "sofa",
    "shelves": "rack",
    "armrests": "arm",
    "armrest": "arm",
    "arms": "arm",
    "wooden": "wood",
    "seater": "seat",
    "seats": "seat",
    "chairs": "chair",
    "sofas": "sofa",
    "tables": "table",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "oval": "round",
    "staircase": "stairs",
    "stair": "stairs",
    "steps": "stairs",
    "rectangular": "rectangle",
    "fans": "fan",
    "robots": "robot",
    "robotic": "robot",
    "treadmills": "treadmill",
}


# Longest phrase first so 电视柜 never becomes the name of a screen.
_PHRASES = {
    "壁挂": "wall",
    "挂墙": "wall",
    "墙挂": "wall",
    "上墙": "wall",
    "悬浮": "floating",
    "悬挂": "floating",
    "悬空": "floating",
    "挂壁": "wall",
    "无底座": "wall",
    "无支脚": "wall",
    "没有底座": "wall",
    "无脚架": "wall",
    "没底座": "wall",
    "离地": "floating",
    "落地": "floor",
    "底座": "pedestal",
    "座式": "pedestal",
    "台式": "pedestal",
    "台座": "pedestal",
    "台面式": "pedestal",
    "超薄": "thin",
    "电视机柜": "console",
    "电视地柜": "floor console",
    "电视柜": "console",
    "影音柜": "console",
    "地柜": "kitchen base cabinet",
    "下柜": "kitchen base cabinet",
    "吊柜": "kitchen upper cabinet",
    "上柜": "kitchen upper cabinet",
    "橱柜": "kitchen cabinet",
    "厨房": "kitchen",
    "餐边柜": "sideboard",
    "餐厅柜": "sideboard",
    "模块化": "modular",
    "连续": "continuous",
    "电视机": "television",
    "电视": "television",
    "屏幕": "screen",
    "显示器": "computer screen",
    "衣橱": "wardrobe",
    "衣柜": "wardrobe",
    "浅款": "shallow",
    "浅柜": "shallow cabinet",
    "窄": "narrow",
    "单门": "1 door",
    "双门": "2 door",
    "两门": "2 door",
    "三门": "3 door",
    "四门": "4 door",
    "六门": "6 door",
    "到顶": "full height",
    "通顶": "full height",
    "推拉": "sliding",
    "移门": "sliding",
    "平开": "hinged",
    "对开": "hinged",
    "抽屉": "drawer",
    "百叶": "louvered",
    "开放式": "open",
    "开放格": "open",
    "高脚": "raised legs",
    "带腿": "legs",
    "鞋柜": "shoe cabinet",
    "玄关柜": "entry cabinet",
    "书柜": "bookcase",
    "书架": "bookcase",
    "置物架": "rack",
    "储物架": "rack",
    "收纳架": "rack",
    "层架": "rack",
    "货架": "rack",
    "三层架": "3 rack",
    "四层架": "4 rack",
    "五层架": "5 rack",
    "三层": "3",
    "四层": "4",
    "五层": "5",
    "矮": "low",
    "宽": "wide",
    "高": "tall",
    "金属": "metal",
    "木质": "wood",
    "储物柜": "storage",
    "柜子": "cabinet",
    "书桌": "desk",
    "办公桌": "desk",
    "写字台": "desk",
    "餐桌": "dining table",
    "茶几": "coffee table",
    "椅子": "chair",
    "餐椅": "dining chair",
    "冰箱": "fridge",
    "饮水机": "water dispenser",
    "饮水器": "water dispenser",
    "上置": "top load",
    "上装": "top load",
    "下置": "bottom load",
    "下装": "bottom load",
    "洗衣机": "washer",
    "干衣机": "dryer",
    "烘干机": "dryer",
    "双人床": "double bed",
    "单人床": "single bed",
    "床头柜": "cabinet bed",
    "床": "bed",
    "沙发": "sofa",
    "无扶手": "armless",
    "单人": "1 seat",
    "双人": "2 seat",
    "三人": "3 seat",
    "四人": "4 seat",
    "单座": "1 seat",
    "双座": "2 seat",
    "三座": "3 seat",
    "四座": "4 seat",
    "转角": "corner",
    "直排": "straight",
    "楼梯": "stairs",
    "地毯": "rug",
    "风扇": "fan",
    "扫地机器人": "robot vacuum",
}
_TRANSLATE = re.compile("|".join(sorted(_PHRASES, key=len, reverse=True)))


def terms(s):
    words = re.sub(r"\b(?:no|without) (?:a )?(?:base|stand|feet|pedestal)\b", "wall", s, flags=re.I)
    words = _TRANSLATE.sub(lambda m: " " + _PHRASES[m.group()] + " ", words)
    words = re.sub(r"([a-z])([A-Z])", r"\1 \2", words).lower()
    return [ALIASES.get(k, k) for k in re.findall("[a-z]+|[0-9]+", words)]


def _intent(wanted):
    """Return an unambiguous installation and the requested physical object."""
    if "fridge" in wanted and "dispenser" in wanted:
        category = "fridge"
    elif "dispenser" in wanted:
        category = "appliance"
    elif "sideboard" in wanted:
        category = "storage"
    elif "rack" in wanted and not wanted & {"coat", "wardrobe", "console", "television", "drying"}:
        category = "shelf"
    elif (
        "console" in wanted
        or "media" in wanted
        or (
            "television" in wanted
            and ("cabinet" in wanted or ("stand" in wanted and "with" not in wanted))
        )
    ):
        category = "console"
    elif "television" in wanted or ("screen" in wanted and not wanted & {"computer", "cabinet"}):
        category = "tv"
    elif wanted & {"wardrobe", "storage", "shoe"} or (
        "cabinet" in wanted and wanted & {"kitchen", "base", "upper"}
    ):
        category = "storage"
    elif "desk" in wanted and "chair" not in wanted:
        category = "desk"
    else:
        category = None
    mount = "wall" if "wall" in wanted and wanted & {"bookcase", "rack"} and not category else None
    if category == "storage" and "cabinet" in wanted and wanted & {"kitchen", "upper", "base"}:
        if wanted & {"upper", "wall", "floating"}:
            mount = "wall"
        elif wanted & {"base", "lower", "floor"}:
            mount = "floor"
    elif category in {"tv", "console", "desk", "shelf"}:
        if wanted & {"floating", "wall"}:
            mount = "wall"
        elif category == "tv" and (wanted & {"pedestal", "base"} or "stand" in wanted):
            mount = "tabletop"
        elif "floor" in wanted:
            mount = "floor"
    return category, mount


def _installation(name):
    if name in TEMPLATES:
        spec = TEMPLATES[name]
        return spec.category, spec.mounting
    if name in TABLETOP_TVS:
        return "tv", "tabletop"
    if name.startswith("cabinetTelevision"):
        return "console", "floor"
    if name.startswith("bookcaseClosed"):
        return "storage", "floor"
    if name.startswith("desk"):
        return "desk", "floor"
    if name.startswith("kitchenFridge"):
        return "fridge", "floor"
    if name.startswith("washer"):
        return "washer", "floor"
    if name.startswith(("bedDouble", "bedSingle", "bedBunk")):
        return "bed", "floor"
    if name in SOFAS or name.startswith(("loungeSofa", "loungeDesignSofa")):
        return "sofa", "floor"
    if name.startswith("table") or name in TABLES:
        return "desk", "floor"
    if name.startswith("kitchenCabinet"):
        return "storage", "wall" if name.startswith("kitchenCabinetUpper") else "floor"
    if name.startswith("bookcaseOpen"):
        return "shelf", "floor"
    # The equipment builders all model freestanding objects. Their support
    # says nothing about which observation category may claim them.
    if name in EQUIPMENT:
        return None, "floor"
    if name.startswith(("bathroomCabinet", "bookcase", "cabinetBed", "chair", "paramChair")):
        return None, "floor"
    if name == "computerScreen":
        return None, "tabletop"
    return None, None


def dimension_notes(scene, catalog):
    """Screen fixed meshes for severe nonuniform scaling. No geometry or gate changes."""
    notes = []
    for group in scene["objects"]:
        for i, row in enumerate(group.get("items", ())):
            name = row[0]
            if (
                name not in catalog
                or name in PARAMETRIC
                or not name.startswith(
                    (
                        "bookcase",
                        "kitchen",
                        "cabinet",
                        "washer",
                        "desk",
                        "table",
                        "bed",
                        "lounge",
                        "chair",
                    )
                )
            ):
                continue
            nominal = catalog[name]
            w, d, h = row[4:7]
            ratio = float(strain(nominal, (w, d, h)))
            if ratio < 4:
                continue
            swapped = float(strain(nominal, (d, w, h)))
            dims = np.array((w, d, h)) / nominal
            thin = "width depth height".split()[int(np.argmin(dims))]
            hint = (
                "Check local W/D before turn. Swapping axes and rotating preserves footprint."
                if swapped < ratio / 2
                else f"Recheck {thin} from another face or use a better template."
            )
            notes.append(
                dict(
                    key=f"{group['id']}/items/{i}",
                    asset=name,
                    local_wdh_m=[w, d, h],
                    scale_ratio=round(ratio, 2),
                    check=hint,
                )
            )
    return sorted(notes, key=lambda x: -x["scale_ratio"])


@lru_cache(maxsize=1024)
def profile(name):
    if name in ("stairs", "stairsOpen", "stairsOpenSingle"):
        return "straight"
    if name == "stairsCorner":
        return "turning"
    if name in SOFAS:
        if SOFAS[name][0] in ("OpenArm", "Armless"):
            return "straight"
        return "_".join(terms(SOFAS[name][0]))
    if name in {"towerAirConditioner", "towerFan"}:
        return "round"
    if name == "paramTableLegs" or name in TEMPLATES:
        return "rectangle"
    if name in PROFILES:
        return PROFILES[name]
    return "round" if "round" in terms(name) else "unspecified"


def strain(size, actual):
    ratios = np.array(actual, dtype=float) / np.asarray(size)
    return float(ratios.max() / ratios.min())


@lru_cache(maxsize=1024)
def _features(name):
    """Search by function as well as filename. A table lamp is not a table."""
    tags = set(terms(name) + terms(profile(name)))
    info = {}
    category, mount = _installation(name)
    if mount:
        info["mounting"] = mount
    if category:
        info["anchor_category"] = category
        if category != "desk":
            tags.add(category)
    if name.startswith("cabinetBed"):
        tags.discard("bed")
        tags.add("nightstand")
    if name == "computerScreen":
        tags.add("computer")
    if category == "tv":
        tags.update(("television", "screen"))
        if mount == "tabletop":
            tags.update(("pedestal", "base"))
    if category == "console":
        tags.update(("cabinet", "television", "stand", "media"))
    if category == "shelf":
        tags.add("rack")
    if name in TEMPLATES:
        info["features"] = TEMPLATES[name].features
        tags.update(set(terms(info["features"])) - {"and", "with", "a"})
    if name in SOFAS:
        style, seats = SOFAS[name]
        tags.add("seat")
        opened = style == "OpenArm"
        if opened:
            tags.add("wood")
        info.update(seats=seats, arms={"OpenArm": "open", "Armless": "none"}.get(style, "solid"))
    elif name in TABLES:
        tags.update(("dining", "coffee", "open", "wood"))
        info["support"] = "pedestal" if name == "paramTableRound" else "four_legs"
        tags.update(terms(info["support"]))
    elif name in EQUIPMENT:
        info["features"] = EQUIPMENT_CUES[name]
        tags.update(set(terms(info["features"])) - {"and", "with", "y"})
    elif name.startswith("table"):
        tags.add("coffee" if "coffee" in tags else "dining")
    elif not name.startswith("sideTable"):
        tags.discard("table")
    if name.startswith("chair") and name != "chairDesk":
        tags.add("dining")
    return frozenset(tags), info


def mounting_options(catalog, category):
    """Offer contrasting installations directly after locating a TV or its console."""
    if category not in ("tv", "console"):
        return []
    return [
        dict(name=name, mounting=spec.mounting, features=spec.features)
        for name, spec in TEMPLATES.items()
        if name in catalog and spec.category == category
    ]


# Do not turn a known but unsupported form factor into an item with a different function.
_UNSUPPORTED = re.compile(
    r"\b(?:(?:3d|desktop|tabletop|label|inkjet) printer|printer (?:cart|stand|table)|"
    r"(?:wall(?: mounted)?|portable|window) (?:air conditioner|ac)|single workstation)\b"
    r"|(?:桌面|台式|标签|3d)打印机|打印机(?:推车|架)|(?:壁挂|挂壁|移动|窗式)空调|单人工位"
)
_GENERAL = {
    "officeChairMesh": {"chair"},
    "towerFan": {"fan"},
    "glazedDisplayCabinet": {"cabinet"},
    "officeUtilityCart": {"cart", "trolley"},
    "stepLadderFolding": {"ladder"},
    "laundryBasket": {"basket", "hamper"},
    "officeWorkstationPair": {"workstation"},
    "towerAirConditioner": {"conditioner"},
}


def _specialists(phrase, size=None):
    """Use whole phrases before handling generic words such as rack, robot and desk."""
    if phrase in exhibition.STANDALONE:
        return {exhibition.STANDALONE[phrase]}
    matches = {
        name
        for name, aliases in INTERIOR_ALIASES.items()
        if any(
            (term in phrase if not term.isascii() else " " + term + " " in " " + phrase + " ")
            for term in aliases
        )
    }
    if phrase in ("clothes drying rack", "garment drying rack"):
        matches.add("clothesRackDouble")
    if not matches and any(
        term in phrase for term in ("晾衣架", "clothes rack", "dry rack", "drying stand")
    ):
        matches.update(("clothesRackDouble", "dryingRackWinged"))
    if phrase == "空调":
        matches.add("towerAirConditioner")
    return industrial.specialists(phrase, matches, size)


def search(catalog, query, shape="any", size=None, limit=6, mounting="any"):
    """Match category, shape and metric proportions in the asset's local axes."""
    if hasattr(catalog, "combined"):
        return catalog.combined(query, shape, size, limit, mounting)
    if size is not None and (min(size) <= 0 or not np.isfinite(size).all()):
        raise ValueError("Use positive target width, depth and height")
    wanted = set(terms(query))
    category, inferred = _intent(wanted)
    phrase = re.sub(r"[-_ /]+", " ", query.lower()).strip()
    if _UNSUPPORTED.search(phrase):
        return []
    preferred = _specialists(phrase, size)
    if preferred:
        category = None
    if mounting == "any":
        mounting = inferred
    elif inferred and mounting != inferred:
        raise ValueError("Query and mounting disagree. Choose a single mounting or use any.")
    if "bed" in wanted and "cabinet" in wanted:
        wanted.difference_update(("bed", "cabinet"))
        wanted.add("nightstand")
    if category:
        wanted.add(category)
    if category == "storage" and "cabinet" in wanted and wanted & {"base", "upper"}:
        wanted.add("kitchen")
    classes = wanted & {
        "table",
        "chair",
        "sofa",
        "rug",
        "bed",
        "lamp",
        "television",
        "stairs",
        "fan",
        "vacuum",
        "robot",
        "treadmill",
    }
    if category:
        classes.clear()
    if classes & {"lamp", "chair", "fan"}:
        classes.discard("table")
    if "vacuum" in classes:
        classes.discard("robot")
    ranked = []
    needle = query.lower()
    for name, extent in catalog.items():
        code = profile(name)
        tags, info = _features(name)
        exact = needle == name.lower()
        # Native IDs win over natural-language aliases. Do not promote another family
        # on a single word shared with a precise request.
        if not exact and preferred and name not in preferred:
            continue
        if (
            not exact
            and not preferred
            and name in INTERIOR_ALIASES
            and not wanted.intersection(_GENERAL.get(name, ()))
        ):
            continue
        specific = exact or name in preferred
        if mounting and info.get("mounting") != mounting:
            continue
        if category and not exact and info.get("anchor_category") != category:
            continue
        if not specific and category == "desk" and not name.startswith(("desk", "officeWorkstation")):
            continue
        if (
            not exact
            and category == "storage"
            and (wanted & {"wardrobe", "shoe", "sideboard", "kitchen"}) - tags
        ):
            continue
        if not specific and name == "officeChairMesh" and wanted & {"lounge", "dining", "armchair"}:
            continue
        if not specific and {"coat", "rack"} <= wanted and "coat" not in tags:
            continue
        if not specific and "rack" in wanted and "drying" in wanted:
            continue  # A shelving unit or coat stand is not a drying rack.
        if not exact and category == "appliance" and "dispenser" in wanted and "dispenser" not in tags:
            continue
        if not specific and "rack" in wanted and not wanted & {"coat", "console", "wardrobe"}:
            if not name.startswith(("bookcaseRack", "bookcaseOpen")):
                continue
        if not specific and not category and "bookcase" in wanted and not name.startswith("bookcase"):
            continue
        if (
            not exact
            and not category
            and "screen" in wanted
            and "computer" in wanted
            and name != "computerScreen"
        ):
            continue
        matches = wanted & tags
        if not specific and (not matches or (classes and not classes & tags)):
            continue
        p = 0 if shape in ["any", code] else 2.0
        p -= 3 * len(matches) / max(len(wanted), 1)
        if mounting is None and category in {"console", "desk"} and info.get("mounting") == "wall":
            p += 0.08
        if (
            size is None
            and name.startswith("wardrobeFullHeight")
            and not wanted & {"full", "height", "upper"}
        ):
            p += 0.08
        if info.get("arms") == "open" and not wanted.intersection(("open", "arm", "wood")):
            p += 0.10
        if info.get("arms") == "none" and "armless" not in wanted and size is None:
            p += 0.10
        if code == "ottoman" and "ottoman" not in wanted:
            p += 2
        row = dict(name=name, size=extent, profile=code, parametric=name in PARAMETRIC, **info)
        if name in exhibition.LIMITS:
            lo, hi = exhibition.LIMITS[name]
            row.update(min_size=list(lo), max_size=list(hi))
            if size is not None:
                exhibition.validate(name, size)
                row.update(nominal_size=extent, size=list(size))
        if name in RUN_PITCH:
            row["door_count"] = door_count(name, size[0] if size else extent[0])
            if size:
                # Show the actual panel count and fit. The nominal size remains the search prior.
                row.update(nominal_size=extent, size=list(size))
        if size is not None:
            ratio = strain(extent, size)
            if name in RUN_PITCH:
                p += 0.28 * np.linalg.norm(np.log(np.array(size[1:]) / extent[1:]))
            elif name in PARAMETRIC:
                p += 0.28 * np.linalg.norm(np.log(np.array(size) / extent))
            else:
                row["axis_ratio"] = round(ratio, 2)
                if "sofa" in name.lower() and ratio > 1.55 and not exact:
                    continue
                p += np.log(ratio)
        # Prefer an adjustable envelope only when function, shape and scale tie.
        ranked.append((float("-inf") if exact else p, not row["parametric"], name, row))
    return [r for _, _, _, r in sorted(ranked)[:limit]]


def _camera(xyz, rgba, eye, w=188, h=122):
    center = (xyz.max((0, 1)) + xyz.min((0, 1))) / 2
    forward = -np.asarray(eye, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-5:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, np.cross(forward, right), forward])
    centered = xyz - center
    extent = np.ptp(centered @ pose[:3, :3], axis=(0, 1))
    distance = max(extent) * 6
    pose[:3, 3] = center - forward * distance
    f = distance * 0.81 * min(w / extent[0], h / extent[1])
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    n = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-10)
    shade = 0.65 + 0.35 * np.maximum(0, n @ [-0.35, -0.45, 0.82])
    paint = rgba.copy()
    paint[:, :3] = np.clip(paint[:, :3] * shade[:, None], 0, 255)
    rgb, _, mask = render(xyz, paint, np.zeros(len(xyz), "i4"), pose, K, w, h)
    rgb[mask < 0] = [238, 242, 244]
    return Image.fromarray(rgb)


def contact_sheet(assets, rows):
    """The sheet has one row per result, with the same turn-zero orientation throughout."""
    sheet = Image.new("RGB", (568, 146 * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        group = dict(id="example", role="furniture", items=[[row["name"], 0, 0, 0, *row["size"], 0]])
        m = build(dict(objects=[group]), assets)
        y = 146 * i
        draw.text(
            (6, y + 4), f"{i + 1}   {row['name']}    {row['profile']}    {row['size']}", fill="#253743"
        )
        for k, eye in enumerate(([0, -1, 0.1], [0.8, -1, 0.7], [0, 0, 1])):
            sheet.paste(_camera(m.xyz, m.rgba, eye), (190 * k, y + 21))
    return jpeg(sheet)
