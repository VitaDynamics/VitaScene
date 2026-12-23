"""Name already partitioned spaces using a single text-only model tool call.

No photo, original label, address, file name, object ID or coordinate is sent.
The model picks both fields. The harness validates them without rewriting them.
"""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

# Only controlled descriptive tokens can leave the scene. A zone can have more
# than one cue. Never add a neighbouring room just because it is in a landmark.
CUES = re.compile(
    r"\b(?:living|dining|bedroom|master|kitchen|galley|office|open|cubicle|workstation|desk|"
    r"meeting|conference|study|laundry|utility|closet|walk-in|storage|exercise|play|pantry|"
    r"foyer|entrance|entry|hallway|hall|inner|vestibule|corridor|alcove|recessed|recess|"
    r"nook|bay|window|sunroom|balcony|glazed|robotics|bathroom|toilet|wc|small|room|"
    r"lounge|garage|stairs|stairwell|workshop|guest|shower|studio|service)\b|"
    r"客厅|客餐厅|餐厅|主卧|次卧|卧室|厨房|书房|卫生间|浴室|衣帽间|阳台|办公室|会议室|"
    r"茶水间|大厅|储物间|洗衣房|玄关|走廊|过厅|窗湾|角落|多功能房"
)
CATEGORIES = re.compile(
    r"bedside|bed|workstation|cabinet|chair|desk|table|sofa|stool|lamp|fridge|shelf|"
    r"television|screen|whiteboard|mirror|bookcase|quadruped|laundry|rack|dryer|bench|"
    r"wardrobe|toilet|sink|oven|washing|kitchen|display|clothes|plant|fan|"
    r"电视柜|电视|冰箱|床头柜|床架|双层床|床|衣柜|洗衣机|办公椅|显示器|收纳箱|鞋柜|"
    r"抽屉柜|储物柜|书桌|沙发|台灯|花盆|盆栽|餐桌|餐椅|桌台|置物架|茶几|长凳|边桌|镜|马桶"
)
FUNCTIONS = (
    "客厅 客餐厅 餐厅 厨房 书房 卧室 主卧 次卧 客卧 卫生间 浴室 衣帽间 储物间 阳台 "
    "阳光房 玄关 洗衣房 家政间 走廊 过厅 大厅 机器人大厅 办公室 办公区 工作间 会议室 "
    "茶水间 楼梯间 活动室 多功能房 休息区 角落 收纳角 窗湾 窗台 小间 房间 空间"
).split()
RARE = ("传说中", "不可思议", "被遗忘", "永恒")
PROMPT = """你负责给户型图中每个真实分间起一个可长期使用的简短中文名字。调用一次 name_rooms，完整返回所有 key。
你亲自判断功能名 function 和词缀 adjective。显示名由这两段加“的”连接。adjective 不含末尾的“的”。
主风格为趣味、轻松、拟人，像 RPG 地图名。贴合用途，读起来顺口，避免硬凑、冒犯和过度夸张。
例如慵懒的客厅、贪睡的卧室、忙碌的厨房、神秘的卫生间、勤奋的办公室、严肃的会议室。可以创造合适的新词。
整批约 5% 可用稀有词缀（传说中、不可思议、被遗忘、永恒），同户最多一处。其余以有性格的词为主。
不要推测光照、颜色、材质、朝向和真实居住者。紧凑、小巧只用于不超过8㎡，宽敞不小于18㎡，开阔不小于35㎡，狭长长宽比至少2.4。
每户内全名不重复，尽量避免相同形容词。参考 zones 分区功能线索和物品类别，物品仅供参考。合并区域按主要功能命名，
客厅和餐厅共用时可叫客餐厅。不要新建房间。窗湾、凹角保持局部身份。未明确用途的小房间用小间、房间或空间。
只提交一个工具调用，不附带解释。"""


def summarize(level, objects):
    """Build anonymous evidence in original space order."""
    rows = []
    for space in level["spaces"]:
        boxes = space["rectangles_xy"]
        w = max(r[2] for r in boxes) - min(r[0] for r in boxes)
        d = max(r[3] for r in boxes) - min(r[1] for r in boxes)
        zones = []
        for zone in space.get("zones") or [space]:
            subject = re.split(
                r"[,;:—]|\b(?:behind|between|beside|leading|through|off|with|at|by|"
                r"west of|east of|south of|north of)\b",
                zone.get("label", "").lower(),
                maxsplit=1,
            )[0]
            words = CUES.findall(subject)
            if words:
                zones.append(" ".join(dict.fromkeys(words)))
        categories = Counter()
        for obj in objects:
            if obj.get("role") != "furniture":
                continue
            points = [(i[1], i[2]) for i in obj.get("items", [])]
            points += [((b[0] + b[3]) / 2, (b[1] + b[4]) / 2) for b in obj.get("boxes", [])]
            if any(a <= x < c and b <= y < e for x, y in points for a, b, c, e in boxes):
                category = CATEGORIES.search(obj.get("label", "").lower())
                if category:
                    categories[category.group()] += 1
        rows.append(
            dict(
                zones=zones,
                area_m2=round(space["area_m2"], 2),
                aspect=round(max(w, d) / min(w, d), 2),
                objects=dict(categories),
            )
        )
    return rows


def evidence(batch):
    if not batch or any(not re.fullmatch(r"H[1-9][0-9]*", k) or not v for k, v in batch.items()):
        raise ValueError("Use anonymous H1..Hn groups with at least one space each")
    return {f"{k}.{i}": row for k, rows in batch.items() for i, row in enumerate(rows, 1)}


def validate(batch, records):
    expected = evidence(batch)
    if not isinstance(records, list) or len(records) != len(expected):
        raise ValueError("Return exactly one name per supplied key")
    accepted, used, rare = {}, set(), set()
    for r in records:
        if not isinstance(r, dict) or set(r) != {"key", "adjective", "function"}:
            raise ValueError("Expected key, adjective, function")
        key, word, role = r["key"], r["adjective"], r["function"]
        if not isinstance(key, str) or key not in expected or key in accepted:
            raise ValueError("Missing, duplicate or unexpected key")
        if (
            not isinstance(word, str)
            or not re.fullmatch(r"[一-鿿]{2,5}", word)
            or word.endswith("的")
            or role not in FUNCTIONS
        ):
            raise ValueError(f"{key} requires an adjective without 的 and an allowed function")
        group = key.split(".")[0]
        area = expected[key]["area_m2"]
        if (
            re.search("明亮|向阳|通透|暖黄|昏暗|斑斓|朦胧", word)
            or ("宽敞" in word and area < 18)
            or ("开阔" in word and area < 35)
            or ("狭长" in word and expected[key]["aspect"] < 2.4)
            or (re.search("紧凑|小巧|狭小", word) and area > 8)
        ):
            raise ValueError(f"{key} needs a personality word without unsupported physical traits")
        name = word + "的" + role
        if (group, name) in used or (word in RARE and group in rare):
            raise ValueError(f"{key} duplicates a name or rare prefix in one home")
        if word in RARE:
            rare.add(group)
        used.add((group, name))
        accepted[key] = dict(**r, name=name)
    return accepted


def request(batch, correction=""):
    inputs = evidence(batch)
    fields = dict(
        key=dict(type="string", enum=list(inputs)),
        adjective=dict(type="string", description="中文词缀，2 至 5 字，末尾不加的"),
        function=dict(type="string", enum=FUNCTIONS),
    )
    schema = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
    items = dict(type="array", items=schema, minItems=len(inputs), maxItems=len(inputs))
    params = dict(
        type="object", properties={"rooms": items}, required=["rooms"], additionalProperties=False
    )
    tool = dict(
        type="function",
        function=dict(name="name_rooms", description="为所有分间提交趣味房名", parameters=params),
    )
    messages = [
        dict(role="system", content=PROMPT),
        dict(role="user", content=json.dumps(inputs, ensure_ascii=False, separators=(",", ":"))),
    ]
    if correction:
        messages.append(dict(role="user", content="上次没有采纳，请重新完整提交。" + correction))
    return messages, [tool]


def propose(batch, complete, correction=""):
    calls = complete(*request(batch, correction))
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        raise ValueError("Expected one complete name_rooms tool call")
    f = calls[0].get("function")
    if (
        not isinstance(f, dict)
        or f.get("name") != "name_rooms"
        or not isinstance(f.get("arguments"), str)
    ):
        raise ValueError("Invalid name_rooms tool envelope")
    try:
        args = json.loads(f["arguments"])
    except json.JSONDecodeError:
        raise ValueError("Invalid JSON in name_rooms") from None
    if not isinstance(args, dict) or set(args) != {"rooms"}:
        raise ValueError("Submit only the rooms array")
    return validate(batch, args["rooms"])


def name_export(folder, complete):
    """Resolve one already selected export. Callers persist this sidecar separately."""
    root = Path(folder)
    source = (root / "rooms.json").read_bytes()
    (level,) = json.loads(source)["levels"]
    objects = json.loads((root / "refined_scene.json").read_bytes())["objects"]
    ids = [sp["id"] for sp in level["spaces"]]
    if len(set(ids)) != len(ids) or not all(isinstance(key, str) and key for key in ids):
        raise ValueError("Expected unique non-empty room identifiers")
    labels = propose({"H1": summarize(level, objects)}, complete)
    return dict(
        rooms_sha256=hashlib.sha256(source).hexdigest(),
        names={key: labels[f"H1.{i}"]["name"] for i, key in enumerate(ids, 1)},
    )
