"""Tileable procedural finishes for the metric, world-aligned floor slabs."""

import re
from collections.abc import Mapping
from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image

# Metres per full UV repeat. Each oak plank is 15 cm across, each tile 60 cm.
REPEAT = {
    "oak": (2.4, 1.2),
    "tile": (1.2, 1.2),
    "stone": (1.8, 1.8),
    "concrete": (1.5, 1.5),
    "carpet": (1.0, 1.0),
}
_SIZE = 512
_REMAPPED = {"tile", "stone", "oak"}


def floor_overrides(scene, materials):
    """Use explicit whole-house floor descriptions only for unlabeled, single-finish slabs."""
    hints = {
        "tile": r"\btiles? floors?\b|瓷砖地面",
        "oak": r"\b(?:wood|oak|walnut|parquet) floors?\b|木地板",
        "stone": r"\b(?:stone|marble|granite) floors?\b|大理石地面",
        "concrete": r"\bconcrete floors?\b|水泥地面",
        "carpet": r"\bcarpet(?:ed floor)?\b|地毯",
    }
    found = [name for name, pattern in hints.items() if re.search(pattern, materials, re.I)]
    if len(found) != 1:
        return "auto"
    result = {}
    for group in scene["objects"]:
        if group["role"] != "floor" or len({b[6] for b in group["boxes"]}) != 1:
            continue
        label = group["id"] + " " + group["label"]
        if not re.search(
            r"tile|stone|marble|granite|oak|wood|parquet|carpet|concrete|bath|kitchen|木|砖|石|地毯|水泥",
            label,
            re.I,
        ):
            result[group["id"]] = found[0]
    return result or "auto"


def choose_finish(setting, part, source):
    """Accept a single preset, or overrides by original component and then group."""
    group = source.split("/")[0]
    if isinstance(setting, Mapping):
        setting = setting.get(source, setting.get(group, "auto"))
    if setting in REPEAT:
        return setting
    if setting != "auto":
        raise ValueError("Expected auto, oak, tile, stone, concrete or carpet as floor finish")
    label = (group + " " + part["label"]).lower()
    for name, hints in (
        ("stone", ("stone", "marble", "granite", "大理石", "石材")),
        ("oak", ("oak", "wood", "parquet", "木地板", "木纹")),
        ("concrete", ("concrete", "cement", "水泥", "混凝土")),
        ("carpet", ("carpet", "地毯")),
        ("tile", ("tile", "bath", "kitchen", "瓷砖", "卫生间", "厨房")),
    ):
        if any(hint in label for hint in hints):
            return name
    # Legacy scenes often encode only an authored floor colour.
    r, g, b = part["color"]
    if r > g and r - b >= 22:
        return "oak"
    return "tile" if max(r, g, b) >= 195 else "concrete"


def _noise(rng, w, h):
    """Smooth periodic value noise with independent grain scales on each axis."""
    field = rng.uniform(-1, 1, (h, w))
    for axis, size in enumerate((h, w)):
        p = (np.arange(_SIZE) + 0.5) * size / _SIZE
        i = p.astype(int)
        t = p - i
        weight = (t * t * (3 - 2 * t)).reshape((-1, 1) if axis == 0 else (1, -1))
        field = (1 - weight) * field.take(i, axis) + weight * field.take((i + 1) % size, axis)
    return field


def _png(pixels):
    buffer = BytesIO()
    Image.fromarray(np.clip(np.rint(pixels * 255), 0, 255).astype("u1")).save(buffer, "PNG")
    return buffer.getvalue()


@lru_cache(maxsize=len(REPEAT))
def _maps(finish):
    """Return an sRGB tint, tangent-space normal and glTF roughness (green) map."""
    rng = np.random.default_rng(47)
    u = (np.arange(_SIZE) + 0.5) / _SIZE
    v = u[:, None]
    grain = rng.uniform(-1, 1, (_SIZE, _SIZE))
    cloud = _noise(rng, 8, 8)
    fine = _noise(rng, 64, 64)
    if finish == "oak":
        row = (8 * v).astype(int)
        along = 2 * u + rng.random(8)[row]
        board = rng.uniform(-1, 1, (8, 2))[row, along.astype(int) % 2]
        joints = np.minimum(abs(8 * v - np.rint(8 * v)) * 0.15, abs(along - np.rint(along)) * 1.2)
        edge = np.exp(-np.square(joints / 0.0025))
        wave = np.sin(2 * np.pi * (79 * v + 0.55 * cloud + 0.2 * _noise(rng, 3, 48)))
        fibre = 0.45 * wave + 0.55 * _noise(rng, 12, 247)
        shade = 0.92 + 0.042 * board + 0.042 * fibre + 0.014 * grain - 0.21 * edge
        height = 0.0002 * fibre - 0.0014 * edge
        roughness = 0.43 + 0.05 * fibre + 0.18 * edge
    elif finish == "tile":
        distance = 0.60 * np.minimum(abs(2 * u - np.rint(2 * u)), abs(2 * v - np.rint(2 * v)))
        grout = np.exp(-np.square(distance / 0.0025))
        shade = 0.97 + 0.019 * cloud + 0.011 * fine - 0.31 * grout
        height = -0.0018 * grout + 0.00008 * fine
        roughness = 0.25 + 0.47 * grout + 0.02 * cloud
    elif finish == "stone":
        vein = np.exp(-np.square((_noise(rng, 4, 4) + cloud * 0.35 + fine * 0.08) / 0.05))
        shade = 0.95 + 0.038 * cloud + 0.018 * fine - 0.135 * vein
        height = 0.00008 * fine - 0.00015 * vein
        roughness = 0.32 + 0.05 * fine + 0.08 * vein
    elif finish == "carpet":
        yarn = np.sin(2 * np.pi * (130 * v + 0.16 * fine))
        shade = 0.94 + 0.028 * cloud + 0.04 * grain + 0.016 * yarn
        height = 0.00035 * grain + 0.00012 * yarn
        roughness = 0.91 + 0.03 * grain
    else:
        shade = 0.91 + 0.047 * cloud + 0.03 * fine + 0.035 * grain
        height = 0.00028 * grain + 0.00023 * fine
        roughness = 0.69 + 0.09 * grain + 0.06 * fine

    du, dv = REPEAT[finish]
    nx = (np.roll(height, 1, 1) - np.roll(height, -1, 1)) * (_SIZE / (2 * du))
    ny = (np.roll(height, 1, 0) - np.roll(height, -1, 0)) * (_SIZE / (2 * dv))
    ones = np.ones_like(height)
    normal = np.stack((nx, ny, ones), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    # Keep the finish variation while broadening highlights on smoother slabs.
    if finish in _REMAPPED:
        roughness = 1.0 - (1.0 - roughness) * 0.72
    # glTF packs roughness in G and metallic in B. Keep the texture dielectric
    # even for readers that skip the scalar metallic factor.
    packed = np.stack((ones, roughness, np.zeros_like(ones)), axis=-1)
    return _png(shade), _png(normal * 0.5 + 0.5), _png(packed)


def embed(doc, blob, finish):
    """Embed one self-contained set per finish, aligned for glTF's binary chunk."""
    textures = doc.setdefault("textures", [])
    images = doc.setdefault("images", [])
    doc.setdefault("samplers", [dict(wrapS=10497, wrapT=10497, minFilter=9987, magFilter=9729)])
    first = len(textures)
    for name, data in zip(("albedo", "normal", "roughness"), _maps(finish), strict=True):
        views = doc["bufferViews"]
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data)))
        blob.extend(data)
        blob.extend(b"\0" * (-len(blob) % 4))
        images.append(dict(name=f"{finish}_{name}", mimeType="image/png", bufferView=len(views) - 1))
        textures.append(dict(sampler=0, source=len(images) - 1))
    return first


def apply(mat, finish, first, positions, normals):
    """Use world-space coordinates across pivots, and avoid collapsed UVs on slab edges."""
    mat["extras"].update(floor_finish=finish, repeat_m=REPEAT[finish])
    if finish in _REMAPPED:
        mat["extras"]["roughness_remapped"] = True
    mat["pbrMetallicRoughness"].update(
        baseColorTexture=dict(index=first),
        metallicRoughnessTexture=dict(index=first + 2),
        metallicFactor=0.0,
        roughnessFactor=1.0,
    )
    mat["normalTexture"] = dict(index=first + 1)
    # Axes in glTF coordinates. On the floor top U,V follow VbotScene X,Y.
    axis = np.abs(normals).argmax(axis=1)
    u = np.array([[0, 0, -1], [1, 0, 0], [1, 0, 0]])[axis]
    v = np.array([[0, 1, 0], [0, 0, -1], [0, 1, 0]])[axis]
    uv = positions @ np.stack((u, v), axis=2) / REPEAT[finish]
    sign = np.sign((np.cross(u, v) * normals).sum(axis=1))
    tangent = np.cross(v, normals) * sign[:, None]
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent = np.column_stack((tangent, sign)).repeat(3, axis=0)
    return uv, tangent
