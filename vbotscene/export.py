"""Write a standalone glTF with one editable node per placed component."""

import json
import re
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import floor_materials
from .appearance import paint
from .finishes import PBR, fixed_swatch, instance_swatch, interaction_finish, interaction_kind, surface
from .geometry import linear
from .interiors import TEMPLATES


def _chunk(tag, data):
    return struct.pack("<I4s", len(data), tag) + data


def triangle_count(path):
    """Count the faces actually written, after dropping degenerate triangles."""
    with Path(path).open("rb") as f:
        magic, version, _, length, tag = struct.unpack("<4sIII4s", f.read(20))
        if (magic, version, tag) != (b"glTF", 2, b"JSON"):
            raise ValueError("Expected a binary glTF 2.0 file")
        doc = json.loads(f.read(length))
    return sum(
        doc["accessors"][p.get("indices", p["attributes"]["POSITION"])]["count"] // 3
        for mesh in doc["meshes"]
        for p in mesh["primitives"]
    )


def material(key, part, sample=None):
    """Resolve one glTF slot, including cached palettes predating slot protection."""
    evidence = fixed_swatch(part) or sample or dict(mode="original", rgb=part["color"])
    if part["role"] == "wall" and sample is not None and part.get("alpha", 255) == 255:
        valid_paint = (
            sample.get("mode") == "feature_wall"
            and len(set(sample.get("frames", ()))) >= 2
            and sample.get("wall_source")
        )
        if not valid_paint:
            evidence = paint()
    rgba = linear(evidence["rgb"]) + [part["alpha"] / 255.0]
    finish = surface(part)
    metallic, roughness = PBR[finish]
    mat = dict(
        name=key,
        pbrMetallicRoughness=dict(
            baseColorFactor=rgba, metallicFactor=metallic, roughnessFactor=roughness
        ),
        doubleSided=True,
        extras=dict(source=evidence["mode"], finish=finish),
    )
    if part["alpha"] < 255:
        mat["alphaMode"] = "BLEND"
    return mat, evidence


def _catalog_colors(parts, indices, xyz, slots, target):
    """Tint related swatches around the largest surface; preserve distinct accents."""
    normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    areas = np.bincount(slots, weights=np.linalg.norm(normal, axis=1))
    base = np.array(parts[indices[int(np.argmax(areas[indices]))]]["color"], dtype=float)
    result = {}
    for i in indices:
        src = parts[i]["color"]
        delta = np.asarray(src) - base
        if abs(delta).max() > 48:
            result[i] = dict(mode="original", rgb=src)
        else:
            rgb = np.clip(target + delta, 0, 255).astype(int).tolist()
            result[i] = dict(mode="instance_rgb", rgb=rgb)
    return result


def save(
    path,
    mesh,
    aliases,
    colors,
    *,
    node_metadata=None,
    floor_finish=None,
    metallic_boost=0.0,
    interactions=None,
    asset_anchors=None,
):
    """Write the GLB and optionally collect its exact node extras in file order.

    floor_finish accepts 'auto', a single preset or a mapping from floor groups
    or components to presets. Without it, retain the untextured colour palette.
    interactions maps source components to classes or None to disable a tag.
    asset_anchors records the selected instance categories and physical assemblies.
    metallic_boost is an additive glTF factor for hard interactive surfaces.
    """
    if not 0 <= metallic_boost <= 1:
        raise ValueError("metallic_boost must be in [0, 1]")
    interactions = interactions or {}
    asset_anchors = asset_anchors or {}
    textures = {}
    dst = Path(path)
    doc = dict(
        asset=dict(version="2.0", generator="VbotScene"),
        scene=0,
        scenes=[dict(nodes=[])],
        nodes=[],
        materials=[],
        meshes=[],
        buffers=[],
        bufferViews=[],
        accessors=[],
    )
    blob = bytearray()

    def vectors(points):
        lanes = points.shape[-1]
        a = np.ascontiguousarray(points, dtype="<f4").reshape(-1, lanes)
        n = len(doc["bufferViews"])
        doc["bufferViews"].append(
            dict(buffer=0, byteOffset=len(blob), byteLength=a.nbytes, target=34962)
        )
        blob.extend(a.tobytes())
        doc["accessors"].append(
            dict(
                bufferView=n,
                componentType=5126,
                count=len(a),
                type=f"VEC{lanes}",
                min=a.min(0).tolist(),
                max=a.max(0).tolist(),
            )
        )
        return len(doc["accessors"]) - 1

    slots = defaultdict(list)
    for i, p in enumerate(mesh.parts):
        slots[p["component"]].append(i)
    applied = {}
    for component, indices in slots.items():
        # Keep each pivot at the foot of the object so it rotates in place in an editor.
        selected = np.isin(mesh.ids, indices)
        v, local_slots = mesh.xyz[selected], mesh.ids[selected]
        lo = v.min((0, 1))
        hi = v.max((0, 1))
        center = lo + (hi - lo) * [0.5, 0.5, 0]
        pivot = center[[0, 2, 1]] * [1, 1, -1]
        source = aliases.get(component, component)
        info = mesh.parts[indices[0]]
        anchor = asset_anchors.get(source, {})
        kind = interactions.get(source, interaction_kind(info, source, anchor.get("category")))
        # An explicit interaction tag must not turn wall or floor finishes metallic.
        boost = 0.0 if info["role"] in {"wall", "floor"} else metallic_boost
        if kind is not None and (not isinstance(kind, str) or not kind.strip()):
            raise ValueError("Interaction class must be a nonempty string or None for " + source)
        extras = dict(
            component=source,
            role=info["role"],
            label=info["label"],
            asset=info["asset"],
            interactive=kind is not None,
        )
        if info["asset"] in TEMPLATES:
            extras["mounting"] = TEMPLATES[info["asset"]].mounting
        overrides = {}
        if "catalog" in info:
            extras.update(asset_source=info["catalog"], mounting=info["catalog"]["mount"])
            if "uid" in anchor and re.fullmatch("#[a-fA-F0-9]{6}", anchor.get("appearance") or ""):
                rgb = list(bytes.fromhex(anchor["appearance"][1:]))
                overrides = _catalog_colors(mesh.parts, indices, v, local_slots, rgb)
        if "uid" in anchor:
            fields = ("uid", "anchor_ids", "appearance", "facing", "assembly", "category")
            extras.update({k: anchor[k] for k in fields if anchor.get(k) is not None})
        if kind is not None:
            extras.update(interaction_kind=kind, metallic_boost=boost)
            if anchor:
                extras["assembly"] = anchor["assembly"]
        if "opening_index" in info:
            extras["opening_index"] = info["opening_index"]
        name = source + ("/" + info["asset"] if info["asset"] != "box" else "")
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
        doc["nodes"].append(
            dict(
                name=name,
                mesh=len(doc["meshes"]),
                translation=pivot.tolist(),
                extras=extras,
            )
        )
        primitives = []
        for j in indices:
            part = mesh.parts[j]
            key = source + "/" + part["material"]
            sample = overrides.get(j) or instance_swatch(part, anchor) or colors.get(key)
            mat, applied[key] = material(key, part, sample)
            if kind is not None:
                interaction_finish(mat, boost)
            doc["materials"].append(mat)
            q = v[local_slots == j][:, :, [0, 2, 1]] * [1, 1, -1] - pivot
            n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
            length = np.linalg.norm(n, axis=1)
            valid = length > 1e-12
            if not valid.any():
                raise ValueError("No valid triangles for " + key)
            normal = n[valid] / length[valid, None]
            attrs = dict(POSITION=vectors(q[valid]), NORMAL=vectors(normal.repeat(3, axis=0)))
            if floor_finish is not None and part["role"] == "floor":
                finish = floor_materials.choose_finish(floor_finish, part, source)
                if finish not in textures:
                    textures[finish] = floor_materials.embed(doc, blob, finish)
                uv, tangent = floor_materials.apply(
                    mat, finish, textures[finish], q[valid] + pivot, normal
                )
                attrs.update(TEXCOORD_0=vectors(uv), TANGENT=vectors(tangent))
            primitives.append(dict(attributes=attrs, material=len(doc["materials"]) - 1))
        doc["meshes"].append(dict(name=name, primitives=primitives))
    doc["buffers"] = [dict(byteLength=len(blob))]
    txt = json.dumps(doc, allow_nan=False, separators=(",", ":")).encode()
    chunks = _chunk(b"JSON", txt + b" " * (-len(txt) % 4)) + _chunk(b"BIN\0", blob)
    dst.write_bytes(struct.pack("<4sII", b"glTF", 2, len(chunks) + 12) + chunks)
    if node_metadata is not None:
        node_metadata.extend(node["extras"] for node in doc["nodes"])
    return applied
