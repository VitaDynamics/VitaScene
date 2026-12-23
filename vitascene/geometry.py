"""Metric, Z-up scene geometry. One stable material key per instance and finish."""

import json
import re
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .asset_manifest import attribution, manifest
from .forms import PARAMETRIC, cylinder, furniture_item
from .measured_steps import solid as measured_steps


def matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype="f8").reshape(4, 4).T
    q = np.asarray(node.get("rotation", [0, 0, 0, 1]))
    x, y, z, w = q / np.linalg.norm(q)
    r = np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ]
    )
    m = np.eye(4)
    m[:3, :3] = r * np.asarray(node.get("scale", [1, 1, 1]))
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


def geometry(raw):
    magic, version, length, size, kind = struct.unpack_from("<4s4I", raw)
    assert (magic, version, length, kind) == (b"glTF", 2, len(raw), 0x4E4F534A)
    d = json.loads(raw[20 : 20 + size])
    blen, btype = struct.unpack_from("<2I", raw, 20 + size)
    assert btype == 0x004E4942 and 28 + size + blen == length
    binary = raw[28 + size :]
    # The CPU geometry audit only needs the opaque mesh and material factors.
    # Embedded floor maps are consumed by the glTF viewer.
    for image in d.get("images", ()):
        if "uri" in image or image.get("mimeType") != "image/png" or "bufferView" not in image:
            raise ValueError("Expected an embedded PNG")
    assert len(d["buffers"]) == 1 and "uri" not in d["buffers"][0]
    assert not d.get("skins") and not d.get("animations")
    result = []

    def arr(i):
        a = d["accessors"][i]
        assert "sparse" not in a
        view = d["bufferViews"][a["bufferView"]]
        typ = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]])
        lanes = {"VEC3": 3, "SCALAR": 1}[a["type"]]
        shape = (a["count"], lanes)
        step = view.get("byteStride", typ.itemsize * lanes)
        off = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        assert (
            off + (shape[0] - 1) * step + lanes * typ.itemsize
            <= view.get("byteOffset", 0) + view["byteLength"]
        )
        return np.ndarray(shape, dtype=typ, buffer=binary, offset=off, strides=(step, typ.itemsize))

    def walk(i, parent, ancestors):
        assert i not in ancestors
        node = d["nodes"][i]
        m = parent @ matrix(node)
        if "mesh" in node:
            for p in d["meshes"][node["mesh"]]["primitives"]:
                assert not p.get("targets")
                a = arr(p["attributes"]["POSITION"])
                if "indices" in p:
                    a = a[arr(p["indices"]).ravel()]
                xyz = a @ m[:3, :3].T + m[:3, 3]
                result.append((node["name"], d["materials"][p["material"]]["name"], xyz))
        for c in node.get("children", []):
            walk(c, m, ancestors | {i})

    for i in d["scenes"][d.get("scene", 0)]["nodes"]:
        walk(i, np.eye(4), set())
    return result


def linear(rgb):
    s = np.array(rgb, dtype=float) / 255
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4).tolist()


@lru_cache(maxsize=256)
def _materials(path):
    raw = Path(path).read_bytes()
    doc = json.loads(raw[20 : 20 + int.from_bytes(raw[12:16], "little")])
    byname = {}
    for mat in doc["materials"]:
        v = np.asarray(mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1.0] * 4))
        srgb = np.where(v[:3] <= 0.0031308, 12.92 * v[:3], 1.055 * v[:3] ** (1 / 2.4) - 0.055)
        alpha = v[3] if mat.get("alphaMode") == "BLEND" else 1.0
        byname[mat["name"]] = np.clip(np.rint(255 * np.r_[srgb, alpha]), 0, 255).astype("u1")
    result = []
    for _, name, p in geometry(raw):
        xyz = (p[:, [0, 2, 1]] * [1, -1, 1]).reshape(-1, 3, 3)
        result.append((name, xyz, byname[name]))
    return result


def asset(path):
    """Read a static GLB's geometry and named base colors, ignoring texture samples."""
    parts = _materials(Path(path).resolve())
    return np.concatenate([x for _, x, _ in parts]), np.vstack(
        [np.tile(c, (len(x), 1)) for _, x, c in parts]
    )


def box_triangles(b, *, pane=False, footprint=None):
    lo, hi = np.asarray(b[:6], float).reshape(2, 3)
    if not np.isfinite([lo, hi]).all() or np.any(hi <= lo):
        raise ValueError("Invalid box")
    if pane:
        # Export one double-sided sheet. Two transparent faces would tint the same ray twice.
        normal = int(np.argmin((hi - lo)[:2]))
        tangent = 1 - normal
        sheet = np.tile(lo, (4, 1))
        sheet[:, normal] = (lo[normal] + hi[normal]) / 2
        sheet[1:3, tangent] = hi[tangent]
        sheet[2:, 2] = hi[2]
        return sheet[[[0, 1, 2], [0, 2, 3]]]
    corners = np.array([(i & 1, (i >> 1) & 1, (i >> 2) & 1) for i in range(8)]) * (hi - lo) + lo
    if footprint is not None:
        xy = np.asarray(footprint, dtype=float)
        if (
            xy.shape != (4, 2)
            or not np.isfinite(xy).all()
            or not np.allclose(xy.min(0), lo[:2], rtol=0, atol=1e-6)
            or not np.allclose(xy.max(0), hi[:2], rtol=0, atol=1e-6)
        ):
            raise ValueError("Invalid swept profile bounds")
        edges = np.roll(xy, -1, axis=0) - xy
        turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
        if np.any(turns <= 0):
            raise ValueError("Invalid swept profile winding")
        corners[:, :2] = xy[[0, 1, 3, 2] * 2]
    quads = np.array(
        [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
    )
    return corners[quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)]


def _curtain_triangles(b, axis):
    """One double-sided pleated cloth sheet with a gently scalloped hem."""
    lo, hi = np.array(b[:6], float).reshape(2, 3)
    if axis not in (0, 1) or not np.isfinite([lo, hi]).all() or np.any(hi <= lo):
        raise ValueError("Invalid folded panel")
    normal = 1 - axis
    folds = min(32, max(2, round((hi[axis] - lo[axis]) / 0.14)))
    t = np.linspace(0, 1, 6 * folds + 1)
    profile = np.cos(t * 2 * np.pi * folds)
    cloth = np.empty((len(t), 2, 3))
    cloth[:, :, axis] = (lo[axis] + t * (hi[axis] - lo[axis]))[:, None]
    cloth[:, :, normal] = (lo[normal] + hi[normal]) / 2 + (
        (hi[normal] - lo[normal]) * profile[:, None] * [0.5, 0.28]
    )
    cloth[:, 0, 2] = lo[2] + (1 + profile) * min(0.008, 0.03 * (hi[2] - lo[2]))
    cloth[:, 1, 2] = hi[2]
    strips = np.concatenate((cloth[:-1], cloth[1:]), axis=1)
    return strips[:, [[0, 2, 3], [0, 3, 1]]].reshape(-1, 3, 3)


@dataclass
class Mesh:
    xyz: np.ndarray
    rgba: np.ndarray
    ids: np.ndarray
    groups: np.ndarray
    parts: list


def build(scene, assets):
    return _build(scene, assets, detail=None)


def _build(scene, assets, *, detail):
    """Share validation, placement and finish identities across both geometry levels."""
    metadata = manifest(assets)
    keys = {}
    parts = []
    tris = []
    colors = []
    slots = []
    groups = []

    def add(i, g, kind, j, name, material, x, c):
        component = f"{g['id']}/{kind}/{j}"
        key = component + "/" + material
        if key not in keys:
            keys[key] = len(parts)
            parts.append(
                dict(
                    key=key,
                    component=component,
                    asset=name,
                    material=material,
                    role=g["role"],
                    label=g.get("label", g["id"]),
                    color=c[:3].tolist(),
                    alpha=int(c[3]),
                )
            )
            if kind == "boxes" and "opening_indices" in g:
                parts[-1]["opening_index"] = g["opening_indices"][j]
            if kind == "items" and name in metadata:
                parts[-1]["catalog"] = attribution(metadata[name])
        tris.append(x)
        colors.append(np.tile(c, (len(x), 1)))
        slots.append(np.full(len(x), keys[key], "i4"))
        groups.append(np.full(len(x), i, "i4"))

    for i, g in enumerate(scene["objects"]):
        if g["role"] == "void":
            continue
        furniture = detail if g["role"] == "furniture" else None
        if "measured_steps" in g:
            finish = g["measured_steps"].get("finish", {}).get("rgb", "#B6A593")
            if not isinstance(finish, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", finish):
                raise ValueError("Expected an RGB finish on measured steps")
            add(
                i,
                g,
                "steps",
                0,
                "stair",
                finish.upper(),
                measured_steps(g),
                np.array([*bytes.fromhex(finish[1:]), 255], "u1"),
            )
        footprints = g.get("profile_quads")
        if footprints is not None and (
            not g.get("fixed_profile") or g["role"] != "other" or len(footprints) != len(g["boxes"])
        ):
            raise ValueError("Invalid swept profile")
        for j, b in enumerate(g.get("boxes", [])):
            if len(b) != 7 or not re.fullmatch(r"#[0-9a-fA-F]{6}", b[6]):
                raise ValueError("Expected #RRGGBB")
            pane = g["role"] == "glass"
            fold = g.get("fold_axes", {}).get(str(j)) if g["role"] == "curtain" else None
            if furniture is not None:
                xyz = furniture.box(b)
            elif fold is not None:
                xyz = _curtain_triangles(b, fold)
            else:
                footprint = footprints[j] if footprints is not None else None
                xyz = box_triangles(b, pane=pane, footprint=footprint)
            add(
                i,
                g,
                "sweep" if footprints is not None else "boxes",
                j,
                "box",
                b[6].upper(),
                xyz,
                np.array([*bytes.fromhex(b[6][1:]), 50 if pane else 255], "u1"),
            )
        for j, row in enumerate(g.get("cylinders", [])):
            if (
                len(row) != 6
                or not isinstance(row[-1], str)
                or not re.fullmatch(r"#[0-9a-fA-F]{6}", row[-1])
            ):
                raise ValueError("Expected [x,y,z,radius,height,#RRGGBB]")
            add(
                i,
                g,
                "cylinders",
                j,
                "cylinder",
                row[-1].upper(),
                cylinder(row) if furniture is None else furniture.cylinder(row),
                np.array([*bytes.fromhex(row[-1][1:]), 255], "u1"),
            )
        for j, (name, x, y, z, w, d, h, turn) in enumerate(g.get("items", [])):
            if (
                not re.fullmatch(r"[A-Za-z0-9_-]+", name)
                or min(w, d, h) <= 0
                or type(turn) is not int
                or not np.isfinite([x, y, z, w, d, h]).all()
            ):
                raise ValueError("Invalid asset, dimensions or quarter turn")
            if name in PARAMETRIC:
                make_item = furniture_item if furniture is None else furniture.item
                for mat, local, c in make_item(name, w, d, h):
                    for _ in range(turn % 4):
                        local = local[:, :, [1, 0, 2]] * [-1, 1, 1]
                    add(i, g, "items", j, name, mat, local + [x, y, z], c)
                continue
            path = (Path(assets) / (name + ".glb")).resolve()
            if path.parent != Path(assets).resolve():
                raise ValueError("External asset path")
            primitives = _materials(path)
            if furniture is not None:
                primitives = furniture.asset(path, primitives, (w, d, h))
            cloud = np.concatenate([v for _, v, _ in primitives])
            lo = cloud.min((0, 1))
            hi = cloud.max((0, 1))
            if np.min(hi - lo) < 1e-8:
                raise ValueError("Zero thickness asset")
            scale = [w, d, h] / (hi - lo)
            pivot = lo + (hi - lo) * [0.5, 0.5, 0]
            for mat, v, c in primitives:
                local = (v - pivot) * scale
                for _ in range(turn % 4):
                    local = local[:, :, [1, 0, 2]] * [-1, 1, 1]
                add(i, g, "items", j, name, mat, local + [x, y, z], c)
    if not tris:
        raise ValueError("Empty scene")
    return Mesh(
        np.concatenate(tris),
        np.concatenate(colors),
        np.concatenate(slots),
        np.concatenate(groups),
        parts,
    )


def triangles(scene, assets):
    mesh = build(scene, assets)
    return mesh.xyz, mesh.rgba, mesh.groups
