"""A single design palette for each home. Photo RGB is evidence, never albedo."""

import colorsys

import numpy as np

from .finishes import fixed_swatch, surface

WALL_WHITE = "#EFECE6"
DEFAULT_PALETTE = dict(
    wall=WALL_WHITE, wood="#F3CCA8", fabric="#F9A39E", metal="#DFEAEC", accent="#94ABB5"
)


def _rgb(color):
    return list(bytes.fromhex(color[1:]))


def _hex(rgb):
    return "#" + "".join(f"{c:02X}" for c in rgb)


def _mix(a, b, t):
    return _hex(np.rint((1 - t) * np.array(_rgb(a)) + t * np.array(_rgb(b))).astype(int))


def _textile(hint, default):
    # A weak hue cue often comes from shadows or beige lighting. Keep the
    # designed textile in that case. Only borrow a hue family from the photo.
    rgb = _rgb(hint)
    if max(rgb) - min(rgb) < 32:
        return default
    h = colorsys.rgb_to_hsv(*rgb)[0] * 360
    if h < 15 or h >= 345:
        return "#F9A39E"
    if h < 55:
        return "#E8B38C"
    if h < 155:
        return "#B1C7A1"
    if h < 195:
        return "#8FCAC4"
    if h < 265:
        return "#94B4CA"
    return "#C3ADCA"


def resolve_palette(proposal):
    """Resolve each global hint once, before visiting any asset or wall fragment."""
    base = DEFAULT_PALETTE
    wood = _mix(base["wood"], proposal["wood"], 0.14)
    metal = _mix(base["metal"], proposal["metal"], 0.12)
    fabric = _textile(proposal["fabric"], base["fabric"])
    return dict(
        wall=WALL_WHITE,
        wood=wood,
        woodDark=_mix(wood, "#A37B58", 0.34),
        metal=metal,
        metalLight="#F8FDFA",
        metalMedium=_mix(metal, "#6B8384", 0.52),
        metalDark=_mix(metal, "#536969", 0.54),
        fabric=fabric,
        fabricDark=_mix(fabric, "#735958", 0.27),
        linen="#FCFFFF",
        accent=_textile(proposal["accent"], base["accent"]),
        graphite="#5D666B",
        ivory="#F2EFE9",
    )


def paint(color=WALL_WHITE, *, source=None, frames=()):
    if source is None:
        return dict(mode="wall_white", rgb=_rgb(WALL_WHITE))
    return dict(mode="feature_wall", rgb=_rgb(color), wall_source=source, frames=list(frames))


_SLOTS = {
    "wood": "wood",
    "woodDark": "woodDark",
    "legs": "woodDark",
    "top": "wood",
    "frame": "wood",
    "carpet": "fabric",
    "carpetDarker": "fabricDark",
    "upholstery": "fabric",
    "fabric": "fabric",
    "carpetWhite": "linen",
    "carpetBlue": "accent",
    "metal": "metal",
    "metalLight": "metalLight",
    "metalMedium": "metalMedium",
    "metalDark": "metalDark",
}


def _finish(part):
    role, slot = part["role"], part["material"]
    if role == "ceiling":
        return "ivory"
    if role == "door":
        return "woodDark"
    if role not in {"furniture", "other"}:
        return None
    if part["asset"] in {"box", "cylinder"}:
        # Primitives have no material name. Use only their authored family.
        r, g, b = part["color"]
        light = 0.2126 * r + 0.7152 * g + 0.0722 * b
        if light < 55:
            return "graphite"
        if r - b > 24 and r >= g:
            return "woodDark" if light < 120 else "wood"
        if max(r, g, b) - min(r, g, b) > 30:
            return "accent"
        return "ivory" if light > 185 else "metalMedium"
    if surface(part) in {"ceramic", "matte", "plastic", "rubber"}:
        return None
    return _SLOTS.get(slot)


def apply_palette(part, palette):
    """Use the same finish for repeated instances, preserving designed details."""
    fixed = fixed_swatch(part)
    if fixed:
        return fixed
    if part["role"] == "wall":
        return paint()
    name = _finish(part)
    if name:
        return dict(mode="scene", finish=name, rgb=_rgb(palette[name]))
    return dict(mode="original", rgb=part["color"])


def preview_colors(mesh):
    """Neutral design colors during layout review, before palette selection."""
    palette = resolve_palette(DEFAULT_PALETTE)
    rgb = np.asarray([apply_palette(part, palette)["rgb"] for part in mesh.parts], dtype="u1")
    rgba = mesh.rgba.copy()
    rgba[:, :3] = rgb[mesh.ids]
    return rgba
