"""Resolve glazing in the original wall's metric coordinates before every projection."""

import math
import re
from copy import deepcopy

from ..section import aperture
from .validation import validate

_EPS = 1e-6  # Same tolerance as the wall cutter.


def hosted_schema():
    """The author supplies tangent and vertical dimensions. The host supplies the normal."""
    return dict(
        type="object",
        additionalProperties=False,
        required=["wall", "box", "kind", "along", "sill", "width", "height", "cue", "evidence"],
        properties=dict(
            wall=dict(type="string", description="ID of the solid supporting wall group."),
            box=dict(type="integer", minimum=0, description="Zero-based index in the uncut wall boxes."),
            kind=dict(type="string", enum=["window", "glazing"]),
            along=dict(
                type="number",
                description="Centre in metres from the smaller coordinate on the longer XY axis.",
            ),
            sill=dict(type="number", minimum=0, description="Metres above this wall box's bottom."),
            width=dict(type="number", exclusiveMinimum=0),
            height=dict(type="number", exclusiveMinimum=0),
            cue=dict(type="string", enum=["frame_sill", "mullions", "track_handle", "framed_view"]),
            evidence=dict(
                type="array",
                items=dict(type="integer", minimum=0),
                minItems=1,
                maxItems=6,
                description="Observed original frame IDs. Prefer two separated views.",
            ),
            curtain=dict(
                type="string",
                enum=["none", "left", "right", "pair", "closed"],
                description="Left and right mean the lower and higher ends of the long axis.",
            ),
            curtain_side=dict(
                type="string",
                enum=["negative", "positive"],
                description="Room side along Y for an X wall, X for a Y wall.",
            ),
            curtain_color=dict(type="string", description="Fabric sRGB #RRGGBB."),
        ),
    )


def _place(record, walls, index):
    name, slot = record["wall"], record["box"]
    tag = f"glazing[{index}] on {name}/boxes/{slot}"
    if name not in walls or not 0 <= slot < len(walls[name]):
        raise ValueError(f"{tag} needs an existing solid wall box. Use zero-based indices.")
    box = walls[name][slot]
    if len(box) < 6 or any(type(x) not in (int, float) or not math.isfinite(x) for x in box[:6]):
        raise ValueError(f"{tag} needs a finite wall box")
    sizes = [box[i + 3] - box[i] for i in range(3)]
    if min(sizes) <= _EPS or abs(sizes[0] - sizes[1]) <= _EPS:
        raise ValueError(f"{tag} needs a positive wall box with one longer horizontal axis")
    u = int(sizes[1] > sizes[0])
    n = 1 - u
    half, height = record["width"] / 2, record["height"]
    along, sill = record["along"], record["sill"]
    if 2 * half <= _EPS or height <= _EPS:
        raise ValueError(f"{tag} needs positive width and height")
    if along - half < -_EPS or along + half > sizes[u] + _EPS:
        raise ValueError(
            f"{tag} exceeds the {sizes[u]:.5g} m span. "
            "Use local along measured to the centre and fit the full width."
        )
    if sill < 0 or sill + height > sizes[2] + _EPS:
        raise ValueError(f"{tag} needs sill >= 0 and sill + height <= {sizes[2]:.5g} m")
    if len(set(record["evidence"])) != len(record["evidence"]):
        raise ValueError(f"{tag} needs distinct frame IDs")
    if "curtain_color" in record and not re.fullmatch(r"#[0-9a-fA-F]{6}", record["curtain_color"]):
        raise ValueError(f"{tag} needs a #RRGGBB curtain_color")
    center = list(box[:3])
    center[u] += along
    center[n] = (box[n] + box[n + 3]) / 2
    center[2] += sill
    return dict(deepcopy(record), axis="xy"[u], center=center, depth=sizes[n])


def resolve_glazing(scene, records):
    """Return only the resolved panes, preserving local fields for inspection.

    Run on the updated, uncut wall boxes and the retained local records on each
    edit. Ignore stale world-space panes in scene, but respect doors and passages.
    Validate frame IDs against the actual observation log with validate_glazing.
    """
    walls = {g["id"]: g.get("boxes", []) for g in scene["objects"] if g["role"] == "wall"}
    cuts = [
        (f"openings[{i}]", op, aperture(op))
        for i, op in enumerate(scene.get("openings", []))
        if op["kind"] in ("door", "passage")
    ]
    spec = hosted_schema()
    result = []
    for i, record in enumerate(records):
        validate(record, spec)
        pane = _place(record, walls, i)
        rect = aperture(pane)
        for label, op, other in cuts:
            if op["axis"] != pane["axis"]:
                continue
            # Adjacent spans, stacked panes, corners and separate wall layers are valid.
            if all(min(rect[j + 3], other[j + 3]) > max(rect[j], other[j]) + _EPS for j in range(3)):
                raise ValueError(f"glazing[{i}] overlaps {label} ({op['kind']}). Use disjoint openings.")
        cuts.append((f"glazing[{i}]", pane, rect))
        result.append(pane)
    return result
