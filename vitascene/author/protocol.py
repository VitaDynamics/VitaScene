"""Native tool definitions, request limits and stateless proposal checks."""

import re

from ..forms import SOFAS
from ..measured_steps import solid as measured_steps
from ..stairs import flight_boxes
from .library import strain
from .scene_budget import budget_for
from .validation import validate


def record(props, required=()):
    return dict(type="object", properties=props, required=list(required), additionalProperties=False)


def array(item, minimum, maximum):
    return dict(type="array", items=item, minItems=minimum, maxItems=maximum)


def tool(name, description, props=None, required=()):
    return dict(
        type="function",
        function=dict(name=name, description=description, parameters=record(props or {}, required)),
    )


def validate_scene(scene, catalog, *, budget=None):
    total = 0
    for g in scene["objects"]:
        if "measured_steps" in g:
            measured_steps(g)
            total += len(g["measured_steps"]["fronts"]) - 1
        if "flight" in g and (
            g["role"] != "other"
            or g.get("cylinders")
            or g.get("items")
            or g.get("boxes") != flight_boxes(g["flight"])
        ):
            raise ValueError(
                "Use one other group per stair flight. Replace the entire flight to revise it."
            )
        if not re.fullmatch(r"[A-Za-z0-9_-]+", g["id"]) or not (
            g["boxes"] or g["items"] or g.get("cylinders") or "measured_steps" in g
        ):
            raise ValueError("Nonempty groups need alphanumeric IDs, hyphens or underscores")
        total += len(g["boxes"]) + len(g["items"]) + len(g.get("cylinders", []))
        if g["role"] in ("wall", "door") and g["items"]:
            raise ValueError(
                "Use solid boxes for walls and closed door leaves. Keep frames in openings."
            )
        for cyl in g.get("cylinders", []):
            if g["role"] not in ("other", "furniture"):
                raise ValueError(
                    "Put cylinders in other or furniture. Use solid boxes for structural walls and floors."
                )
            for v in cyl[:5]:
                validate(v, {"type": "number"})
            if (
                min(cyl[3:5]) <= 0
                or not isinstance(cyl[-1], str)
                or not re.fullmatch(r"#[0-9a-fA-F]{6}", cyl[-1])
            ):
                raise ValueError("Cylinders need a positive radius, height and a #RRGGBB finish")
        for box in g["boxes"]:
            for v in box[:6]:
                validate(v, {"type": "number"})
            if not all(low < high for low, high in zip(box[:3], box[3:6], strict=False)):
                raise ValueError("Box dimensions must be positive")
            if not isinstance(box[6], str) or not re.fullmatch(r"#[0-9A-Fa-f]{6}", box[6]):
                raise ValueError("Expected #RRGGBB")
        for a in g["items"]:
            for v in a[1:7]:
                validate(v, {"type": "number"})
            if not isinstance(a[0], str) or a[0] not in catalog:
                raise ValueError("Use an exact asset stem from catalog")
            if min(a[4:7]) <= 0 or type(a[7]) is not int or a[7] not in range(4):
                raise ValueError("Use positive pre-turn dimensions and turns 0 through 3")
            if "sofa" in a[0].lower() and a[0] not in SOFAS and strain(catalog[a[0]], a[4:7]) > 1.55:
                raise ValueError(
                    f"{a[0]} would distort by over 1.55x. Search for a matching silhouette or choose a paramSofa with the right footprint and seat count."
                )
    for r in scene.get("rooms", []):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", r["id"]):
            raise ValueError("Use a short alphanumeric room ID")
    if len({r["id"] for r in scene.get("rooms", [])}) != len(scene.get("rooms", [])):
        raise ValueError("Use unique room IDs")
    for p in scene["openings"]:
        if min(p["width"], p["depth"], p["height"]) <= 0:
            raise ValueError("Opening dimensions must be positive")
    limits = budget or budget_for()
    if not 0 < total <= limits.components or len(scene["objects"]) > limits.groups:
        raise ValueError(f"Use 1 to {limits.components} components and at most {limits.groups} groups")


def validate_openings(scene):
    """Check opening metadata after resolving wall-relative pane records."""
    for idx, op in enumerate(scene["openings"]):
        if op["kind"] in ("window", "glazing"):
            if not (op.get("wall") and op.get("cue") and op.get("evidence")):
                raise ValueError(
                    f"Glass opening {idx} needs wall, visible cue and observed evidence IDs. Keep uncertain surfaces solid."
                )
            if "curtain_color" in op and not re.fullmatch(r"#[0-9a-fA-F]{6}", op["curtain_color"]):
                raise ValueError("Use #RRGGBB for curtain_color")
        elif op.get("curtain", "none") != "none":
            raise ValueError("Curtain fields require an observed window or glazing")
