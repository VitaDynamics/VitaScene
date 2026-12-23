"""Shared field validation for the tool protocol and wall-relative glazing."""

import math


def validate(value, spec):
    """Validate the tool schema subset, including nested calls from untrusted model output."""
    kind = spec.get("type")
    if kind == "object":
        if (
            not isinstance(value, dict)
            or set(value) - spec["properties"].keys()
            or not set(spec["required"]).issubset(value)
        ):
            raise ValueError("Check required fields and property names")
        for key, v in value.items():
            validate(v, spec["properties"][key])
    elif kind == "array":
        if type(value) is not list or not spec["minItems"] <= len(value) <= spec["maxItems"]:
            raise ValueError("Invalid array or element count")
        for v in value:
            validate(v, spec["items"])
    elif kind == "integer":
        if type(value) is not int or not spec["minimum"] <= value <= spec.get("maximum", 2**31):
            raise ValueError("Integer out of range")
    elif kind == "number":
        if type(value) not in (float, int) or abs(value) > 100000 or not math.isfinite(value):
            raise ValueError("Expected a finite metric value")
    elif kind == "string":
        limit = spec.get("maxLength", 160)
        if not isinstance(value, str) or not 1 <= len(value) <= limit or not value.isprintable():
            raise ValueError(f"Expected a printable string of 1 to {limit} characters")
    if "enum" in spec and value not in spec["enum"]:
        raise ValueError("Unexpected enum value")
