"""Local orientation-independent support metadata for the bundled furniture meshes."""

from functools import lru_cache
from pathlib import Path

BUNDLED_ASSETS = Path(__file__).resolve().parent / "assets"


def mounting_for(name):
    """Return a support only where the kit has a known installation."""
    if name in {"ceilingFan", "lampSquareCeiling"}:
        return "ceiling"
    if name.startswith("kitchenCabinetUpper") or name in {"bathroomMirror", "lampWall", "coatRack"}:
        return "wall"
    if name.startswith(("computer", "lampRoundTable", "lampSquareTable", "plantSmall")) or name in {
        "books",
        "kitchenBlender",
        "kitchenCoffeeMachine",
        "kitchenMicrowave",
        "laptop",
        "toaster",
        "radio",
    }:
        return "tabletop"
    if name.startswith(
        (
            "bench",
            "dryer",
            "kitchenBar",
            "kitchenSink",
            "kitchenStove",
            "lampRoundFloor",
            "lampSquareFloor",
            "lounge",
            "pottedPlant",
            "rug",
            "shower",
            "sideTable",
            "stairs",
            "stool",
            "toilet",
            "trashcan",
        )
    ) or name in {"bathtub", "coatRackStanding"}:
        return "floor"
    return None


def manifest(assets):
    """Never assign the kit's license to a replacement directory."""
    if assets is None or Path(assets).resolve() != BUNDLED_ASSETS:
        return {}
    return _bundled()


@lru_cache(maxsize=1)
def _bundled():
    return {
        path.stem: dict(
            author="Kenney",
            license="CC0-1.0",
            licenseUrl="https://creativecommons.org/publicdomain/zero/1.0/",
            sourceId=path.stem,
            mount=mounting_for(path.stem) or "surface",
        )
        for path in BUNDLED_ASSETS.glob("*.glb")
    }


def attribution(entry):
    return dict(entry)


def mount_warnings(prepared, assets):
    """Audit explicit special mounts after cutting doors and windows. Never synthesize a support."""
    rows = manifest(assets)
    if not rows:
        return []
    boxes = [(g["role"], b) for g in prepared["objects"] for b in g.get("boxes", ())]
    warnings = []
    for group in prepared["objects"]:
        for i, (key, x, y, z, w, d, h, turn) in enumerate(group.get("items", ())):
            mount = rows.get(key, {}).get("mount", "surface")
            if mount not in ("wall", "ceiling"):
                continue
            if turn % 2:
                w, d = d, w
            if mount == "wall":
                # Fixed entries lack a verified front. Either face along local depth is admissible.
                n = 1 - turn % 2
                u = 1 - n
                pos = (x, y)
                half = (w, d)[n] / 2
                valid = any(
                    role == "wall"
                    and b[u] <= pos[u] <= b[u + 3]
                    and b[2] <= z + h / 2 <= b[5]
                    and any(
                        -0.01 <= gap <= 0.08 for gap in (pos[n] - half - b[n + 3], b[n] - pos[n] - half)
                    )
                    for role, b in boxes
                )
                expected = "backed by a cut solid wall at mounting height"
            else:
                valid = any(
                    role == "ceiling"
                    and b[0] <= x <= b[3]
                    and b[1] <= y <= b[4]
                    and -0.01 <= b[2] - z - h <= 0.08
                    for role, b in boxes
                )
                expected = "ceiling at top of fixture"
            if not valid:
                warnings.append(
                    dict(key=f"{group['id']}/items/{i}", asset=key, mount=mount, expected=expected)
                )
    return warnings
