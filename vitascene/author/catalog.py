"""Metric furniture inventory with bounded, purpose-specific model lookups."""

import math
import re
import struct
from numbers import Real
from pathlib import Path

from .. import exhibition
from ..asset_manifest import BUNDLED_ASSETS, mounting_for
from ..facing import asset_axes
from ..forms import PARAMETRIC
from . import library

_MOUNTS = ("any", "floor", "tabletop", "wall", "ceiling", "surface")
# A shape, colour or room name alone cannot identify an object. Exact identifiers
# and specialist aliases are handled by the native matcher before this check.
_PURPOSES = frozenset(
    "bathtub bear bed bench blender bookcase books box cabinet cart chair conditioner "
    "console desk dispenser dryer fan fridge hamper hood keyboard ladder lamp laptop "
    "microwave mirror mouse nightstand ottoman pillow plant printer rack radio robot rug "
    "screen shower sideboard sink sofa speaker stairs stool stove table television toaster "
    "toilet trashcan treadmill trolley vacuum wardrobe washer workstation".split()
)


_ALIASES = {
    "monitor": "computerScreen",
    "computer monitor": "computerScreen",
    "desktop monitor": "computerScreen",
    "显示器": "computerScreen",
    "washing machine": "washer",
    "bookshelf": "bookcase",
    "coffee machine": "kitchenCoffeeMachine",
    "coffee maker": "kitchenCoffeeMachine",
    "desk lamp": "table lamp",
    "bedside cabinet": "nightstand",
    "bedside table": "nightstand",
    "armchair": "lounge chair",
    "living room chair": "lounge chair",
    "filing cabinet": "officePedestal",
    "file cabinet": "officePedestal",
}


def search_batch(catalog, queries, limit=4):
    """Produce one ordered result per request. An error never discards other lookups."""
    results = []
    for q in queries:
        query = q.get("query") if isinstance(q, dict) else None
        row = dict(query=query if isinstance(query, str) else "", matches=[])
        try:
            if (
                not isinstance(query, str)
                or not query.strip()
                or not query.isprintable()
                or len(query) > 90
            ):
                raise ValueError("Expected a nonempty query of at most 90 printable characters")
            if q.keys() - {"query", "size", "mounting"}:
                raise ValueError("Allowed keys: query, size, mounting")
            if "size" in q and (
                not isinstance(q["size"], list)
                or len(q["size"]) != 3
                or any(type(v) not in (float, int) or not 0 < v < 10000 for v in q["size"])
            ):
                raise ValueError("Use positive local [width,depth,height] in metres")
            row["matches"] = catalog.combined(**q, limit=limit)
        except exhibition.PartialExtent as exc:
            # A visible face can be thinner than the frame supporting it.
            # Re-run the original purpose and mount without size and only expose
            # the rejected ID. Never label it a fit or clamp to its minimum.
            row["error"] = str(exc)[:240]
            try:
                choices = catalog.combined(**{k: v for k, v in q.items() if k != "size"}, limit=limit)
            except (TypeError, ValueError, OverflowError):
                choices = []
            options = [r for r in choices if r["name"] == exc.asset]
            if options:
                row.update(other_sizes=options, measured_size=q["size"].copy())
        except (TypeError, ValueError, OverflowError) as exc:
            row["error"] = str(exc)[:240]
        results.append(row)
    return dict(results=results)


def offered_assets(row):
    """IDs seen in a lookup. The edited dimensions still go through preflight."""
    return {m["name"]: m for m in row["matches"] + row.get("other_sizes", [])}


class Catalog(dict):
    """Dimensions for the compiler and a small ranked shortlist for the model."""

    @classmethod
    def load(cls, assets: Path = BUNDLED_ASSETS):
        from .audit import _native_sizes

        folder = Path(assets).resolve()
        if not folder.is_dir():
            raise ValueError(f"Furniture directory does not exist: {folder}")
        names = {name.casefold() for name in PARAMETRIC}
        for path in folder.glob("*.glb"):
            if (
                path.is_symlink()
                or not path.is_file()
                or not re.fullmatch(r"[A-Za-z0-9_-]+", path.stem)
                or path.stem.casefold() in names
            ):
                raise ValueError(f"Invalid or duplicate furniture asset: {path.name}")
            names.add(path.stem.casefold())
        try:
            sizes = _native_sizes(folder)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            OverflowError,
            AssertionError,
            struct.error,
        ) as exc:
            raise ValueError(f"Cannot load furniture GLBs from {folder}: {exc}") from exc
        for name, dims in sizes.items():
            if len(dims) != 3 or not all(math.isfinite(x) and x > 0 for x in dims):
                raise ValueError(f"Invalid furniture dimensions: {name}")
        return cls(folder, sizes)

    def __init__(self, folder, sizes):
        super().__init__(sizes)
        self.native = sizes
        self.axes = asset_axes(self, folder)
        self._ids = {name.casefold(): name for name in self}

    def guide(self):
        return (
            " Search each observed object by function with local [width,depth,height] in metres "
            "before quarter turns. Use the returned ID, anchor category and mounting. "
            "A null direction has no verified front. Use image evidence for colour and pose."
        )

    def category(self, name):
        from .spatial_identity import template_categories

        allowed = template_categories(name)
        preferred = library._features(name)[1].get("anchor_category")
        return preferred if preferred in allowed else allowed[0]

    def search(self, query, size=None, limit=4, mounting="any", shape="any"):
        return self.combined(query, shape, size, limit, mounting)

    def combined(self, query, shape="any", size=None, limit=4, mounting="any"):
        """Shortlist local templates by purpose, dimensions and mounting."""
        if mounting not in _MOUNTS:
            raise ValueError("Unknown mounting")
        if type(limit) is not int or not 1 <= limit <= 6:
            raise ValueError("Choose a limit from 1 through 6")
        if size is not None and (
            not hasattr(size, "__len__")
            or len(size) != 3
            or not all(isinstance(x, Real) and not isinstance(x, bool) and 0 < x < 10000 for x in size)
        ):
            raise ValueError("Use positive local [width,depth,height] in metres")
        phrase = re.sub(r"[-_ /]+", " ", query.strip().casefold())
        query = self._ids.get(query.strip().casefold()) or _ALIASES.get(phrase, query.strip())
        exact = self._ids.get(query.casefold())
        words = set(library.terms(query))
        purpose, inferred = library._intent(words)
        special = library._specialists(phrase, size)
        if not exact and not special and not purpose and not words.intersection(_PURPOSES):
            return []
        if "lamp" in words or "fan" in words:
            if "table" in words or "pedestal" in words:
                inferred = "tabletop"
            else:
                inferred = next((m for m in ("ceiling", "wall", "floor") if m in words), None)
        if (
            inferred
            and mounting != "any"
            and mounting != inferred
            and not (mounting == "surface" and inferred in ("floor", "tabletop"))
        ):
            raise ValueError("Query and mounting disagree")
        # Filter after ranking so explicit mounts also work for kit models
        # without an installation specified in the procedural template set.
        if mounting in ("any", "surface") and inferred:
            mounting = inferred
        results = []
        for hit in library.search(self.native, exact or query, shape, size, len(self)):
            name = hit["name"]
            if name != exact and not special:
                if exact and exact.casefold() not in _PURPOSES:
                    continue
                tags, _ = library._features(name)
                if not purpose and not words.intersection(_PURPOSES, tags):
                    continue
                if words.intersection({"cabinet", "sink", "table"}) and (
                    words.intersection({"bathroom", "kitchen", "entry", "side", "coffee"}) - tags
                ):
                    continue
            mount = hit.get("mounting") or mounting_for(name)
            if mounting == "surface":
                if mount not in ("floor", "tabletop"):
                    continue
            elif mounting != "any" and mount != mounting:
                continue
            if mount:
                hit["mounting"] = mount
            hit.update(
                anchor_category=self.category(name),
                directions_by_turn=self.axes[name]["turns"].copy(),
            )
            results.append(hit)
            if len(results) == limit:
                break
        return results
