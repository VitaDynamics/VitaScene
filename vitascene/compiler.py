"""Compile a proposed layout and export both full-height and cutaway geometry."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import colors, export
from .appearance import DEFAULT_PALETTE
from .author.contacts import audit_contacts
from .author.doorways import review_doorways
from .facing import orient
from .floorplan import export_plan
from .floors import repair_floors, support_warnings
from .geometry import Mesh, build
from .palette import Evidence, harmonize
from .scan import Scan
from .section import DEFAULT_HEIGHT, align_leaves, prepare, section


@dataclass
class Cutaway:
    """The visible layout, its source keys, applied finishes and section decisions."""

    scene: dict
    mesh: Mesh
    aliases: dict[str, str]
    palette: dict
    report: dict
    swatches: dict


def dump(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )


def export_cutaway(
    prepared: dict,
    full_mesh: Mesh,
    assets: Path | None,
    output: Path,
    scan: Scan | None = None,
    height: float = DEFAULT_HEIGHT,
    *,
    infer_portals: bool,
    node_metadata: list | None = None,
    scene_palette: dict | None = None,
    wall_sources: dict | None = None,
    feature_walls=(),
    floor_finish=None,
    metallic_boost=0.0,
    asset_anchors=None,
) -> Cutaway:
    """Sample the full scene before cutting, then write low.glb and palette.json.

    Pass the mesh built from the same prepared layout. The caller decides which
    adjustments are allowed before this stage and whether to infer door frames.
    With a scene palette, pass the original wall IDs from prepare(). Reuse the
    returned swatches for all geometry levels. scene_palette.json records the
    raw RGB, depth evidence and final choice for each full-height material.
    """
    # A hand-authored plan without a scan keeps its explicit colors.
    if scene_palette is None and scan is None:
        swatches = {}
    else:
        if scene_palette is None:
            scene_palette = DEFAULT_PALETTE
        evidence = Evidence(full_mesh, wall_sources)
        raw = colors.sample(full_mesh, scan, evidence=evidence) if scan else {}
        swatches, receipt = harmonize(
            full_mesh,
            raw,
            evidence,
            scan.eyes if scan else None,
            scene_palette,
            wall_sources,
            feature_walls=feature_walls,
        )
    low, aliases, report = section(prepared, height=height, infer_portals=infer_portals)
    mesh = build(low, assets)
    if infer_portals:
        # The standalone compiler can add inferred frames after the full audit.
        # The selected pipeline rechecks its own cutaway inside the staging area.
        check = audit_contacts(mesh, low.get("openings", ()))
        if check["blockers"]:
            raise ValueError(f"Cutaway has blocking contacts: {check['issues'][:3]}")
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    palette = export.save(
        output / "low.glb",
        mesh,
        aliases,
        swatches,
        node_metadata=node_metadata,
        floor_finish=floor_finish,
        metallic_boost=metallic_boost,
        asset_anchors=asset_anchors,
    )
    dump(output / "palette.json", palette)
    if scene_palette is not None:
        dump(output / "scene_palette.json", receipt)
    return Cutaway(low, mesh, aliases, palette, report, swatches)


def compile_room(scene, assets, output, scan=None, height=DEFAULT_HEIGHT, infer=True, *, plan=False):
    """Repair floors, align doors and furniture, then export a local cutaway."""
    output = Path(output)
    points = scan.points() if scan else np.empty((0, 3))
    eyes = scan.eyes if scan else np.empty((0, 3))
    sources, joins = {}, {}
    room = prepare(scene, wall_sources=sources, join_report=joins)
    room, floors = repair_floors(room, points, eyes, infer=infer and scan is not None)
    changes = align_leaves(room)
    room, facing = orient(room, points, eyes, assets)
    full = build(room, assets)
    contacts = audit_contacts(full, scene.get("openings", ()), sources)
    doors = review_doorways(scene, room, sources)
    if contacts["blockers"] or doors["blockers"]:
        raise ValueError(
            f"Blocked layout. Contacts {contacts['issues'][:3]}, openings {doors['issues'][:3]}"
        )
    floors["asset_support_warnings"] = support_warnings(room)
    cut = export_cutaway(
        room,
        full,
        assets,
        output,
        scan,
        height,
        infer_portals=True,
        wall_sources=sources,
        floor_finish="auto",
    )
    export.save(output / "full.glb", full, {}, cut.swatches, floor_finish="auto")
    cut.report["aligned_leaves"] = changes
    report = dict(
        joinery=joins,
        contacts=contacts,
        doorways=doors,
        floors=floors,
        facing=facing,
        section=cut.report,
        colors=dict(Counter(c["mode"] for c in cut.palette.values())),
        components=len({p["component"] for p in cut.mesh.parts}),
    )
    dump(output / "scene.json", room)
    dump(output / "low.json", cut.scene)
    if plan:
        # Partition the authored layout before any local corrections or wall cuts.
        report["floorplan"] = export_plan(scene, output, eyes=eyes)
    dump(output / "audit.json", report)
    return report
