"""An editable structural document. Version IDs are local to one scan, references are immutable."""

import re
from copy import deepcopy
from math import isfinite

from .protocol import array, record, tool
from .scene_budget import DEFAULT
from .structure_budget import geometry_limits, photo_batch
from .structure_points import KINDS as POINT_KINDS
from .structure_points import patch_points

# Legacy callers may still import the fixed settings. Never mutate these per session.
MAX_DRAFTS = DEFAULT.drafts
MAX_TURNS = DEFAULT.structure_turns
PHOTOS = DEFAULT.photos
COMMENT_LIMIT = 2048
VIRTUAL = {"open", "limit", "unknown"}
INITIAL = """You are reconstructing the observed storey from a calibrated RGB-D survey. Make a useful
connected architectural model, not an inventory or bounding rectangle. Use native tool calls only.
You control spatial meaning and final layout. Do not supply private reasoning. Give short verifiable evidence notes.
Work in metres, XY horizontal, +Z up. Near camera foot level is z=0. Use actual visible hallways, interior walls,
glass and windows. First trace continuous outer runs and L/T intersections, then shared partitions. Model each
long wall ONCE across occluding objects when both ends and photos support continuity. A group of returns
may be a single wall, or the cabinet in front of it. Keep real offsets, ledges and bays. No imaginary halls
beyond doors, windows or scan limits. Give all major walkable areas a floor including occluded
interiors, avoiding exterior ground visible through glass. Describe one or more union rectangles.
Use region seeds inside observed open floor, never inside a wall. Functional zones may share a space.
Represent each meaningful break along the perimeter. Cite only IDs in citable_rgb after viewing the RGB.
An inspect_only suggestion, path position or depth sample does not count. Request more via inspect_structure.
Prefer two different nearby views. Reserve major object footprints as evidence only. Do not produce furniture.
depth_support checks a second camera within four metres. Far points without confirmation are clues only.
Use inspect_only suggestions for unresolved spans. An unseen camera is not an RGB citation.
Review the B graph against real photographs. It provides geometric alternatives, never automatic solids.
Edge {id,run:"B001",kind,frames} copies a centreline. inspect_structure(runs:[...]) returns exact evidence bands.
Prefer B bands [kind,start,end,upper_columns,total_columns] over pixel grids. For an unresolved surface
use regions on opened RGB. Get one batch for the gaps, then revise or select. Avoid repeated surveys.
Measurements are [frame,u,v,XYZ or null]. More than six points per frame use depth summaries.
depth_m=[min,median,max] along camera Z. edge_pair marks the sharpest sampled local depth step, not a boundary.
edge_pair, summarized (no XYZ), unknown index pixels or each region's row-major grid, zero-based. Query
up to six precise landmarks per frame as needed. Missing depth is unknown. Excess and invalid entries are separate.
Explicit a/b override either end. Split a run with distinct IDs and endpoints, join with shared nodes, discard
or draw new coordinates. Crossings need clear openings. Through rays may be glass. Upper-only hits can be beams.
Use the listed junction IDs in start_node/end_node,
move them with nodes:[{id,xy}], or add your own.
Moving a node in a revision updates all attached edges. Direct a or b overrides and detaches that endpoint.
Line P IDs are measured surfaces, NOT wall decisions. 'a,b' are suggested centreline endpoints, offset into the
wall by 6 cm. Choose plane:'P...' to take that geometry or override a/b freely. Extend to physical intersections,
merge co-linear guides and preserve verified setbacks. A missing guide does not rule out a real wall: add your
own edge from RGB + geometry. Resolve ambiguous surfaces with inspect_structure. 'walks' are crossing candidates
[frame,world-along-coordinate]. 'through' is multi-view free rays, not necessarily a doorway.
Use one wall edge with holes for doors, passages, windows and glazing. Holes use absolute WORLD tangent min/max
(X for horizontal walls, Y for vertical), even if negative, not offsets. Templates: wall with a door hole and
side window; glass edge for full pane; screen for lattice; low for half-wall; passage for a beam over clear width.
'open' is a genuine unobstructed boundary. 'limit' means observation ends. 'unknown' is unresolved. These three create
no solids. A glass edge divides space without opaque fill. Preserve real travelled paths under beams and through doors.
Use points in the first draft for observed structural columns, never short wall substitutes or furniture.
Each has id, kind, xy centre, size [world X width, world Y depth] in metres, optional height from the floor,
and two or more opened RGB frames with close depth (within 4 m, cameras separated by 0.20 m or more).
For circular_column repeat the diameter. Only wall_pier needs host (touching wall ID). Keep openings clear.
Use stairs only for measured X/Y aligned straight flights with visible rise and tread evidence.
For an identified turning or oblique stair use reserve with kind="turning_stair", at least two RGB frames
and an upper-run pending note. The harness will independently test only visible lower steps.
Do not force an axis or invent a landing. For uncertain areas omit kind.
On revision defer_stairs:[ID] explicitly moves a flagged oblique flight to reserve and pending.
Follow path_conflicts first. A through interval measures free rays, not necessarily a full-height opening.
Edit an existing wall by its ID to add a hole. Do not add a second parallel wall in the same place.
Phase 1: draft_structure should normally be the first response. Respect before_draft.inspection_turns
and its landmark_turns subset for pixels or regions. Batch independent requests in the same
turn, including all related B runs, RGB and height sections. All inspections reopen after a compiled draft.
Make one full coherent
draft, include observed rooms and openings. It is a real editable version. Phase 2: inspect the returned plan and
reprojections. Resolve hard collisions, improve continuity and supported boundaries, compare whole plans before
selection. Treat missing coverage as a question, do not chase the score. Additional views are evidence only after delivery.
Use returned:true only when offered for an outstanding rejected edit. For a complete rewrite before
any compiled draft, use draft_structure. Use revise_structure(base:...) to branch from a saved draft.
On revision, rooms adds or updates complete records by ID. To remove or rename IDs send all rooms with replace_rooms:true.
Only a change to the actual geometry can fix a real opening. Revisit wrong assumptions, document uncertain places.
Complete plausible walls AND floor at blind corners. Use architectural priors, including when no
local pixels cover a missing return: extend the existing runs to their likely intersection, finish the
floor to the same corner. Split off the guessed span and floor patch so they remain independently editable.
Use evidence on built edges and floor_evidence parallel to floors: observed = clear direct support,
partial = some local evidence, inferred = no direct evidence, plausible from the room layout alone.
Example: {id:"return",kind:"wall",a:[2,1],b:[2,2],evidence:"inferred",frames:[]}.
Only inferred plain walls may omit RGB. Never fabricate citations. Keep doors, columns, windows and
furniture evidence-based. No evidence is not a contradiction. Real traversals, openings, multi-view
clear rays or a measured drop override a guess: remove/shorten it or add the observed opening. Do not
invent rooms past scan limits, extend outdoors, duplicate surfaces, or crop floor to hide unknowns.
Use select_structure only after reviewing at least one physical draft. Pick the strongest credible, safe version.
Do not answer a newly returned image in the same batch of calls. Keep arguments compact."""


def specs(budget=DEFAULT):
    limits = geometry_limits(budget)
    batch = photo_batch(budget)
    num = dict(type="number")
    ids = dict(type="string", maxLength=70)
    label = dict(type="string", maxLength=240)
    comment = dict(type="string", description="Brief observation. Longer text is stored as an excerpt.")
    xy = array(num, 2, 2)
    frame = dict(type="integer", minimum=0)
    # Citing an already shown photo consumes no inspection slot.
    citations = array(frame, 0, budget.photos)
    segment = dict(a=xy, b=xy)
    tier = dict(type="string", enum=["observed", "partial", "inferred"])
    hole = record(
        dict(
            kind=dict(type="string", enum=["door", "passage", "window", "glass"]),
            span=xy,
            sill=num,
            top=num,
            frames=citations,
        ),
        ["kind", "span"],
    )
    edge = record(
        dict(
            id=ids,
            **segment,
            run=ids,
            plane=ids,
            start_node=ids,
            end_node=ids,
            kind=dict(
                type="string",
                enum=["wall", "glass", "low", "screen", "passage", "open", "limit", "unknown"],
            ),
            evidence=tier,
            thickness=num,
            height=num,
            top=num,
            holes=array(hole, 0, 32),
            frames=citations,
            note=comment,
        ),
        ["id"],
    )
    room = record(dict(id=ids, label=label, xy=xy), ["id", "label", "xy"])
    xyz = array(num, 3, 3)
    flight = record(
        dict(
            id=ids,
            start=xyz,
            end=xyz,
            width=num,
            steps=dict(type="integer", minimum=2, maximum=40),
            frames=citations,
        ),
        ["id", "start", "end", "width", "steps", "frames"],
    )
    reserve = record(
        dict(
            id=ids,
            rect=array(num, 4, 4),
            frames=citations,
            kind=dict(type="string", enum=["turning_stair"]),
        ),
        ["id", "rect", "frames"],
    )
    nodes = array(record(dict(id=ids, xy=xy), ["id", "xy"]), 0, limits["edges"])
    point = record(
        dict(
            id=ids,
            kind=dict(type="string", enum=list(POINT_KINDS)),
            xy=xy,
            size=xy,
            height=num,
            host=ids,
            frames=array(frame, 2, budget.photos),
        ),
        ["id", "kind", "xy", "size", "frames"],
    )
    empty = dict(
        height=num,
        nodes=nodes,
        floors=array(array(num, 4, 4), 1, limits["floors"]),
        floor_evidence=array(tier, 1, limits["floors"]),
        rooms=array(room, 1, limits["rooms"]),
        edges=array(edge, 0, limits["edges"]),
        points=array(point, 0, limits["edges"]),
        reserve=array(reserve, 0, limits["reserve"]),
        stairs=array(flight, 0, limits["stairs"]),
        pending=array(comment, 0, limits["pending"]),
        note=comment,
    )
    base = dict(type="integer", minimum=0, maximum=budget.drafts - 1)
    return [
        tool(
            "draft_structure",
            "Save a full structure. Edges use stable ASCII IDs, kind, run or plane or a,b XY centreline, frames. "
            "Every floor/reserve rect is [xmin,ymin,xmax,ymax]. Supply floor_evidence in the same order. Use world-coordinate hole spans. Stair start/end are XYZ lower/upper edge centres.",
            empty,
            ["floors", "edges", "rooms"],
        ),
        tool(
            "inspect_structure",
            f"Batch up to {batch} new photos, B runs, P planes or a,b height sections. For opened RGB, "
            "regions use [frame,x0,y0,x1,y1] inclusive with a 6x4 depth grid. "
            "Pixels [frame,u,v] for exact landmarks.",
            dict(
                frames=array(frame, 0, 2 * batch),
                runs=array(ids, 0, batch),
                planes=array(ids, 0, batch),
                sections=array(record(segment, ["a", "b"]), 0, 5 * budget.factor),
                regions=array(array(dict(type="integer", minimum=0), 5, 5), 0, 4),
                pixels=array(array(dict(type="integer", minimum=0), 3, 3), 0, 32),
            ),
        ),
        tool(
            "revise_structure",
            "Edit by edge ID, inheriting omitted fields. holes:[] clears a host. "
            "Drop edges by ID. Points update by complete record per ID, drop_points removes IDs. "
            "Nodes and rooms patch by ID. To replace the entire room list, "
            "send rooms and replace_rooms:true. Other lists replace.",
            dict(
                **empty,
                base=base,
                returned=dict(type="boolean"),
                replace_rooms=dict(type="boolean"),
                drop=array(ids, 0, limits["edges"]),
                drop_points=array(ids, 0, limits["edges"]),
                defer_stairs=array(ids, 0, limits["stairs"]),
            ),
        ),
        tool(
            "select_structure",
            "Choose one reviewed zero-blocker version. Preserve open questions and summarize observations succinctly.",
            dict(version=base, unresolved=array(comment, 0, 32 * budget.factor), evidence=comment),
            ["version", "unresolved", "evidence"],
        ),
    ]


def bounded_notes(args):
    """Truncate only free-form commentary. Preserve every ID, coordinate and RGB reference."""
    if not isinstance(args, dict):
        return args, []
    clipped = []

    def clean(value, path):
        if not isinstance(value, str):
            return value
        if len(value) > COMMENT_LIMIT:
            clipped.append(path)
        return "".join(c if c.isprintable() else " " for c in value[:COMMENT_LIMIT])

    result = dict(args)
    for k in ("note", "evidence"):
        if k in args:
            result[k] = clean(args[k], k)
    for k in ("pending", "unresolved"):
        if isinstance(args.get(k), list):
            result[k] = [clean(v, f"{k}[{i}]") for i, v in enumerate(args[k])]
    if isinstance(args.get("edges"), list):
        result["edges"] = [
            dict(e, note=clean(e["note"], f"edges[{i}].note"))
            if isinstance(e, dict) and "note" in e
            else e
            for i, e in enumerate(args["edges"])
        ]
    return result, clipped


def errors(value, schema, path="args"):
    typ = schema["type"]
    if typ == "object" and isinstance(value, dict):
        for key in schema["required"]:
            if key not in value:
                yield f"{path}.{key} required"
        for k, x in value.items():
            if k not in schema["properties"]:
                yield f"{path}.{k} unknown; expected {','.join(schema['properties'])}"
            else:
                yield from errors(x, schema["properties"][k], path + "." + k)
    elif typ == "array" and type(value) is list:
        if not schema["minItems"] <= len(value) <= schema["maxItems"]:
            yield f"{path} expected {schema['minItems']}..{schema['maxItems']} entries"
        else:
            for i, x in enumerate(value):
                yield from errors(x, schema["items"], f"{path}[{i}]")
    elif (
        typ == "integer"
        and type(value) is int
        and schema.get("minimum", 0) <= value <= schema.get("maximum", 2**31)
    ):
        return
    elif typ == "number" and type(value) in (float, int) and abs(value) < 1e4 and isfinite(value):
        return
    elif (
        typ == "string"
        and isinstance(value, str)
        and 0 < len(value) <= schema.get("maxLength", len(value))
        and value.isprintable()
    ):
        if "enum" in schema and value not in schema["enum"]:
            yield f"{path} expected {schema['enum']}"
    elif typ == "boolean" and isinstance(value, bool):
        return
    else:
        yield f"{path} expected {typ} within {schema.get('maxLength', schema.get('maximum', 'valid range'))}"


def _room_records(previous, changes, maximum):
    """Room IDs are semantic seeds. Only an explicit replacement can remove one."""
    if changes.get("replace_rooms") and not changes.get("rooms"):
        raise ValueError("replace_rooms:true needs the complete nonempty rooms list")
    edits = changes["rooms"]
    if len({r["id"] for r in edits}) != len(edits):
        raise ValueError("Combine changes into one room record per ID")
    if changes.get("replace_rooms"):
        previous = []
    table = {r["id"]: r for r in previous}
    if len(table) != len(previous):
        raise ValueError("Duplicate base room IDs. Supply rooms with replace_rooms:true")
    table.update((r["id"], deepcopy(r)) for r in edits)
    if len(table) > maximum:
        raise ValueError(
            f"More than {maximum} rooms after edit. Review IDs or send all rooms with replace_rooms:true"
        )
    return list(table.values())


def patch(parent, changes, lines, graph=None, *, retain_unresolved=False, budget=DEFAULT):
    doc = deepcopy(parent)
    patch_points(doc, changes, geometry_limits(budget)["edges"])
    # A reorder may retain an exact footprint but never an old positional label.
    if "floor_evidence" in changes:
        doc["_floor_binding"] = deepcopy(changes.get("floors", doc.get("floors", [])))
    elif "floors" in changes and "floor_evidence" in doc:
        by_rect = dict(
            zip(
                map(tuple, doc.get("_floor_binding", doc["floors"])), doc["floor_evidence"], strict=False
            )
        )
        doc["_floor_binding"] = deepcopy(changes["floors"])
        doc["floor_evidence"] = [by_rect.get(tuple(r), "inferred") for r in changes["floors"]]
    if "rooms" in changes or changes.get("replace_rooms"):
        doc["rooms"] = _room_records(doc.get("rooms", []), changes, geometry_limits(budget)["rooms"])
    table = {e["id"]: e for e in doc.get("edges", [])}
    nodes = {j["id"]: j for j in doc.get("nodes", [])}
    guides = {g["id"]: g for g in (graph or {}).get("runs", [])}
    junctions = {j["id"]: j["xy"] for j in (graph or {}).get("nodes", [])}
    for change in changes.get("edges", []):
        for field in ("start_node", "end_node"):
            node = change.get(field)
            if node in junctions:
                nodes.setdefault(node, dict(id=node, xy=list(junctions[node])))
    updates = changes.get("nodes", [])
    if len({j["id"] for j in updates}) != len(updates):
        raise ValueError("Each shared junction may occur once per patch")
    nodes.update({j["id"]: deepcopy(j) for j in updates})
    doc["nodes"] = list(nodes.values())
    edits = changes.get("edges", [])
    drops = set(changes.get("drop", []))
    if drops - table.keys():
        raise ValueError(f"Unknown edge IDs to drop {sorted(drops - table.keys())}")
    for k in drops:
        del table[k]
    if len({e["id"] for e in edits}) != len(edits):
        raise ValueError("Combine all changes to each edge in a single record")
    for change in edits:
        k = change["id"]
        e = table.setdefault(k, {})
        if "run" in change:
            if "plane" in change:
                raise ValueError(f"{k} use one geometric source, run or plane")
            if change["run"] not in guides:
                raise ValueError(f"{k} unknown run. Inspect a listed B ID or draw endpoints")
            if change["run"] != e.get("run"):
                for field in ("plane", "a", "b", "start_node", "end_node"):
                    e.pop(field, None)
                e.update({field: list(guides[change["run"]][field]) for field in ("a", "b")})
        elif "plane" in change:
            if e.pop("run", None) is not None:
                for field in ("start_node", "end_node"):
                    e.pop(field, None)
        elif "a" in change and "b" in change:
            e.pop("run", None)
        if "plane" not in change and "a" in change and "b" in change and e.get("plane") not in lines:
            e.pop("plane", None)
        if "plane" in change and change["plane"] != e.get("plane"):
            e.pop("a", None)
            e.pop("b", None)
        for end, node in (("a", "start_node"), ("b", "end_node")):
            if end in change and node not in change:
                e.pop(node, None)
        if "kind" in change and change["kind"] != e.get("kind"):
            for z in ["holes", "height", "top"]:
                e.pop(z, None)
        e.update(deepcopy(change))
        guide = lines.get(e.get("plane"))
        if guide:
            for z in ("a", "b"):
                e.setdefault(z, list(guide[z]))
    doc["edges"] = list(table.values())
    for e in doc["edges"]:
        if e.get("evidence") == "inferred":
            e.setdefault("frames", [])
        for end, node in (("a", "start_node"), ("b", "end_node")):
            if node in e:
                if e[node] not in nodes:
                    if retain_unresolved:
                        # Never let a dangling reference inherit a stale coordinate.
                        e.pop(end, None)
                        continue
                    raise ValueError(f"{e['id']} {node} references undefined node {e[node]}")
                e[end] = list(nodes[e[node]]["xy"])
    handled = {"nodes", "edges", "rooms", "replace_rooms", "base", "returned", "drop", "defer_stairs"}
    handled.update(("points", "drop_points"))
    doc.update({k: deepcopy(v) for k, v in changes.items() if k not in handled})
    return doc


def duplicate_glazing(parent, doc):
    """Report new aliases of one existing uncut host. Never change a host or its references."""
    direct = {"id", "evidence", "kind", "a", "b", "thickness", "height", "frames", "note"}
    inherited = {edge["id"] for edge in parent.get("edges", [])}
    reserved = {f["id"] for f in doc.get("stairs", [])}
    old = []
    new = []
    for edge in doc["edges"]:
        if edge["kind"] != "glass" or set(edge) - direct:
            continue
        if (
            edge["id"] in reserved
            or edge["id"] == "__floor"
            or edge["id"].startswith("__screen_")
            or not re.fullmatch("[A-Za-z0-9_-]+", edge["id"])
        ):
            continue
        a, b = edge["a"], edge["b"]
        u = int(a[0] == b[0])
        if a[1 - u] != b[1 - u] or abs(a[u] - b[u]) < 0.02:
            continue
        key = (u, a[1 - u], edge.get("thickness", 0.12), edge.get("height", doc.get("height", 2.7)))
        target = old if edge["id"] in inherited else new
        target.append((key, sorted((a[u], b[u])), edge))
    result = []
    for key, span, edge in new:
        matches = [
            e
            for pos, interval, e in old
            if pos == key and interval[0] <= span[0] and span[1] <= interval[1]
        ]
        if len(matches) == 1:
            result.append(
                dict(alias=edge["id"], host=matches[0]["id"], span=span, frames=edge["frames"])
            )
    return result


def check_doc(doc, seen, lines, *, graph=None, frame_count=None, budget=DEFAULT):
    errs = []
    if "floor_evidence" in doc and len(doc["floor_evidence"]) != len(doc.get("floors", [])):
        errs.append("floor_evidence must contain exactly one evidence value per floor rectangle")
    nodes = {j["id"] for j in doc.get("nodes", [])}
    runs = {g["id"] for g in (graph or {}).get("runs", [])}
    limits = geometry_limits(budget)
    if not doc.get("edges") or len(doc["edges"]) > limits["edges"]:
        errs.append(f"Supply 1..{limits['edges']} unique structural edges")
    for key in ("floors", "rooms", "reserve", "pending", "stairs"):
        if len(doc.get(key, [])) > limits[key]:
            errs.append(f"Supply at most {limits[key]} {key}")
    for e in doc.get("edges", []):
        k = e["id"]
        for field in ("start_node", "end_node"):
            if field in e and e[field] not in nodes:
                errs.append(f"{k} {field} references undefined node {e[field]}")
        if e.get("plane") is not None and e["plane"] not in lines:
            if e["plane"] in runs:
                errs.append(f"{k} unknown guide {e['plane']}. Use run for B IDs, plane for P IDs")
            else:
                errs.append(f"{k} unknown guide {e['plane']}. Use a,b or a listed plane")
        if not all(p in e for p in ("a", "b", "kind")):
            errs.append(f"{k} needs kind and both a,b XY or a valid plane")
        inferred = e.get("evidence") == "inferred"
        if inferred and e.get("kind") not in VIRTUAL and (e.get("kind") != "wall" or e.get("holes")):
            errs.append(f"{k} inference is limited to plain walls. Split off measured openings")
        if e.get("kind") not in VIRTUAL and not inferred and not e.get("frames"):
            errs.append(f"{k} needs actual opened RGB frames")
    for r in doc.get("reserve", []):
        x, y, s, t = r["rect"]
        if x >= s or y >= t:
            errs.append(f"{r['id']} reserve must be xmin,ymin,xmax,ymax")
    for group in ("edges", "stairs", "reserve", "points"):
        for e in doc.get(group, []):
            for i, r in enumerate([e, *e.get("holes", [])]):
                missing = set(r.get("frames", [])) - seen
                if missing:
                    key = e["id"] if not i else f"{e['id']}.holes[{i - 1}]"
                    out_of_range = frame_count is not None and min(missing) >= frame_count
                    if len(seen) >= budget.photos or out_of_range:
                        errs.append(f"{key} unopened frames {sorted(missing)}. Cite only citable_rgb")
                    else:
                        errs.append(f"{key} inspect frames {sorted(missing)} first or correct citations")
    if errs:
        raise ValueError(" | ".join(errs[:20]))
