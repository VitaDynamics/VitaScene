"""Diagnose independent item inputs before composing the room. Never approve an edit here."""

import json
import re
from copy import copy, deepcopy

from .. import exhibition
from ..forms import SOFAS, TABLES, furniture_item
from ..interiors import ALIASES, TEMPLATES
from .protocol import validate_scene
from .structure_protocol import errors

_AXES = "Local metres [width,depth,height] BEFORE turn. Turns 1/3 exchange world X,Y."
_MOUNTS = {
    "floor": "bottom z at floor, not half-height",
    "wall": "align back to solid wall, clear of openings",
    "tabletop": "bottom on a real support top, centre over its footprint",
}


def _queries(catalog, query):
    """Suggest search vocabulary only. Never grant a placement from a keyword overlap."""
    words = re.findall(r"[a-z]+", query["query"].lower())
    if not words or "size" not in query:
        return []
    mount = query.get("mounting", "any")
    ranked = []
    for name, aliases in ALIASES.items():
        if name not in catalog or mount not in ("any", TEMPLATES[name].mounting):
            continue
        # Only use an existing purpose noun with a compatible measured envelope.
        # A shared modifier alone (e.g. "tower" in "tower fan") is not a purpose.
        heads = [a.split() for a in aliases if a.split()[-1] == words[-1]]
        if not heads or name not in exhibition.LIMITS or _size_problem(catalog, name, query["size"]):
            continue
        ranked.append((-max(len(set(words).intersection(a)) for a in heads), name))
    return [name for _, name in sorted(ranked)[:3]]


def search_feedback(catalog, queries, result):
    """Add advice to existing results. Preserve exact matches, individual errors and order."""
    advice = dict(size=_AXES)
    rows = [dict(r) for r in result["results"]]
    for query, row in zip(queries, rows, strict=True):
        if row["matches"]:
            for hit in row["matches"]:
                mount = hit.get("mounting")
                if hit.get("supports") == ["floor", "tabletop"]:
                    advice["surface"] = (
                        "Each instance needs a floor or actual support under its base. "
                        "The same model may sit on a different support at another position."
                    )
                if mount in _MOUNTS:
                    advice[mount] = _MOUNTS[mount]
            continue
        if row.get("other_sizes"):
            row["action"] = (
                "The measured face may omit the base or backing. other_sizes gives nominal examples. "
                "Only place with a verified full size in range. Otherwise leave unresolved."
            )
        elif row.get("error"):
            row["action"] = (
                "Retry only this search with one purpose, "
                "optional positive local size and mounting any/floor/wall/tabletop/"
                "ceiling/surface."
            )
        else:
            row["action"] = "Search one visible purpose. If unsupported leave unresolved."
            hints = _queries(catalog, query)
            if hints:
                row["query_hints"] = hints
                advice["query_hints"] = (
                    "Vocabulary only. Check identity in RGB, then search_assets before placement. "
                    "Do not use a different function to fill space."
                )
    return dict(result, results=rows, placement=advice)


def _size_problem(catalog, name, size):
    """Use the same admission rules as the compiler, including nonparametric sofa strain."""
    try:
        if name in exhibition.LIMITS:
            exhibition.validate(name, size)
        elif name in SOFAS or name in TABLES:
            # Both generators validate the complete envelope before their first yield.
            next(iter(furniture_item(name, *size)))
        elif min(size) <= 0:
            return "Each local dimension must be positive."
        elif "sofa" in name.lower():
            group = dict(id="object", role="furniture", boxes=[], items=[[name, 0, 0, 0, *size, 0]])
            validate_scene(dict(objects=[group], openings=[]), catalog)
    except ValueError as exc:
        return str(exc).split(". If measured in world XYZ")[0]
    return None


def _limits(name):
    if name in exhibition.LIMITS:
        return exhibition.LIMITS[name]
    if name in SOFAS:
        shape, seats = SOFAS[name]
        depth = 0.45 if shape in ("Straight", "OpenArm", "Armless") else 1.05
        return (0.30 * seats, depth, 0.40), (1.65 * seats, 4.5, 1.65)
    if name in TABLES:
        return (0.20, 0.20, 0.15), (None, None, None)


def _diagnose(session, row, schema):
    uid, name = row["uid"], row.get("asset")
    problems = list(errors(row, schema, uid))
    info = dict(check="preflight", uid=uid, asset=name, errors=problems)
    if not isinstance(row.get("color"), str) or not re.fullmatch("#[a-fA-F0-9]{6}", row["color"]):
        problems.append("Use the observed #RRGGBB color.")
    offered = isinstance(name, str) and name in session.offers and name in session.catalog
    if not offered:
        problems.append("Use an exact asset ID returned by search_assets.")
    else:
        mount = session.offers[name].get("mounting")
        if mount in _MOUNTS:
            info["mount"] = f"{mount}: {_MOUNTS[mount]}"
        if bounds := _limits(name):
            info.update(min_size=list(bounds[0]), max_size=list(bounds[1]))
        size = row.get("size")
        if not any(errors(size, schema["properties"]["size"])):
            problem = _size_problem(session.catalog, name, size)
            if problem:
                problems.append(problem)
                info.update(size=size, turn=row.get("turn"), axes=_AXES)
                swapped = [size[1], size[0], size[2]]
                if not _size_problem(session.catalog, name, swapped):
                    info["if_world_xyz"] = dict(
                        local_size=swapped, verify="Only if the measured facing requires turn 1 or 3."
                    )
    if not problems:
        return None
    info["action"] = (
        "Recheck measurements or search_assets by purpose. Do not clamp dimensions. "
        "Retry edit_items with this complete UID only."
    )
    return info


def preflight(session, args):
    """Return (compilable edit, original deferred rows by UID, diagnostics).

    A malformed envelope or ambiguous identity must reach the normal rejection path intact.
    Evidence, mounting, contacts and room checks still run on all compilable placements.
    """
    if not isinstance(args, dict) or not isinstance(args.get("upsert"), list) or not args["upsert"]:
        return args, {}, []
    schema = session.schemas["edit_items"]
    spec = schema["properties"]["upsert"]
    if len(args["upsert"]) > spec["maxItems"] or any(errors(dict(args, upsert=[]), schema)):
        return args, {}, []
    # Deferred records must survive the strict JSON checkpoint writer without lossy repair.
    json.dumps(args, allow_nan=False)
    first = not (
        getattr(session, "saved", None)
        or getattr(session, "current", None)
        or getattr(session, "preview_rows", None)
        or getattr(session, "uid_repairs", 0)
        or any(args.get(k) for k in ("remove", "retired", "boundary"))
    )
    used = set()
    invalid = []
    reserved = {g["id"] for g in session.shell["objects"]}
    for i, row in enumerate(args["upsert"]):
        uid = row.get("uid") if isinstance(row, dict) else None
        duplicate = isinstance(uid, str) and uid in used
        if not isinstance(uid, str) or not uid.strip() or uid in reserved or duplicate:
            why = f"Duplicate upsert for {uid}" if duplicate else "Missing or reserved UID"
            if first:
                session.uid_repairs = 1
                why += ". Send the whole draft with resume_partial=false"
            raise ValueError(f"upsert[{i}]: {why}.")
        if not re.fullmatch("[A-Za-z0-9_-]{1,90}", uid):
            invalid.append(i)
        used.add(uid)
    if invalid:
        message = f"upsert rows {invalid} need UIDs of 1..90 letters, digits, - or _."
        if first:
            # Retain only unambiguous identities. An unsaved repair must pass preflight again.
            session.preview_rows = {
                r["uid"]: deepcopy(r) for i, r in enumerate(args["upsert"]) if i not in invalid
            }
            session.uid_repairs = len(invalid)
            if session.preview_rows:
                message += " Nothing applied. Resend those rows with resume_partial=true."
            message += " Use resume_partial=false for a full replacement."
        raise ValueError(message)
    removed = set(args.get("remove", [])) | {r["uid"] for r in args.get("retired", [])}
    if overlap := sorted(used & removed):
        raise ValueError(f"{overlap}: a UID cannot be upserted and removed or retired together.")
    accepted, deferred, issues = [], {}, []
    for row in args["upsert"]:
        issue = _diagnose(session, row, spec["items"])
        if issue:
            deferred[row["uid"]] = row
            issues.append(issue)
        else:
            accepted.append(row)
    if not deferred:
        return args, {}, []
    if any(args.get(k) for k in ("remove", "retired", "boundary")):
        # An invalid replacement must not commit the deletion or host transfer it depended on.
        detail = " | ".join(f"{i['uid']}: {', '.join(i['errors'])}" for i in issues)
        raise ValueError("No changes. Repair upserts before deleting or changing boundaries. " + detail)
    return dict(args, upsert=accepted), deferred, issues


def resume_preview(session, args):
    """Before the first draft, only an explicit continuation may revive a failed batch."""
    if not isinstance(args, dict):
        return args
    preview = getattr(session, "preview_rows", None)
    flag = args.get("resume_partial")
    if "resume_partial" in args and type(flag) is not bool:
        raise ValueError("resume_partial must be true or false")
    repairs = getattr(session, "uid_repairs", 0)
    if repairs and flag is not False and (not preview or flag is None):
        retry = f"Send {repairs} corrected rows with resume_partial=true. " if preview else ""
        raise ValueError(retry + "Use resume_partial=false for a full replacement.")
    if not flag:
        # A patch can mix corrected rows with entirely new UIDs. Compare the
        # original inventory, not the length or subset status of the new batch.
        if preview and flag is None and isinstance(args.get("upsert"), list):
            rows = args["upsert"]
            if rows and all(isinstance(r, dict) and isinstance(r.get("uid"), str) for r in rows):
                keys = {r["uid"] for r in rows}
                if missing := set(preview) - keys:
                    raise ValueError(
                        f"Partial first draft exists. This would omit {len(missing)} UIDs "
                        f"including {sorted(missing)[:5]}. Use resume_partial=true to patch "
                        "or false to replace it."
                    )
        return {k: v for k, v in args.items() if k != "resume_partial"}
    if session.saved or not preview:
        raise ValueError("No partial first draft. Edit the current room by UID.")
    if set(args) - {"resume_partial", "upsert", "remove"}:
        raise ValueError("Patch an uncommitted preview with upsert or remove only.")
    rows = args.get("upsert", [])
    remove = args.get("remove", [])
    if not isinstance(rows, list) or not all(
        isinstance(r, dict) and isinstance(r.get("uid"), str) for r in rows
    ):
        raise ValueError("Send complete UID records.")
    if not isinstance(remove, list) or not all(isinstance(k, str) and k in preview for k in remove):
        raise ValueError("Remove only UIDs in the current preview.")
    keys = [r["uid"] for r in rows]
    if len(set(keys) - set(preview)) < repairs:
        raise ValueError(
            "Send each rejected UID row with a new ID or replace all with resume_partial=false."
        )
    if len(set(keys)) != len(keys) or set(remove).intersection(keys) or not (rows or remove):
        raise ValueError("Patch each preview UID at most once and provide at least one change.")
    table = {k: v for k, v in preview.items() if k not in remove}
    table.update(zip(keys, rows, strict=True))
    if not table or table == preview:
        raise ValueError("No usable change to the partial first draft")
    return dict(upsert=list(table.values()))


def preview(session, original, args, deferred, issues, media):
    """Compile a sibling for feedback. Never create a selectable version or mutate the active room."""
    if session.saved or session.current or not deferred or not args["upsert"]:
        raise ValueError("Only a partial first draft can be previewed")
    preview = copy(session)
    preview.saved = []
    preview.seen = set(session.seen)
    preview.support_history = dict(session.support_history)
    index = getattr(session, "preview_number", 0)
    preview.out = session.out / f"preview_{index}"
    preview.out.mkdir(exist_ok=True)
    attachments = []
    # Do not let an unaccepted first draft spend conflict-camera slots needed by
    # a subsequent complete edit. The preview's evidence must already be visible.
    result = preview.edit(args, attachments, refits={}, deferred=deferred, issues=issues)
    session.preview_number = index + 1
    session.uid_repairs = 0
    session.preview_rows = deepcopy({r["uid"]: r for r in original["upsert"]})
    media.extend(attachments)
    result.pop("version")
    result.update(
        eligible=False,
        partial_preview=index,
        preview_uids=list(session.preview_rows),
        next="No whole draft saved yet. To patch, send resume_partial=true and correct the listed UIDs. "
        "To replace, send the entire draft with resume_partial=false.",
    )
    return result
