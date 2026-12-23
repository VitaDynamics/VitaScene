"""Normalize explicit furniture edits before the usual validation and transaction."""

from copy import deepcopy

from .structure_protocol import errors


def keep_batch(args, schema, version, turn):
    """Cache only well-formed upserts from a failed mixed edit. No implicit deletes."""
    if not isinstance(args, dict) or version < 0 or set(args) - {"upsert", "remove", "retired"}:
        return None
    rows = args.get("upsert")
    if not rows or not (args.get("remove") or args.get("retired")):
        return None
    if any(errors({"upsert": rows}, schema)) or len({r["uid"] for r in rows}) != len(rows):
        return None
    return dict(key=f"v{version}_t{turn}", version=version, rows=deepcopy(rows))


def retry_tools(choices, batch):
    if not batch:
        return choices
    result = []
    for t in choices:
        if t["function"]["name"] == "edit_items":
            t = deepcopy(t)
            t["function"]["parameters"]["properties"]["reuse_upserts"] = dict(
                type="string",
                enum=[batch["key"]],
                description="Retry these upserts unchanged. Send the complete remove and retired lists, including [] for none. No other fields.",
            )
        result.append(t)
    return result


def expand_retry(args, batch, version):
    if not isinstance(args, dict) or "reuse_upserts" not in args:
        return args
    if not batch or version != batch["version"] or args["reuse_upserts"] != batch["key"]:
        raise ValueError("No matching rejected upserts for this version. Send the complete edit.")
    if set(args) != {"reuse_upserts", "remove", "retired"}:
        raise ValueError("Retry only with reuse_upserts, remove and retired. Use [] for an empty list.")
    return dict(upsert=deepcopy(batch["rows"]), remove=args["remove"], retired=args["retired"])


def normalize_edit(args, current, retired, unmatched, schema, *, observed=()):
    """Accept deletion shorthand without inventing a UID, reason, or object.

    An explicit retirement of a live UID can supply an omitted remove list.
    An older retirement can instead be a late confirmation. Never expand an
    explicit remove list or interpret omitted furniture as removed.
    """
    if not isinstance(args, dict):
        return args
    edit = dict(args)
    if any(edit.get(k) for k in ("remove", "retired", "boundary")):
        edit.setdefault("upsert", [])

    # Preserve the caller's full schema diagnostics, including limits before
    # deduplication. Never normalize malformed rows into a valid transaction.
    if any(errors(edit, schema)):
        return edit
    if "upsert" not in edit:
        raise ValueError("Empty edit. Supply upsert, remove, retired or a boundary change.")

    writes = set()
    for row in edit["upsert"]:
        uid = row["uid"]
        if uid in writes:
            raise ValueError(f"Duplicate upsert for {uid}. Send one complete item for this UID.")
        writes.add(uid)

    removals = dict.fromkeys(edit.get("remove", []))
    notes = {}
    for note in edit.get("retired", []):
        uid = note["uid"]
        if uid in notes and notes[uid] != note:
            raise ValueError(f"Conflicting retirement reasons for {uid}. Send one reason per UID.")
        notes[uid] = note

    conflicts = []
    for uid in dict.fromkeys([*removals, *notes]):
        if uid in writes:
            conflicts.append(f"Choose either upsert or removal for {uid}. Omit retired if keeping it.")
        elif uid in current:
            if uid not in removals:
                if "remove" in args or uid in unmatched:
                    conflicts.append(
                        f"{uid} is live. Include it in remove to retire it, or omit its retired record."
                    )
                else:
                    removals[uid] = None
        elif uid in retired:
            # A confirmation must still reach edit(), even after an earlier removal.
            continue
        elif uid in unmatched:
            if uid in notes:
                conflicts.append(f"{uid} was never placed. Clear its pending entry with remove only.")
        elif uid in observed and uid not in removals and writes and current and "boundary" not in edit:
            # Annotation about a lead that never became a scene object. Its
            # observation stays pending. Do not consume a repair turn or
            # manufacture an object, alias, removal or confirmation.
            del notes[uid]
        else:
            conflicts.append(f"Unknown removal UID {uid}. Check working_uids, then retry edit_items.")
    if conflicts:
        raise ValueError(" | ".join(conflicts))

    if "remove" in edit or removals:
        edit["remove"] = list(removals)
    if "retired" in edit:
        edit["retired"] = list(notes.values())
    return edit
