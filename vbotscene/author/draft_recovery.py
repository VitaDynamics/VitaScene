"""Recover an interrupted furniture run without promoting on-disk diagnostics to drafts."""

import hashlib
import json
import re
from functools import wraps
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..compiler import dump
from . import item_review


class RequestBudgetExhausted(RuntimeError):
    """A metered callback has no remaining requests, including any retries."""


def _sources(folder):
    """Prefer a saved draft to every preview, even a newer one."""
    for pattern, prefix, kind in (
        ("v*.json", r"v([0-9]+)\.json", "draft"),
        ("preview_*", r"preview_([0-9]+)", "preview"),
    ):
        options = []
        for entry in folder.glob(pattern):
            match = re.fullmatch(prefix, entry.name)
            if match and not entry.is_symlink():
                options.append((int(match[1]), entry))
        for number, entry in sorted(options, reverse=True):
            yield kind, number, entry if kind == "draft" else entry / "v0.json"


def discover(items_dir):
    """Locate the newest readable diagnostic, including a separate partial first edit.

    Re-scan on demand so a terminated process needs no finalizer. Never infer permission to
    publish from JSON, a filename or a previous recovery receipt.
    """
    root = Path(items_dir)
    if root.is_symlink():
        return None
    for kind, index, path in _sources(root):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            data = path.read_bytes()
            draft = json.loads(data)
        except (OSError, ValueError, RecursionError):
            continue
        if not isinstance(draft, dict) or not isinstance(draft.get("structure"), dict):
            continue
        items = draft.get("items")
        rays = draft.get("raw_views")
        if not isinstance(items, dict) or not items or not isinstance(rays, dict):
            continue
        if any(
            not isinstance(t, dict)
            or t.get("uid") != uid
            or not t.get("asset")
            or not isinstance(t.get("frames"), list)
            or not isinstance(rays.get(uid), dict)
            for uid, t in items.items()
        ):
            continue
        if not all(
            isinstance(draft.get(k), list) for k in ("blocking", "needs_review", "deferred_items")
        ):
            continue
        return dict(
            kind=kind,
            source=path.relative_to(root).as_posix(),
            sha256=hashlib.sha256(data).hexdigest(),
            items=len(items),
            blocking=len(draft["blocking"]),
            protected=len(draft["needs_review"]),
            deferred=len(draft["deferred_items"]),
            version=index if kind == "draft" else None,
            preview=index if kind == "preview" else None,
        )
    return None


def record_on_failure(run):
    """Leave a diagnostic pointer, while preserving cancellation and the original error."""

    @wraps(run)
    def guarded(session, *args, **kwargs):
        try:
            return run(session, *args, **kwargs)
        except (Exception, KeyboardInterrupt, SystemExit) as exc:
            temp = None
            try:
                folder = Path(session.out)
                source = discover(folder)
                # The original terminal audit already wrote its diagnostic pointer.
                known = folder / "unclassified_surfaces.json"
                if source and source["kind"] == "draft" and known.is_file() and not known.is_symlink():
                    try:
                        prior = json.loads(known.read_bytes())
                    except (OSError, ValueError, RecursionError):
                        prior = None
                    if isinstance(prior, dict) and prior.get("diagnostic_version") == source["version"]:
                        source = None
                if source:
                    with NamedTemporaryFile("w", dir=folder, delete=False, encoding="utf8") as f:
                        temp = Path(f.name)
                        json.dump(dict(error=type(exc).__name__, diagnostic=source), f, indent=2)
                    temp.replace(folder / "recovery.json")
            except (OSError, ValueError, TypeError, AttributeError, RecursionError):
                # A disk failure must not replace the exception from authoring or publication.
                if temp is not None:
                    try:
                        temp.unlink(missing_ok=True)
                    except OSError:
                        pass
            raise

    return guarded


def publish_best(session, trace, turn, *, interruption=None):
    """Keep the original ranking. Only a pre-export audit refusal can try the next eligible draft."""

    def rank(index):
        coverage = session.saved[index]["measure"].report
        return coverage["near"]["template"], coverage["template"], coverage["supported_items"], index

    pool = [v for v, row in enumerate(session.saved) if item_review.eligible(row)]
    details = dict(interruption=interruption) if interruption is not None else {}
    for i, v in enumerate(sorted(pool, key=rank, reverse=True)):
        pending = [
            f"Unresolved item: {uid}"
            for uid, row in session.saved[v]["retired"].items()
            if row["reason"] == "unresolved"
        ]
        try:
            result = session.publish(v, pending, selected_by="harness", **details)
        except ValueError as exc:
            if (
                str(exc) != "Final room audit failed"
                or (session.out / "export").exists()
                or i + 1 == len(pool)
            ):
                raise
            trace.append(dict(turn=turn, tool="final_audit_rejected", version=v))
            continue
        trace.append(dict(turn=turn, tool="final_audit", selected=v))
        dump(session.out / "trace.json", trace)
        return result
    raise RuntimeError("No approved full-room draft. See per-version audit files.")
