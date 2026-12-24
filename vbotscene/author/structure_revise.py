"""Second pass over a previously compiled draft. This module has no model client."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from ..compiler import dump
from ..scan import scan_digest
from . import structure_align
from .scan import Scan
from .structure_first import publish
from .structure_local import SHAPES, compile_reviewed, propose, variant
from .structure_review import _reports, _reserved, audit
from .structure_survey import Survey
from .structure_witness import Witness, compare


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def evaluate(survey, w, doc, base=None):
    scene = compile_reviewed(doc)
    if "support_review" in doc:
        from .structure_evidence import review

        review(survey, doc, scene)
    refs = {f for e in doc["edges"] for k in [e, *e.get("holes", [])] for f in k.get("frames", [])}
    record, view = audit(survey, doc, scene, refs, base)
    # The review's top-N lists are for presentation, not for validating an edit.
    record["reservations"] = {(x, y): area for x, y, area in _reserved(view.scene, doc)}
    record["hard_ids"] = {digest(item) for item in _reports(view)}
    record["frame_pixels"] = survey.scan.width * survey.scan.height
    record.update(id=0 if base is None else base["id"] + 1, scene=scene, witness=w.evaluate(scene))
    return record


def summary(r):
    d = r["detail"]
    w = r["witness"]
    return dict(
        blockers=d["blockers"],
        spaces=d["spaces"],
        components=d["physical"]["components"],
        dominant=d["physical"]["dominant"],
        unknown_m=d["unbuilt_perimeter_m"],
        undeclared_m=d["undeclared_m"],
        paired_m=d["slab"]["paired_m"],
        covered_m=d["slab"]["paired_covered_m"],
        outside_m2=d["slab"]["outside_m2"],
        long_pct=w["long_pct"],
        longest_gap_m=w["longest_gap_m"],
        near_early_pct=w["near_early_pct"],
        gaps=w["gaps"],
        mask=w["long_mask_sha256"],
        long_pixels=w["long_pixels"],
        openings=len(r["scene"]["openings"]),
        scene_sha256=digest(r["scene"]),
        draft_sha256=digest(r["doc"]),
        regions=d["regions"],
    )


def kept_openings(old, new):
    """Compare host and actual overlap, not an exact tuple after a small jamb edit."""
    remaining = list(new["openings"])
    for o in old["openings"]:
        u = int(o["axis"] == "y")

        def shared_width(p, o=o, u=u):
            if any(o.get(k) != p.get(k) for k in ("wall", "axis", "kind", "leaf")):
                return 0.0
            if abs(o["center"][1 - u] - p["center"][1 - u]) > 0.035:
                return 0.0
            if abs(o["center"][2] - p["center"][2]) > 0.02 or abs(o["height"] - p["height"]) > 0.02:
                return 0.0
            a, b = o["center"][u], p["center"][u]
            r, s = o["width"] / 2, p["width"] / 2
            return max(0.0, min(a + r, b + s) - max(a - r, b - s))

        # A supported door state changes its leaf, never its opening.
        if o["kind"] == "door" and "leaf" not in o:
            matches = [{**p, "leaf": None} for p in remaining]
        else:
            matches = remaining
        score, idx = max(((shared_width(p), j) for j, p in enumerate(matches)), default=(0.0, None))
        limit = (
            o["width"] - 1e-5
            if o["kind"] in ("door", "passage")
            else max(0.8 * o["width"], o["width"] - 0.12)
        )
        if idx is None or score < limit:
            return False
        remaining.pop(idx)
    return True


def guard(base, trial, choice):
    """A local error vetoes this mutation, never a valid sibling. No scalar compensation."""
    x, y = base["detail"], trial["detail"]
    change = y["change"]
    before, after = base["witness"], trial["witness"]
    diff = compare(before, after)
    reasons = []
    if y["blockers"] and (y["blockers"] >= x["blockers"] or trial["hard_ids"] - base["hard_ids"]):
        reasons.append("hard_conflict")
    if not kept_openings(base["scene"], trial["scene"]):
        reasons.append("lost_opening")
    if set(y["unplaced"]) - set(x["unplaced"]):
        reasons.append("lost_room_seed")
    if y["physical"]["components"] > x["physical"]["components"]:
        reasons.append("fragmentation")
    if change["newly_merged"] or y["spaces"] < x["spaces"]:
        reasons.append("merged_rooms")
    if (change["newly_split"] or y["spaces"] > x["spaces"]) and choice != "passage":
        reasons.append("unexpected_split")
    if choice == "passage" and y["spaces"] > x["spaces"] + 1:
        reasons.append("unrelated_split")
    if y["slab"]["outside_m2"] > x["slab"]["outside_m2"] + 1e-5:
        reasons.append("lost_floor")
    if any(c["severity"] == "loss" for c in change["losses"]):
        reasons.append("lost_observations")
    if diff["losses"]:
        reasons.append("lost_columns")
    if (diff["long_pct_delta"] or 0) < -0.05:
        reasons.append("long_surface_regression")
    if (diff["near_early_pct_delta"] or 0) > 0.05:
        reasons.append("early_occlusion")
    if any(area > base["reservations"].get(key, 0) for key, area in trial["reservations"].items()):
        reasons.append("reserve_conflict")
    # Disallow a large new local obstruction even with a favourable whole-house average.
    worst = max(
        (
            b - a
            for a, b in zip(before["near_early_per_frame"], after["near_early_per_frame"], strict=True)
        ),
        default=0,
    )
    if worst > max(256, 0.02 * base["frame_pixels"]):
        reasons.append("local_occlusion")
    if choice == "floor_seam" and y["unbuilt_perimeter_m"] >= x["unbuilt_perimeter_m"] - 1e-5:
        reasons.append("no_seam_gain")
    if choice in ("wall", "glass", "screen") and not (
        diff["gained_m"]
        or y["physical"]["components"] < x["physical"]["components"]
        or y["slab"]["paired_covered_m"] > x["slab"]["paired_covered_m"] + 0.05
    ):
        reasons.append("no_supported_gain")
    return dict(
        eligible=not reasons,
        violations=reasons,
        witness_change=diff,
        change=change,
        worst_new_early=worst,
        after={k: v for k, v in summary(trial).items() if k not in ("gaps", "regions")},
    )


def _test(survey, w, base, doc, choice):
    try:
        trial = evaluate(survey, w, doc, base)
    except ValueError as exc:
        return None, dict(eligible=False, violations=["compile"], failure=str(exc)[:350])
    return trial, guard(base, trial, choice)


def _write(survey, w, r, stage, out, report):
    """Only a reproducible stage is published. Blocked stages remain diagnostic drafts."""
    root = out / stage
    if compile_reviewed(r["doc"]) != r["scene"]:
        raise RuntimeError("Inconsistent document")
    manifest = publish(root, survey.scan, r)
    dump(root / "structure.json", r["doc"])
    dump(root / "witness.json", r["witness"])
    dump(root / "review.json", r["detail"])
    report["stages"][stage] = summary(r)
    report["stages"][stage]["full_sha256"] = manifest["files"]["full.glb"]


def _receipt(key, stage, kind, result, reason):
    return dict(
        id=key,
        stage=stage,
        kind=kind,
        status="accepted" if result["eligible"] else "rejected",
        reason=reason if result["eligible"] else ", ".join(result["violations"]),
        **result,
    )


def align(survey, w, first, edits):
    best = first
    attempted = set()
    for _ in range(32):
        item = next(
            (x for x in structure_align.proposals(best["doc"], best) if x["id"] not in attempted), None
        )
        if not item:
            break
        attempted.add(item["id"])
        trial, result = _test(survey, w, best, item["doc"], item["kind"])
        edits.append(
            {
                **{k: v for k, v in item.items() if k != "doc"},
                **_receipt(item["id"], "align", item["kind"], result, item["reason"]),
            }
        )
        if result["eligible"]:
            best = trial
    return best


def _consider(survey, w, base, q, choice):
    doc = variant(base["doc"], q, choice)
    if doc is None:
        return None, None
    return _test(survey, w, base, doc, choice)


def offline(scan, doc, output, *, original_scene=None):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    survey = Survey(Scan(Path(scan), normalize_ground=True))
    w = Witness(survey)
    first = evaluate(survey, w, doc)
    if original_scene is not None and original_scene != first["scene"]:
        raise ValueError("Input draft does not reproduce its original scene")
    report = dict(
        scene=out.name,
        sensor_digest=scan_digest(survey.static),
        stages=dict(initial=summary(first)),
        edits=[],
        decisions=[],
        semantic=dict(status="pending"),
        candidates=[],
    )
    dump(out / "initial_witness.json", first["witness"])
    best = align(survey, w, first, report["edits"])
    _write(survey, w, best, "align", out, report)
    # Rebuild each time to avoid using old endpoint IDs across an accepted correction.
    for i in range(6):
        candidates = propose(survey, best["doc"], best, best["witness"])
        for q in candidates:
            if not q.get("automatic"):
                continue
            q = dict(q, id=f"A{i:02d}_" + q["id"])
            trial, result = _consider(survey, w, best, q, "wall")
            if result is None:
                continue
            entry = _receipt(q["id"], "auto", q["kind"], result, "supported_connection")
            report["edits"].append(dict(entry, evidence=q))
            if result["eligible"]:
                best = trial
                break
        else:
            break
    else:
        candidates = propose(survey, best["doc"], best, best["witness"])
    _write(survey, w, best, "auto", out, report)
    for q in candidates:
        q["trials"] = {}
        for choice in q["options"]:
            if choice not in SHAPES:
                continue
            trial, result = _consider(survey, w, best, q, choice)
            if result is not None:
                q["trials"][choice] = result
        report["candidates"].append(q)
    dump(out / "report.json", report)
    return report


def reconcile(scan, output, decisions):
    """Rebase accepted local hypotheses on the last safe document and repeat the entire audit."""
    out = Path(output)
    report = json.loads((out / "report.json").read_text())
    doc = json.loads((out / "auto" / "structure.json").read_text())
    survey = Survey(Scan(Path(scan), normalize_ground=True))
    w = Witness(survey)
    best = evaluate(survey, w, doc)
    stored = json.loads((out / "auto" / "witness.json").read_text())
    if (
        report.get("sensor_digest") != scan_digest(survey.static)
        or digest(doc) != report["stages"]["auto"]["draft_sha256"]
        or best["witness"]["grid_sha256"] != stored["grid_sha256"]
        or summary(best)["scene_sha256"] != report["stages"]["auto"]["scene_sha256"]
        or summary(best)["mask"] != report["stages"]["auto"]["mask"]
    ):
        raise ValueError("Draft or scan changed since the proposal")
    report["decisions"] = deepcopy(decisions)
    answers = {d["id"]: d["choice"] for d in decisions}
    for q in report["candidates"]:
        k = q["id"]
        choice = answers.get(k, "unknown")
        if choice not in q["options"]:
            choice = "unknown"
        edit = dict(
            id=k, stage="semantic", kind=q["kind"], choice=choice, status="held", reason="unknown"
        )
        pre = q["trials"].get(choice)
        if pre and pre["eligible"]:
            trial, result = _consider(survey, w, best, q, choice)
            if result is not None:
                edit.update(_receipt(k, "semantic", q["kind"], result, "confirmed_by_model"))
                if result["eligible"]:
                    best = trial
            else:
                edit.update(reason="stale_geometry")
        elif pre:
            edit.update(_receipt(k, "semantic", q["kind"], pre, ""))
        elif choice != "unknown":
            edit.update(reason="identity_only")
        report["edits"].append(edit)
    # Semantic claims live separately from geometry. They never grant extra coverage.
    report["claims"] = [
        dict(
            id=q["id"],
            plane=q["plane"],
            axis=q["axis"],
            span=q["span"],
            at=q["at"],
            frames=q["frames"],
            interpretation=edit["choice"],
            effect=edit["status"],
        )
        for q, edit in zip(
            report["candidates"], [e for e in report["edits"] if e["stage"] == "semantic"], strict=True
        )
    ]
    checked = evaluate(survey, w, best["doc"])
    if summary(checked) != summary(best):
        raise RuntimeError("Final review drift")
    _write(survey, w, checked, "semantic", out, report)
    report["semantic"] = dict(status="done")
    dump(out / "report.json", report)
    return report
