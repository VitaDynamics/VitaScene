"""Bounded offline replay of full-run geometry on a frozen and compiled parent."""

import json
from copy import deepcopy
from math import ceil
from pathlib import Path

from ..compiler import dump
from ..scan import scan_digest
from . import structure_floor, structure_runs
from .profile_frame import world_path
from .scan import Scan
from .structure_revise import _test, _write, digest, evaluate, guard, summary
from .structure_survey import Survey
from .structure_witness import Witness, compare


def _read(p):
    return json.loads(p.read_bytes())


def _validate(base, trial, kind, result):
    """Compare real mesh, not plan annotations. Preserve the option of doing nothing."""
    if trial is None:
        return
    x, y = base["detail"], trial["detail"]
    issues = result["violations"]
    diff = result["witness_change"]
    gain = round(y["depth"]["matched"] - x["depth"]["matched"], 5)
    result.update(depth_gain=gain, depth_early_delta=y["change"]["early_delta"])
    if x["regions"] != y["regions"]:
        issues.append("changed_regions")
    if structure_floor.orphan_area(trial) > structure_floor.orphan_area(base) + 0.00001:
        issues.append("unassigned_fragment")
    if y["change"]["early_delta"] > 0.0005:
        issues.append("early_scene")
    if gain < -0.0005:
        issues.append("depth_loss")
    if kind == "floor_support":
        if y["slab"]["outside_m2"] >= x["slab"]["outside_m2"] - 1e-6:
            issues.append("no_floor_gain")
        if gain <= max(0, y["change"]["early_delta"]):
            issues.append("poor_floor_reprojection")
    elif kind == "rim_extension":
        if gain <= 0 or y["undeclared_m"] >= x["undeclared_m"] - 0.1:
            issues.append("no_verified_run_gain")
    elif kind == "lintel":
        if gain <= 0 or y["physical"]["components"] >= x["physical"]["components"]:
            issues.append("no_verified_head_gain")
    elif kind == "face_step":
        if not diff["gained_m"] or gain <= 0:
            issues.append("no_fitted_surface")
    elif y["physical"]["components"] >= x["physical"]["components"] and not diff["gained_m"]:
        issues.append("no_join_gain")
    result["eligible"] = not issues


def _attempt(survey, w, base, variants, item, report):
    """Evaluate sibling alternatives against exactly one parent, commit at most one."""
    successes = []
    pending = [(kind, doc, {}) for kind, doc in variants]
    for kind, doc, extra in pending:
        trial, result = _test(survey, w, base, doc, kind)
        _validate(base, trial, kind, result)
        row = dict(item, stage="runs", kind=kind, **result, **extra)
        if result["violations"] == ["unassigned_fragment"] and kind in ("joint_overlap", "extend_host"):
            linked = structure_floor.trim_orphan(survey, base, trial)
            if linked:
                revised, rect = linked
                pending.append(("joint_floor", revised, dict(trim_rect=rect, from_variant=kind)))
        row["parent_sha256"] = digest(base["doc"])
        row.update(status="rejected", reason=", ".join(result["violations"]))
        report["edits"].append(row)
        if result["eligible"]:
            row.update(status="held", reason="alternative")
            quality = (
                trial["detail"]["physical"]["components"],
                result["worst_new_early"],
                -result["depth_gain"],
            )
            successes.append((quality, row, trial))
    if not successes:
        return base
    _, row, winner = min(successes, key=lambda x: x[0])
    row.update(status="accepted", reason=row["kind"])
    return winner


def _validate_archive(survey, source, stage, first, archived):
    row = summary(first)
    if any(row[k] != archived["stages"][stage][k] for k in row):
        raise ValueError("Scan or parent changed since the archived review")
    if first["witness"] != _read(source / stage / "witness.json"):
        raise ValueError("Reprojection differs from the frozen parent")
    if archived.get("sensor_digest") != scan_digest(survey.static):
        raise ValueError("Need a sensor-bound offline replay of the parent")
    if archived["semantic"]["status"] not in ("done", "skipped") and archived["candidates"]:
        raise ValueError("Unfinished local review")
    items = {q["id"]: q["options"] for q in archived["candidates"]}
    votes = archived["decisions"]
    if len(items) != len(archived["candidates"]) or len(set(v["id"] for v in votes)) != len(votes):
        raise ValueError("Duplicate semantic reference")
    if any(v["choice"] not in items.get(v["id"], []) for v in votes):
        raise ValueError("Unbound vote")
    if stage == "semantic":
        expected = [
            (q["id"], q["axis"], q["span"], q["at"], q["frames"]) for q in archived["candidates"]
        ]
        claims = [(x["id"], x["axis"], x["span"], x["at"], x["frames"]) for x in archived["claims"]]
        if expected != claims or {v["id"]: v["choice"] for v in votes} != {
            x["id"]: x["interpretation"] for x in archived["claims"]
        }:
            raise ValueError("Archived choices and their observation intervals differ")
    elif votes:
        raise ValueError("Unused votes in an automatic archive")
    # Missing decisions are reserved observations. An absent key would allow
    # the automatic "unasked" pass to turn an abstention into a new lintel.
    answers = {key: "unknown" for key in items}
    answers.update({v["id"]: v["choice"] for v in votes if v["status"] == "answered"})
    return answers


def _held_sections(source, archived, sections):
    """Reserve both unanswered height bands and each unresolved profile face."""
    unresolved = set(archived["semantic"].get("local_review", {}).get("unresolved", []))
    plan_ids = {q["id"] for q in archived["candidates"]}
    unresolved.difference_update(plan_ids)
    if not unresolved:
        return []
    if sections is None:
        sections = _read(source / "sections.json")
    heights = sections["questions"]
    profiles = sections.get("profile_questions", [])
    section_ids = {q["id"] for q in heights + profiles}
    if plan_ids & section_ids or len(section_ids) != len(heights) + len(profiles):
        raise ValueError("Duplicate semantic reference")
    if not unresolved <= section_ids:
        raise ValueError("Unbound unresolved height section")
    held = [q for q in heights if q["id"] in unresolved]
    claimed = plan_ids | section_ids
    for profile in profiles:
        if profile["id"] not in unresolved:
            continue
        # Profiles have several distinct offsets and height spans. Treating
        # their ID as a height question either aborts replay or loses the hold.
        faces = profile.get("faces", {})
        if not {"A", "B"} <= faces.keys():
            raise ValueError("Unbound unresolved profile faces")
        for face in faces.values():
            if face["id"] in claimed:
                raise ValueError("Duplicate semantic reference")
            claimed.add(face["id"])
            held.append(
                dict(
                    id=face["id"],
                    kind="profile_face",
                    **({"yaw_deg": profile["yaw_deg"]} if "yaw_deg" in profile else {}),
                    axis=profile["axis"],
                    span=profile["span"],
                    at=face["at"],
                    z=face["z"],
                )
            )
    return held


def _plan_reservations(held):
    """Reserve a diagonal witness in the room-axis wall solver, never its whole bounding box."""
    for face in held:
        if not face.get("yaw_deg"):
            yield face
            continue
        a, b = world_path(face, face["at"])
        length = face["span"][1] - face["span"][0]
        count = max(1, ceil(length / 0.09))
        for i in range(count):
            for u in (0, 1):
                n = 1 - u
                step = (b[u] - a[u]) / count
                cross = (b[n] - a[n]) / count
                yield dict(
                    id=face["id"],
                    kind=face["kind"],
                    z=face["z"],
                    axis="xy"[u],
                    span=sorted([a[u] + i * step, a[u] + (i + 1) * step]),
                    at=a[n] + (i + 0.5) * cross,
                    thickness=abs(cross),
                )


def replay(scan, source, output, *, sections=None, graph=None):
    source = Path(source)
    out = Path(output)
    archived = _read(source / "report.json")
    stage = "semantic" if archived["semantic"]["status"] == "done" else "auto"
    doc = _read(source / stage / "structure.json")
    survey = Survey(Scan(Path(scan), normalize_ground=True))
    w = Witness(survey)
    first = evaluate(survey, w, doc)
    answers = _validate_archive(survey, source, stage, first, archived)
    held = list(_plan_reservations(_held_sections(source, archived, sections)))
    answers.update({q["id"]: "unknown" for q in held})
    report = dict(
        scene=out.name,
        stages={stage: archived["stages"][stage]},
        edits=[],
        parent_stage=stage,
        parent_digest=digest(archived),
        sensor_digest=archived["sensor_digest"],
        requests=0,
    )
    out.mkdir(parents=True, exist_ok=False)
    best = first
    # Never grow recursively from a newly added floor fringe.
    for patch in structure_floor.proposals(survey, doc, first):
        proposal = deepcopy(best["doc"])
        proposal["floors"].append(patch["rect"])
        item = {k: v for k, v in patch.items() if k != "doc"}
        best = _attempt(survey, w, best, [(patch["kind"], proposal)], item, report)
    report["floor_only"] = summary(best)
    frozen = archived["candidates"] + held
    checked = set()
    # Regenerate after a successful edit. No endpoint of a stale proposal is reused.
    for _ in range(8):
        for item, variants, reason in structure_runs.proposals(survey, best, frozen, answers):
            key = (item["kind"], item.get("wall"), tuple(item["a"]), tuple(item["b"]))
            if key in checked:
                continue
            checked.add(key)
            if not variants:
                report["edits"].append(dict(item, stage="runs", status="held", reason=reason))
                continue
            current = _attempt(survey, w, best, variants, item, report)
            if current is not best:
                best = current
                break
        else:
            break
    # Evaluate remaining adjacent ends together. Declared semantic intervals
    # stay reserved, including questions without a confident decision.
    from .wall_network import review as review_network

    reserved = archived["candidates"] + held
    if sections is not None:
        bound = {q["id"] for q in held}
        reserved.extend(q for q in sections["questions"] if q["id"] not in bound)
    best, joins = review_network(survey, w, best, reserved, origin=first)
    report["edits"].extend(dict(row, stage="runs") for row in joins)
    # A confirmed upper band is a current structural decision. Refit it against
    # the *selected* network before handing the shell to the furniture editor.
    if sections is not None:
        from .lintel_fit import fit_lintels

        revised, audit = fit_lintels(survey, best["doc"], sections, graph)
        report["lintels"] = audit
        if revised != best["doc"]:
            trial = evaluate(survey, w, revised, first)
            cumulative = guard(first, trial, "runs")
            rejected = list(cumulative["violations"])
            if structure_floor.orphan_area(trial) > structure_floor.orphan_area(first) + 0.00001:
                rejected.append("unassigned_fragment")
            if trial["detail"]["change"]["early_delta"] > 0.0005:
                rejected.append("cumulative_occlusion")
            if rejected:
                audit.update(cumulative_rejection=rejected, applied=0, pending=audit["confirmed"])
                for case in audit["cases"]:
                    if case["status"] == "applied":
                        case["status"] = "pending"
                        case["reasons"].extend(rejected)
            else:
                best = trial
        dump(out / "lintels.json", audit)
    final = evaluate(survey, w, best["doc"], first)
    check = guard(first, final, "runs")
    if structure_floor.orphan_area(final) > structure_floor.orphan_area(first) + 0.00001:
        check["eligible"] = False
        check["violations"].append("unassigned_fragment")
    if final["detail"]["change"]["early_delta"] > 0.0005:
        check["eligible"] = False
        check["violations"].append("cumulative_occlusion")
    if not check["eligible"] or summary(final) != summary(best):
        raise ValueError("Combined review failed: " + str(check["violations"]))
    report["combined"] = check
    report["delta"] = compare(first["witness"], final["witness"])
    _write(survey, w, final, "runs", out, report)
    dump(out / "report.json", report)
    return report
