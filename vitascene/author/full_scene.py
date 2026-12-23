"""A single calibrated scan, optional live callbacks, and immutable outputs per stage."""

import json
import time
from pathlib import Path

from ..compiler import dump
from . import item_leads, profile_review, scene_context
from .catalog import Catalog
from .draft_recovery import RequestBudgetExhausted
from .output_budget import DeadlineRetry, TruncationLimit
from .placement_schedule import Reserves
from .scan import Scan
from .scene_budget import DEFAULT, budget_for, budget_scope
from .scene_items import Furnishing, _transport_interruption
from .structure_first import Session
from .structure_revise import offline
from .structure_run_replay import replay
from .structure_semantics import LocalReviewInterrupted, resolve_local
from .structure_survey import Survey
from .vertical_review import vertical_review


def _read(p):
    return json.loads(p.read_bytes())


class Meter:
    """At most two sends per envelope, including truncation and transport failures."""

    def __init__(self, complete, log, limit=None):
        self.limit = limit
        self.hold = 0
        self.placement_policy = None
        self.attempts = 0
        self.stage = "structure"
        self.log = log
        self.complete = complete
        self.events = []

    @property
    def requests_left(self):
        return None if self.limit is None else max(0, self.limit - self.attempts - self.hold)

    def __call__(self, messages, tools):
        for attempt in range(2):
            try:
                if self.requests_left == 0:
                    raise RequestBudgetExhausted("Scene request limit reached")
                self.attempts += 1
                calls = self.complete(messages, tools)
            except Exception as exc:
                event = _transport_interruption(exc, attempt + 1)
                if event is None:
                    raise
                # Legacy unmetered callbacks have no explicit retry allowance.
                # Never retry rejected credentials, storage errors, exhausted
                # budgets or an already received tool result.
                code = event.get("http_status")
                transient = code in (408, 429, 500, 502, 503, 504) or (
                    code is None and not isinstance(exc, RequestBudgetExhausted)
                )
                limited = self.limit is not None
                # Optional labels run after certification, in a single request.
                retry = (
                    limited
                    and attempt == 0
                    and self.requests_left > 0
                    and transient
                    and self.stage != "room_names"
                )
                if self.stage != "local" and (not limited or not transient):
                    raise
                event["stage"] = self.stage
                if not isinstance(exc, RequestBudgetExhausted):
                    self.events.append(
                        dict(stage=self.stage, retry=attempt, usage={}, tools=[], interruption=event)
                    )
                    dump(self.log, self.events)
                if retry:
                    if code in (408, 504) or isinstance(exc, TimeoutError):
                        messages = DeadlineRetry(messages)
                    elif code in (429, 500, 502, 503):
                        time.sleep(2)
                    continue
                if self.stage != "local":
                    raise
                raise LocalReviewInterrupted(event) from exc
            info = getattr(calls, "receipt", {})
            self.events.append(
                dict(
                    stage=self.stage,
                    retry=attempt,
                    usage=info,
                    tools=[c["function"]["name"] for c in calls],
                )
            )
            dump(self.log, self.events)
            if info.get("output_error") != "length":
                return calls
            messages = [
                *messages,
                dict(
                    role="user",
                    content="Previous output was truncated. No edits applied. Return one compact complete tool call.",
                ),
            ]
        raise TruncationLimit("Truncated at retry limit. Saved earlier stages, no partial edit applied.")


def _review_unmatched(session, selected, complete, *, fit=False):
    """A separate record of semantic claims. Never edit or certify a draft here."""
    from .surface_review import evaluate, persistent

    saved = session.saved[selected]
    _, rows = session._surface_review(saved, saved["measure"])
    if not rows:
        return {}
    from copy import copy

    frozen = copy(session)
    frozen.doc = saved["doc"]
    frozen.shell = saved["shell"]
    frozen.current = saved["items"]
    frozen.retired = saved["retired"]
    state = frozen.assess(frozen.shell, frozen.current)
    if fit:
        return evaluate(frozen, state, complete, unresolved=rows, measure_faces=True)
    return persistent(frozen, state, rows, complete)


def _input_scale(out):
    """Record the input contract without guessing a scale from furniture or poses."""
    report = dict(units="m", up_axis="Z", status="declared", applied=False)
    dump(out / "input_scale.json", report)
    return report


def _name_rooms(out, result, call):
    """Name only the selected export. Never edit the certified plan or its geometry."""
    from .room_naming import name_export

    report = dict(version=result["selected"], model=getattr(call.complete, "model", None))
    if result.get("interruption"):
        report.update(status="skipped", reason="model_transport_interrupted")
    else:
        call.stage = "room_names"
        try:
            labels = name_export(out / "items/export", call)
        except Exception as exc:
            # Naming may fail after successful publication. Do not
            # include transport errors, raw replies or unvalidated names in logs.
            report.update(status="unresolved", reason=type(exc).__name__)
        else:
            report.update(labels, status="accepted", count=len(labels["names"]))
    try:
        dump(out / "items/room_names.json", report)
    except (OSError, TypeError, ValueError) as exc:
        return dict(status="unresolved", report_error=type(exc).__name__)
    return {k: v for k, v in report.items() if k != "names"}


def _prepare_survey(scan, out, adaptive, request_cap):
    survey = Survey(Scan(scan, normalize_ground=True))
    if adaptive:
        survey.plan_space()
    limits = budget_for(survey) if adaptive else DEFAULT
    cap = request_cap if type(request_cap) is int else DEFAULT.requests
    survey.budget = limits.with_request_cap(cap)
    if adaptive:
        survey.section_fits = list(survey.fit_profiles(6 * survey.budget.factor))
        dump(out / "profile_fits.json", survey.section_fits)
    receipt = dict(
        mode="adaptive" if adaptive else "fixed",
        limits=survey.budget.as_dict(),
        request_target=limits.requests,
        request_limit=survey.budget.requests,
    )
    if adaptive and (policy := Reserves.for_cap(survey.budget.requests)):
        receipt["placement_reserves"] = policy.report()
    dump(out / "budget.json", receipt)
    return survey, receipt


def plan(scan, out, *, adaptive=True, request_cap=DEFAULT.requests):
    """Run the very same first structure turn, without a catalog, credentials or network."""
    scan, out = Path(scan), Path(out)
    if out.resolve().is_relative_to(scan.resolve()):
        raise ValueError("Use an output directory outside the input scan")
    out.mkdir(parents=True, exist_ok=False)
    survey, receipt = _prepare_survey(scan, out, adaptive, request_cap)
    with budget_scope(budget_for(survey)):
        session = Session(survey, out / "structure")
        session.opening()
    opening = _read(session.run / "opening.json")
    result = dict(**receipt, opening_frames=opening["opened"], calls=0)
    if adaptive:
        result["spatial_plan"] = opening["spatial_plan"]
        result["comparison"] = survey.spatial_plan.compare_opening(survey, opening["opened"])
    dump(out / "summary.json", result)
    return result


def run(
    scan,
    assets,
    out,
    complete,
    *,
    review_unmatched=False,
    fit_unmatched=False,
    inventory=False,
    identity_review="off",
    associate_views=False,
    refine_wall_faces=False,
    room_names=True,
    adaptive=True,
    condition_mode="joint",
):
    if condition_mode not in scene_context.MODES:
        raise ValueError("Unknown structure conditioning mode")
    if identity_review not in item_leads.MODES:
        raise ValueError("Unknown identity review mode")
    scan, assets, out = map(Path, (scan, assets, out))
    Catalog.load(assets)  # Check searchable geometry before the first model request.
    out.mkdir(parents=True, exist_ok=False)
    scale = _input_scale(out)
    survey, receipt = _prepare_survey(scan, out, adaptive, getattr(complete, "request_limit", None))
    call = Meter(complete, out / "usage.json", receipt["request_limit"])
    if adaptive and (policy := Reserves.for_cap(call.limit, room_names)):
        call.placement_policy = policy
        receipt["placement_reserves"] = policy.report()
        dump(out / "budget.json", receipt)
    with budget_scope(budget_for(survey)):
        return _author(
            scan,
            assets,
            out,
            survey,
            call,
            scale,
            receipt,
            review_unmatched=review_unmatched,
            fit_unmatched=fit_unmatched,
            inventory=inventory,
            identity_review=identity_review,
            associate_views=associate_views,
            refine_wall_faces=refine_wall_faces,
            room_names=room_names,
            condition_mode=condition_mode,
        )


def _refine(scan, out, survey, call, source, original, graph):
    work = out / "review"
    report = offline(scan, source, work, original_scene=original)
    sections = vertical_review(survey, _read(work / "auto/structure.json"), graph)
    fits = getattr(survey, "section_fits", [])
    if fits:
        sections["profile_questions"] = profile_review.cases(
            survey.static, fits, 4 * survey.budget.factor
        )
    resolve_local(scan, work, report, sections, call)
    shell = out / "walls"
    revised = replay(scan, work, shell, sections=sections, graph=graph)
    if revised["stages"]["runs"]["blockers"]:
        raise ValueError("Unsafe initial geometry")
    scene = _read(shell / "runs/refined_scene.json")
    doc = _read(shell / "runs/structure.json")
    if fits:
        from .profile_compile import attach_profiles

        doc, scene, ledger = attach_profiles(survey, doc, scene, fits, sections)
        dump(shell / "profile_review.json", ledger)
        dump(shell / "profiled_structure.json", doc)
        dump(shell / "profiled_scene.json", scene)
    return doc, scene, sections, revised


def _author(
    scan,
    assets,
    out,
    survey,
    call,
    scale,
    receipt,
    *,
    review_unmatched,
    fit_unmatched,
    inventory,
    identity_review,
    associate_views,
    refine_wall_faces,
    room_names,
    condition_mode="joint",
):
    phase1 = out / "structure"
    policy = call.placement_policy
    if policy:
        # Protect local review, inventory and the first editing batch even on retries.
        call.hold = policy.finish + policy.after_draft + min(7, policy.draft_by // 3)
    inventory = inventory or associate_views or identity_review in item_leads.PART_MODES
    conditioned = bool(policy and inventory and condition_mode != "off")
    if conditioned:
        call.hold += policy.retry_margin
        receipt["placement_reserves"]["first_attempt_by"] = policy.draft_by - policy.retry_margin
        receipt["conditions"] = scene_context.prime(survey, out / "prepass", call, condition_mode)
        dump(out / "budget.json", receipt)
    structure = Session(survey, phase1)
    structure.allow_diagnostic = conditioned
    structure.run_model(call)
    if policy:
        call.hold = policy.finish + policy.after_draft + min(4, policy.draft_by // 4)
        if conditioned:
            call.hold += policy.retry_margin
    diagnostic_file = phase1 / "run/diagnostic.json"
    diagnostic = _read(diagnostic_file) if conditioned and diagnostic_file.exists() else None
    selected = (diagnostic or _read(phase1 / "run/selection.json"))["selected"]
    source = _read(phase1 / "run" / f"structure_v{selected}.json")
    graph = _read(phase1 / "run/graph.json")
    original = _read(phase1 / ("diagnostic" if diagnostic else "export") / "refined_scene.json")
    if not diagnostic:
        try:
            doc, scene, sections, revised = _refine(scan, out, survey, call, source, original, graph)
        except ValueError as exc:
            if not conditioned or not (
                str(exc) == "Unsafe initial geometry" or str(exc).startswith("Combined review failed: ")
            ):
                raise
            diagnostic = dict(
                status="diagnostic",
                selected=selected,
                reason="wall_review_failed",
                detail=str(exc)[:480],
            )
    if diagnostic:
        dump(out / "placement_only.json", diagnostic)
        doc, scene = source, original
        sections = dict(local_review=dict(status="skipped_diagnostic"))
        revised = dict(edits=[])
    call.stage = "items"
    session = Furnishing(
        survey,
        scene,
        doc,
        assets,
        out / "items",
        graph=graph,
        previous_sections=sections,
        lintel_audit=revised.get("lintels"),
    )
    if diagnostic:
        session.diagnostic_structure = diagnostic["reason"]
    if identity_review != "off":
        session.identity_review = identity_review
    if associate_views:
        session.associate_views = True
    if refine_wall_faces:
        session.refine_wall_faces = True
    if any(r.get("kind") == "turning_stair" for r in doc.get("reserve", [])):
        record = _read(phase1 / "run" / f"review_v{selected}.json")
        session.stair_source = set(record["seen"]).union(record.get("stair_views", []))
        session.stair_log = (session.out if diagnostic else out / "walls") / "measured_stairs.json"

    def observe(messages, tools):
        call.stage = "inventory"
        try:
            return call(messages, tools)
        finally:
            call.stage = "items"

    result = session.run(call, inventory=observe) if inventory else session.run(call)
    if policy:
        call.hold = policy.naming
    if not diagnostic and (review_unmatched or fit_unmatched):
        if result.get("interruption"):
            audit = dict(
                version=result["selected"],
                status="skipped",
                reason="model_transport_interrupted",
                interruption=result["interruption"],
            )
        else:
            call.stage = "surface_review"
            try:
                checks = _review_unmatched(session, result["selected"], call, fit=fit_unmatched)
                audit = dict(version=result["selected"], checks=checks)
            except (ValueError, TruncationLimit) as exc:
                audit = dict(version=result["selected"], status="unresolved", reason=str(exc)[:320])
        dump(out / "items/surface_review.json", audit)
    call.hold = 0
    naming = _name_rooms(out, result, call) if room_names and not diagnostic else None
    summary = dict(
        **({"status": "diagnostic", "reason": diagnostic["reason"]} if diagnostic else {}),
        **({"room_names": naming} if room_names and not diagnostic else {}),
        **({"identity_review": identity_review} if identity_review != "off" else {}),
        **({"associate_views": True} if associate_views else {}),
        **({"refine_wall_faces": True} if refine_wall_faces else {}),
        input_scale=scale,
        budget=receipt,
        structure_version=selected,
        local_review=sections["local_review"],
        original_runs=len(_read(phase1 / "run/graph.json")["runs"]),
        wall_edits=sum(e["status"] == "accepted" for e in revised["edits"])
        + revised.get("lintels", {}).get("applied", 0),
        items=result,
        calls=len(call.events),
        tokens=sum(e["usage"].get("total_tokens", 0) for e in call.events),
    )
    dump(out / "summary.json", summary)
    return summary
