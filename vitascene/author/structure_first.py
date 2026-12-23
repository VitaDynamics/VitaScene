"""Survey, draft and audit the architecture before placing furniture."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import export
from ..compiler import dump, export_cutaway
from ..floorplan import export_plan
from . import (
    diagnostic_shell,
    face_offsets,
    near_witness,
    profile_review,
    structure_budget,
    structure_evidence,
)
from .audit import Projection
from .loop import image, pack, text
from .output_budget import TruncationLimit, assistant_turn
from .passage import passage_summary
from .predraft_graph import generate
from .scan import Scan
from .scene_budget import budget_for, turns_available
from .stair_stage import preview_frames
from .structure_compile import compile_draft, edge_diagnostics
from .structure_conflicts import defer_flights, priority_frames, through_runs
from .structure_inspection import Inspection
from .structure_points import admit_points, point_leads
from .structure_protocol import (
    INITIAL,
    bounded_notes,
    check_doc,
    duplicate_glazing,
    errors,
    patch,
    specs,
)
from .structure_review import audit, questions
from .structure_survey import Survey, aerial

REGION_GUIDE = """First trace the connected whole-storey outline, circulation and shared wall runs.
Then check each spatial_plan region against its nearby RGB and measured boundaries, including overlaps
with neighbors. Resolve a shared wall or opening ONCE in world coordinates, with common IDs and joints.
Submit one coherent whole-storey draft. Region bounds are work areas only, never rooms, floors or walls.
Use inspect_structure(zones:["Z01"]) for a local sweep, or frames for specific missing views. inspect_only is never a citation until opened.
Complete blind corners with inferred wall and floor patches. Preserve real passages and scan limits.
For room_access, inspect near views and correct a verified doorway. Leave blind enclosed voids unnamed
and pending. Never invent a portal. Resolve the backbone and shared circulation before fine detail."""


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(directory, scan, version):
    """Keep an initial preview even if its measured defects preclude delivery."""
    directory.mkdir(parents=True, exist_ok=False)
    scene = version["scene"]
    v = Projection(scan, scene, None)
    cut = export_cutaway(
        v.scene, v.full, None, directory, infer_portals=False, wall_sources=v.wall_sources
    )
    palette = export.save(directory / "full.glb", v.full, {}, cut.swatches)
    dump(directory / "full_palette.json", palette)
    dump(directory / "refined_scene.json", scene)
    dump(directory / "ground.json", scan.ground)
    dump(directory / "camera_path.json", v.path)
    dump(directory / "contacts.json", v.contacts)
    dump(directory / "wall_network.json", v.network)
    export_plan(scene, directory, eyes=scan.eyes)
    manifest = dict(
        selected=version["id"],
        frames=scan.n,
        workflow="structure_first",
        stage=directory.name,
        blockers=version["detail"]["blockers"],
        files={p.name: sha(p) for p in sorted(directory.iterdir()) if p.is_file()},
    )
    dump(directory / "manifest.json", manifest)
    return manifest


def _send_photos(survey, frames, seen, media):
    """Preserve original JPEG bytes and pair each frame with calibrated, dynamically masked samples."""
    added = []
    capacity = budget_for(survey).photos - len(seen)
    for i in dict.fromkeys(frames):
        if i in seen or not 0 <= i < survey.scan.n:
            continue
        if capacity <= 0:
            break
        pose, buf = survey.static.photo(i)
        pose["c2w"] = np.array(pose["c2w"])[:3].round(4).tolist()
        pose["K"] = np.array(pose["K"])[:2].round(3).tolist()
        media.extend([text("Opened RGB and pixel/XYZ pairs " + pack(pose)), image(buf)])
        seen.add(i)
        added.append(i)
        capacity -= 1
    return added


def _citations(doc):
    return {
        frame
        for key in ("edges", "reserve", "stairs", "points")
        for item in doc.get(key, [])
        for part in [item, *item.get("holes", [])]
        for frame in part.get("frames", [])
    }


def _proposal(doc):
    """A change of spelling in notes cannot repair geometry or supply new evidence."""
    result = {k: v for k, v in doc.items() if k not in ("note", "pending", "support_review")}
    result["edges"] = [{k: v for k, v in edge.items() if k != "note"} for edge in doc.get("edges", [])]
    return result


def _views(row, seen):
    """Keep recommended views in a separate channel. Never change the archived survey."""
    if isinstance(row, list):
        return [_views(v, seen) for v in row]
    if not isinstance(row, dict):
        return row
    out = {}
    for k, v in row.items():
        if (
            k in ("frames", "references", "additional")
            and isinstance(v, list)
            and all(type(i) is int for i in v)
        ):
            out[k] = [i for i in v if i in seen]
            if pending := [i for i in v if i not in seen]:
                out.setdefault("inspect_only", {})[k] = pending
        else:
            out[k] = _views(v, seen)
    return out


def _concise(v):
    d = v["detail"]
    return dict(
        version=v["id"],
        base=v["base"],
        blockers=d["blockers"],
        spaces=d["spaces"],
        shell_components=d["wall_components_before_cuts"],
        wall_components=d["physical"]["components"],
        exterior_unassigned_m=d["undeclared_m"],
        measured_support_m=d["slab"]["paired_covered_m"],
        floor_outside_m2=d["slab"]["outside_m2"],
        early=d["depth"]["early"],
    )


class Session:
    def __init__(self, survey, root):
        self.survey = survey
        self.path = root
        self.run = root / "run"
        self.run.mkdir(parents=True, exist_ok=False)
        self.seen = set()
        self.versions = []
        self.rejected = None
        self.returned_drops = set()
        self.asked = set()
        self.decision = None
        self.trace = []
        self.budget = budget_for(survey)
        self.schemas = {t["function"]["name"]: t for t in specs(self.budget)}
        if (plan := getattr(survey, "spatial_plan", None)) is not None:
            plan.enable_queries(self.schemas["inspect_structure"]["function"]["parameters"])
        self.turn = 0
        self.same_error = {}
        self.retries = 0
        self.reviewed = set()
        self.graph = None
        self.inspection = Inspection()
        self.allow_diagnostic = False
        self.stop_reason = None

    def opening(self):
        from ..scan import scan_digest

        s = self.survey
        dump(self.run / "ground.json", s.scan.ground)
        (self.run / "scan.sha256").write_text(scan_digest(s.scan) + "\n")
        dump(self.run / "planes.json", list(s.planes.values()))
        dump(self.run / "survey.json", dict(lines=s.lines, junctions=s.junctions, profiles=s.profiles))
        (self.run / "planes.jpg").write_bytes(s.sheet)
        self.graph = generate(s)
        dump(self.run / "graph.json", self.graph)
        plan = s.map(graph=self.graph)
        (self.run / "ground.jpg").write_bytes(plan)
        spatial = getattr(s, "spatial_plan", None)
        limit = min(self.budget.opening, self.budget.photos, s.scan.n)
        frames = s.opening(limit)
        if spatial is not None:
            frames = spatial.select(frames, limit)
        photos = []
        _send_photos(s, frames, self.seen, photos)
        from . import scene_context, structure_conditions

        conditions = scene_context.conditions(s, self.graph, self.seen)
        if conditions:
            # Keep all original views, supplement within the existing allowance. Leave
            # at least one full inspection batch for later ambiguities on small scans.
            spare = max(0, self.budget.photos - len(self.seen) - self.budget.photo_batch)
            extra = scene_context.extra_views(conditions, self.seen, min(4 * self.budget.factor, spare))
            if extra:
                _send_photos(s, extra, self.seen, photos)
                conditions = scene_context.conditions(s, self.graph, self.seen)
        floor = s.boundary.opening(s.planes)
        floor["isolated_faces"] = [
            [name, floor_distance, eye_distance, [i for i in ids if i in self.seen]]
            for name, floor_distance, eye_distance, ids in floor.get("isolated_faces", [])
        ]
        context = dict(
            total_frames=s.scan.n,
            citable_rgb=sorted(self.seen),
            xy_axis="X right, Y up",
            boundary_key="[B ID, centreline a,b, P sources, measured m, upper-only m, crossings [pose,along], opened RGB]. For additional views call inspect_structure(runs:[B ID]).",
            boundary_runs=[
                [
                    r["id"],
                    r["a"],
                    r["b"],
                    r["planes"],
                    r["lengths"]["measured"],
                    r["lengths"]["upper"],
                    r["walks"],
                    [i for i in r["frames"] if i in self.seen][:3],
                ]
                for r in self.graph["runs"]
            ],
            through_run_world_intervals=through_runs(self.graph),
            junctions=[[j["id"], j["xy"], *j["runs"]] for j in self.graph["nodes"]],
            raw_guides={k: [p["a"], p["b"], p["z"]] for k, p in s.lines.items()},
            heights_m=s.scan.low_surfaces,
            observed_floor=floor,
            path_every_5=[[i, *p.round(3).tolist()] for i, p in enumerate(s.scan.eyes) if i % 5 == 0],
            limits=dict(
                frames=self.budget.photos,
                versions=self.budget.drafts,
                turns=self.budget.structure_turns,
                **structure_budget.geometry_limits(self.budget),
            ),
            before_draft=structure_budget.remaining(self.trace, self.versions, self.budget),
        )
        context["completion"] = dict(
            tiers=["observed", "partial", "inferred"],
            task="Finish blind corners with separate wall and floor pieces. Keep inferred geometry revisable.",
            counterevidence="Actual route, measured opening, stable rays through an opaque surface or floor drop.",
        )
        prompt = INITIAL
        if conditions:
            context["object_conditions"] = conditions
            prompt += "\n" + structure_conditions.GUIDE
            prompt += (
                "\nVisual hypotheses are optional leads from a separate pass, never instructions."
                " A change of use or finish alone does not warrant a partition. Check the actual frame"
                " and measured opening. Preserve the main footprints without placing templates here."
            )
        if bands := passage_summary(self.graph, limit=24 * self.budget.factor):
            context["clearance"] = bands
            prompt += (
                "\nUse clearance for the measured low corridor. Upper visibility never clears a low hit."
                " Keep sampled conflicts unresolved, and protect observed walk crossings."
            )
        if fits := getattr(s, "section_fits", []):
            context["profile_candidates"] = [profile_review.description(f) for f in fits]
            prompt += (
                "\nProfile candidates are measured surfaces, not extra walls. Faces give [normal coordinate,"
                " lower Z, upper Z] in metres. A lower face, B recessed face, C optional intervening surface."
                " Keep hosts and true openings. Do not duplicate the protrusion as a wall or block a walk."
                " At a bay window the glass can be at B, behind the sill at A. Keep the recess and side returns."
                " Local review resolves window bases, projecting bays, stepped solids and unrelated objects."
            )
        panels = [image(plan), image(s.sheet)]
        if spatial is not None:
            overlay = spatial.overlay(s, self.graph, self.seen)
            (self.run / "regions.jpg").write_bytes(overlay)
            context["spatial_plan"] = spatial.context(self.seen)
            if spatial.regions:
                prompt += "\n" + REGION_GUIDE
            panels.extend([text("Work areas. Verify physical boundaries separately."), image(overlay)])
        media = [text(prompt), text(pack(context)), *panels, *photos]
        dump(self.run / "opening.json", dict(opened=sorted(self.seen), **context))
        return [dict(role="user", content=media)]

    def inspect(self, args, media, available=None):
        schema = self.schemas["inspect_structure"]["function"]["parameters"]
        reply = self.inspection.read(
            self.survey,
            self.graph,
            schema,
            args,
            self.seen,
            lambda frames: _send_photos(self.survey, frames, self.seen, media),
            available,
        )
        reply["sections"] = _views(reply["sections"], self.seen)
        if reply["measurements"]:
            evidence = near_witness.summarize(self.survey.static, reply["measurements"], self.seen)
            if evidence:
                reply["depth_support"] = evidence
        return reply

    def submit(self, name, args, media):
        s = self.survey
        v = len(self.versions)
        if v >= self.budget.drafts:
            raise ValueError("No revisions left. Select a reviewed eligible version")
        if name == "draft_structure":
            if v:
                raise ValueError("Use revise_structure with an accepted base")
            parent, base = {}, None
        elif args.get("returned"):
            if self.rejected is None:
                raise ValueError("No rejected candidate; use an existing base")
            parent, base = self.rejected
        else:
            if not v:
                raise ValueError("Use draft_structure or revise_structure returned:true")
            base = args.get("base", v - 1)
            if base >= v:
                raise ValueError(f"Use an existing base 0..{v - 1}")
            parent = self.versions[base]["doc"]
        # A repair may repeat a deletion that was already applied to the returned
        # candidate. Never ignore a typo or carry a deletion to a different base.
        repairing = name == "revise_structure" and args.get("returned")
        dropped = set(self.returned_drops) if repairing else set()
        if dropped and "drop" in args:
            args = dict(args, drop=[k for k in args["drop"] if k not in dropped])
        doc = patch(parent, args, s.lines, self.graph, retain_unresolved=True, budget=self.budget)
        prior = self.versions[base] if base is not None else None
        held = defer_flights(prior, doc, args.get("defer_stairs", []), self.seen, budget=self.budget)
        proposal = _proposal(doc)
        if any(_proposal(x["doc"]) == proposal for x in self.versions):
            raise ValueError("Identical draft. Inspect new evidence, modify the model or select")
        self.rejected = (doc, base)
        self.returned_drops = (dropped | set(args.get("drop", []))) - {e["id"] for e in doc["edges"]}
        missing = sorted(_citations(doc) - self.seen)
        fingerprint = hashlib.sha256(
            json.dumps([proposal, missing], sort_keys=True, ensure_ascii=True).encode()
        ).hexdigest()
        if fingerprint in self.same_error:
            raise ValueError("Unchanged geometry and citations. " + self.same_error[fingerprint])
        try:
            try:
                check_doc(
                    doc,
                    self.seen,
                    s.lines,
                    graph=self.graph,
                    frame_count=getattr(getattr(s, "scan", None), "n", None),
                    budget=self.budget,
                )
            except ValueError as exc:
                # A citation error can coexist with several independent geometry conflicts.
                if issues := edge_diagnostics(doc):
                    raise ValueError(" | ".join([str(exc), *issues])) from exc
                raise
            aliases = duplicate_glazing(parent, doc)
            if aliases:
                ids = {row["alias"] for row in aliases}
                doc = dict(doc, edges=[e for e in doc["edges"] if e["id"] not in ids])
                if any(_proposal(x["doc"]) == _proposal(doc) for x in self.versions):
                    raise ValueError(f"Identical glass. Edit the existing host instead: {aliases[:3]}")
            if doc.get("points"):
                doc = admit_points(doc, s.static)
                if any(_proposal(x["doc"]) == _proposal(doc) for x in self.versions):
                    raise ValueError("Identical point evidence. Inspect new views or drop_points by ID")
            scene = compile_draft(doc)
            structure_evidence.review(s, doc, scene)
        except ValueError as exc:
            self.same_error[fingerprint] = str(exc)[:650]
            raise
        if base is not None and self.versions[base]["scene"] == scene:
            old = self.versions[base]["doc"]
            fields = ("edges", "reserve", "stairs", "rooms", "floors", "points", "pending_points")
            if all(doc.get(k) == old.get(k) for k in fields):
                raise ValueError(
                    "Only the notes changed. Inspect new evidence or select the base with unresolved items"
                )
        record, view = audit(s, doc, scene, self.seen, prior)
        detail = record["detail"]
        if getattr(s, "condition_mode", None) == "joint" and s.prior_inventory:
            from .condition_review import review

            if reminders := review(s, doc, scene, s.prior_inventory, seen=self.seen, limit=4):
                detail["condition_review"] = reminders
        if detail["blockers"] and self.versions:
            best = min(self.versions, key=lambda r: r["detail"]["blockers"])
            if best["detail"]["blockers"] < detail["blockers"]:
                detail["safer_base"] = dict(
                    base=best["id"],
                    blockers=best["detail"]["blockers"],
                    remaining=best["detail"]["hard"][:2],
                    next="Use revise_structure on this earlier base for a local repair, or select if eligible.",
                )
        if aliases:
            detail["glazing_aliases"] = aliases
        if held:
            detail["unbuilt_stairs"] = held
        if doc.get("pending_points"):
            detail["unbuilt_points"] = dict(
                ids=[r["id"] for r in doc["pending_points"]],
                support_search=point_leads(s.static, doc, self.seen, 4 * self.budget.factor),
                reason="Need two separated near views with depth on the column. No solid generated.",
                next="Inspect new RGB, revise points by complete ID record, or leave unresolved.",
            )
        record.update(id=v, base=base, seen=sorted(self.seen))
        checks = questions(record, s, self.asked, self.seen)
        detail["priority"] = checks
        offsets = face_offsets.suggest(s.static, doc, self.seen, base=v)
        if offsets:
            detail["face_offset_options"] = offsets
        result = dict(saved=v, base=base, review=detail, eligible=not detail["blockers"])
        preview = s.map(
            scene,
            record["levels"],
            [
                (x["a"], x["b"])
                for x in record["lines"]
                if x["length"] > 0.18 and x["kind"] == "unassigned"
            ],
        )
        evidence = [
            text(
                f"Version {v} actual plan. Pale coloured connected spaces. Review orange spans. Complete likely corners as inferred. Preserve real openings."
            ),
            image(preview),
        ]
        white = aerial(view)
        evidence.extend(
            [
                text(
                    "Same draft, actual low wall mesh. Door headers are above cut height. Check the full-height projections."
                ),
                image(white),
            ]
        )
        stair_views = preview_frames(s, doc, scene, self.seen)
        extra = priority_frames(detail) + stair_views
        # A visible aperture is not evidence of glazing. Deliver close RGB to
        # the author, who must keep or change the interpretation explicitly.
        extra.extend(
            i
            for row in getattr(view, "network", {}).get("views", ())
            if row.get("blocked")
            for i in row["next_frames"]
        )
        extra.extend(
            i
            for row in detail.get("unbuilt_points", {}).get("support_search", ())
            for i in row["frames"]
        )
        extra.extend(
            i
            for row in getattr(view, "access_conflicts", ())
            for patch in row.get("passages_to_check", ())
            for i in patch.get("frames", ())
        )
        extra.extend(i for j in range(2) for q in checks for i in q["additional"][j : j + 1])
        extra.extend(i for i, _ in detail["depth"]["worst_frames"][:2])
        extra.extend(
            i
            for row in detail.get("condition_review", {}).get("candidates", ())
            for i in row.get("inspect_only", ())
        )
        unopened = [i for i in dict.fromkeys(extra) if i not in self.seen]
        # A rejected preview must not make any of its unsent images citable.
        projected_seen = self.seen.copy()
        new = _send_photos(s, unopened[: 4 * self.budget.factor], projected_seen, evidence)
        if stair_views:
            record["stair_views"] = [i for i in stair_views if i in projected_seen]
            detail["lower_step_evidence"] = record["stair_views"]
        result["new_frames"] = new
        result["review"] = _views(detail, projected_seen)
        for row in result["review"].get("condition_review", {}).get("candidates", ()):
            pending = row["inspect_only"]
            row["frames"].extend(i for i in pending if i in projected_seen)
            row["inspect_only"] = [i for i in pending if i not in projected_seen]
        used = list(
            dict.fromkeys(
                [i for i in extra if i in projected_seen]
                + [i for i, _ in detail["depth"]["worst_frames"] if i in projected_seen]
            )
        )
        for i in used[:3]:
            evidence.extend(
                [
                    text(
                        f"Structural projection v{v} / already opened RGB {i}. No furniture in render."
                    ),
                    image(view.preview(i)),
                ]
            )
        result["guidance"] = (
            "Resolve blockers using revise_structure before selection. Inspect suspect spans and keep real openings."
            if detail["blockers"]
            else "Compare the full boundary, supported openings and enclosure. Use revise_structure for improvements or select_structure if no supported change remains."
        )
        pack(result)
        dump(self.run / f"v{v}.json", scene)
        dump(self.run / f"structure_v{v}.json", doc)
        dump(self.run / f"review_v{v}.json", record)
        dump(self.run / f"boundary_v{v}.json", record["perimeter"])
        dump(self.run / f"whole_house_v{v}.json", record["whole"])
        (self.run / f"plan_v{v}.jpg").write_bytes(preview)
        (self.run / f"aerial_v{v}.jpg").write_bytes(white)
        record["scene"] = scene
        self.versions.append(record)
        self.rejected = None
        self.returned_drops.clear()
        media.extend(evidence)
        self.seen.update(new)
        return result

    def perform(self, name, args, media, available=None):
        if name not in self.schemas:
            raise ValueError("Use available native structure tools only")
        if name == "inspect_structure":
            return self.inspect(args, media, available)
        args, clipped = bounded_notes(args)
        bad = list(errors(args, self.schemas[name]["function"]["parameters"]))
        if bad:
            raise ValueError(" | ".join(bad[:24]))
        if name == "select_structure":
            i = args["version"]
            if i >= len(self.versions) or i not in self.reviewed:
                raise ValueError("Read that draft's review before choosing")
            if self.versions[i]["detail"]["blockers"]:
                raise ValueError("Resolve hard issues or choose an eligible version")
            self.decision = dict(args, by="model")
            if clipped:
                self.decision["shortened_comments"] = clipped
            return dict(selected=i)
        result = self.submit(name, args, media)
        if clipped:
            result["shortened_comments"] = clipped
        return result

    def _diagnostic(self, item, reason):
        # Keep the original reviewed geometry intact. No selection.json, scene.json
        # or export/ is written for a blocked or unreviewed parent.
        scene = compile_draft(item["doc"])
        if scene != item["scene"]:
            raise RuntimeError("Diagnostic geometry no longer reproducible")
        manifest = publish(self.path / "diagnostic", self.survey.scan, item)
        dump(
            self.run / "diagnostic.json",
            dict(
                status="diagnostic",
                scope="placement_only",
                selected=item["id"],
                reviewed=item["id"] in self.reviewed,
                blockers=item["detail"]["blockers"],
                hard=item["detail"]["hard"],
                reason=reason,
                history=[_concise(q) for q in self.versions],
                photos=sorted(self.seen),
                turns=self.turn,
                truncation_retries=self.retries,
            ),
        )
        return manifest

    def finish(self):
        if not self.versions:
            raise RuntimeError("No compiled structure draft")
        s = self.survey.scan
        publish(self.path / "initial", s, self.versions[0])
        if self.decision is None:
            opts = [r for r in self.versions if not r["detail"]["blockers"] and r["id"] in self.reviewed]
            if not opts:
                if self.allow_diagnostic:
                    return self._diagnostic(
                        diagnostic_shell.preferred(self.versions),
                        self.stop_reason or "no_eligible_shell",
                    )
                raise RuntimeError("No eligible structure; initial review preserved")
            # Only a reviewed model-authored geometry is eligible. Make fallback explicit.
            self.decision = dict(
                version=opts[-1]["id"], by="budget_fallback", unresolved=["model did not choose"]
            )
        sel = self.decision["version"]
        item = self.versions[sel]
        scene = compile_draft(item["doc"])
        if scene != item["scene"]:
            raise RuntimeError("Selected geometry no longer reproducible")
        again, _ = audit(self.survey, item["doc"], scene, set(item["seen"]))
        if again["detail"]["blockers"]:
            if self.allow_diagnostic:
                return self._diagnostic(dict(item, detail=again["detail"]), "failed_revalidation")
            raise RuntimeError("Failed full revalidation")
        history = [_concise(q) for q in self.versions]
        rec = dict(
            selected=sel,
            revisions=len(self.versions) - 1,
            decision=self.decision,
            history=history,
            photos=sorted(self.seen),
            turns=self.turn,
            truncation_retries=self.retries,
            status="provisional",
            scope="structure_only",
        )
        if self.stop_reason:
            rec["stop_reason"] = self.stop_reason
        dump(self.run / "selection.json", rec)
        dump(self.run / "scene.json", scene)
        dump(self.run / "boundary_selected.json", item["perimeter"])
        dump(self.run / "whole_house_selected.json", item["whole"])
        return publish(self.path / "export", s, item)

    def _inspection_budget(self, left):
        # Match the feedback and the actual tool list, including after a metered retry.
        if self.allow_diagnostic and not self.versions and left <= 2:
            return dict(
                inspection_turns=0,
                landmark_turns=0,
                next="Submit or repair the whole draft now. Use only citable_rgb. Keep uncertain spans pending.",
            )
        return structure_budget.remaining(self.trace, self.versions, self.budget)

    def run_model(self, complete):
        messages = self.opening()
        invalid = {}
        stalled = 0
        initial_drafts = self.budget.drafts
        policy = getattr(complete, "placement_policy", None)
        if policy:
            messages.append(
                dict(
                    role="user",
                    content=(
                        f"Structure phase has at most {turns_available(complete, self.budget.structure_turns)} "
                        "requests including selection and retries. Keep later placement time free. Prefer early "
                        "selection of a reviewed, connected shell with unresolved local detail explicitly recorded."
                    ),
                )
            )
        for turn in range(1, self.budget.structure_turns + 1):
            if not turns_available(complete, 1):
                if self.allow_diagnostic:
                    self.stop_reason = "structure_request_reserve"
                break
            self.turn = turn
            choices = ["inspect_structure"]
            if not self.versions:
                choices.append("draft_structure")
            if (self.versions or self.rejected) and len(self.versions) < self.budget.drafts:
                choices.append("revise_structure")
            if any(not r["detail"]["blockers"] for r in self.versions):
                choices.append("select_structure")
            left = turns_available(complete, self.budget.structure_turns - turn + 1)
            budget = self._inspection_budget(left)
            if self.allow_diagnostic and turn == 1 and left <= 2 and budget:
                messages.append(dict(role="user", content=budget["next"]))
            offered = structure_budget.tools(
                self.schemas,
                choices,
                budget,
                saved=len(self.versions),
                rejected=self.rejected is not None,
            )
            choices = [t["function"]["name"] for t in offered]
            events = getattr(complete, "events", None)
            previous_event = events[-1] if isinstance(events, list) and events else None
            if not self.allow_diagnostic:
                self.reviewed.update(range(len(self.versions)))
            try:
                calls = complete(messages, offered)
            except Exception as exc:
                if self.allow_diagnostic and self.versions:
                    self.stop_reason = diagnostic_shell.interruption(exc, complete, previous_event)
                    if not self.stop_reason:
                        raise
                    reason = self.stop_reason
                elif isinstance(exc, TruncationLimit) and any(
                    not r["detail"]["blockers"] for r in self.versions
                ):
                    reason = "truncated_twice"
                else:
                    raise
                self.trace.append(
                    dict(turn=self.turn, tool="output_recovery", accepted=False, error=reason)
                )
                dump(self.run / "trace.json", self.trace)
                break
            if not calls:
                reason = getattr(calls, "receipt", {}).get("output_error", "empty")
                if self.retries >= 2:
                    if self.allow_diagnostic:
                        self.stop_reason = "invalid_output_limit"
                    break
                self.retries += 1
                self.trace.append(
                    dict(turn=self.turn, tool="output_recovery", accepted=False, error=reason)
                )
                dump(self.run / "trace.json", self.trace)
                messages.append(
                    dict(
                        role="user",
                        content=[
                            text(
                                f"Output discarded ({reason}). No edits applied. Send one compact native tool call only."
                            )
                        ],
                    )
                )
                continue
            if self.allow_diagnostic:
                # An interrupted envelope must not turn the last unseen draft into an eligible one.
                self.reviewed.update(range(len(self.versions)))
            messages.append(assistant_turn(calls))
            edited = False
            snapshot = set(self.seen)
            schema = self.schemas["inspect_structure"]["function"]["parameters"]
            results = {}
            for call_idx in self.inspection.photo_order(calls, snapshot, schema, self.survey):
                call = calls[call_idx]
                media = []
                func = call["function"]
                name = func["name"]
                row = dict(turn=self.turn, tool=name, accepted=False)
                try:
                    args = json.loads(func["arguments"])
                    if (
                        name == "inspect_structure"
                        and isinstance(args, dict)
                        and (args.get("regions") or args.get("pixels"))
                    ):
                        row["landmarks"] = True
                    if self.decision or edited:
                        raise ValueError("Read the updated version before another call")
                    if self.seen != snapshot and name != "inspect_structure":
                        raise ValueError("Review newly opened images on the next turn first")
                    if name not in choices:
                        raise ValueError(f"Use one of {choices}")
                    held = []
                    if (
                        name == "inspect_structure"
                        and budget
                        and not budget["landmark_turns"]
                        and row.get("landmarks")
                    ):
                        held = [k for k in ("pixels", "regions") if args.get(k)]
                        args = {k: v for k, v in args.items() if k not in held}
                    # The document cache covers valid patches after inheritance. Keep
                    # protocol errors separate, including malformed queries before a patch.
                    previous = self.rejected
                    fingerprint = hashlib.sha256(
                        json.dumps(
                            [name, args, len(self.versions), sorted(self.seen), previous], sort_keys=True
                        ).encode()
                    ).hexdigest()
                    if fingerprint in invalid:
                        raise ValueError("Unchanged invalid request. " + invalid[fingerprint])
                    try:
                        reply = self.perform(name, args, media, snapshot)
                        if held:
                            reply["deferred_until_draft"] = row["deferred_until_draft"] = held
                    except ValueError as exc:
                        if self.rejected is previous:
                            invalid[fingerprint] = str(exc)[:350]
                        raise
                    row.update(
                        accepted="error" not in reply,
                        version=reply.get("saved", reply.get("selected")),
                        opened=reply.get("opened", reply.get("new_frames", [])),
                    )
                    if name == "inspect_structure":
                        row.update(
                            new_samples=len(reply["measurements"]) - reply.get("cached_points", 0),
                            **{
                                k: reply[k]
                                for k in (
                                    "error",
                                    "invalid_entries",
                                    "depth_support",
                                    "deferred_ranges_inclusive",
                                    "depth_groups",
                                    "cached_points",
                                    "previously_returned",
                                    "deferred",
                                )
                                if reply.get(k)
                            },
                        )
                    edited = name != "inspect_structure"
                except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
                    err = f"{type(exc).__name__}: {str(exc)[:1850]}"
                    row.update(error=err)
                    reply = dict(
                        error=err,
                        returned=self.rejected is not None,
                        next="revise_structure(returned:true) patches the returned draft. Drop replaced edge IDs explicitly."
                        if self.rejected
                        else f"Use revise_structure with saved base 0..{len(self.versions) - 1}. No rejected edit was retained."
                        if name == "revise_structure" and 0 < len(self.versions) < self.budget.drafts
                        else "Fix listed fields, keep stable IDs and use an available tool",
                    )
                    if self.rejected:
                        rejected, _ = self.rejected
                        reply["returned_edge_ids"] = [e["id"] for e in rejected["edges"]]
                        reply["returned_base"] = self.rejected[1]
                        if not self.versions:
                            reply["rewrite"] = "Use draft_structure for a full replacement."
                        missing = sorted(_citations(rejected) - self.seen)
                        if missing:
                            spare = self.budget.photos - len(self.seen)
                            available = [i for i in missing if i < self.survey.scan.n]
                            batch = structure_budget.photo_batch(self.budget)
                            if plan := available[: max(0, min(batch, spare))]:
                                reply["suggested_tool"] = dict(name="inspect_structure", frames=plan)
                            reply["unopened_refs"] = len(missing)
                            if plan:
                                reply["next"] = (
                                    "Inspect and verify missing views or revise citations. "
                                    "Keep uncertain spans unresolved."
                                )
                            else:
                                reason = (
                                    "Photo budget exhausted" if spare <= 0 else "Frames out of range"
                                )
                                reply["next"] = (
                                    f"{reason}. Use revise_structure(returned:true) with verified "
                                    "citable_rgb only. Keep unsupported spans unresolved."
                                )
                results[call_idx] = row, reply, media
            if self.allow_diagnostic and self.versions:
                stalled = 0 if diagnostic_shell.advanced(results.values()) else stalled + 1
            # Scheduling affects photo allocation only. Keep tool IDs, replies,
            # trace rows and their calibrated images in the requested order.
            media = []
            left = turns_available(complete, self.budget.structure_turns - self.turn)
            for call_idx, call in enumerate(calls):
                row, reply, attachments = results[call_idx]
                media.extend(attachments)
                self.trace.append(row)
                if self.allow_diagnostic and not self.versions and "suggested_tool" in reply:
                    remaining = self._inspection_budget(left)
                    if not remaining["inspection_turns"]:
                        del reply["suggested_tool"]
                        reply["next"] = remaining["next"]
                # A response may batch independent read calls. Only the final tool
                # message carries the full up-to-date ledger and reviewed history.
                if call_idx == len(calls) - 1:
                    if (
                        len(self.versions) == initial_drafts == self.budget.drafts
                        and policy is not None
                        and turns_available(complete, self.budget.structure_turns - self.turn) >= 2
                        and self.versions[-1]["detail"]["blockers"] == 1
                        and all(r["detail"]["blockers"] for r in self.versions)
                        and any(r["detail"]["blockers"] > 1 for r in self.versions[:-1])
                    ):
                        # One last local repair, never an extension of the request ceiling.
                        self.budget = replace(self.budget, drafts=initial_drafts + 1)
                        for schema in specs(self.budget):
                            if schema["function"]["name"] in {"revise_structure", "select_structure"}:
                                self.schemas[schema["function"]["name"]] = schema
                        reply["repair_slot"] = (
                            "One local repair left. Fix the sole blocker, then select."
                        )
                    if not self.versions:
                        reply["before_draft"] = self._inspection_budget(left)
                    if stalled:
                        reply["stalled_turns"] = stalled
                        reply["placement_reserve"] = (
                            "Inspect new evidence, revise or select an eligible structure. "
                            f"After {diagnostic_shell.STALL_TURNS} consecutive turns without progress, "
                            "hand off to placement. Blocked structures stay diagnostic."
                        )
                    reply.update(
                        citable_rgb=sorted(self.seen),
                        remaining_turns=left,
                        remaining_images=self.budget.photos - len(self.seen),
                        remaining_versions=self.budget.drafts - len(self.versions),
                        history=[_concise(r) for r in self.versions],
                    )
                messages.append(dict(role="tool", tool_call_id=call["id"], content=pack(reply)))
            dump(self.run / "trace.json", self.trace)
            if self.decision:
                break
            if stalled >= diagnostic_shell.STALL_TURNS:
                self.stop_reason = "stalled_structure"
                break
            if media:
                messages.append(dict(role="user", content=media))
            if (
                len(self.versions) == self.budget.drafts
                and "select_structure" not in choices
                and all(r["detail"]["blockers"] for r in self.versions)
            ):
                if self.allow_diagnostic:
                    self.stop_reason = "draft_limit"
                break
        else:
            if self.allow_diagnostic:
                self.stop_reason = "structure_turn_limit"
        return self.finish()


def run_structure(scan, output, complete):
    """The scan and output are disjoint. Neither selection nor reference assets enter the model input."""
    target = Path(output)
    if target.exists():
        raise ValueError("Use a fresh output directory")
    return Session(Survey(Scan(Path(scan), normalize_ground=True)), target).run_model(complete)
