"""Fit confirmed overhead returns, retaining the wall above any new host opening."""

from copy import deepcopy

import numpy as np

from ..portals import _intersects
from ..section import aperture, prepare
from . import vertical_review as vr
from .audit import Projection
from .boundary_exchange import guarded_shell
from .hybrid_evidence import separated_pair
from .structure_local import compile_reviewed, segment
from .structure_review import _physical
from .surface_delta import compare_views, protect_surface
from .windows import _overlaps


def _measure(scan, strip):
    ticks, pts = vr._grid(strip)
    state = vr._observe(scan, pts, np.full(len(pts), 1 - strip.u))
    flags = (vr._HIT, vr._CLEAR, vr._FORE, vr._VERTICAL, vr._FLAT, vr._LIGHT, vr._DARK)
    return ticks, pts, state, [vr._paired(scan, state, flag) for flag in flags]


def _match(scan, doc, graph, q):
    """Reproduce just the voted section. V-numbers are unstable after a structural edit."""
    if (
        q.get("kind") != "upper_surface"
        or q.get("axis") not in ("x", "y")
        or "lintel" not in q.get("options", [])
        or q.get("origin") not in ("solid", "run", "return")
        or (q["origin"] == "solid") != (q.get("edge_id") is not None)
    ):
        return None
    u = int(q["axis"] == "y")
    strip = vr._Strip(u, q["at"], q["face"], tuple(q["context_span"]), q["origin"])
    a, b = strip.ends
    if not 0.45 <= b - a <= 100 or abs(strip.at - strip.face) > 0.06 + 1e-6:
        return None
    if graph is None:
        # Older replays may lack the source graph. Still reject a newly occupied
        # span, including a virtual transfer or an existing opening on this axis.
        start, end = segment(u, strip.at, strip.ends)
        graph = dict(runs=[dict(axis=q["axis"], a=start, b=end, observed_face=strip.face)])
    # Take the height from the current host, never from an earlier ranked question.
    strip = next(
        (
            r
            for r in vr._strips(doc, graph)
            if r.edge == q.get("edge_id")
            and (r.u, r.at, r.face, r.ends) == (u, strip.at, strip.face, strip.ends)
        ),
        None,
    )
    if strip is None:
        return None
    ticks, pts, state, paired = _measure(scan, strip)
    for test in vr._tests(strip, paired):
        if test[0] != q["kind"]:
            continue
        current = vr._question(scan, strip, ticks, pts, state, paired, test)
        if current and all(current[k] == q.get(k) for k in ("trigger", "span", "z", "frames")):
            return strip
    return None


def _supports(doc, scene, strip, q):
    """Look at solid fragments after cutting holes and joining corners. Never move a host."""
    kinds = {e["id"]: e["kind"] for e in doc["edges"]}
    u, n = strip.u, 1 - strip.u
    lo, hi = q["span"]
    bottom, top = q["z"]
    a, b = segment(u, strip.at, [lo, hi])
    envelope = [*a, bottom, *b, top]
    envelope[n] -= 0.06
    envelope[n + 3] += 0.06
    result = []
    for side, sign in enumerate((-1, 1)):
        candidates = []
        for group in scene["objects"]:
            if group["role"] != "wall" or group["id"] not in kinds:
                continue
            for box in group["boxes"]:
                face = box[u + (0 if side else 3)]
                gap = sign * (face - q["span"][side])
                # One survey column of tolerance at a transverse return or rounded seam.
                if gap < -0.10 or sign * (face - strip.ends[side]) > 0.10:
                    continue
                width = min(box[n + 3], envelope[n + 3]) - max(box[n], envelope[n])
                if width < -0.10:
                    continue
                issues = []
                if kinds[group["id"]] != "wall" or box[2] > 1e-6:
                    issues.append("no_solid_jamb")
                if width < 0.02 - 1e-6:
                    issues.append("lateral_miss")
                if _overlaps(envelope, box, 2) < 0.02 - 1e-6:
                    issues.append("height_miss")
                candidates.append(
                    dict(
                        host=group["id"],
                        face=round(face, 6),
                        gap_m=round(gap, 4),
                        width_m=round(width, 4),
                        top_m=box[5],
                        issues=issues,
                    )
                )
        result.append(
            min(candidates, key=lambda r: (bool(r["issues"]), abs(r["gap_m"]), r["host"]), default=None)
        )
    return result


def _evidence(scan, strip, span, z):
    """Unknown depths or a ceiling alone cannot justify extending the measured member."""
    probe = vr._Strip(strip.u, strip.at, strip.face, span, strip.origin)
    _, _, _, (hit, clear, _, vertical, *_) = _measure(scan, probe)
    band = (vr._Z >= z[0]) & (vr._Z <= z[1])
    solid = (hit & ~clear & vertical & band).any(1)
    return dict(
        span=span,
        columns=len(solid),
        supported=int(solid.sum()),
        through=int((clear & band).any(1).sum()),
    )


def _opening_spans(scene, strip, measured):
    """Bound proposals to the verified strip and one physical host fragment."""
    yield "observed", list(measured)
    u = strip.u
    for group in scene["objects"]:
        if group["id"] != strip.edge:
            continue
        for box in group["boxes"]:
            if box[2] > 0 or box[5] < strip.top - 1e-6:
                continue
            lo, hi = max(strip.ends[0], box[u]), min(strip.ends[1], box[u + 3])
            if lo > measured[0] or hi < measured[1]:
                continue
            # A second proposal may reach the inner jambs of this fragment if
            # at least half its width was voted on. Recheck every added column.
            if hi - lo <= 2 * (measured[1] - measured[0]) and hi - lo > measured[1] - measured[0] + 1e-6:
                yield "jambs", [lo, hi]
            return


def _opening_profile(scan, strip, span, q):
    """Re-measure both bands. Unobserved space or a low cabinet cannot prove clearance."""
    probe = vr._Strip(strip.u, strip.at, strip.face, span, strip.origin)
    _, _, state, (hit, clear, _, vertical, *_) = _measure(scan, probe)
    lower = vr._Z < 1.8
    upper = (vr._Z >= q["z"][0]) & (vr._Z <= q["z"][1])
    upright = (hit & ~clear & vertical & upper).any(1)
    through = clear & ~hit
    free = ((through & lower).sum(1) >= 3) & ((through & (vr._Z < 1)).sum(1) >= 2)
    # Confirm the actual pair that carried the label also sees through below.
    cited = state[q["frames"]].reshape(2, len(free), -1)
    both = ((cited & vr._CLEAR) != 0).all(0) & through & lower
    return dict(
        columns=len(free),
        supported=int(upright.sum()),
        clear=int(free.sum()),
        through=int((clear & upper).any(1).sum()),
        solid_below=int((hit & (vr._Z < q["z"][0])).any(1).sum()),
        cited_clear=int(both.sum()),
    )


def _check_geometry(survey, doc, proposed, shell, trial, record, *, opening):
    """A clear line of sight to unmodelled space earns no matching evidence."""
    reasons = record["reasons"]
    try:
        guarded_shell(survey, doc, proposed)
    except ValueError as exc:
        reasons.append("shell_guard")
        record["guard"] = str(exc)
    scan = survey.static
    delta = compare_views(Projection(scan, shell, None), Projection(scan, trial, None))
    record["rays"] = delta
    names = dict(measured_surface_lost="lost_depth_matches", new_early_occlusion="new_early_hits")
    if opening and delta["early_to_blank"] > delta["early_to_match"]:
        names["occlusion_to_blank"] = "mostly_unmodelled_background"
    reasons.extend(names.get(reason, reason) for reason in protect_surface(delta))
    field = "early_to_match" if opening else "gained"
    minimum = max(32, round(64 * scan.width * scan.height / (480 * 270)))
    frames = [r["frame"] for r in delta["by_frame"] if r[field] >= minimum]
    record["recovery_pair"] = separated_pair(frames, scan.eyes, vr._BASELINE)
    if not record["recovery_pair"]:
        reasons.append("missing_paired_gain")


def _host_opening(survey, doc, shell, scene, strip, q, case):
    """Trial sibling apertures against one parent. The retained host owns the head."""
    variants = case["variants"] = []
    case.update(
        host=strip.edge,
        observed_span=q["span"],
        observed_z=q["z"],
        frames=q["frames"],
        storey=doc.get("height", 2.7),
    )
    # Heights are sample centres. Retain the lower half of the first solid cell.
    bottom = round(float(q["z"][0] - (vr._Z[1] - vr._Z[0]) / 2), 6)
    if bottom < 1.8 or bottom + 0.02 > min(strip.top, case["storey"]):
        case["reasons"].append("outside_storey")
        return doc
    accepted = []
    for kind, span in _opening_spans(scene, strip, q["span"]):
        hole = dict(kind="passage", span=span, top=bottom, frames=q["frames"])
        proposed = deepcopy(doc)
        host = next(e for e in proposed["edges"] if e["id"] == strip.edge)
        host.setdefault("holes", []).append(hole)
        reasons = []
        row = dict(kind=kind, trial=hole, reasons=reasons, status="rejected")
        variants.append(row)
        try:
            trial = compile_reviewed(proposed)
            ready = prepare(trial)
        except ValueError as exc:
            row["error"] = str(exc)
            reasons.append("invalid_trial")
            continue
        row["components"] = [_physical(scene)["components"], _physical(ready)["components"]]
        # Re-check jambs on the actual cut mesh and disallow compiler-clipped apertures.
        supports = row["supports"] = _supports(proposed, ready, strip, dict(q, span=span))
        if any(not s or s["issues"] or abs(s["gap_m"]) > 1e-5 for s in supports):
            reasons.append("unsupported_end")
        u = strip.u
        if not any(
            o.get("wall") == strip.edge
            and o["kind"] == "passage"
            and abs(o["center"][u] - sum(span) / 2) < 1e-6
            and abs(o["width"] - (span[1] - span[0])) < 1e-6
            for o in trial["openings"]
        ):
            reasons.append("clipped_aperture")
        profile = row["evidence"] = _opening_profile(survey.static, strip, span, q)
        if profile["supported"] < profile["columns"] or profile["through"]:
            reasons.append("unsupported_upper_band")
        if profile["clear"] < profile["columns"] or profile["solid_below"] or profile["cited_clear"] < 2:
            reasons.append("unverified_clearance")
        _check_geometry(survey, doc, proposed, shell, trial, row, opening=True)
        if not reasons:
            row["status"] = "alternate"
            accepted.append((row, proposed))
    if not accepted:
        case["reasons"] = sorted({why for r in variants for why in r["reasons"]})
        return doc
    winner, proposed = min(
        accepted, key=lambda x: (x[0]["rays"]["early_to_blank"], -x[0]["rays"]["early_to_match"])
    )
    # The enclosing run may still reject an accepted local proposal.
    winner["status"] = "selected"
    case.update(
        status="applied",
        trial=winner["trial"],
        supports=winner["supports"],
        components=winner["components"],
    )
    return proposed


def _trial(survey, doc, graph, q, case):
    strip = _match(survey.static, doc, graph, q)
    reasons = case["reasons"]
    if strip is None:
        reasons.append("stale_or_unverified_section")
        return doc
    shell = compile_reviewed(doc)
    scene = prepare(shell)
    if strip.edge:
        return _host_opening(survey, doc, shell, scene, strip, q, case)
    supports = case["supports"] = _supports(doc, scene, strip, q)
    bottom, top = q["z"][0], min(q["z"][1], doc.get("height", 2.7))
    case.update(
        observed_span=q["span"], observed_z=q["z"], frames=q["frames"], storey=doc.get("height", 2.7)
    )
    for side, support in zip(("start", "end"), supports, strict=True):
        if not support or support["issues"]:
            reasons.append("unsupported_" + side)
    # Report both continuations even if the nearest jamb is too low. Out-of-storey
    # observations stay diagnostic and are never projected down onto a wall.
    ends = [s["face"] if s else x for s, x in zip(supports, q["span"], strict=True)]
    z = q["z"] if top < bottom + 0.02 else [bottom, top]
    evidence = case["evidence"] = []
    for left, right in ((ends[0], q["span"][0]), tuple(q["span"]), (q["span"][1], ends[1])):
        if right - left > 1e-6:
            evidence.append(_evidence(survey.static, strip, [left, right], z))
    if top < bottom + 0.02:
        reasons.append("outside_storey")
        return doc
    # A missing jamb still yields a diagnostic trial of the observed span only.
    span = list(q["span"]) if reasons else ends
    if any(r["supported"] != r["columns"] for r in evidence):
        reasons.append("unsupported_columns")
    if any(r["through"] for r in evidence):
        reasons.append("paired_through_rays")

    a, b = segment(strip.u, strip.at, span)
    member = dict(id="head_" + q["id"], a=a, b=b, bottom=bottom, height=top, frames=q["frames"])
    proposed = deepcopy(doc)
    proposed.setdefault("lintels", []).append(member)
    trial = compile_reviewed(proposed)
    box = next(g["boxes"][0] for g in trial["objects"] if g["id"] == member["id"])
    case.update(
        trial=member,
        components=[_physical(scene)["components"], _physical(prepare(trial))["components"]],
    )
    if any(_intersects(box, aperture(o)) for o in shell["openings"]):
        reasons.append("opening_conflict")
    if any(_intersects(box, b) for g in scene["objects"] for b in g["boxes"]):
        reasons.append("solid_conflict")
    # The same complete guard as a requested structural revision, including room IDs,
    # camera paths, lost surfaces, local occlusion, reservations and cut openings.
    _check_geometry(survey, doc, proposed, shell, trial, case, opening=False)
    if reasons:
        return doc
    case["status"] = "applied"
    return proposed


def fit_lintels(survey, doc, sections, graph=None):
    """Trial each answered lintel once. Return a fresh document and a JSON audit."""
    current = deepcopy(doc)
    sections = deepcopy(sections or {})
    votes = sections.get("decisions", [])
    cases = []
    for vote in votes:
        if vote.get("status") != "answered" or vote.get("choice") != "lintel":
            continue
        key = vote.get("id")
        case = dict(id=key, status="pending", reasons=[])
        cases.append(case)
        matches = [q for q in sections.get("questions", []) if q.get("id") == key]
        if (
            not isinstance(key, str)
            or not key
            or len(matches) != 1
            or sum(d.get("id") == key for d in votes) != 1
        ):
            case["reasons"].append("ambiguous_vote")
            continue
        if any(row["id"] == "head_" + key for row in current.get("lintels", [])):
            case["reasons"].append("existing_member_id")
            continue
        try:
            current = _trial(survey, current, graph, matches[0], case)
        except (KeyError, ValueError, TypeError) as exc:
            case["reasons"].append("invalid_trial")
            case["error"] = str(exc)
    count = sum(c["status"] == "applied" for c in cases)
    return current, dict(confirmed=len(cases), applied=count, pending=len(cases) - count, cases=cases)
