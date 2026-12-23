"""Fill only an explicitly identified turning stair after the wall network has settled."""

from copy import deepcopy
from io import BytesIO
from itertools import combinations

import numpy as np
from PIL import Image

from .riser_fit import measured_run
from .riser_trim import trim
from .structure_conflicts import _oblique
from .structure_local import compile_reviewed
from .structure_review import audit
from .surface_delta import compare_views, protect_surface

MAX_SUPPLEMENTS = 8
MAX_PAIRS = 4


def grounded(front, floors):
    t = np.linspace(0, 1, 21)[:, None]
    xy = np.array(front["a"]) * (1 - t) + np.array(front["b"]) * t
    supported = np.zeros(len(t), bool)
    for rect in floors:
        supported |= ((xy >= rect[:2]) & (xy <= rect[2:])).all(1)
    return float(np.mean(supported)) >= 0.90


def riser_color(scan, run):
    """One vote per visible riser per view. Exclude edges, landings and neighboring walls."""
    samples = {}
    for i in run["frames"]:
        mask = scan.valid[i] & (scan.z[i] > 0.25) & (scan.z[i] <= 4.0)
        if getattr(scan, "dynamic", None) is not None:
            mask &= ~scan.dynamic[i].astype(bool)
        y, x = np.nonzero(mask)
        p = scan._world(i, x, y)
        rgb = None
        votes = []
        base = run["floor"]
        for edge in run["fronts"][:-1]:
            h = edge["z"] - base
            if i in edge["frames"]:
                a, b = np.array([edge["a"], edge["b"]])
                width = np.linalg.norm(b - a)
                u = (b - a) / width
                rel = p[:, :2] - a
                side = rel @ u / width
                hits = (
                    (side > 0.15)
                    & (side < 0.85)
                    & (p[:, 2] > base + 0.2 * h)
                    & (p[:, 2] < base + 0.8 * h)
                    & (np.abs(rel @ np.array([-u[1], u[0]])) < 0.035)
                )
                if hits.sum() >= 32:
                    if rgb is None:
                        with Image.open(BytesIO(scan.photo(i)[1])) as src:
                            rgb = np.array(src.convert("RGB"))
                    votes.append(np.median(rgb[y[hits], x[hits]], axis=0))
            base = edge["z"]
        if len(votes) >= 2:
            samples[i] = np.median(votes, axis=0)
    if len(samples) < 2:
        return None
    mid = np.median(list(samples.values()), axis=0)
    keep = [i for i in samples if max(abs(samples[i] - mid)) <= 28]
    if not any(np.linalg.norm(scan.eyes[i] - scan.eyes[j]) >= 0.18 for i, j in combinations(keep, 2)):
        return None
    color = np.rint(np.median([samples[i] for i in keep], axis=0)).astype("u1")
    return dict(rgb="#" + color.tobytes().hex().upper(), frames=keep)


def _supplement_pairs(scan, frames, rgb, extra, seen, partial):
    """Rank bounded pairs inside this flight. A supplementary view can pair with an original."""
    if len(extra) < 2 or len(frames) + 2 > 24:  # measured_run's camera limit
        return []
    ranked = []
    for a, b in combinations(extra, 2):
        ids = [*sorted(rgb), a, b]
        eyes = scan.eyes[ids]
        distance = np.linalg.norm(eyes[:, None] - eyes, axis=2)
        separated = {i for i, ok in zip(ids, (distance >= 0.18).any(1), strict=True) if ok}
        if a not in separated or b not in separated or len(rgb & separated) < 2:
            continue
        # Prefer already delivered cameras, then complementary single fits that
        # found real steps before wall clearance or citation checks failed.
        rank = (
            int(a not in seen) + int(b not in seen),
            -sum(i in partial for i in (a, b)),
            -sum(partial.get(i, 0) for i in (a, b)),
            -float(distance.max()),
            a,
            b,
        )
        ranked.append((rank, (a, b)))
    return [pair for _, pair in sorted(ranked)[:MAX_PAIRS]]


def _proposal(survey, area, seen, doc, scene, *, preview=True):
    uid = area["id"]
    frames = sorted(set(area["frames"]))
    scan = survey.static
    if len(frames) < 2 or not set(frames).issubset(seen) or min(frames) < 0 or max(frames) >= scan.n:
        return None
    hint = _oblique(scan, frames, 0.0)
    if not hint:
        return None
    lo, hi = np.asarray(area["rect"]).reshape(2, 2)
    mid = hint["first_visible_xy"]
    if not ((lo <= mid) & (hi >= mid)).all():
        return None
    rgb = set(frames) & set(hint["shared"])
    if len(rgb) < 2:
        return None
    # A supplementary depth camera is not a semantic citation. Never add it to seen.
    available = {i for i in hint["shared"] if 0 <= i < scan.n and (preview or i in seen)}
    extra = sorted(available - set(frames), key=lambda i: (i not in seen, i))[:MAX_SUPPLEMENTS]
    partial = {}

    def extensions():
        yield ()
        for i in extra:
            yield (i,)
        yield from _supplement_pairs(scan, frames, rgb, extra, seen, partial)

    for supplement in extensions():
        extended = sorted([*frames, *supplement])
        fit = measured_run(scan, dict(hint, frames=extended))
        if not fit:
            continue
        if len(supplement) == 1 and supplement[0] in fit["frames"]:
            partial[supplement[0]] = len(fit["fronts"])
        if len(supplement) == 2 and not set(supplement).issubset(fit["frames"]):
            continue
        change = trim(fit, scene)
        if not change:
            continue
        run = change["run"]
        refs = sorted(rgb & set(run["frames"]))
        if (
            len(refs) < 2
            or not any(
                np.linalg.norm(scan.eyes[i] - scan.eyes[j]) >= 0.18
                for i, j in combinations(run["frames"], 2)
            )
            or not grounded(run["fronts"][0], doc["floors"])
        ):
            continue
        return dict(
            id=uid,
            rgb=refs,
            supporting_views=sorted(set(run["frames"]) - set(frames)),
            upper_unresolved=True,
            **change,
        )
    return None


def preview_frames(survey, doc, scene, seen):
    """Return support IDs, never open photos. Callers enforce their own existing RGB budget."""
    result = []
    for r in doc.get("reserve", []):
        if r.get("kind") == "turning_stair":
            fit = _proposal(survey, r, seen, doc, scene)
            if fit:
                result.extend(fit["supporting_views"])
    return list(dict.fromkeys(result))


def complete_stairs(survey, doc, scene, seen):
    """No wall cuts, no implicit replacement of a straight proposal and no guessed upper flight."""
    trials = []
    for area in doc.get("reserve", []):
        if area.get("kind") != "turning_stair":
            continue
        uid = area["id"]
        trial = dict(id=uid, status="pending")
        trials.append(trial)
        if (
            any(g["id"] == uid for g in scene["objects"])
            or sum(r["id"] == uid for r in doc["reserve"]) != 1
        ):
            trial["reason"] = "ambiguous_or_built"
            continue
        fit = _proposal(survey, area, seen, doc, scene, preview=False)
        if not fit:
            trial["reason"] = "insufficient_supported_treads"
            continue
        if not set(fit["supporting_views"]).issubset(seen):
            trial.update(reason="awaiting_rgb", additional=fit["supporting_views"])
            continue
        sample = riser_color(survey.static, fit["run"])
        if sample:
            fit["run"]["finish"] = sample
        parent, old = audit(survey, doc, scene, seen)
        candidate = deepcopy(doc)
        candidate.setdefault("measured_stairs", []).append(fit)
        try:
            shell = compile_reviewed(candidate)
            current, new = audit(survey, candidate, shell, seen)
        except ValueError as e:
            trial["reason"] = str(e)[:200]
            continue
        before, after = parent["detail"], current["detail"]
        trial.update(fit=fit, blocking=after["blockers"])
        if (
            before["blockers"]
            or after["blockers"]
            or any(before[k] != after[k] for k in ("spaces", "regions", "physical", "unplaced"))
        ):
            trial["reason"] = "physical_or_topology_conflict"
            continue
        d = trial["delta"] = compare_views(old, new)
        if not d["gained"] or d["lost"] or protect_surface(d):
            trial["reason"] = "unresolved_surface_change"
            continue
        trial["status"] = "applied"
        doc, scene = candidate, shell
    return doc, scene, trials
