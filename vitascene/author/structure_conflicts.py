"""Read-only spatial probes for structural conflicts. Never cut or move an edge here."""

from copy import copy

import numpy as np

from ..stairs import stair_profile
from .scene_budget import DEFAULT
from .structure_budget import geometry_limits


def through_runs(graph):
    """Expose long free-ray bands in the first view, even on runs without a path crossing."""
    rows = [
        [r["id"], *band["span"]]
        for r in graph["runs"]
        for band in r.get("segments", ())
        if band["kind"] == "through" and band["span"][1] - band["span"][0] >= 0.45
    ]
    return sorted(rows, key=lambda q: q[1] - q[2])[:24]


def path_conflicts(survey, doc, issues):
    """Measure along the intersected wall itself, separately from any neighbouring guide."""
    table = {e["id"]: e for e in doc["edges"]}
    result = []
    used = set()
    for issue in issues:
        if issue.get("reason") != "track" or "xyz" not in issue:
            continue
        key = issue["key"].partition("/")[0]
        edge = table.get(key)
        if not edge or edge["kind"] not in ("wall", "low", "passage", "glass"):
            continue
        hit = issue["xyz"]
        a, b = edge["a"], edge["b"]
        u = int(abs(b[1] - a[1]) > abs(b[0] - a[0]))
        if (key, round(hit[u], 2)) in used or abs(a[u] - b[u]) > 100:
            continue
        used.add((key, round(hit[u], 2)))
        measured = survey.witnesses(a, b)
        # A through vote at one height alone never gives an opening width or a clear head.
        spans = [s for s in measured["unobstructed"] if s[0] <= hit[u] <= s[1]]
        row = dict(
            edge=key,
            along="xy"[u],
            hit_xyz=hit,
            along_m=hit[u],
            frames=issue["frames"][:2],
            through_m=spans,
            upper_m=measured["upper"][:4],
            supported_m=measured["strong"][:4],
            action="revise_structure: verify the path in RGB. Refit the wall or split around the "
            "observed passage. Preserve supported sides, headers and existing openings. "
            "Free rays alone do not determine a door, width or height.",
        )
        result.append(row)
        if len(result) >= 3:
            break
    return result


def _local_flights(scan, seed, cited, floor):
    """Look around the cited camera, not just the potentially misplaced flight."""
    pose = scan.poses[seed]
    distances = np.linalg.norm(scan.eyes - scan.eyes[seed], axis=1)
    near = (distances <= 1.25) & (scan.poses[:, :3, 2] @ pose[:3, 2] > 0.2)
    ids = np.flatnonzero(near)
    if len(ids) < 2:
        return []
    if len(ids) > 24:
        ids = np.unique([seed, *ids[np.linspace(0, len(ids) - 1, 23, dtype=int)]])
    local = copy(scan)
    local.n = len(ids)
    local.z, local.valid, local.K = scan.z[ids], scan.valid[ids], scan.K[ids]
    center = pose[:2, 3] + pose[:2, 2]
    found = []
    for angle in (0, 15, 25, 35, 45, 55, 65, 75):
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        local.poses = scan.poses[ids]
        local.poses[:, :3] = rotation @ local.poses[:, :3]
        local.eyes = local.poses[:, :3, 3]
        xy = rotation[:2, :2] @ center
        bounds = [*(xy - 2), floor - 0.10, *(xy + 2), floor + 2.4]
        profile = stair_profile(local, bounds, include_views=True)
        if not profile["reliable"]:
            continue
        run = profile["flights"][0]
        shared = ids[run["witness_frames"]].tolist()
        if not cited.intersection(shared):
            continue
        levels = run["face_position_height_m"]
        if not floor < levels[0][1] <= floor + 0.35:
            continue
        axis = int(run["ascent"][1] == "Y")
        points = np.array([[v[0], t] for v in levels for t in run["transverse_m"]])
        world = points[:, [axis, 1 - axis]] @ rotation[:2, :2]
        vector = rotation[axis, :2] * (1 if run["ascent"][0] == "+" else -1)
        found.append(
            dict(
                frames=ids[run["frames"]].tolist(),
                shared=shared,
                risers=run["risers"],
                rise_m=run["rise_m"],
                tread_m=run["tread_m"],
                ascent_xy=vector.round(3).tolist(),
                observed_rect=np.r_[world.min(0), world.max(0)].round(3).tolist(),
                first_visible_xy=world[:2].mean(0).round(3).tolist(),
                angle=angle,
            )
        )
        if angle == 0:
            break
    return found


def _oblique(scan, frames, floor):
    """Require separated cameras, consecutive rising faces and consistent oblique fits."""
    for seed in frames[:3]:
        fits = _local_flights(scan, seed, set(frames), floor)
        if any(x["angle"] == 0 for x in fits):
            return None
        oblique = [x for x in fits if 15 <= x["angle"] <= 75]
        for best in sorted(oblique, key=lambda x: (-x["risers"], -len(x["shared"]))):
            # At least four consecutive faces in the same separated views
            # already form a coherent flight. A shorter sequence needs a
            # second consistent fit in a neighbouring basis.
            if best["risers"] >= 4:
                return best
            for other in oblique:
                if (
                    other is best
                    or np.dot(best["ascent_xy"], other["ascent_xy"]) < 0.93
                    or abs(best["rise_m"] - other["rise_m"]) > 0.035
                    or np.linalg.norm(np.subtract(best["first_visible_xy"], other["first_visible_xy"]))
                    > 0.5
                ):
                    continue
                return best
    return None


def stair_conflicts(survey, doc, view, base=None):
    """A failed X/Y test alone neither proves a diagonal stair nor invalidates a real flight."""
    claimed = {f["id"]: f for f in doc.get("stairs", [])}
    if not claimed:
        return []
    cache = vars(survey).setdefault("_stair_witnesses", {})
    results = []
    previous = base["detail"] if base else {}
    history = {
        x["id"]: x for x in previous.get("oblique_stairs", []) + previous.get("unbuilt_stairs", [])
    }
    for assessment in view.stairs["items"]:
        uid = assessment["key"]
        if uid not in claimed or assessment["status"] == "confirmed":
            continue
        # Changing the cited cameras cannot erase a witnessed contradiction.
        hit = history.get(uid)
        if not hit:
            if assessment["status"] != "unverified":
                continue
            f = claimed[uid]
            refs = tuple(f.get("frames", ()))
            if not refs or not all(0 <= i < survey.static.n for i in refs):
                continue
            key = refs, f["start"][2]
            if key not in cache:
                cache[key] = _oblique(survey.static, *key)
            hit = cache[key]
        if hit:
            results.append(
                dict(
                    test="stair_geometry",
                    reason="oblique_risers",
                    id=uid,
                    **{
                        k: v
                        for k, v in hit.items()
                        if k not in ("angle", "shared", "test", "reason", "id", "action")
                    },
                    action="Inspect the shared RGB. Do not snap oblique risers to X/Y. "
                    f"Use revise_structure(defer_stairs=['{uid}']) to preserve its measured footprint "
                    "and references as explicitly unbuilt, or refit a verified straight flight.",
                )
            )
    return results


def defer_flights(base, doc, requested, seen, *, budget=DEFAULT):
    """Expand an explicit revision command on the new document, never on its parent."""
    old = base["detail"] if base else {}
    evidence = {r["id"]: r for r in old.get("oblique_stairs", []) + old.get("unbuilt_stairs", [])}
    if set(requested) - evidence.keys():
        raise ValueError("defer_stairs requires a reviewed oblique flight ID")
    active = {f["id"] for f in doc.get("stairs", [])} - set(requested)
    held = []
    for uid, conflict in evidence.items():
        if uid in active:
            continue
        rect, frames = conflict["observed_rect"], conflict["frames"]
        if uid in requested:
            missing = set(frames) - seen
            if missing:
                raise ValueError(f"Inspect stair frames {sorted(missing)} before deferring {uid}")
            doc["stairs"] = [f for f in doc.get("stairs", []) if f["id"] != uid]
            if not any(r["id"] == uid for r in doc.get("reserve", [])):
                doc.setdefault("reserve", []).append(dict(id=uid, rect=list(rect), frames=list(frames)))
            if not any(uid in note for note in doc.get("pending", [])):
                doc.setdefault("pending", []).append(f"{uid} observed oblique risers. Geometry unbuilt.")
        rows = [r for r in doc.get("reserve", []) if r["id"] == uid]
        if not (
            len(rows) == 1
            and set(frames).issubset(rows[0]["frames"])
            and np.all(np.asarray(rows[0]["rect"][:2]) <= np.asarray(rect[:2]) + 0.01)
            and np.all(np.asarray(rows[0]["rect"][2:]) >= np.asarray(rect[2:]) - 0.01)
            and any(uid in note for note in doc.get("pending", []))
        ):
            raise ValueError(
                f"Preserve {uid} via defer_stairs=['{uid}'] with its reserve {rect} and pending note"
            )
        held.append({k: v for k, v in conflict.items() if k not in ("test", "reason", "action")})
    limits = geometry_limits(budget)
    if (
        len(doc.get("pending", [])) > limits["pending"]
        or len(doc.get("reserve", [])) > limits["reserve"]
    ):
        raise ValueError(
            f"Keep at most {limits['pending']} pending notes and {limits['reserve']} reservations "
            "including unbuilt flights"
        )
    return held


def priority_frames(detail):
    return [
        i
        for key in ("oblique_stairs", "path_conflicts")
        for row in detail.get(key, [])
        for i in row["frames"]
    ]
