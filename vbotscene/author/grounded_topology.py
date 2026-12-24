"""Read-only, opening-first structural evidence for grounded authoring.

Use the same wall votes and closed-portal connectivity as export. A tracked
crossing is evidence to preserve access, not evidence to build a wall.
"""

from collections import Counter, defaultdict

import numpy as np

from ..floorplan import narrow_leaks, probe_threshold, unregistered
from ..floorplan import plan_levels as _plan
from ..portals import crossings as _crossings
from ..section import prepare
from .wall_review import _axis, _boxes, _grid, _runs, _stable, _votes


def _gap(p, lo, hi, crossing, heights):
    u = int(p["axis"] == "y")
    return dict(
        plane=p["id"],
        axis=p["axis"],
        at_m=p["start"][1 - u],
        span_m=[round(lo, 3), round(hi, 3)] if hi > lo else None,
        clearance_m=round(hi - lo, 3) if hi > lo else None,
        through_z_m=heights,
        path=crossing,
    )


def _portals(planes, eyes):
    found = []
    for p in planes.values():
        u = int(p["axis"] == "y")
        lo, hi = p["start"][u], p["end"][u]
        hits = list(_crossings(eyes, u, p["start"][1 - u], lo, hi))
        spans = []
        for op in p.get("openings", ()):
            left, right = lo + op["start_m"], lo + op["end_m"]
            crossing = next((h for h in hits if left <= h["along_m"] <= right), None)
            levels = op.get("clear_heights_m", [])
            if crossing or len(set(levels)) >= 2:
                found.append(_gap(p, left, right, crossing, levels))
                spans.append((left, right))
        for h in hits:
            t = h["along_m"]
            if any(a - 0.12 <= t <= b + 0.12 for a, b in spans):
                continue
            # A track alone does not measure width. Keep that explicit.
            found.append(_gap(p, t, t, h, []))
            spans.append((t - 0.18, t + 0.18))
    found.sort(key=lambda g: (not g["path"], -len(g["through_z_m"])))
    chosen = []
    for g in found:
        if not any(
            g["axis"] == k["axis"]
            and abs(g["at_m"] - k["at_m"]) <= 0.24
            and abs(_centre(g) - _centre(k)) <= 0.30
            for k in chosen
        ):
            chosen.append(g)
    return chosen


def _centre(g):
    return g["path"]["along_m"] if g["path"] else sum(g["span_m"]) / 2


def _between_jambs(scene, eyes, observed, levels):
    """A real crossing of two split runs may have no fitted plane at all."""
    for level in levels:
        for j, gap in enumerate(unregistered(level, scene, eyes)):
            start, end = gap["span_m"]
            if any(
                abs(level["z_m"]) <= 0.30
                and g["axis"] == gap["axis"]
                and abs(g["at_m"] - gap["at_m"]) <= 0.24
                and start - 0.1 <= _centre(g) <= end + 0.1
                for g in observed
            ):
                continue
            if j < 8:
                gap["probe"] = probe_threshold(scene, level, gap, eyes)[0]
            yield dict(gap, level=level["level"])


def _wall_ends(scene, g):
    """Return neighbors for local inspection. Never infer a wall from a gap."""
    u = int(g["axis"] == "y")
    n = 1 - u
    rows = []
    for key, b in _boxes(scene, {"wall"}):
        if _axis(b) != u or not b[n] - 0.18 <= g["at_m"] <= b[n + 3] + 0.18:
            continue
        mid = _centre(g)
        if b[u] - 1 <= mid <= b[u + 3] + 1 and b[2] <= 0.3 and b[5] >= 1.35:
            rows.append([key, b[u], b[u + 3]])
    return rows[:3]


def _space(level, g, side):
    u = int(g["axis"] == "y")
    for step in (0.22, 0.36, 0.55):
        xy = [g["at_m"] + side * step] * 2
        xy[u] = _centre(g)
        for row in level["spaces"]:
            if any(a <= xy[0] <= c and b <= xy[1] <= d for a, b, c, d in row["rectangles_xy"]):
                return row
    return None


def _split_jamb_gaps(scene, g, op, bounds, floor):
    """Identify a declared crossing just short of its two collinear jambs.

    A narrow return can be shorter than wall thickness. Match its actual
    footprint instead of assuming the longer side is along the passage.
    """
    if (
        not g.get("plane")
        or not g["path"]
        or len(set(g["through_z_m"])) < 2
        or not op.get("wall")
        or "box" in op
        or abs(op["center"][2] - floor) > 0.22
        or not op["center"][2] < g["path"]["eye_z_m"] < op["center"][2] + op["height"]
    ):
        return None
    u = int(g["axis"] == "y")
    n = 1 - u
    ends = [[], []]
    for key, b in _boxes(scene, {"wall"}):
        if key.split("/")[0] != op["wall"] or b[2] > floor + 0.3 or b[5] < floor + 1.35:
            continue
        if not b[n] <= op["center"][n] <= b[n + 3] or not b[n] - 0.14 <= g["at_m"] <= b[n + 3] + 0.14:
            continue
        for side, gap in enumerate((bounds[u] - b[u + 3], b[u] - bounds[u + 2])):
            if abs(gap) <= 0.02 + 1e-6:
                ends[side].append((b, gap))
    if len(ends[0]) != 1 or len(ends[1]) != 1:
        return None
    (a, left), (b, right) = ends[0][0], ends[1][0]
    if max(abs(a[i] - b[i]) for i in (n, n + 3)) > 0.02 + 1e-6:
        return None
    return [round(left, 4), round(right, 4)]


def _opening_match(level, g, scene):
    """Match the hosted aperture first. A bad sill or normal offset is an edit, not another door."""
    u = int(g["axis"] == "y")
    n = 1 - u
    matches = []
    for cut in level["openings"]:
        if cut["axis"] != g["axis"] or cut["kind"] not in ("door", "passage"):
            continue
        b = cut["bounds"]
        if not b[u] <= _centre(g) <= b[u + 2]:
            continue
        if g["span_m"]:
            a, c = g["span_m"]
            if min(c, b[u + 2]) - max(a, b[u]) < 0.60 * (c - a):
                continue
        op = scene["openings"][cut["index"]]
        offset = op["center"][n] - g["at_m"]
        edge = max(0.0, abs(offset) - op["depth"] / 2)
        # The measured vertical plane is a face, not the centre of the wall.
        # Beyond ordinary overlap require corroboration by this very host
        # within the same 18 cm face tolerance used in wall_review._omissions.
        if edge > 0.18:
            continue
        overhang = 0.0
        split = None
        if edge > 0.14 or not cut["hosted"]:
            # Outside proven plan bridges, a small endpoint overshoot on a
            # named host must be repaired on that host, not treated as no opening.
            overhang = min(
                (
                    max(0.0, a[u] - b[u], b[u + 2] - a[u + 3])
                    for key, a in _boxes(scene, {"wall"})
                    if key.split("/")[0] == op.get("wall")
                    and _axis(a) == u
                    and a[2] <= level["z_m"] + 0.30
                    and a[5] >= level["z_m"] + 1.35
                    and a[n] - 0.18 <= g["at_m"] <= a[n + 3] + 0.18
                    and min(a[n + 3], b[n + 2]) > max(a[n], b[n])
                ),
                default=float("inf"),
            )
            if overhang > 0.02:
                split = _split_jamb_gaps(scene, g, op, b, level["z_m"])
                if split is None:
                    continue
        sill = op["center"][2] - level["z_m"]
        bad = not cut["hosted"] or abs(sill) > 0.22 or op["height"] < 1.35 or edge > 0.14
        matches.append(
            (bad, abs(offset), cut["index"], offset, edge, sill, cut["hosted"], overhang, split)
        )
    if not matches:
        return None
    bad, _, idx, offset, edge, sill, hosted, overhang, split = min(matches)
    op = scene["openings"][idx]
    return dict(
        opening=idx,
        hosted=hosted,
        **({"split_jamb_gaps_m": split} if split else {"jamb_overhang_m": round(overhang, 4)}),
        wall=op.get("wall"),
        center=op["center"],
        height_m=op["height"],
        floor_z_m=level["z_m"],
        sill_above_floor_m=round(sill, 3),
        normal_delta_m=round(offset, 3),
        edge_distance_m=round(edge, 3),
        misaligned=bad,
    )


def _obstructions(report, issues):
    """Tie measured through rays to the existing aperture or to a precise wall interval."""
    for row in report["walls"]:
        key = row["key"]
        for conflict in row.get("conflicts", ()):
            lo, hi = conflict["span_m"]
            # Attach local through-ray evidence to a doorway diagnosis instead
            # of recommending several unrelated edits to the same stretch.
            linked = next(
                (
                    i
                    for i in issues
                    if i["kind"]
                    in ("misaligned_opening", "unregistered_crossing", "unregistered_clearance")
                    and i.get("span_m")
                    and any(r[0] == key for r in i["wall_runs"])
                    and min(hi, i["span_m"][1]) - max(lo, i["span_m"][0]) >= 0.5 * (hi - lo)
                ),
                None,
            )
            if linked is not None:
                linked["through_span_m"] = [lo, hi]
                linked["through_views"] = conflict["views"]
                linked["frames"] = list(dict.fromkeys(linked["frames"] + conflict["frames"]))[:4]
                continue
            # Ray conflicts flag where to look, not where to cut. A shorter
            # wall can lower hit agreement or detach a neighboring opening.
            yield dict(
                kind="wall_obstruction",
                key=key,
                axis=row["axis"],
                span_m=[lo, hi],
                frames=conflict["frames"][:3],
                through_views=conflict["views"],
                diagnostic_only=True,
                action="Inspect RGB, wall ends and hosted openings. Through rays alone do not justify a cut.",
            )


def _weak_span(scan, b, pieces):
    """Locate the longest run with >=75% unknown cells, excluding cutouts."""
    n = 1 - _axis(b)
    edges, pts, solid = _grid(b, pieces)
    free, hit = _votes(
        scan, pts.reshape(-1, 3), np.full(solid.size, n), np.full(solid.size, (b[n + 3] - b[n]) / 2)
    )
    total = free.sum(0) + hit.sum(0)
    known = np.zeros(solid.size, dtype=bool)
    for v in (free, hit):
        known |= _stable(v, scan.eyes) & (v.sum(0) >= 0.7 * total)
    n_solid = solid.sum(1)
    weak = (n_solid >= 3) & ((solid & known.reshape(solid.shape)).sum(1) <= 0.25 * n_solid)
    runs = [(edges[a], edges[b]) for a, b in _runs(weak)]
    if not runs:
        return None
    a, b = max(runs, key=lambda r: r[1] - r[0])
    return [round(float(a), 3), round(float(b), 3)] if b - a >= 0.75 else None


def _near_frames(scan, plane, centre, *, z=0):
    """Use the plane's actual witnesses; prefer a framed location over the crossing pose."""
    u = int(plane["axis"] == "y")
    target = np.array([*plane["start"], z + 1.0])
    target[u] = centre
    refs = plane["reference_frames"] + plane.get("alternate_frames", [])
    ranked = []
    for i in refs:
        offset = target - scan.eyes[i]
        dist = np.linalg.norm(offset)
        if dist > 2.5:
            continue
        if hasattr(scan, "poses"):
            cam = offset @ scan.poses[i, :3, :3]
            if cam[2] <= 0.1:
                continue
            x, y = (cam @ scan.K[i].T)[:2] / cam[2]
            if not (0 <= x < scan.width and 0 <= y < scan.height):
                continue
            pixel = (i, int(y), int(x))
            if not scan.valid[pixel] or scan.z[pixel] < cam[2] - 0.18:
                continue
        ranked.append((abs(dist - 1.25), i))
    result = []
    for _, i in sorted(ranked):
        if all(np.linalg.norm(scan.eyes[j] - scan.eyes[i]) >= 0.25 for j in result):
            result.append(i)
            if len(result) == 2:
                break
    return result


def _gap_views(scan, gap, z):
    """Prefer two nearby RGB views with visible depth over frames on the threshold."""
    u = int(gap["axis"] == "y")
    target = [gap["at_m"]] * 2
    target[u] = sum(gap["span_m"]) / 2
    if not hasattr(scan, "poses"):
        return []
    refs = np.flatnonzero(np.abs(scan.eyes[:, 2] - z - 0.95) <= 1.05).tolist()
    face = dict(axis=gap["axis"], start=target, reference_frames=refs)
    return _near_frames(scan, face, target[u], z=z)


class GroundedTopology:
    """Small model summaries without tool execution or changes to selection eligibility."""

    def __init__(self, studio):
        self.studio = studio
        self.planes = studio.structure.planes
        self.gaps = _portals(self.planes, studio.scan.eyes)
        self.weak = {}
        self.history = {}
        self.last_issues = []
        for g in self.gaps:
            g["frames"] = _near_frames(studio.scan, self.planes[g["plane"]], _centre(g))

    def frames(self, limit=4):
        """Priority near cameras to include in an existing opening budget."""
        return list(dict.fromkeys(i for g in self.gaps for i in g["frames"]))[: max(0, limit)]

    def opening(self):
        ids = list(dict.fromkeys([g["plane"] for g in self.gaps] + list(self.planes)))
        rows = []
        for k in ids[:24]:
            p = self.planes[k]
            h = p.get("height_unknown", [])
            rows.append(
                [
                    k,
                    p["start"],
                    p["end"],
                    p["z_range_m"],
                    p["reference_frames"][:2],
                    round(float(np.mean(h)), 2) if h else None,
                ]
            )
        return dict(
            columns="id,startXY,endXY,zRange,referenceRGB,meanUnknown",
            faces=rows,
            face_count=len(ids),
            openings=self.gaps[:12],
            opening_count=len(self.gaps),
            opened=sorted(self.studio.seen),
            guide=(
                "Metres. axis runs along gap; at_m is the other coordinate. Clearance is measured free span only. "
                "Preserve tracked paths. Check jambs with observe or inspect_planes. For verified doors author "
                "a host wall AND an explicit door/passage. openings.center[2] is the sill at floor Z, not half the height. "
                "Empty space alone merges rooms. "
                "A high opening can be glass. Unseen is unknown; never extend walls to force closure."
            ),
        )

    def _extrapolation(self, scene, report):
        flagged = {
            r["key"]: r
            for r in report["walls"]
            if r["solid"]
            and r["unknown"] >= 0.72 * r["solid"]
            and r["key"] != (report.get("required") or {}).get("key")
        }
        if not flagged:
            return
        sources = {}
        pieces = defaultdict(list)
        for k, b in _boxes(prepare(scene, wall_sources=sources), {"wall"}):
            pieces[sources.get(k, k)].append(b)
        for key, b in _boxes(scene, {"wall"}):
            if key not in flagged:
                continue
            r = flagged[key]
            token = (tuple(b), tuple(tuple(p) for p in pieces[key]))
            if token not in self.weak:
                self.weak[token] = _weak_span(self.studio.scan, b, pieces[key])
            span = self.weak[token]
            if not span:
                continue
            u = _axis(b)
            at = (b[1 - u] + b[4 - u]) / 2
            near = []
            for i, p in self.planes.items():
                if p["axis"] != "xy"[u] or abs(p["start"][1 - u] - at) > 1.35:
                    continue
                if min(span[1], p["end"][u]) - max(span[0], p["start"][u]) < 0.4:
                    continue
                near.append((abs(p["start"][1 - u] - at), i))
            ids = [i for _, i in sorted(near)[:3]]
            yield dict(
                kind="unknown_wall",
                key=key,
                span_m=span,
                axis="xy"[u],
                at_m=round(at, 3),
                supported=r["supported"],
                through=r["free"],
                unknown=r["unknown"],
                nearby=ids,
                frames=list(
                    dict.fromkeys(j for i in ids for j in self.planes[i]["reference_frames"][:2])
                )[:3],
                action="Check nearby returns, glazing and cabinets. Refit supported runs only; leave unknown extents open or uncertain.",
            )

    def review(self, version, scene=None):
        source = self.studio.version(version)
        report = self.studio.structure.reports[version]
        scene = source if scene is None else scene
        levels = _plan(scene, eyes=self.studio.scan.eyes)
        regions = [
            dict(id=r["id"], m2=round(r["area_m2"], 2), zones=[q["id"] for q in r["zones"]][:10])
            for level in levels
            for r in level["spaces"]
        ]
        issues = []
        for g in [*self.gaps, *_between_jambs(scene, self.studio.scan.eyes, self.gaps, levels)]:
            # Planes and sampled heights belong to the ground-normalized floor.
            z = (g["path"] or {}).get("eye_z_m", 1.0)
            level = next(
                (
                    layer
                    for layer in levels
                    if (layer["level"] == g["level"] if "level" in g else abs(layer["z_m"]) <= 0.30)
                    and 0.05 <= z - layer["z_m"] <= 2.4
                ),
                None,
            )
            if level is None:
                continue
            if g.get("arrangement"):
                views = _gap_views(self.studio.scan, g, level["z_m"])
                g = dict(g, frames=list(dict.fromkeys(views + g["frames"])))
            registered = _opening_match(level, g, scene)
            sample = g if not registered else dict(g, at_m=registered["center"][int(g["axis"] == "x")])
            left, right = (_space(level, sample, side) for side in (-1, 1))
            if registered and registered["misaligned"]:
                issues.append(
                    dict(
                        g,
                        **registered,
                        kind="misaligned_opening",
                        key=g["plane"] or g["jamb"],
                        wall_runs=_wall_ends(scene, g),
                        action=f"Review existing openings[{registered['opening']}]. Keep one opening. "
                        + (
                            "Check the two small gaps between the aperture and its named jambs. Verify joins."
                            if "split_jamb_gaps_m" in registered
                            else f"Use sill center[2]={level['z_m']} at floor. Fit both jambs inside the host. "
                            "Check measured face vs wall centre and through height."
                        ),
                    )
                )
            elif not registered:
                issues.append(
                    dict(
                        g,
                        kind="unregistered_crossing" if g["path"] else "unregistered_clearance",
                        key=g["plane"] or g["jamb"],
                        wall_runs=_wall_ends(scene, g),
                        action=(
                            "Check RGB and correct the overlapping opening first. Avoid duplicate cuts."
                            if g.get("overlapping_openings")
                            else "Check RGB jambs. Preserve free passage. Only declare a verified door/passage. "
                            "A 2D probe predicts split groups, not proof of a door."
                        ),
                    )
                )
            if (
                left is not None
                and left is right
                and len(left["zones"]) >= 2
                and (g["path"] or registered)
            ):
                issues.append(
                    dict(
                        kind="possible_merge",
                        key=left["id"],
                        plane=g["plane"],
                        frames=g["frames"],
                        wall_runs=_wall_ends(scene, g),
                        action="Both sides lead to the same zone group. Check other leaks and wall ends. Preserve intentional open plans. Do not invent missing dividers.",
                    )
                )
        for level in levels:
            for leak in narrow_leaks(level, scene, self.studio.scan.eyes):
                issues.append(
                    dict(
                        leak,
                        kind="possible_merge",
                        key=leak["jamb"],
                        frames=_gap_views(self.studio.scan, leak, level["z_m"]),
                        action="A narrow wall-end gap joins the listed zones. Inspect both ends and free rays. "
                        "The split is hypothetical. Preserve all observed passages.",
                    )
                )
        # Do not apply archived per-wall evidence to a different shell.
        if list(_boxes(scene, {"wall"})) == list(_boxes(source, {"wall"})) and scene.get(
            "openings"
        ) == source.get("openings"):
            obstructed = {row["key"] for row in report["walls"] if row.get("conflicts")}
            issues.extend(_obstructions(report, tuple(issues)))
            # Prefer long, almost entirely unsupported runs to small weak edges.
            weak = sorted(
                (r for r in self._extrapolation(scene, report) if r["key"] not in obstructed),
                key=lambda r: r["span_m"][0] - r["span_m"][1],
            )
            issues.extend(weak[:2])
            required = (report.get("required") or {}).get("key")
            for row in report["issues"]:
                k = row["key"]
                if (
                    k == required
                    or k in obstructed
                    or report.get("labels", {}).get(k, {}).get("kind")
                    in (
                        "cabinet",
                        "other",
                        "door_leaf",
                    )
                ):
                    continue
                issues.append(
                    dict(
                        kind="check_structure",
                        key=k,
                        frames=row.get("frames", [])[:2],
                        reason=row["reason"],
                        span_m=row.get("span_m"),
                        action="Compare the indicated surface and model. Revise only confirmed geometry.",
                    )
                )
            issues.extend(weak[2:])
        # Rotate unresolved evidence across versions. Identical repeats are
        # reported by key only; the full counts still reflect this candidate.
        unique = {}
        for row in issues:
            key = row["key"]
            sig = (
                row["kind"],
                key,
                row.get("at_m"),
                str(row.get("span_m")),
                str(row.get("wall_runs")),
                str(row.get("center")),
                row.get("height_m"),
            )
            unique.setdefault(sig, row)
        # Persist a full snapshot for local audits only. Do not send the same
        # findings to the model twice when a fitted variant leaves them intact.
        self.last_issues = list(unique.values())
        previous = self.history.get(version, self.history.get(version - 1, set()))
        fresh = [s for s in unique if s not in previous][:7]
        self.history[version] = previous.intersection(unique) | set(fresh)
        detail = []
        suggested = set()
        remaining = max(0, self.studio.photo_limit(version + 1) - len(self.studio.seen))
        for sig in fresh:
            r = unique[sig].copy()
            key = r["key"]
            unseen = [i for i in r["frames"] if i not in self.studio.seen and i not in suggested]
            if r["kind"] == "check_structure":
                r.update(next_tool="inspect_structure", args=dict(version=version, key=key))
            elif unseen and remaining:
                ids = unseen[: min(remaining, 2)]
                r.update(next_tool="observe", args=dict(ids=ids))
                remaining -= len(ids)
                suggested.update(ids)
            elif r.get("probe") and any(i["key"] == key for i in report["issues"]):
                r.update(next_tool="inspect_structure", args=dict(version=version, key=key))
            elif r.get("plane") or r.get("nearby"):
                r.update(next_tool="inspect_planes", args=dict(planes=r.get("nearby") or [r["plane"]]))
            elif r["kind"] == "wall_obstruction" and any(i["key"] == key for i in report["issues"]):
                r.update(next_tool="inspect_structure", args=dict(version=version, key=key))
            detail.append(r)
        return dict(
            regions=regions[:12],
            region_count=len(regions),
            counts=dict(Counter(s[0] for s in unique)),
            issues=detail,
            persistent=list(dict.fromkeys(s[1] for s in unique if s in previous))[:10],
        )
