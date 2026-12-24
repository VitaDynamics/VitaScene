"""Read-only survey inspection. Keep a record of every skipped or summarized entry."""

import json
from collections import defaultdict

import numpy as np

from .scene_budget import budget_for
from .structure_budget import photo_batch
from .structure_protocol import errors

EXACT = 6


def split_requests(args, schema):
    """Validation belongs to the independent request, never to a sibling panel."""
    if type(args) is not dict:
        raise ValueError("Supply an inspect_structure argument object")
    accepted = defaultdict(list)
    invalid, extra = {}, {}
    for field, rows in args.items():
        fmt = schema["properties"].get(field)
        if not fmt or type(rows) is not list:
            invalid[field] = "expected array" if fmt else "unknown field"
            continue
        for j, value in enumerate(rows):
            if j >= fmt["maxItems"]:
                extra[field] = [j, len(rows) - 1]
                break
            bad = list(errors(value, fmt["items"], "entry"))
            if bad:
                invalid[f"{field}[{j}]"] = ", ".join(bad)
            else:
                accepted[field].append((j, value))
    return accepted, invalid, extra


def _grid(left, top, right, bottom):
    # Pixel bounds are inclusive. Retain a single sample on a one-pixel axis.
    x = np.unique(np.rint(np.linspace(left, right, 6)).astype(int)).tolist()
    y = np.unique(np.rint(np.linspace(top, bottom, 4)).astype(int)).tolist()
    return [(u, v) for v in y for u in x]


def _representatives(uv, depth):
    """Look at raw depth before back-projection. Never infer a filled surface across gaps."""
    if len(uv) <= EXACT:
        return list(range(len(uv))), None
    take = list(dict.fromkeys([int(depth.argmin()), int(depth.argmax())]))
    # Give both sides of a large local step priority over more samples on a smooth face.
    dist = np.linalg.norm(uv[:, None] - uv, axis=-1)
    steps = []
    for i, row in enumerate(dist):
        for j in np.argsort(row, kind="stable")[1:4]:
            jump = abs(depth[j] - depth[i])
            if jump > max(0.25, 0.10 * min(depth[i], depth[j])):
                steps.append((jump / row[j], i, int(j)))
    edge = None
    if steps:
        _, i, j = max(steps)
        take = list(dict.fromkeys([*take, i, j]))
        edge = [i, j]
    while len(take) < EXACT:
        take.append(int(dist[:, take].min(axis=1).argmax()))
    return sorted(take), edge


def _profile(row):
    if "segments" not in row:
        return row
    # These fields have already appeared in opening.boundary_runs. Keep all
    # measured bands exact; their endpoints are world coordinates, not lengths.
    return dict(
        id=row["id"],
        face=row["observed_face"],
        source=row["source"],
        frames=row["frames"],
        bands=[[q["kind"], *q["span"], q["upper_columns"], q["columns"]] for q in row["segments"]],
        **(
            {
                "clearance": [
                    [b["status"], *b["span"], b["columns"][len(b["columns"]) // 2]]
                    for b in row["passage"]
                ]
            }
            if row.get("passage")
            else {}
        ),
    )


class Inspection:
    """One immutable scan per instance. No references outside opened RGBs."""

    def __init__(self):
        self.points = {}
        self.groups = {}
        self.sections = {}
        self.profiles = set()
        self.served_frames = set()

    def photo_order(self, calls, seen, schema, survey):
        """Spend scarce slots on a group's first delivery before filling its deferred tail."""
        original = range(len(calls))
        capacity = budget_for(survey).photos - len(seen)
        if len(calls) < 2 or capacity <= 0:
            return original
        # Only independent, well-formed photo batches may be scheduled out of order.
        # Mixed requests need the original validation, edit and reference semantics.
        requested = set()
        served = self.served_frames.copy()
        repeat = []
        for call in calls:
            fn = call["function"]
            if fn["name"] != "inspect_structure":
                return original
            try:
                args = json.loads(fn["arguments"])
            except (TypeError, ValueError, KeyError):
                return original
            if not isinstance(args, dict) or args.keys() != {"frames"} or any(errors(args, schema)):
                return original
            group = tuple(args["frames"])
            if not group or max(group) >= survey.scan.n:
                return original
            requested.update(group)
            repeat.append(group in served)
            served.add(group)
        if len(requested - seen) <= capacity:
            return original
        return sorted(original, key=repeat.__getitem__)

    def read(self, survey, graph, schema, args, seen, send_photos, available=None):
        requests, invalid, extra = split_requests(args, schema)
        scan = survey.static
        if available is None:
            available = seen
        profiles = []
        frames = []
        reused = []
        for j, i in requests["frames"]:
            if i < scan.n:
                frames.append(i)
            else:
                invalid[f"frames[{j}]"] = "outside scan"
        requested = tuple(frames)
        zones = [zone for _, zone in requests["zones"]]
        if zones:
            frames.extend(survey.spatial_plan.zone_views(zones, seen))
        by_id = {r["id"]: r for r in (graph or {}).get("runs", [])}
        for kind, rows in (("runs", by_id), ("planes", survey.lines)):
            for j, key in requests[kind]:
                if key not in rows:
                    invalid[f"{kind}[{j}]"] = "unknown ID"
                    continue
                row = rows[key]
                frames.extend(
                    i for i in (row["frames"] if kind == "runs" else row["references"]) if i not in seen
                )
                if key in self.profiles:
                    reused.append(key)
                    continue
                profiles.append(_profile(row) if kind == "runs" else dict(id=key, **row))
                self.profiles.add(key)
        for j, row in requests["sections"]:
            a, b = row["a"], row["b"]
            key = tuple(sorted((tuple(a), tuple(b))))
            if key in self.sections:
                q = self.sections[key]
                reused.append(f"sections[{j}]")
            else:
                try:
                    q = survey.witnesses(a, b)
                except ValueError as exc:
                    invalid[f"sections[{j}]"] = str(exc)
                    continue
                self.sections[key] = q
                profiles.append(dict(a=a, b=b, **q))
            frames.extend(q["frames"][:2])
        samples = defaultdict(dict)
        dense = []
        cached = 0
        measurements = []
        for field in ("regions", "pixels"):
            for j, (i, x, y, *rest) in requests[field]:
                k = f"{field}[{j}]"
                if i >= scan.n:
                    invalid[k] = "outside scan"
                elif i not in available:
                    invalid[k] = f"open RGB {i} first"
                elif (
                    x >= scan.width
                    or y >= scan.height
                    or (rest and not (x <= rest[0] < scan.width and y <= rest[1] < scan.height))
                ):
                    invalid[k] = "outside RGB or reversed corners"
                elif rest:
                    samples[i, k] = {p: index for index, p in enumerate(_grid(x, y, *rest))}
                else:
                    indices = samples[i, "pixels"]
                    if (x, y) in indices:
                        reused.append(f"{k}={indices[x, y]}")
                    else:
                        indices[x, y] = j
        for (i, src), coords in samples.items():
            positions = list(coords)
            if len(coords) > EXACT or src != "pixels":
                group = (i, src, tuple(coords.items()))
                if group in self.groups:
                    reused.append(f"{src}@{i}={self.groups[group]}")
                    continue
                self.groups[group] = f"depth{len(self.groups) + 1}"
                uv = np.array(positions)
                x, y = uv.T
                valid = scan.valid[i, y, x]
                depth = scan.z[i, y, x]
                keep = np.flatnonzero(valid)
                representatives, edge = _representatives(uv[valid], depth[valid])
                picked = keep[representatives]
                selected = set(picked)
                indices = list(coords.values())
                dense.append(
                    dict(
                        frame=i,
                        id=self.groups[group],
                        source=src,
                        depth_m=np.quantile(depth[valid], [0, 0.5, 1]).round(3).tolist()
                        if len(keep)
                        else [],
                        edge_pair=[indices[keep[h]] for h in edge] if edge else [],
                        summarized=[
                            j for h, j in enumerate(coords.values()) if valid[h] and h not in selected
                        ],
                        unknown=[j for h, j in enumerate(coords.values()) if not valid[h]],
                    )
                )
                positions = [positions[k] for k in picked]
            missing = [p for p in positions if (i, *p) not in self.points]
            cached += len(positions) - len(missing)
            if missing:
                for (u, v), point in zip(missing, scan.measure(i, missing), strict=True):
                    self.points[i, u, v] = point
            measurements.extend([i, u, v, self.points[i, u, v]] for u, v in positions)

        pending = list(dict.fromkeys(i for i in frames if i not in seen and 0 <= i < scan.n))
        budget = budget_for(survey)
        capacity = max(0, min(photo_batch(budget), budget.photos - len(seen)))
        opened = send_photos(pending[:capacity])
        sent = set(opened)
        if sent.intersection(requested) and len(requested) == len(args["frames"]):
            self.served_frames.add(requested)
        result = dict(
            opened=opened,
            deferred=[i for i in pending if i not in sent],
            sections=profiles,
            measurements=measurements,
        )
        if zones:
            current = survey.spatial_plan.context(seen)
            result["zones"] = [row for row in current["regions"] if row["id"] in zones]
        if known := sorted(set(frames) & (seen - sent)):
            result["already_available"] = known
        if invalid:
            result["invalid_entries"] = invalid
        if extra:
            result["deferred_ranges_inclusive"] = extra
        if reused:
            result["previously_returned"] = reused
        if cached:
            result["cached_points"] = cached
        if dense:
            result["depth_groups"] = dense
        if not (profiles or frames or measurements or dense or reused or zones):
            result["error"] = "No usable query. Correct invalid entries or inspect an observed run."
        elif not profiles and not opened and not dense and cached == len(measurements):
            result["next"] = (
                "No new evidence. Use earlier results to revise or select, or ask about a distinct unresolved area."
            )
        return result
