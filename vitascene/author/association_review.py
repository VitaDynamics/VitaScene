"""Resolve a proposed split/merge only after independent RGB marks and depth checks.

The input ledger stays immutable. Photo-scoped relationships follow the particular
observation, not every frame ever labelled with its UID.
"""

import numpy as np

from .object_witness import _visible_in
from .observation_coverage import BASELINE, PITCH
from .photo_inventory import _inside, locate, measure
from .view_association import _overlap


def _touch(scan, view):
    f = view["frame"]
    x, y = (np.array(view["touch"]) * [scan.width, scan.height] / 1000).astype(int)
    if not 0 <= x < scan.width or not 0 <= y < scan.height:
        return None
    y, x = np.mgrid[max(y - 2, 0) : y + 3, max(x - 2, 0) : x + 3]
    valid = (y < scan.height) & (x < scan.width)
    x, y = x[valid], y[valid]
    valid = scan.valid[f, y, x] & (scan.z[f, y, x] >= 0.25)
    if getattr(scan, "dynamic", None) is not None:
        valid &= ~scan.dynamic[f, y, x]
    if valid.sum() < 5:
        return None
    points = scan._world(f, x[valid], y[valid])
    points = points[np.linalg.norm(points - scan.eyes[f], axis=1) <= 4]
    if len(points) < 5:
        return None
    p = np.median(points, axis=0)
    if np.median(np.linalg.norm(points - p, axis=1)) > PITCH:
        return None
    return p


def _continuous(scan, q, views, p, r, size):
    """A long mark separation can describe a face jointly traced in both photos.

    Use only for duplicates already co-labelled in *both* frames. The whole
    connecting segment has to be visible in both masks and on both depths.
    """
    distance = np.linalg.norm(p - r)
    if distance > max(size):
        return False
    line = np.linspace(p, r, int(np.ceil(distance / (PITCH / 2))) + 1)
    for f in q["frames"]:
        boxes = [box for i, *box in q["visible_boxes"] if i == f]
        if len(boxes) != 2 or _overlap(*boxes) < 0.65:
            return False
        ix, uv = _visible_in(scan, f, line)
        if len(ix) != len(line) or np.any(np.linalg.norm(line - scan.eyes[f], axis=1) > 4):
            return False
        if not all(_inside(scan, uv, b).all() for b in [*boxes, views[f]["box"]]):
            return False
        x, y = uv.T
        if getattr(scan, "dynamic", None) is not None and scan.dynamic[f, y, x].any():
            return False
        if np.max(np.linalg.norm(line[ix] - scan._world(f, x, y), axis=1)) > PITCH / 3:
            return False
    return True


def _contact(coverage, q, answer):
    if answer.get("state") != "present":
        return None
    views = {v["frame"]: v for v in answer["views"]}
    i, j = q["frames"]
    scan = coverage.scan
    if not {i, j} <= views.keys() or np.linalg.norm(scan.eyes[i, :2] - scan.eyes[j, :2]) < BASELINE:
        return None
    for f, x, y, u, v in q["visible_boxes"] + (
        [q["search_area_only"]] if q.get("search_area_only") else []
    ):
        left, top, right, bottom = views[f]["box"]
        if min(right, u) <= max(left, x) or min(bottom, v) <= max(top, y):
            return None
        # A large replacement box can barely intersect the original lead and
        # put both marks on the same unrelated background surface.
        if f in {row[0] for row in q["visible_boxes"]}:
            px, py = views[f]["touch"]
            if not (x <= px <= u and y <= py <= v):
                return None
    p, r = (_touch(scan, views[f]) for f in (i, j))
    if p is None or r is None:
        return None
    if np.linalg.norm(p - r) > 2 * PITCH and not _continuous(scan, q, views, p, r, answer["size"]):
        return None
    if not locate(coverage, {f: views[f]["box"] for f in (i, j)}):
        return None
    return (p + r) * 0.5


def _decision(coverage, issue, answers, rows):
    a, b = issue["source"], issue["destination"]
    qs = issue["questions"]
    if issue["kind"] == "split":
        verified = next(q["frames"] for q in qs if q["uid"] == b)
        if set(issue["moved"]) - set(verified):
            return None
        marks = {q["uid"]: _contact(coverage, q, answers.get(q["uid"], {})) for q in qs}
        # The corroborated pair can be repaired even if another location remains unresolved.
        # Require the donor to retain evidence; never create a child on this path.
        if (
            b in rows
            and marks[b] is not None
            and answers.get(a, {}).get("state") == "uncertain"
            and set(rows[a]["boxes"]) - set(issue["moved"])
            and issue["gap_m"] > np.linalg.norm(answers[b]["size"])
        ):
            return dict(kind="reassign", source=a, destination=b, moved=issue["moved"])
        if any(m is None for m in marks.values()):
            return None
        # Long objects seen by their two ends should remain one hypothesis.
        extent = sum(np.linalg.norm(answers[k]["size"]) / 2 for k in (a, b))
        if np.linalg.norm(marks[a] - marks[b]) <= max(1, extent):
            return None
        return dict(kind="split", source=a, destination=b, moved=issue["moved"])
    if answers.get(b, {}).get("state") == "duplicate":
        a, b = b, a
    drop = answers.get(a, {})
    if drop.get("state") != "duplicate" or drop.get("peer") != b:
        return None
    q = next(q for q in qs if q["uid"] == b)
    # No automatic transitive transfer of an unreviewed third frame. Only
    # co-labelled, overlapping frames can fall outside the verified pair.
    for f in rows[a]["boxes"].keys() - set(q["frames"]):
        other = rows[b]["boxes"].get(f)
        if not other or _overlap(rows[a]["boxes"][f], other) < 0.65:
            return None
    q = dict(q, visible_boxes=qs[0]["visible_boxes"] + qs[1]["visible_boxes"])
    if _contact(coverage, q, answers.get(b, {})) is None:
        return None
    return dict(kind="merge", source=a, destination=b, moved=sorted(rows[a]["boxes"]))


def resolve(coverage, report, selected, answers):
    rows = report["items"]
    accepted = []
    pending = []
    keep = dict(answers)
    applied = set()
    for issue in selected:
        ids = {issue["source"], issue["destination"]}
        if ids & applied:
            raise ValueError("Conflicting identity reviews")
        applied.update(ids)
        patch = _decision(coverage, issue, answers, rows)
        if patch:
            accepted.append(patch)
        else:
            pending.append(dict(kind=issue["kind"], uids=sorted(ids)))
            # Never issue placements for hypothetical children or unresolved cross-ID pairs.
            for u in ids:
                if issue["kind"] == "split" or keep.get(u, {}).get("state") == "duplicate":
                    keep.pop(u, None)
                elif (
                    u in keep
                    and keep[u]["state"] == "present"
                    and not all(v["frame"] in rows[u]["boxes"] for v in keep[u]["views"])
                ):
                    keep.pop(u)
    if not accepted:
        return report, keep, accepted, pending
    items = {u: dict(uid=u, category=r["category"], boxes=dict(r["boxes"])) for u, r in rows.items()}
    changes = {}
    for patch in accepted:
        a, b = patch["source"], patch["destination"]
        target = items.setdefault(b, dict(uid=b, category=answers[b]["category"], boxes={}))
        for f in patch["moved"]:
            box = items[a]["boxes"].pop(f)
            target["boxes"].setdefault(f, box)
            changes[a, f] = b
        destinations = [b]
        if patch["kind"] == "merge":
            del items[a]
            keep.pop(a, None)
        elif patch["kind"] == "reassign":
            pending.append(
                dict(kind="unconfirmed_remainder", uids=[a], frames=sorted(items[a]["boxes"]))
            )
        else:
            destinations.append(a)
        for k in destinations:
            items[k]["category"] = answers[k]["category"]
            q = next(q for issue in selected for q in issue["questions"] if q["uid"] == k)
            verified = set(q["frames"])
            keep[k] = dict(answers[k], views=[v for v in answers[k]["views"] if v["frame"] in verified])
            for v in keep[k]["views"]:
                items[k]["boxes"][v["frame"]] = v["box"]
    links = []
    for edge in report["links"]:
        f = edge["photo"]
        a, b = (changes.get((edge[k], f), edge[k]) for k in ("source", "target"))
        if a == b:
            raise ValueError("A same-frame relation contradicts a merge")
        link = dict(source=a, target=b, relation=edge["relation"], photo=f)
        if link not in links:
            links.append(link)
    for u, row in keep.items():
        for field in ("peer", "host"):
            if field in row and row[field] not in items:
                keep[u] = {k: v for k, v in keep[u].items() if k != field}
    revised = measure(coverage, items, links, list(report["issues"]))
    return revised, keep, accepted, pending
