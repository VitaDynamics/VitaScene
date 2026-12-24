"""Read-only wall connections and projected opening evidence before wall cutting."""

from collections import defaultdict

from ..floorplan import _levels, _partition
from ..portals import EPS, _intersects, _occupied
from ..section import aperture
from .windows import BASELINE, KINDS, _overlaps, _views

MAX_SEAM = 0.08


def _connections(walls):
    """Adjacent boxes share a face or overlap in the uncut structural envelope."""
    neighbors = {key: set() for key in walls}
    for key, b in walls.items():
        for other, c in walls.items():
            if other >= key or _overlaps(b, c, 2) <= EPS:
                continue
            if _intersects(b, c, -EPS) and max(_overlaps(b, c, j) for j in (0, 1)) > EPS:
                neighbors[key].add(other)
                neighbors[other].add(key)
    return neighbors


def _joints(walls, neighbors, holes, eyes):
    """Offer a shared coordinate at one end of a wall, without moving its opposite end."""
    used = set()
    for key, b in walls.items():
        u = int(b[4] - b[1] > b[3] - b[0])
        n = 1 - u
        thickness = b[n + 3] - b[n]
        if b[u + 3] - b[u] < 1.5 * thickness:
            continue
        for side in (-1, 1):
            end = u + (3 if side > 0 else 0)
            start = b[end]
            # A transverse cap may already cover part of the extension.
            edge = start
            for other in neighbors[key]:
                c = walls[other]
                if (
                    c[u + 3] - c[u] <= 2 * thickness
                    and c[u] - EPS <= start <= c[u + 3] + EPS
                    and _overlaps(c, b, n) >= thickness * 0.8
                    and _overlaps(c, b, 2) >= 0.4
                ):
                    edge = side * max(side * edge, side * c[end])
            candidates = []
            for other, c in walls.items():
                if other == key or other in neighbors[key]:
                    continue
                stop = c[u if side > 0 else u + 3]
                gap = (stop - edge) * side
                if (
                    EPS < gap <= MAX_SEAM + EPS
                    and _overlaps(c, b, n) >= 0.02
                    and _overlaps(c, b, 2) >= 0.4
                ):
                    candidates.append((gap, other, stop))
            if not candidates:
                continue
            gap, target, stop = min(candidates)
            pair = frozenset((key, target))
            extension = b.copy()
            extension[u], extension[u + 3] = sorted((start, stop))
            if pair in used or _occupied(extension, holes, eyes):
                continue
            used.add(pair)
            yield (
                dict(
                    wall=key,
                    neighbor=target,
                    endpoint="xy"[u] + ("max" if side > 0 else "min"),
                    old_m=start,
                    shared_m=stop,
                    gap_m=round(gap, 5),
                ),
                extension,
            )


def _splits(scene, joints, eyes=None):
    """Prioritize seams that change connected rooms on the same grid as plan export."""
    if not joints:
        return
    for i, floors in enumerate(_levels(scene), 1):

        def count(objects, floors=floors, index=i):
            trial = dict(scene, objects=objects)
            return len(_partition(trial, floors, index, [], [], eyes=eyes)["spaces"])

        base = count(scene["objects"])
        for joint, box in joints[:12]:
            wall = dict(role="wall", id="__trial__", boxes=[box])
            if count([*scene["objects"], wall]) > base:
                joint["splits_plan"] = True


def _view_review(scene, scan, seen):
    rows, blockers, advice, suggestions = [], [], [], []
    citations = defaultdict(list)
    for i, op in enumerate(scene.get("openings", ())):
        for frame in op.get("evidence", ()):
            citations[frame].append(i)
    for i, op in enumerate(scene.get("openings", ())):
        glass = op["kind"] in KINDS
        refs = op.get("evidence", [])
        flags = []
        views, baseline, more, earlier = _views(scan, op, aperture(op), seen, flags)
        visible = [v["frame"] for v in views if v["status"] == "visible"]
        outside = [v["frame"] for v in views if v["status"] == "outside"]
        hidden = [v["frame"] for v in views if v["status"] == "occluded"]
        edge = [v["frame"] for v in views if v["status"] == "edge"]
        reused = {k: [j for j in citations[k] if j != i] for k in refs if len(citations[k]) > 1}
        blocked = bool(refs) and len(outside) == len(refs)
        rows.append(
            dict(
                index=i,
                kind=op["kind"],
                source="cited" if refs else "suggested",
                views=views,
                baseline_m=baseline,
                reused=reused,
                next_frames=more,
                observed_alternatives=earlier,
                flags=flags,
                blocked=blocked,
            )
        )
        tag = f"Opening {i} ({op['kind']} on {op.get('wall', 'untargeted')})"
        check = f"Recheck observed RGB {earlier}." if earlier else "Recheck host."
        if more and (not earlier or blocked):
            check += f" Try observe {more}."
        if blocked:
            blockers.append(
                f"{tag} outside ALL cited frames {outside}. {check} "
                "Correct wall/along or cite matching RGB cues. Remove if unsupported."
            )
        elif glass:
            if outside or hidden or edge or baseline < BASELINE:
                notes = []
                if outside:
                    notes.append(f"offscreen {outside}")
                if hidden:
                    notes.append(f"likely occluded {hidden}")
                if edge:
                    notes.append(f"borderline {edge}")
                if baseline < BASELINE:
                    notes.append("no separated support")
                if reused:
                    notes.append(f"shared photos {sorted(reused)}")
                advice.append(f"{tag} {', '.join(notes)}. {check}")
        elif not visible:
            advice.append(f"{tag} lacks clear projected depth. Verify jambs and location.")
        elif not set(visible).issubset(seen):
            suggestions.append(f"{tag} check jambs in RGB {visible}.")
    return rows, blockers, advice + suggestions


def review_shell(scene, scan, seen=None):
    """Inspect resolved openings on the original solids. Only certain frustum misses block."""
    walls = {
        f"{g['id']}/boxes/{j}": b[:6]
        for g in scene["objects"]
        if g["role"] == "wall"
        for j, b in enumerate(g.get("boxes", ()))
    }
    neighbors = _connections(walls)
    holes = [aperture(op) for op in scene.get("openings", ())]
    joints = list(_joints(walls, neighbors, holes, scan.poses[:, :3, 3]))
    _splits(scene, joints, scan.poses[:, :3, 3])
    joints.sort(key=lambda pair: not pair[0].get("splits_plan"))
    rows, blockers, advice = _view_review(scene, scan, set() if seen is None else seen)
    edits = []
    for joint, _ in joints:
        effect = " separates plan regions" if joint.get("splits_plan") else ""
        edits.append(
            f"{joint['gap_m'] * 100:.1f} cm seam to {joint['neighbor']}. "
            f"If continuous, {joint['wall']} {joint['endpoint']}={joint['shared_m']:.4g}{effect}. "
            "Preserve openings."
        )
    return dict(
        blockers=len(blockers),
        issues=blockers + edits + advice,
        adjacency={key: sorted(values) for key, values in neighbors.items()},
        joints=[j for j, _ in joints],
        views=rows,
    )
