"""Check the usable span through each cut and immediately outside both jambs."""

from ..section import aperture
from .shell import EPS

APPROACH = 0.20
END_MARGIN = 0.04  # Exclude thresholds and slight variations in lintel heights.


def _widest(start, end, spans):
    """Largest unobstructed interval after unioning projected wall segments."""
    cursor, widest = start, 0.0
    for left, right, _ in sorted(spans):
        widest = max(widest, left - cursor)
        cursor = max(cursor, right)
    return max(widest, end - cursor)


def _duplicate(a, b, normal):
    """Require essentially the same wall plane, horizontal span and storey."""
    if abs(a[normal] + a[normal + 3] - b[normal] - b[normal + 3]) > 2 * 0.04 + EPS:
        return False
    for axis in range(3):
        overlap = min(a[axis + 3], b[axis + 3]) - max(a[axis], b[axis])
        shorter = min(a[axis + 3] - a[axis], b[axis + 3] - b[axis])
        if overlap < 0.8 * shorter:
            return False
    return True


def _measure(cut, tangent, walls):
    normal = 1 - tangent
    start, end = cut[tangent], cut[tangent + 3]
    low, high = cut[normal], cut[normal + 3]
    margin = min(END_MARGIN, (cut[5] - cut[2]) / 4)
    bands = dict(negative=(low - APPROACH, low), through=(low, high), positive=(high, high + APPROACH))
    spans = {side: [] for side in bands}
    for key, box in walls:
        if min(cut[5] - margin, box[5]) <= max(cut[2] + margin, box[2]) + EPS:
            continue
        left = max(start, box[tangent])
        right = min(end, box[tangent + 3])
        if left + EPS >= right:
            continue
        for side, (a, b) in bands.items():
            if min(b, box[normal + 3]) > max(a, box[normal]) + EPS:
                spans[side].append((left, right, key))
    widths = {side: _widest(start, end, parts) for side, parts in spans.items()}
    return widths, sorted({key for parts in spans.values() for _, _, key in parts})


def review_doorways(original, prepared, wall_sources):
    """Review all wall groups, including uncut neighbours outside the named host.

    Treat the two approaches independently. Opposing jambs on different sides
    need not constrain the same cross section. Only wall solids count; leaves,
    trim and furniture have separate checks.
    """
    sources = wall_sources or {}
    walls = []
    for group in prepared["objects"]:
        if group["role"] == "wall":
            for j, box in enumerate(group.get("boxes", ())):
                key = f"{group['id']}/boxes/{j}"
                walls.append((sources.get(key, key), box))

    blockers, advice, approaches = [], [], []
    previous = {"x": [], "y": []}
    for index, opening in enumerate(original.get("openings", ())):
        if opening["kind"] not in ("door", "passage"):
            continue
        axis = opening["axis"]
        tangent = int(axis == "y")
        cut = aperture(opening)
        tag = f"Opening {index} ({opening['kind']} on {opening.get('wall', 'untargeted')})"
        matches = [i for i, other in previous[axis] if _duplicate(cut, other, 1 - tangent)]
        if matches:
            blockers.append(
                f"{tag} duplicates opening {matches[0]} on the same axis and level. "
                "Verify the jambs in RGB and submit one opening per physical doorway."
            )
        previous[axis].append((index, cut))
        widths, keys = _measure(cut, tangent, walls)
        side = min(widths, key=widths.get)
        clear, width = widths[side], opening["width"]
        lost = width - clear
        blocked = clear <= EPS or lost > max(0.10, 0.20 * width) + EPS
        if lost > EPS:
            location = "inside the cut" if side == "through" else f"on the {side} {'yx'[tangent]} side"
            state = "wall not cut through" if clear <= EPS else "reduced clear width"
            (blockers if blocked else advice).append(
                f"{tag} has {state} {location}, {clear:.3f} of {width:.3f} m clear. "
                f"Check {', '.join(keys[:6])}. Verify the host and depth, then adjust wall ends "
                "or the opening position against observed jambs."
            )
        approaches.append(
            dict(
                index=index,
                kind=opening["kind"],
                width_m=width,
                clear_width_m=round(clear, 6),
                sides_m={s: round(w, 6) for s, w in widths.items()},
                source_walls=keys,
                duplicates=matches,
                blocking=blocked or bool(matches),
            )
        )
    return dict(blockers=len(blockers), issues=blockers + advice, approaches=approaches)
