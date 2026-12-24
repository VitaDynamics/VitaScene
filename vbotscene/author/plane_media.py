"""Metric slices and image-space projections of candidate vertical planes."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .planes import HEIGHTS
from .scan import jpeg

_INK, _PLANE, _GAP, _PATH = "#183449", "#204CAF", "#E78914", "#A93776"
_SURFACE, _FREE, _CONFLICT = "#126E67", "#CEF0F3", "#A75325"


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow 10.0
        return ImageFont.load_default()


def _map_bounds(scan, stable, candidates):
    # Keep the full track and all candidates. Suppress distant stray returns.
    points = [scan.eyes[:, :2]]
    if len(stable):
        points.append(np.quantile(stable[:, :2], [0.005, 0.995], axis=0))
    points.extend([c["start"], c["end"]] for c in candidates)
    xy = np.vstack(points)
    return np.floor(xy.min(0) - 0.35), np.ceil(xy.max(0) + 0.35)


def _label_box(a, b, width, occupied, bounds):
    """Seek a short leader that leaves other labels and plane segments uncovered."""
    horizontal = abs((b - a)[0]) >= abs((b - a)[1])
    half = np.array([width // 2, 12])
    options = []
    for gap in (10, 24, 40, 64, 92):
        for t in (0.5, 0.28, 0.72, 0.1, 0.9):
            anchor = a + (b - a) * t
            for side in (1, -1):
                offset = np.array([0, side]) if horizontal else np.array([side, 0])
                center = anchor + offset * (half + gap)
                center = np.clip(center, bounds[0] + half, bounds[1] - half).round().astype(int)
                lo, hi = center - half, center + half
                overlap = np.minimum(hi + 3, occupied[:, 1]) - np.maximum(lo - 3, occupied[:, 0])
                penalty = np.maximum(overlap, 0).prod(1).sum()
                result = (anchor, center, [lo, hi])
                if not penalty:
                    return result
                options.append((penalty, result))
    return min(options, key=lambda item: item[0])[1]


def _segments(draw, candidates, to_uv, bounds):
    if not candidates:
        return
    lines = to_uv([[c["start"], c["end"]] for c in candidates])
    occupied = np.stack((lines.min(1) - 2, lines.max(1) + 2), axis=1)
    labels = []
    font = _font(16)
    for c, (a, b) in zip(candidates, lines, strict=True):
        draw.line([*a, *b], _PLANE, 5)
        for opening in c.get("openings", []):
            step = (b - a) / c["length_m"]
            p = a + opening["start_m"] * step
            q = a + opening["end_m"] * step
            draw.line([*p, *q], _GAP, 5)
        width = int(draw.textlength(c["id"], font)) + 12
        anchor, center, box = _label_box(a, b, width, occupied, bounds)
        occupied = np.vstack([occupied, [box]])
        labels.append((box, center, c["id"]))
        draw.line([*anchor, *center], _PLANE, 2)
    for (lo, hi), center, name in labels:
        draw.rounded_rectangle([*lo, *hi], radius=5, fill="white", outline=_PLANE, width=2)
        draw.text(tuple(center), name, _PLANE, font=font, anchor="mm")


def plan_sheet(scan, plan, candidates):
    """Plan and five exact voxel layers in the same world XY window."""
    surface = scan.centers[getattr(plan, "layout", plan.stable)]
    through = plan.centers[plan.clear]
    conflicts = scan.centers[plan.disputed]
    lo, hi = _map_bounds(scan, surface, candidates)
    dx, dy = hi - lo
    width = 1240
    bottom = int(np.clip(1120 * dy / dx, 510, 960)) + 112
    image = Image.new("RGB", (width, bottom + 296), "white")
    draw = ImageDraw.Draw(image)
    font = _font(16)
    draw.rectangle((0, 0, width, 42), fill=_INK)
    draw.text((16, 8), f"VERTICAL PLANES    /    {len(candidates)} candidates", "white", font=_font(21))
    draw.text((752, 12), "World metres    +X right    +Y up    |    White = unknown", "white", font=font)
    for x, color, label in (
        (16, _PLANE, "Candidate"),
        (167, _GAP, "Possible opening"),
        (380, _PATH, "Camera path"),
        (561, _SURFACE, "Stable surface"),
        (766, _FREE, "Free in slice"),
        (938, _CONFLICT, "Conflicting rays in slice"),
    ):
        draw.rectangle((x, 57, x + 16, 73), fill=color)
        draw.text((x + 24, 55), label, _INK, font=font)

    def panel(rect, level=None):
        x0, y0, w, h = rect
        scale = min(w / dx, h / dy)
        center = np.array([x0 + w / 2, y0 + h / 2])
        origin = (lo + hi) / 2

        def to_uv(points):
            return center + (np.asarray(points) - origin) * [scale, -scale]

        def cells(points, color):
            p = points[:, :2]
            keep = ((p >= lo) & (p < hi)).all(1)
            if level is not None:
                keep &= np.floor(points[:, 2] / scan.pitch) == np.floor(level / scan.pitch)
            else:
                keep &= (points[:, 2] > 0.1) & (points[:, 2] < 2.2)
            xy = np.unique(p[keep], axis=0)
            uv = to_uv(xy)
            radius = scan.pitch * scale / 2
            start = (uv - radius).round().astype(int)
            end = np.maximum(start, (uv + radius).round().astype(int) - 1)
            for box in np.column_stack((start, end)).tolist():
                draw.rectangle(box, color)

        top_left = to_uv([lo[0], hi[1]])
        bottom_right = to_uv([hi[0], lo[1]])
        draw.rectangle([*top_left, *bottom_right], outline="#BCD1DC")
        if level is not None:
            cells(through, _FREE)
            cells(conflicts, _CONFLICT)
            cells(surface, _SURFACE)
            return
        cells(surface, "#9DCDC5")
        grid_step = max(1, int(np.ceil(54 / scale)))
        for x in np.arange(lo[0], hi[0] + 0.1, grid_step):
            u = to_uv([x, 0])[0]
            draw.line((u, top_left[1], u, bottom_right[1]), "#DAE5EA")
            draw.text((u, top_left[1] - 22), f"{x:g}", _INK, font=font, anchor="mt")
        for y in np.arange(lo[1], hi[1] + 0.1, grid_step):
            v = to_uv([0, y])[1]
            draw.line((top_left[0], v, bottom_right[0], v), "#DAE5EA")
            draw.text((top_left[0] - 11, v), f"{y:g}", _INK, font=font, anchor="rm")
        draw.line(to_uv(scan.eyes[:, :2]).flatten().tolist(), _PATH, 2)
        _segments(draw, candidates, to_uv, np.array([[52, 110], [width - 10, bottom]]))

    panel((72, 112, width - 108, bottom - 120))
    draw.text(
        (16, bottom + 7),
        f"Horizontal slices   /   {100 * scan.pitch:g} cm voxels   /   Height above ground   /   Shared XY bounds",
        _INK,
        font=font,
    )
    for j, z in enumerate(HEIGHTS):
        x = 14 + j * 244
        draw.text((x + 115, bottom + 34), f"{z:.1f} m", _INK, font=_font(18), anchor="mt")
        panel((x, bottom + 63, 230, 216), z)
    return jpeg(image)


def _project(scan, candidate, i):
    """Intersect calibrated pixel-centre rays with the finite vertical rectangle."""
    a, b = np.array([candidate["start"], candidate["end"]], dtype=float)
    tangent = (b - a) / np.linalg.norm(b - a)
    normal = np.array([-tangent[1], tangent[0]])
    eye = scan.eyes[i]
    y, x = np.ogrid[: scan.height, : scan.width]
    rx, ry, rz = (r[0] * x + r[1] * y + r[2] for r in scan.unproject[i])
    den = rx * normal[0] + ry * normal[1]
    depth = np.divide((a - eye[:2]) @ normal, den, out=np.zeros_like(den), where=np.abs(den) > 1e-9)
    along = (eye[:2] - a) @ tangent + depth * (rx * tangent[0] + ry * tangent[1])
    z = eye[2] + depth * rz
    low, high = candidate.get("z_range_m", (HEIGHTS[0], HEIGHTS[-1]))
    inside = (depth > 0) & (along >= 0) & (along <= np.linalg.norm(b - a)) & (z >= low) & (z <= high)
    return inside


def candidate_sheet(scan, candidate, i):
    """Outline only the projected extent. RGB pixel coordinates and framing are unchanged."""
    _, photo = scan.photo(i)
    with Image.open(BytesIO(photo)) as src:
        image = src.convert("RGB")
    inside = _project(scan, candidate, i)
    if inside.any():
        mask = Image.fromarray(inside.astype("uint8") * 255)
        # Draw inside the silhouette, including image edges if the plane fills the view.
        padded = Image.new("L", (image.width + 8, image.height + 8))
        padded.paste(mask, (4, 4))
        for k, color in ((7, _INK), (5, "#00FCE1")):
            inner = np.asarray(padded.filter(ImageFilter.MinFilter(k)))[4:-4, 4:-4]
            image.paste(color, mask=Image.fromarray(inside & (inner == 0)))
    draw = ImageDraw.Draw(image)
    title = f"{candidate['id']}    RGB {i}    " + ("Projection only" if inside.any() else "Outside view")
    font = _font(max(13, min(20, image.width // 32)))
    draw.rounded_rectangle((5, 5, 24 + draw.textlength(title, font), 30), 4, fill=_INK)
    draw.text((13, 17), title, "white", font=font, anchor="lm")
    return jpeg(image)
