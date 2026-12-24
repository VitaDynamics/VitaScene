"""Spatial work index. Use the structural overview's metric projection and run IDs."""

import numpy as np

from .plane_media import _font
from .scan import jpeg

INK = "#173442"
FILL = ("#92d8c9", "#f4cb97", "#b8cdec", "#edb0b4", "#c3df9f", "#d1bce8")


def draw_regions(survey, regions, graph, pitch, coverage):
    im, draw, uv, lo, hi, scale = survey.map_canvas(graph=graph)
    draw.text((38, 22), "Observation regions", fill=INK, font=_font(25))
    draw.text(
        (38, 55),
        "Z = work area   /   B = candidate boundary   /   Green = camera path   /   +Y up",
        fill=INK,
        font=_font(16),
    )
    paired = sum(r["separated_views"] for r in coverage)
    draw.text(
        (1150, 26), f"Two viewpoints   {paired} / {len(coverage)}", fill=INK, font=_font(18), anchor="ra"
    )
    draw.text((1150, 55), "Amber = needs another view", fill="#905415", font=_font(15), anchor="ra")
    step = max(1, int(np.ceil(58 / scale)))
    for x in np.arange(lo[0], hi[0] + 0.1, step):
        draw.line((uv(x, lo[1]), uv(x, hi[1])), fill="#e1e9ec")
        draw.text(uv(x, hi[1]), f"{x:g}", fill=INK, anchor="mb", font=_font(14))
    for y in np.arange(lo[1], hi[1] + 0.1, step):
        draw.line((uv(lo[0], y), uv(hi[0], y)), fill="#e1e9ec")
        draw.text(uv(lo[0] - 0.1, y), f"{y:g}", fill=INK, anchor="rm", font=_font(14))
    labels = []
    for i, region in enumerate(regions):
        points = region.tiles * pitch
        for x, y in points:
            draw.rectangle([uv(x, y + pitch), uv(x + pitch, y)], fill=FILL[i % len(FILL)])
        # Label a measured patch, including for L-shaped and disjoint footprints.
        ix = np.argmin(np.linalg.norm(points - points.mean(axis=0), axis=1))
        labels.append((region.id, uv(*(points[ix] + pitch / 2))))
    occupied = [point for _, point in labels]
    for run in graph["runs"]:
        a, b = uv(*run["a"]), uv(*run["b"])
        draw.line([a, b], fill="#476979", width=2)
        x, y = np.mean([a, b], axis=0)
        if np.linalg.norm(np.subtract(a, b)) > 60 and not any(
            abs(x - u) < 50 and abs(y - v) < 26 for u, v in occupied
        ):
            occupied.append((x, y))
            draw.text(
                (x, y),
                run["id"],
                fill=INK,
                font=_font(13),
                anchor="mm",
                stroke_width=2,
                stroke_fill="white",
            )
    path = [uv(x, y) for x, y in survey.static.eyes[:, :2]]
    if len(path) > 1:
        draw.line(path, fill="white", width=5)
        draw.line(path, fill="#096657", width=2)
    for (name, (x, y)), row in zip(labels, coverage, strict=True):
        color = INK if row["separated_views"] else "#905415"
        draw.rounded_rectangle((x - 25, y - 14, x + 25, y + 14), radius=6, fill=color, outline="white")
        draw.text((x, y), name, fill="white", anchor="mm", font=_font(17))
    # A tall survey leaves a natural margin for a lookup table without rescaling the map.
    if labels and uv(*hi)[0] < 860:
        draw.text((890, 115), "Opened RGB frames", fill=INK, font=_font(20))
        draw.text((890, 146), "Up to three per work area", fill=INK, font=_font(15))
        for i, row in enumerate(coverage):
            y = 194 + i * min(34, 628 // len(labels))
            draw.rectangle((890, y - 7, 901, y + 7), fill=FILL[i % len(FILL)])
            draw.text((911, y), row["id"], fill=INK, font=_font(16), anchor="lm")
            ids = row["citable_rgb"]
            caption = "   ".join(map(str, ids[:3])) if ids else "Uncovered"
            draw.text((968, y), caption, fill=INK, font=_font(16), anchor="lm")
    if not labels:
        draw.text((595, 467), "Insufficient near-field support", fill=INK, anchor="mm", font=_font(18))
    return jpeg(im)
