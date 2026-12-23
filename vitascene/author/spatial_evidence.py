"""Project registered surface IDs into photos, then restrict object claims to those samples."""

import re
from collections import defaultdict
from io import BytesIO
from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .observation_coverage import BASELINE, PITCH
from .protocol import array, tool
from .scan import jpeg


def install(studio):
    item = next(t["function"] for t in studio.specs if t["function"]["name"] == "locate_asset")
    item["description"] = (
        "Bind ONE real instance to observed surface IDs before submit. Give persistent uid, "
        "current slot key group/items/i, assembly, category, anchor_ids, perceived #RRGGBB "
        "appearance and facing. Only use IDs from delivered views. Optional tight rectangles "
        "[frame,x0,y0,x1,y1] on previous RGBs refine a patch or recover an unlabeled face."
    )
    params = item["parameters"]
    fields = params["properties"]
    string = dict(type="string")
    aids = array(string, 1, 8)
    fields["category"]["enum"].extend(["chair", "screen", "other"])
    fields.update(
        uid=string,
        appearance=string,
        facing=string,
        anchor_ids=aids,
        size=array(dict(type="number"), 3, 3),
    )
    params["required"] = ["uid", "key", "assembly", "category"]
    studio.specs.extend(
        [
            tool(
                "inspect_anchors",
                "See near RGB pairs for surface IDs. Or give one previously opened frame to list its visible surfaces. Wait one response before binding.",
                dict(anchor_ids=aids, frame=dict(type="integer", minimum=0)),
            ),
            tool(
                "classify_surfaces",
                "Record non-asset evidence for indicated surfaces seen in photos. Keep unresolved when unsure. Classification never adds geometry.",
                dict(
                    anchor_ids=array(string, 1, 32),
                    kind=dict(
                        type="string",
                        enum=["structure", "dynamic", "reflection", "misread", "uncertain"],
                    ),
                    reason=string,
                ),
                ["anchor_ids", "kind", "reason"],
            ),
        ]
    )
    studio.rules = {t["function"]["name"]: t["function"]["parameters"] for t in studio.specs}


def annotated(scan, obs, frame, visible):
    """Mark actual first-hit samples; never paint an entire rectangle as foreground."""
    canvas = Image.open(BytesIO(scan.photo(frame)[1])).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=13)
    labels = []
    for a, v in visible:
        uv = obs.samples(a, frame)
        color = (255, 196, 41) if v["primary"] else (154, 201, 249)
        draw.point([tuple(map(int, p)) for p in uv[:: max(1, len(uv) // 200)]], fill=color)
        u, y = v["uv"]
        w, h = draw.textbbox((0, 0), a, font=font)[2:]
        for x0, y0 in [
            (u + 5, y - 9),
            (u - w - 9, y - 9),
            (u - w // 2, y - h - 12),
            (u - w // 2, y + 9),
        ]:
            x0 = max(0, min(x0, scan.width - w - 5))
            y0 = max(0, min(y0, scan.height - h - 5))
            if all(x0 + w + 4 < x or x0 > x2 or y0 + h + 4 < y1 or y0 > y2 for x, y1, x2, y2 in labels):
                break
        labels.append((x0, y0, x0 + w + 4, y0 + h + 4))
        draw.line((u, y, x0 + w // 2, y0 + h // 2), fill=color, width=1)
        draw.ellipse((u - 3, y - 3, u + 3, y + 3), fill=color, outline="black")
        draw.rectangle(labels[-1], fill=(16, 24, 30))
        draw.text((x0 + 2, y0 + 1), a, font=font, fill=color)
    return jpeg(canvas)


def _crop(grid, rows, rect):
    if rect is None or not len(rows):
        return rows
    x, y, u, v = rect
    a, b = (grid.uv[rows] * grid.step).T
    return rows[(a >= x) & (a < u) & (b >= y) & (b < v)]


def _in_frame(scan, seen, rectangles):
    bounds = {}
    for i, x, y, u, v in rectangles:
        if i not in seen or i in bounds or not (0 <= x < u <= scan.width and 0 <= y < v <= scan.height):
            raise ValueError(
                "Use distinct previously opened frames and valid half-open pixel rectangles"
            )
        bounds[i] = [x, y, u, v]
    return bounds


def locate(
    obs,
    seen,
    *,
    key,
    category,
    assembly,
    uid,
    anchor_ids=(),
    rectangles=(),
    appearance=None,
    facing=None,
):
    """Only triangulated shared near cells can supply a metric surface. Crops restrict evidence."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+/(items|boxes)/(0|[1-9][0-9]*)", key):
        raise ValueError("Use the current component key group/items/i or group/boxes/i")
    if not anchor_ids and not rectangles:
        raise ValueError("Pass anchor_ids from marked RGBs, or tight rectangles in already opened RGBs")
    grid, scan = obs.coverage, obs.scan
    bounds = _in_frame(scan, seen, rectangles)
    if set(anchor_ids) - obs.records.keys():
        raise ValueError("Unknown surface ID. Use inspect_anchors(frame) to list available IDs.")
    allowed = set(bounds) if bounds else set(seen)
    by_patch = {}
    for aid in dict.fromkeys(anchor_ids or obs.records):
        per_view = {}
        for v in obs.records[aid]["views"]:
            i = v["frame"]
            if i not in allowed or not v["primary"]:
                continue
            rows = _crop(grid, obs.sample_indices(aid, i), bounds.get(i))
            if len(rows) >= 3:
                per_view[i] = rows
        if per_view:
            by_patch[aid] = per_view
    if anchor_ids and set(anchor_ids) - by_patch.keys():
        ids = sorted(set(anchor_ids) - by_patch.keys())
        if not bounds or by_patch:
            raise ValueError(
                f"{ids} lack near visible samples here. Use inspect_anchors, or reframe with tight rectangles only."
            )
        # A supplied but contradictory ID must never be awarded a different surface.
        raise ValueError(
            f"{ids} not visible in your crops. Correct IDs or omit them for fresh back-projection."
        )
    candidates = []
    for aid, per_view in by_patch.items():
        cells = {i: set(grid.ids[rows].tolist()) for i, rows in per_view.items()}
        shared = set()
        for i, j in combinations(cells, 2):
            if np.linalg.norm(scan.eyes[i] - scan.eyes[j]) >= BASELINE:
                shared.update(cells[i] & cells[j])
        candidates.append((len(shared), sum(map(len, per_view.values())), aid, shared))
    candidates.sort(key=lambda x: x[:2], reverse=True)
    ambiguous = False
    if not anchor_ids:
        # A crop may contain several surfaces. Don't automatically combine unrelated faces.
        ambiguous = len(candidates) > 1 and candidates[1][0] > 0.70 * candidates[0][0]
        candidates = candidates[:1]
    active = [x[2] for x in candidates]
    per_frame = defaultdict(list)
    for aid in active:
        for i, rows in by_patch[aid].items():
            per_frame[i].extend(rows.tolist())
    frames = sorted(per_frame, key=lambda i: -len(per_frame[i]))
    if len(frames) > 6:
        keep = list(dict.fromkeys(i for aid in active for i in obs.pair(aid, by_patch[aid])))
        frames = list(dict.fromkeys(keep + frames))[:6]
    # Derive the supported surface from exactly the samples actually bound to the instance.
    samples = {i: np.unique(per_frame[i]) for i in frames}
    cells = {i: set(grid.ids[rows].tolist()) for i, rows in samples.items()}
    shared = set()
    for i, j in combinations(frames, 2):
        if np.linalg.norm(scan.eyes[i] - scan.eyes[j]) >= BASELINE:
            shared.update(cells[i] & cells[j])
    boxes = []
    witness = {}
    for i, rows in samples.items():
        uv = grid.uv[rows] * grid.step
        lo = np.maximum(0, uv.min(0) - 2)
        hi = np.minimum([scan.width, scan.height], uv.max(0) + 3)
        boxes.append([i, *bounds.get(i, lo.tolist() + hi.tolist())])
        witness[str(i)] = (uv[:, 1] * scan.width + uv[:, 0]).tolist()
    result = dict(
        key=key,
        uid=uid,
        category=category,
        assembly=assembly,
        anchor_ids=active,
        rectangles=boxes,
        appearance=appearance,
        facing=facing,
        sample_pixels=witness,
        cells=len(shared),
    )
    if not boxes:
        # Keep a weak reference inspectable for recovery, never turn context into a vote.
        result.update(status="insufficient_shared_surface", rectangles=list(rectangles))
    elif len(boxes) == 1:
        result["status"] = "single_view"
    elif ambiguous:
        result["status"] = "ambiguous_surface"
    elif len(shared) < 6:
        result["status"] = "insufficient_shared_surface"
    else:
        pts = grid.centers[sorted(shared)]
        lo, hi = np.quantile(pts, [0.025, 0.975], axis=0)
        c = pts[np.linalg.norm(pts - np.median(pts, axis=0), axis=1).argmin()]
        result.update(
            status="measured_surface",
            visible_bounds_m=np.r_[lo - PITCH / 2, hi + PITCH / 2].round(4).tolist(),
            center_m=c.round(4).tolist(),
        )
    return result
