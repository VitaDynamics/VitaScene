"""Keep physical face identifiers distinct from a semantic vote on their relationship."""

from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw

from .loop import image, pack, text
from .profile_frame import basis
from .structure_survey import jpeg

OPTIONS = [
    "fixed_step",
    "fixed_bench",
    "fixed_counter",
    "window_base",
    "bay_window",
    "separate",
    "movable",
    "unknown",
]
GUIDE = """For profile cases compare A (lower face), B (recessed face) and optional C (intervening
surface). The letters identify actual visible pixels, never a shared target centre. Check the surroundings.
When yaw_deg is present axis/span/at are local. path_xy gives the rear endpoints in room coordinates.
Choose fixed_step if A and B form one fixed two-level solid with uncertain function. Use fixed_bench
or fixed_counter only with visible functional cues. For a bench look for a continuous seat and upright
back attached to the building. window_base means a simple sill below an existing window.
Choose bay_window for a deep window alcove with a projecting ledge and recessed framed window B.
Neither choice fills the upper opening. C can be a separate foreground cover on the ledge.
Depth alone cannot identify a window. Choose separate for unrelated A/B, movable for
loose furniture, unknown for uncertain attachment. Do not decide path clearance or report dimensions."""


def _faces(fit):
    yield "A", fit["front"], 0.06, fit["low"]
    yield "B", fit["back"], fit.get("back_bottom", fit["low"]), fit["high"]
    if fit.get("middle") is not None:
        yield "C", *fit["middle"]


def _visible(scan, i, fit, face):
    """Use a real supported pixel within the face. A projected centroid can land on an occluder."""
    _, at, z0, z1 = face
    if z1 <= z0:
        return None
    u = int(fit["axis"] == "y")
    p, q = np.meshgrid(np.linspace(*fit["span"], 15), np.linspace(z0, z1, 12))
    xyz = np.full((p.size, 3), float(at))
    xyz[:, u], xyz[:, 2] = p.ravel(), q.ravel()
    if fit.get("yaw_deg"):
        xyz = xyz @ basis(fit["yaw_deg"])
    delta = xyz - scan.eyes[i]
    camera = delta @ scan.poses[i, :3, :3]
    uv = camera @ scan.K[i].T
    x, y = np.rint(uv[:, :2] / np.maximum(uv[:, 2:], 0.1)).astype(int).T
    dist = np.linalg.norm(delta, axis=1)
    take = np.flatnonzero(
        (camera[:, 2] > 0.20)
        & (dist <= 4)
        & (x >= 1)
        & (x < scan.width - 1)
        & (y >= 1)
        & (y < scan.height - 1)
    )
    if not len(take):
        return None
    ix = i, y[take], x[take]
    good = scan.valid[ix] & (abs(scan.z[ix] / camera[take, 2] - 1) * dist[take] < 0.085)
    if getattr(scan, "dynamic", None) is not None:
        good &= ~scan.dynamic[ix]
    hits = take[good]
    if len(set(zip(x[hits], y[hits], strict=True))) < 5:
        return None
    error = np.linalg.norm(xyz[hits] - xyz.mean(axis=0), axis=1)
    j = hits[np.argmin(error)]
    return dict(pixel=[int(x[j]), int(y[j])], support=len(hits))


def cases(scan, fits, limit):
    """Only expose pairs visible together from at least two separated cameras."""
    result = []
    for fit in fits:
        faces = list(_faces(fit))
        views = []
        for i in dict.fromkeys(fit["frames"]):
            marks = {f[0]: v for f in faces if (v := _visible(scan, i, fit, f))}
            if "A" not in marks or "B" not in marks:
                continue
            if np.linalg.norm(np.subtract(marks["A"]["pixel"], marks["B"]["pixel"])) < 8:
                continue
            views.append(dict(frame=int(i), marks=marks))
        pairs = []
        for a, b in combinations(views, 2):
            d = np.linalg.norm(scan.eyes[a["frame"]] - scan.eyes[b["frame"]])
            if d >= 0.20:
                score = sum(min(v["marks"][k]["support"] for k in "AB") for v in [a, b])
                pairs.append((score * min(d, 0.7), [a, b]))
        if not pairs:
            continue
        pair = max(pairs, key=lambda v: v[0])[1]
        result.append(
            dict(
                id=fit["id"],
                kind="profile",
                axis=fit["axis"],
                span=fit["span"],
                **{k: fit[k] for k in ("yaw_deg", "path_xy", "local_span") if k in fit},
                options=OPTIONS,
                faces={f[0]: dict(id=fit["id"] + "_" + f[0], at=f[1], z=list(f[2:])) for f in faces},
                frames=[v["frame"] for v in pair],
                views=pair,
            )
        )
        if len(result) >= limit:
            break
    return result


def add_case(media, case, rgb):
    fields = ("id", "axis", "span", "faces", "options", "yaw_deg", "path_xy", "local_span")
    media.append(text(pack({k: case[k] for k in fields if k in case})))
    for view in case["views"]:
        i = view["frame"]
        with Image.open(rgb / f"{i:04d}.jpg") as source:
            im = source.convert("RGB")
        draw = ImageDraw.Draw(im)
        for letter, mark in view["marks"].items():
            x, y = mark["pixel"]
            c = {"A": "#ffb703", "B": "#00ffff", "C": "#f689ff"}[letter]
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline=c, width=2)
            tx = x + 7 if x < im.width - 22 else x - 16
            draw.text((tx, max(0, y - 7)), letter, fill=c, stroke_width=2, stroke_fill="black")
        media.extend([text(pack(view)), image(jpeg(im))])


def description(fit):
    record = dict(
        id=fit["id"],
        axis=fit["axis"],
        span=fit["span"],
        faces={fit["id"] + "_" + k: [d, lo, hi] for k, d, lo, hi in _faces(fit)},
    )
    for key in ("profile", "window", "unresolved", "yaw_deg", "path_xy", "local_span", "source_span"):
        if key in fit:
            record[key] = fit[key]
    return record
