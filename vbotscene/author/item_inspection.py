"""Budgeted RGB queries. Only previously delivered frames can supply colour samples."""

from PIL import Image

from .scene_budget import budget_for
from .structure_protocol import errors
from .triangulate import triangulate


def inspect_items(session, args, media, available=None):
    schema = session.schemas["inspect_items"]
    limits = schema["properties"]
    photos = budget_for(session).photos
    batched = ("frames", "pixels", "landmarks") + (("zones",) if "zones" in limits else ())
    ordinary = {k: v for k, v in args.items() if k not in batched}
    invalid = list(errors(ordinary, schema))
    for key in batched:
        if not isinstance(args.get(key, []), list):
            invalid.append(f"{key} must be an array")
    if invalid:
        raise ValueError(" | ".join(invalid[:20]))
    scan = session.scan
    before = set(session.seen)
    delivered = before if available is None else available
    payload = dict(pixels=[])
    rejected = []
    frames = []
    probes = {}
    duplicates = 0
    deferred = []
    if args.get("landmarks"):
        fits = []
        landmarks = limits["landmarks"]["maxItems"]
        for j, observations in enumerate(args["landmarks"][:landmarks]):
            try:
                result = triangulate(scan, before.intersection(delivered), observations)
            except ValueError as e:
                rejected.append(["landmarks", j, str(e)])
                continue
            fits.append(dict(index=j, **result))
        payload["landmarks"] = fits
        if len(args["landmarks"]) > landmarks:
            payload["deferred_landmarks"] = [landmarks, len(args["landmarks"]) - 1]
    for i, f in enumerate(args.get("frames", [])):
        if type(f) is not int or not 0 <= f < scan.n:
            rejected.append(["frames", i, "invalid_frame"])
        elif f not in before and f not in frames:
            frames.append(f)
    zones = []
    for i, zone in enumerate(args.get("zones", [])):
        if zone in limits["zones"]["items"]["enum"]:
            zones.append(zone)
        else:
            rejected.append(["zones", i, "unknown_zone"])
    if zones:
        frames.extend(
            i for i in session.survey.spatial_plan.zone_views(zones, before) if i not in frames
        )
    for i, p in enumerate(args.get("pixels", [])):
        if not isinstance(p, list) or len(p) != 3 or any(type(x) is not int for x in p):
            rejected.append(["pixels", i, "expected_frame_u_v"])
            continue
        f, u, v = p
        if not (0 <= f < scan.n and 0 <= u < scan.width and 0 <= v < scan.height):
            rejected.append(["pixels", i, "out_of_range"])
        elif f not in delivered:
            rejected.append(["pixels", i, "inspect_rgb_first", f])
        elif tuple(p) in probes:
            duplicates += 1
        elif len(probes) < limits["pixels"]["maxItems"]:
            probes[tuple(p)] = None
        else:
            deferred.append(i)
    for f in dict.fromkeys(p[0] for p in probes):
        group = [p for p in probes if p[0] == f]
        points = scan.measure(f, [list(p[1:]) for p in group])
        with Image.open(scan.photos / f"{f:04d}.jpg") as im:
            rgb = im.convert("RGB")
            for p, xyz in zip(group, points, strict=True):
                probes[p] = [*p, xyz, "#{:02X}{:02X}{:02X}".format(*rgb.getpixel(p[1:]))]
    payload["pixels"] = list(probes.values())
    if "audit_version" in args:
        version = args["audit_version"]
        if version >= len(session.saved):
            rejected.append(["audit_version", version, "unknown_version"])
        else:
            start = args.get("offset", 0)
            rows = session.saved[version]["hard"]
            payload.update(audit=rows[start : start + 6], total=len(rows), offset=start)
    count = min(limits["frames"]["maxItems"], max(0, photos - len(before)))
    payload["opened"] = session.photos(frames[:count], media)
    if zones:
        current = session.survey.spatial_plan.context(session.seen)
        payload["zones"] = [row for row in current["regions"] if row["id"] in zones]
    already = list(dict.fromkeys(f for f in args.get("frames", []) if type(f) is int and f in before))
    remaining = [f for f in frames if f not in session.seen]
    if already:
        payload["already_available"] = already
    if remaining:
        payload["deferred_frames"] = remaining
        payload["remaining_photo_budget"] = max(0, photos - len(session.seen))
    if deferred:
        payload["deferred_pixel_indices"] = deferred
    if rejected:
        payload["rejected_parts"] = rejected
    if duplicates:
        payload["duplicate_samples"] = duplicates
    return payload
