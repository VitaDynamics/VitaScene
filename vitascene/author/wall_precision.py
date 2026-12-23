"""Offer a tighter wall face as a new sibling, never a waiver of a lost ray.

The original padded profile can hide a measured point at its return. Preserve the
back, head, opposite clearances and all objects. The caller must compile and
fully audit this option against the same unchanged parent.
"""

from copy import deepcopy

import numpy as np

from .contacts import TOL as CONTACT_TOL
from .contacts import _bodies, _inside
from .object_review import TOL
from .structure_compile import EPS, _edge, _profile_clear
from .surface_delta import protect_surface

# One unit of the contact report's four-decimal metre precision inside the
# surviving face, plus the compiler's rounding tolerance.
_RESERVE = 1e-4 + 2 * EPS


def _sites(before, after, edge, spec, delta):
    """Reproduce every loss on the calibrated host. Unexplained losses stop the trial."""
    s = before.scan
    if s is not after.scan or s.z.shape != (s.n, s.height, s.width):
        return None
    host = next(i for i, g in enumerate(before.scene["objects"]) if g["id"] == edge.key)
    if before.scene["objects"][host]["role"] != "wall":
        return None
    points, frames = [], set()
    for fr in delta["by_frame"]:
        if not fr["lost"]:
            continue
        i = fr["frame"]
        if i in frames or not 0 <= i < s.n:
            return None
        frames.add(i)
        z = s.z[i]
        valid = s.valid[i] & (z > 0.25) & (z <= 4.0)
        if getattr(s, "dynamic", None) is not None:
            valid &= ~s.dynamic[i].astype(bool)
        _, old, owner = before.render(i)
        _, new, _ = after.render(i)
        if not old.shape == new.shape == owner.shape == z.shape:
            return None
        lost = valid & (abs(old - z) <= TOL) & (abs(new - z) > TOL)
        if lost.sum() != fr["lost"] or np.any(owner[lost] != host):
            return None
        if not np.isfinite(new[lost]).all() or np.any(new[lost] < z[lost] - TOL):
            return None
        y, x = np.nonzero(lost)
        pose = s.poses[i]
        rays = np.c_[x, y, np.ones(len(y))] @ np.linalg.inv(s.K[i]).T @ pose[:3, :3].T
        points.append(pose[:3, 3] + rays * old[lost, None])
    if not points:
        return None
    xyz = np.concatenate(points)
    if len(xyz) != delta["lost"] or not np.isfinite(xyz).all():
        return None
    face = edge.at + spec["side"] * edge.half
    if np.any(abs(xyz[:, 1 - edge.u] - face) > 2 * EPS):
        return None
    if np.any((xyz[:, 2] < spec["bottom"] - EPS) | (xyz[:, 2] > spec["top"] + EPS)):
        return None
    return xyz[:, edge.u]


def _contact(item, edge, spec, end, limit):
    """Bound overlap even below contact tolerance, rejecting a coplanar side or solid strip."""
    u, n = edge.u, 1 - edge.u
    lo, hi = item.bounds.copy()
    # A missing face in the tested interval cannot license a change to another band.
    if lo[2] < spec["bottom"] - EPS or hi[2] > spec["top"] + EPS:
        return None
    if end:
        lo[u] = max(lo[u], limit)
    else:
        hi[u] = min(hi[u], limit)
    lo[n], hi[n] = max(lo[n], edge.at - edge.half), min(hi[n], edge.at + edge.half)
    if hi[n] <= lo[n] or hi[u] - lo[u] > CONTACT_TOL / 4:
        return None
    tris = item.triangles
    if tris is None or np.any(np.max(abs(tris[:, :, u] - limit), axis=1) <= EPS):
        return None
    if hi[u] <= lo[u]:
        return dict(edge_contact_mm=0.0, upper_ml=0.0, estimated_ml=0.0)
    size = hi - lo
    volume = float(size.prod())
    # Keep the entire envelope below the ordinary hard contact volume. Also
    # reject any overlap at or above contacts._pair's minimum sampled volume.
    if volume >= 0.0002:
        return None
    samples = []
    for count in (
        np.clip(np.ceil(size / 0.022), 4, 16),
        2 * np.clip(np.ceil(size / CONTACT_TOL), 4, 32),
    ):
        axes = [a + d * (np.arange(k) + 0.5) / k for a, d, k in zip(lo, size, count, strict=True)]
        samples.append(float(_inside(tris, axes).mean()) * volume)
    if max(samples) >= 0.000008:
        return None
    return dict(
        edge_contact_mm=round(float(size[u]) * 1000, 4),
        upper_ml=round(volume * 1e6, 4),
        estimated_ml=round(max(samples) * 1e6, 4),
    )


def _refine(before, after, option, proposal):
    ev = option["evidence"]
    if (
        option["kind"] != "wall_face"
        or not option["automatic"]
        or option.get("positions")
        or option.get("move")
        or ev.get("hidden")
        or "precision" in ev
        or ev["members"] != [option["uid"]]
        or proposal["target"] != option["uid"]
        or proposal["kind"] != option["kind"]
        or proposal["evidence"] != ev
        or proposal["reasons"] != ["measured_surface_lost"]
        or proposal["structure_check"]["reasons"]
        or proposal["shared_rays"]["lost_hits"]
        or proposal["shared_rays"]["new_obstructions"]
        or not proposal["after"]["positive_pair"]
        or not proposal["after"]["cited_depth_pair"]
    ):
        return None
    delta = proposal["delta"]
    if protect_surface(delta) != ["measured_surface_lost"] or (
        delta["classification"]["lost_by_cause"]["structure_core"] != delta["lost"]
    ):
        return None
    doc = option["doc"]
    row = next(e for e in doc["edges"] if e["id"] == ev["wall"])
    edge = _edge(row["id"], row, doc.get("height", 2.7))
    spec = row["recess"]
    if (
        edge.kind != "wall"
        or row.get("transferred_to")
        or spec["side"] not in (-1, 1)
        or not 0 < spec["depth"] <= 2 * edge.half - 0.04
        or any(ev[k] != v for k, v in spec.items())
    ):
        return None
    positions = _sites(before, after, edge, spec, delta)
    if positions is None:
        return None
    lo, hi = spec["span"]
    if np.min(positions) < lo - EPS or np.max(positions) > hi + EPS:
        return None
    # Only one end may move. Interior observations, incompatible sides and
    # returns that would consume a substantial part of the item are ineligible.
    end = int(hi - positions.min() < positions.max() - lo)
    span = list(spec["span"])
    span[end] = round(float(positions.min() - _RESERVE if end else positions.max() + _RESERVE), 6)
    if span[1] - span[0] < 0.12 or not _profile_clear(edge, *span, spec["bottom"], spec["top"], False):
        return None
    item = next(b for b in _bodies(before.full, ()) if b.key == option["uid"] + "/items/0")
    if item.bounds[0, edge.u] < lo - EPS or item.bounds[1, edge.u] > hi + EPS:
        return None
    contact = _contact(item, edge, spec, end, span[end])
    if contact is None:
        return None
    candidate = deepcopy(option)
    next(e for e in candidate["doc"]["edges"] if e["id"] == edge.key)["recess"]["span"] = span
    candidate["evidence"].update(
        span=span, precision=dict(original_span=[lo, hi], protected_rays=len(positions), **contact)
    )
    return candidate


def refine(before, after, option, proposal):
    """Return at most one unapproved wall_face option. Keep the failed trial and its evidence intact."""
    try:
        return _refine(before, after, option, proposal)
    except (
        AttributeError,
        IndexError,
        KeyError,
        StopIteration,
        TypeError,
        ValueError,
        np.linalg.LinAlgError,
    ):
        return None
