"""Paired first hits in calibrated views. A missing ray is not a match."""

from collections import Counter

import numpy as np

from .object_review import TOL
from .surface_loss import SurfaceLoss


def transitions(ref, valid, before, after, owners=None):
    """Compare on an identical sensor mask, including the case of no model hit."""
    m0 = valid & (np.abs(before - ref) <= TOL)
    m1 = valid & (np.abs(after - ref) <= TOL)
    e0 = valid & (before > 0) & (before < ref - TOL)
    e1 = valid & (after > 0) & (after < ref - TOL)
    blank = ~np.isfinite(after)
    lost = m0 & ~m1
    gained = m1 & ~m0
    out = dict(
        before_matches=int(m0.sum()),
        after_matches=int(m1.sum()),
        before_early=int(e0.sum()),
        after_early=int(e1.sum()),
        gained=int(gained.sum()),
        lost=int(lost.sum()),
        early_to_blank=int((e0 & blank).sum()),
        early_to_match=int((e0 & m1).sum()),
        matched_to_blank=int((m0 & blank).sum()),
        new_early=int((e1 & ~e0).sum()),
        lost_item=0,
        gained_item=0,
        reassigned_item=0,
    )
    if owners is not None:
        old, new = owners
        out.update(
            lost_item=int((lost & (old >= 0)).sum()),
            gained_item=int((gained & (new >= 0)).sum()),
            reassigned_item=int((m0 & m1 & (old >= 0) & (old != new)).sum()),
        )
    return out


def _slots(view, ids):
    return np.asarray([ids.get(g["id"], -1) for g in view.scene["objects"]] + [-1], dtype="i4")


def protect_surface(delta):
    """Use classified evidence for wall edits, fail closed on unclassified counts."""
    reasons = []
    if delta["lost_item"] or delta["reassigned_item"]:
        reasons.append("matched_item_changed")
    classification = delta.get("classification", {})
    if delta["lost"] and (
        classification.get("protected", delta["lost"])
        or classification.get("supported_edge") != delta["lost"]
    ):
        reasons.append("measured_surface_lost")
    if delta["new_early"]:
        reasons.append("new_early_occlusion")
    if delta["early_to_blank"]:
        reasons.append("occlusion_to_blank")
    return reasons


def compare_views(before, after, *, moving=(), trace_reveals=(), trace_neighbors=False):
    """Normalized by stable group IDs, never by transient renderer slots."""
    s = before.scan
    if after.scan is not s:
        raise ValueError("Use the same calibrated scan and mask for both renders")
    ids = {
        k: i
        for i, k in enumerate(
            sorted({g["id"] for v in (before, after) for g in v.original["objects"] if g.get("items")})
        )
    }
    old, new = _slots(before, ids), _slots(after, ids)
    # Do not allow an improvement on a moved part to obscure a different
    # supported surface, including one that would still have similar depth.
    fixed = np.asarray([key not in moving for key in ids] + [False])
    neighbors = Counter()
    revealed = {uid: {"behind_mover": 0, "unexplained": 0} for uid in trace_reveals}
    if any(uid not in ids or uid in moving for uid in revealed):
        raise ValueError("Reveal attribution requires stationary furniture")
    total = Counter()
    changes = []
    losses = SurfaceLoss(before, after, moving)
    for i, z in enumerate(s.z):
        ok = s.valid[i] & (z > 0.25) & (z <= 4.0)
        if getattr(s, "dynamic", None) is not None:
            ok &= ~s.dynamic[i].astype(bool)
        _, d0, k0 = before.render(i)
        _, d1, k1 = after.render(i)
        stats = transitions(z, ok, d0, d1, (old[k0], new[k1]) if ids else None)
        if stats["gained"] or stats["lost"]:
            losses.observe(i, z, ok, d0, d1, k0, k1, old)
        if moving:
            source = old[k0]
            keep = fixed[source] & ok & (np.abs(d0 - z) <= TOL)
            changed = keep & ((source != new[k1]) | (np.abs(d1 - z) > TOL))
            stats["lost_stationary_item"] = int(changed.sum())
            if trace_neighbors and stats["lost_stationary_item"]:
                counts = np.bincount(source[changed], minlength=len(ids))
                neighbors.update({key: int(counts[j]) for key, j in ids.items() if counts[j]})
            stats["lost_structure"] = int(
                (ok & (source < 0) & (np.abs(d0 - z) <= TOL) & (np.abs(d1 - z) > TOL)).sum()
            )
            if revealed:
                # Object votes include sensor depths out to six metres. A newly visible
                # erroneous neighbour is only a reveal when the previous mover was even
                # closer on that same ray. Never excuse a new obstruction of a correct ray.
                valid = s.valid[i] & (z >= 0.25) & (z <= 6.0)
                if getattr(s, "dynamic", None) is not None:
                    valid &= ~s.dynamic[i].astype(bool)
                target = new[k1]
                early = valid & (d1 > 0) & (d1 < z - np.maximum(0.25, 0.10 * z))
                exposed = (source >= 0) & ~fixed[source] & (d0 > 0) & (d0 < d1)
                for uid, counts in revealed.items():
                    fresh = early & (target == ids[uid]) & (source != target)
                    counts["behind_mover"] += int((fresh & exposed).sum())
                    counts["unexplained"] += int((fresh & ~exposed).sum())
        total.update(stats)
        if (
            any(stats[k] for k in ("gained", "lost", "new_early", "early_to_blank", "reassigned_item"))
            or stats["before_early"] != stats["after_early"]
        ):
            changes.append(dict(frame=i, **stats))
    return dict(
        total,
        **({"reveals": revealed} if revealed else {}),
        **({"affected_items": dict(neighbors.most_common())} if trace_neighbors else {}),
        classification=losses.summary(total["lost"]),
        by_frame=changes,
        worst_lost=max((x["lost"] for x in changes), default=0),
        worst_new_early=max((x["new_early"] for x in changes), default=0),
    )
