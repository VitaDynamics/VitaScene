"""Per-scene placement reserves and fair, auditable work queues for adaptive runs."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

from ..compiler import dump
from .protocol import array, record, tool
from .structure_protocol import errors


def defer_tool():
    entry = record(
        dict(uid=dict(type="string", maxLength=90), reason=dict(type="string", maxLength=240)),
        ["uid", "reason"],
    )
    return tool(
        "defer_items",
        "Explain unresolved UIDs from the current focus. No deletion, placement, "
        "or acceptance. Cite the missing evidence or conflicting identity.",
        dict(rows=array(entry, 1, 8)),
        ["rows"],
    )


def deferrals(args, focus):
    problems = list(errors(args, defer_tool()["function"]["parameters"]))
    if problems:
        raise ValueError(" | ".join(problems[:8]))
    allowed = {r["uid"] for r in focus.get("revisit", [])}
    for row in args["rows"]:
        if row["uid"] not in allowed or not row["reason"].strip():
            raise ValueError("Give each focused UID once with a specific evidence gap")
        allowed.remove(row["uid"])
    return args["rows"]


@dataclass(frozen=True)
class Reserves:
    requests: int
    placement_rounds: int
    after_draft: int
    final_review: int = 3
    naming: int = 1

    @classmethod
    def for_cap(cls, cap, naming=True):
        # Tiny smoke-test ceilings keep the original best-effort contract.
        if cap < 16:
            return None
        tier = min(3, max(0, (cap - 34) // 8))
        allowance = min(8 + tier * 4, cap // 4 if cap < 32 else cap)
        return cls(cap, min(3 + tier, max(1, (allowance - 2) // 2)), allowance, 3, int(naming))

    @property
    def finish(self):
        return self.final_review + self.naming

    @property
    def draft_by(self):
        return self.requests - self.after_draft - self.finish

    @property
    def retry_margin(self):
        """Bring forward the first edit to leave two attempts for repair."""
        return 2 if self.requests >= 32 else 0

    def report(self):
        return dict(**asdict(self), draft_by=self.draft_by)


def _unplaced(rows):
    return {x["uid"]: x for x in rows if x.get("state") == "unplaced"}


def transition(before, after):
    """Use persistent identities. A retirement, renaming or deletion cannot earn a placement."""
    pending = _unplaced(before.get("observed_instances", ()))
    a, b = set(before["items"]), set(after["items"])
    old = before.get("hard", before.get("blocking", ()))
    new = after.get("hard", after.get("blocking", ()))
    return dict(
        placed=sorted((b - a) & pending.keys()),
        added=sorted(b - a),
        lost=sorted(a - b),
        fewer_blockers=len(new) < len(old),
    )


def _zone(frames, regions):
    # A camera's region is a scheduling hint only. It cannot ground a placement.
    counts = Counter({r.id: n for r in regions if (n := len(set(frames).intersection(r.frames)))})
    return counts.most_common(1)[0][0] if counts else "unassigned"


class Queue:
    """One opportunity = a focused look and an edit. A query alone never earns completion."""

    def __init__(self, policy, regions=()):
        self.policy = policy
        self.regions = regions
        self.visits = Counter()
        self.events = []
        self.completed = 0
        self.active = []
        self.active_turns = 0
        self.credited = set()
        self.unresolved = {}
        self.best_blockers = None

    def focus(self, rows, available):
        pending = _unplaced(rows)
        self.active = [uid for uid in self.active if uid in pending]
        if not self.active:
            groups = defaultdict(list)
            self.active_turns = 0
            for uid, row in pending.items():
                refs = row.get("frames", [])
                if not refs or uid in self.unresolved or self.visits[uid] >= 2:
                    continue
                groups[_zone(refs, self.regions)].append(row)
            if not groups:
                return {}

            def rank(row):
                return self.visits[row["uid"]], -len(set(row["frames"])), row["uid"]

            group = min(groups.values(), key=lambda g: (min(map(rank, g))[:2], -len(g)))
            self.active = [r["uid"] for r in sorted(group, key=rank)[:8]]
        batch = [pending[k] for k in self.active]
        return dict(
            region_hint=_zone(batch[0]["frames"], self.regions),
            pending=len(pending),
            successful_rounds=self.completed,
            target_rounds=self.policy.placement_rounds,
            requests_available=available,
            revisit=[
                {k: row[k] for k in ("uid", "purpose", "frames", "target", "relation") if k in row}
                for row in batch
            ],
            action="Prefer a grouped edit now, preserving confirmed items. Check each UID against its own "
            "RGB and geometry. If unsupported, use defer_items with the reason. Never invent a proxy. "
            "Fix an existing item first only if it blocks this group.",
        )

    def record(self, turn, before, after, *, evidence=False, deferred=()):
        change = transition(before, after)
        count = len(after.get("hard", after.get("blocking", ())))
        if self.best_blockers is None:
            self.best_blockers = len(before.get("hard", before.get("blocking", ())))
        change["best_repair"] = count < self.best_blockers and not change["lost"]
        self.best_blockers = min(self.best_blockers, count)
        new = set(change["placed"]) - self.credited
        self.credited.update(new)
        self.completed += int(bool(new))
        self.active_turns += 1
        self.unresolved.update({row["uid"]: row["reason"] for row in deferred})
        for uid in change["added"]:
            self.unresolved.pop(uid, None)
        event = dict(
            turn=turn,
            focus=self.active[:],
            **change,
            new_support=bool(evidence),
            deferred=[row["uid"] for row in deferred],
            placement_round=bool(new),
        )
        self.events.append(event)
        if new or deferred or self.active_turns >= 2:
            self.visits.update(self.active)
            self.active = []
        return event

    def productive(self):
        # Only actual progress earns extra slots. Never extend for unchanged failures.
        return any(
            e["placement_round"] or e["best_repair"] or e["new_support"] for e in self.events[-2:]
        )

    def save(self, out, meter):
        dump(
            out / "placement_schedule.json",
            dict(
                policy=self.policy.report(),
                requests_used=meter.attempts,
                successful_rounds=self.completed,
                unresolved=self.unresolved,
                events=self.events,
            ),
        )
