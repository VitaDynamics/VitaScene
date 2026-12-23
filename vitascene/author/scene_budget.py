"""Per-scene limits. No model calls, image selection, or geometry tolerances live here."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from math import ceil


@dataclass(frozen=True)
class SceneBudget:
    """Independent structure and item histories each have their own photo allowance."""

    factor: int = 1
    photos: int = 42
    opening: int = 22
    structure_turns: int = 14
    drafts: int = 5
    inspect_turns: int = 4
    landmark_turns: int = 2
    item_turns: int = 10
    review_photos: int = 14
    inventory: int = 64
    assets: int = 150
    groups: int = 300
    components: int = 3000
    requests: int = 34

    @classmethod
    def for_factor(cls, factor):
        if type(factor) is not int or not 1 <= factor <= 4:
            raise ValueError("Expected a scene scale of 1 to 4")
        extra = factor - 1
        return cls(
            factor=factor,
            photos=cls.photos * factor,
            opening=cls.opening + 8 * extra,
            structure_turns=cls.structure_turns + 4 * extra,
            drafts=cls.drafts + 2 * extra,
            inspect_turns=cls.inspect_turns + extra,
            landmark_turns=cls.landmark_turns + extra,
            item_turns=cls.item_turns + 4 * extra,
            review_photos=cls.review_photos * factor,
            inventory=cls.inventory * factor,
            assets=cls.assets * factor,
            groups=cls.groups * factor,
            components=cls.components * factor,
            requests=cls.requests + 8 * extra,
        )

    @property
    def photo_batch(self):
        return 6 * self.factor

    @property
    def floors(self):
        return min(64 * self.factor, 128)

    @property
    def edges(self):
        return min(128 * self.factor, 256)

    def as_dict(self):
        return asdict(self)

    def with_request_cap(self, cap):
        """Keep the structure stage's share so a tight API ceiling cannot crowd out furnishing."""
        if type(cap) is not int or cap < 1:
            raise ValueError("Request ceiling must be positive")
        requests = min(cap, self.requests)
        return replace(
            self,
            requests=requests,
            structure_turns=ceil(self.structure_turns * requests / self.requests),
        )


def turns_available(complete, left):
    """External callbacks may not have a meter. A retry consumes a physical request."""
    remaining = getattr(complete, "requests_left", None)
    return min(left, remaining) if type(remaining) is int else left


# Shared geometry compilers also run inside speculative repairs without a Survey.
# Scope the fallback to the current run and restore it on all exit paths.
DEFAULT = SceneBudget()
_active = ContextVar("scene_budget", default=DEFAULT)


def budget_for(survey=None):
    budget = getattr(survey, "budget", None)
    if not isinstance(budget, SceneBudget):
        budget = getattr(getattr(survey, "spatial_plan", None), "budget", None)
    return budget if isinstance(budget, SceneBudget) else _active.get()


@contextmanager
def budget_scope(budget):
    token = _active.set(budget)
    try:
        yield
    finally:
        _active.reset(token)
