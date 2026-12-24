"""Parametric templates shared by search, authoring, preview and export."""

from . import exhibition, household, office
from .casework import TEMPLATES as CASEWORK
from .casework import Template, casework

ALIASES = {**household.ALIASES, **office.ALIASES, **exhibition.ALIASES}
TEMPLATES = {
    **CASEWORK,
    **{
        name: Template(*spec)
        for module in (household, office, exhibition)
        for name, spec in module.SPECS.items()
    },
}


def furniture(name, w, d, h, *, steps=1):
    if name in household.SPECS:
        return household.household(name, w, d, h, steps=steps)
    if name in office.SPECS:
        return office.office(name, w, d, h, steps=steps)
    if name in exhibition.SPECS:
        return exhibition.exhibition(name, w, d, h, steps=steps)
    return casework(name, w, d, h, steps=steps)
