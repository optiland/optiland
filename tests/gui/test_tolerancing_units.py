"""Tests of tolerance display units."""

from __future__ import annotations

import math

import pytest

from optiland.tolerancing.registry import tolerance_registry
from optiland_gui.services.tolerancing_units import (
    FAMILIES,
    UNITS,
    family_of,
    is_available,
    to_core,
    to_display,
    unit_for,
)


def test_every_builtin_type_has_a_family():
    assert set(tolerance_registry.names()) <= set(FAMILIES)


@pytest.mark.parametrize(
    ("family", "key"),
    [(family, unit.key) for family, units in UNITS.items() for unit in units],
)
def test_round_trip(family, key):
    value = to_display(to_core(1.2345, family, key, -37.5), family, key, -37.5)
    assert math.isclose(value, 1.2345, rel_tol=1e-12)


def test_known_values():
    assert math.isclose(to_core(60.0, "tilt", "arcmin"), 1.0)
    assert math.isclose(to_core(1.0, "tilt", "mrad"), math.degrees(0.001))
    assert math.isclose(to_core(1.0, "radius", "pct", -50.0), 0.5)
    assert math.isclose(to_display(1e-3, "thickness", "um"), 1.0)


def test_percentage_needs_a_finite_nominal():
    unit = unit_for("radius", "pct")
    for context in (None, math.inf, 0.0):
        assert not is_available(unit, context)
        with pytest.raises(ValueError):
            to_core(1.0, "radius", "pct", context)


def test_defaults():
    assert unit_for("tilt").key == "arcmin"
    assert unit_for("tilt", "nope").key == "arcmin"
    assert family_of("nope") is None
