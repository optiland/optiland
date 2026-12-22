"""Tests for the descriptors of the surface types."""

from __future__ import annotations

from dataclasses import fields
from typing import get_args

import pytest

import optiland.backend as be
from optiland._types import SurfaceParameters, SurfaceType
from optiland.coordinate_system import CoordinateSystem
from optiland.samples.objectives import CookeTriplet
from optiland.surfaces.factories import geometry_configs
from optiland.surfaces.factories.geometry_configs import (
    config_registry,
    descriptor_for_geometry,
    descriptor_for_type,
)
from optiland.surfaces.factories.geometry_factory import GeometryFactory
from optiland.surfaces.factories.surface_factory import SurfaceFactory

BUILT_IN = [
    key
    for key, config in config_registry.items()
    if config.__module__ == geometry_configs.__name__
]


@pytest.mark.parametrize("surface_type", BUILT_IN)
def test_built_in_types_describe_themselves(surface_type):
    assert "descriptor" in vars(config_registry[surface_type])


@pytest.mark.parametrize("surface_type", BUILT_IN)
def test_seed_builds_a_geometry_with_the_described_values(
    set_test_backend, surface_type
):
    from optiland.surfaces.factories._geometry_seeds import _Seed

    described = descriptor_for_type(surface_type)
    seed = _Seed(50.0, -0.5, 10.0, None)
    kwargs = seed.base if described.seed is None else described.seed(seed)
    geometry = GeometryFactory.create(surface_type, CoordinateSystem(), **kwargs)
    if described.by_interaction:
        assert SurfaceFactory.forced_interaction(surface_type) is not None
        assert be.to_numpy(kwargs["f"]) > 0
        return
    if surface_type != "plane":
        shown = descriptor_for_geometry(geometry)
        assert shown.vertex == described.vertex
        assert shown.terms == described.terms
    parameters = [*described.vertex, described.terms, *described.norms]
    for parameter in filter(None, parameters):
        if surface_type == "plane" and parameter.attribute == "k":
            continue  # the conic column of a plane shows 0
        assert hasattr(geometry, parameter.attribute), parameter.attribute


def test_geometry_class_names_are_unique():
    names = [n for key in BUILT_IN for n in descriptor_for_type(key).geometries]
    assert len(names) == len(set(names))


def test_unknown_type_gets_a_radius_and_a_conic():
    described = descriptor_for_type("my_new_type")
    assert described.label == "My New Type"
    assert [p.role for p in described.vertex] == ["radius", "conic"]


def test_subclass_does_not_inherit_the_descriptor(monkeypatch):
    base = config_registry["biconic"]
    # A subclass registers itself as "biconic" too; monkeypatch restores the base.
    monkeypatch.setitem(config_registry, "biconic", base)
    monkeypatch.setitem(config_registry, "my_biconic", type("Mine", (base,), {}))
    assert descriptor_for_type("my_biconic").label == "My Biconic"


def test_registering_subclass_keeps_the_built_in_descriptor(monkeypatch):
    """A subclass of a built-in configuration replaces it under the same key."""
    base = config_registry["even_asphere"]
    monkeypatch.setitem(config_registry, "even_asphere", base)
    subclass = type("Mine", (base,), {})
    assert config_registry["even_asphere"] is subclass
    assert descriptor_for_type("even_asphere") is base.descriptor


def test_borrowed_configuration_does_not_lend_its_descriptor(monkeypatch):
    monkeypatch.setitem(config_registry, "my_lens", config_registry["biconic"])
    assert descriptor_for_type("my_lens").label == "My Lens"


@pytest.mark.parametrize("surface_type", BUILT_IN)
def test_only_normalized_types_get_a_paraxial_update(monkeypatch, surface_type):
    optic = CookeTriplet()
    optic.surfaces[1].surface_type = surface_type
    calls = []
    monkeypatch.setattr(optic.updater, "update_paraxial", lambda: calls.append(1))
    optic.updater.update()
    normalized = {"chebyshev", "zernike", "forbes_qbfs", "forbes_q2d"}
    assert bool(calls) == (surface_type in normalized)


def test_abbe_lens_refuses_an_infinite_focal_length():
    (focal_length,) = descriptor_for_type("abbe_lens").vertex
    for value in (float("inf"), 0.0, -10.0):
        with pytest.raises(ValueError, match="positive and finite"):
            focal_length.write(object(), value)


def test_type_hints_follow_the_registry():
    """The literals for type checkers repeat the registry. These gaps are known."""
    assert set(BUILT_IN) - set(get_args(SurfaceType)) == {
        "abbe_lens",
        "grid_sag",
        "plane",
    }
    assert set(get_args(SurfaceType)) <= set(BUILT_IN)
    accepted = {f.name for key in BUILT_IN for f in fields(config_registry[key])}
    hints = set(SurfaceParameters.__annotations__)
    assert accepted - hints == {
        "max_stall",
        "sag_values",
        "x_coordinates",
        "y_coordinates",
    }
