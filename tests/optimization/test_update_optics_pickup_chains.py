"""Tests for dependency-ordered optic updates across pickup chains."""

from __future__ import annotations

import copy

import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem
from tests.utils import assert_allclose

SOURCE_RADIUS = 21.5
CFG1_RADIUS = 1.02 * SOURCE_RADIUS - 0.2
CFG2_RADIUS = 0.97 * CFG1_RADIUS + 0.3


def _chain():
    """Return a base optic and two configurations picking it up in a chain."""
    base = Optic()
    base.surfaces.add(index=0, thickness=float("inf"))
    base.surfaces.add(
        index=1,
        radius=20.0,
        thickness=3.0,
        material=IdealMaterial(n=1.5),
        is_stop=True,
    )
    base.surfaces.add(index=2, radius=-30.0, thickness=40.0)
    base.surfaces.add(index=3)
    base.set_aperture("EPD", 6.0)
    base.fields.set_type("angle")
    base.fields.add(y=0.0)
    base.wavelengths.add(0.55, is_primary=True)

    cfg1, cfg2 = copy.deepcopy(base), copy.deepcopy(base)
    cfg1.pickups.add(
        source_surface_idx=1,
        attr_type="radius",
        target_surface_idx=1,
        scale=1.02,
        offset=-0.2,
        source_optic=base,
    )
    cfg2.pickups.add(
        source_surface_idx=1,
        attr_type="radius",
        target_surface_idx=1,
        scale=0.97,
        offset=0.3,
        source_optic=cfg1,
    )
    return base, cfg1, cfg2


def _add_operand(problem, optic):
    """Add a merit operand that references ``optic``."""
    problem.add_operand(
        operand_type="f2", target=100.0, weight=1.0, input_data={"optic": optic}
    )


def _radius(optic):
    """Return the radius of surface 1 as a backend-agnostic numpy array."""
    return be.to_numpy(optic.surfaces[1].geometry.radius)


@pytest.mark.parametrize("operand_order", ["cfg1_first", "cfg2_first"])
def test_update_optics_updates_pickup_chain_in_dependency_order(
    set_test_backend, operand_order
):
    """Both configurations are consistent after one update, in either order."""
    base, cfg1, cfg2 = _chain()
    problem = OptimizationProblem()
    problem.add_variable(base, "radius", surface_number=1)

    if operand_order == "cfg1_first":
        _add_operand(problem, cfg1)
        _add_operand(problem, cfg2)
    else:
        _add_operand(problem, cfg2)
        _add_operand(problem, cfg1)

    base.updater.set_radius(SOURCE_RADIUS, 1)
    problem.update_optics()

    assert_allclose(_radius(cfg1), CFG1_RADIUS)
    assert_allclose(_radius(cfg2), CFG2_RADIUS)


def test_update_optics_updates_pickup_source_without_operand(set_test_backend):
    """A pickup source that has no operand of its own is still updated."""
    base, cfg1, cfg2 = _chain()
    problem = OptimizationProblem()
    problem.add_variable(base, "radius", surface_number=1)
    _add_operand(problem, cfg2)

    base.updater.set_radius(SOURCE_RADIUS, 1)
    problem.update_optics()

    assert_allclose(_radius(cfg1), CFG1_RADIUS)
    assert_allclose(_radius(cfg2), CFG2_RADIUS)
