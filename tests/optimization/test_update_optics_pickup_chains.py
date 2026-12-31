"""Tests for dependency-ordered optic updates across pickup chains."""

from __future__ import annotations

import copy

import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem, minimize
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


def _add_reader(problem, optic, reader):
    """Make the problem read ``optic`` in one of the ways it can."""
    if reader == "operand":
        _add_operand(problem, optic)
    elif reader == "constraint":
        problem.add_constraint("f2", target=100.0, input_data={"optic": optic})
    else:
        problem.add_default_merit(optic, reader)


@pytest.mark.parametrize("batching", [True, False])
@pytest.mark.parametrize("reader", ["operand", "spot", "wavefront", "constraint"])
def test_every_reader_of_a_linked_optic_sees_the_new_design(
    set_test_backend, reader, batching
):
    """The rows equal those of the same lens built without pickups."""
    base, cfg1, cfg2 = _chain()
    problem = OptimizationProblem(batching=batching)
    problem.add_variable(base, "radius", surface_number=1)
    _add_reader(problem, cfg2, reader)
    base.updater.set_radius(SOURCE_RADIUS, 1)
    problem.update_optics()

    unlinked = _chain()[0]
    unlinked.updater.set_radius(CFG2_RADIUS, 1)
    expected = OptimizationProblem(batching=batching)
    _add_reader(expected, unlinked, reader)

    assert_allclose(_radius(cfg1), CFG1_RADIUS)
    assert_allclose(_radius(cfg2), CFG2_RADIUS)
    assert_allclose(
        problem.residuals_and_constraints(), expected.residuals_and_constraints()
    )


def test_each_optic_is_updated_once(monkeypatch, set_test_backend):
    """An optic with several readers is not updated several times."""
    base, cfg1, cfg2 = _chain()
    problem = OptimizationProblem()
    problem.add_variable(base, "radius", surface_number=1)
    for optic in (cfg2, cfg1, base):
        for reader in ("operand", "spot", "constraint"):
            _add_reader(problem, optic, reader)
    updated = []
    for name, optic in (("base", base), ("cfg1", cfg1), ("cfg2", cfg2)):
        monkeypatch.setattr(
            optic.updater, "update", lambda name=name: updated.append(name)
        )

    problem.update_optics()

    assert updated == ["base", "cfg1", "cfg2"]


def test_default_merits_of_two_configurations_are_optimized_together():
    """The reported merit is that of the two lenses the run leaves."""
    base, cfg1, _ = _chain()
    problem = OptimizationProblem()
    for optic in (base, cfg1):
        problem.add_default_merit(optic, "spot")
    problem.add_variable(base, "radius", surface_number=1)
    start = float(problem.sum_squared())

    result = minimize(problem, "dls", maxiter=20)

    fresh = OptimizationProblem()
    radius = float(_radius(base))
    for value in (radius, 1.02 * radius - 0.2):
        lens = _chain()[0]
        lens.updater.set_radius(value, 1)
        fresh.add_default_merit(lens, "spot")
    assert result.fun < 0.5 * start
    assert_allclose(result.fun, float(fresh.sum_squared()), rtol=1e-9)


def test_a_constraint_alone_reaches_its_linked_configuration():
    """A hard limit on the focal length of a configuration with no operand."""
    base, cfg1, _ = _chain()
    problem = OptimizationProblem()
    problem.add_default_merit(base, "spot")
    problem.add_constraint("f2", target=30.0, input_data={"optic": cfg1})
    problem.add_variable(base, "radius", surface_number=1)
    problem.add_variable(base, "radius", surface_number=2)

    minimize(problem, "dls", maxiter=30)

    lens = _chain()[0]
    lens.updater.set_radius(1.02 * float(_radius(base)) - 0.2, 1)
    lens.updater.set_radius(float(be.to_numpy(cfg1.surfaces[2].geometry.radius)), 2)
    assert_allclose(lens.paraxial.f2(), 30.0, atol=1e-6)
