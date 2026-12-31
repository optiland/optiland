from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.multiconfig.multi_configuration import MultiConfiguration
from optiland.optic import Optic
from optiland.optimization import LeastSquares, OptimizationProblem
from optiland.samples import CookeTriplet
from tests.utils import assert_allclose

matplotlib.use("Agg")  # use non-interactive backend for testing


@pytest.fixture
def base_optic():
    optic = Optic()
    # Create a simple triplet-like structure
    # Surfaces: 0 (Obj), 1 (Lens1), 2 (Air), 3 (Lens2), 4 (Img)
    optic.surfaces.add(radius=100, thickness=10, material="air", index=0)
    optic.surfaces.add(radius=-100, thickness=5, material="air", index=1)
    optic.surfaces.add(radius=50, thickness=10, material="air", index=2)
    optic.surfaces.add(radius=-50, thickness=0, material="air", index=3)  # Image
    return optic


def test_set_global_radius(base_optic):
    """Test setting a global radius updates all linked configs."""
    mc = MultiConfiguration(base_optic)
    mc.add_configuration()

    mc.set_radius(1, 200, configurations="all")
    mc.current_config(0).updater.update()
    mc.current_config(1).updater.update()

    assert mc.current_config(0).surfaces[1].geometry.radius == 200
    assert mc.current_config(1).surfaces[1].geometry.radius == 200


def test_set_unique_radius(base_optic):
    """Test setting a unique radius breaks the link."""
    mc = MultiConfiguration(base_optic)
    mc.add_configuration()

    # Set unique on config 1
    mc.set_radius(1, 300, configurations=[1])
    mc.current_config(0).updater.update()
    mc.current_config(1).updater.update()

    assert mc.current_config(0).surfaces[1].geometry.radius == -100  # Original
    assert mc.current_config(1).surfaces[1].geometry.radius == 300

    # Modify global, config 1 should NOT change
    mc.set_radius(1, 400, configurations=[0])
    mc.current_config(0).updater.update()
    mc.current_config(1).updater.update()

    assert mc.current_config(0).surfaces[1].geometry.radius == 400
    assert mc.current_config(1).surfaces[1].geometry.radius == 300


def test_relink_radius(base_optic):
    """Test that setting configurations='all' relinks unique configs."""
    mc = MultiConfiguration(base_optic)
    mc.add_configuration()

    # Make unique
    mc.set_radius(1, 300, configurations=[1])
    assert mc.current_config(1).surfaces[1].geometry.radius == 300

    # Set global 'all', should overwrite unique
    mc.set_radius(1, 500, configurations="all")
    mc.current_config(0).updater.update()
    mc.current_config(1).updater.update()

    assert mc.current_config(0).surfaces[1].geometry.radius == 500
    assert mc.current_config(1).surfaces[1].geometry.radius == 500

    # Update global again, check link persists
    mc.set_radius(1, 600, configurations=[0])  # Only set 0, but 1 is linked now
    mc.current_config(0).updater.update()
    mc.current_config(1).updater.update()

    assert mc.current_config(0).surfaces[1].geometry.radius == 600
    assert mc.current_config(1).surfaces[1].geometry.radius == 600


@pytest.mark.parametrize(
    "setter, surface_index, first, second",
    [
        ("set_radius", 1, 25.0, 30.0),
        ("set_thickness", 2, 7.0, 8.0),
        ("set_material", 1, IdealMaterial(n=1.7), IdealMaterial(n=1.8)),
    ],
)
def test_setting_all_changes_linked_configurations_at_once(
    set_test_backend, setter, surface_index, first, second
):
    """Every configuration has the new value without a call of update()."""
    mc = MultiConfiguration(CookeTriplet())
    mc.add_configuration()
    mc.add_configuration()

    for value in (first, second):
        getattr(mc, setter)(surface_index, value)

        single = CookeTriplet()
        getattr(single.updater, setter)(value, surface_index)
        for config in mc.configurations:
            assert_allclose(config.paraxial.f2(), single.paraxial.f2(), rtol=1e-12)
            assert_allclose(config.surfaces.positions, single.surfaces.positions)


def test_setting_all_changes_a_linked_generic_property_at_once(set_test_backend):
    mc = MultiConfiguration(CookeTriplet())
    mc.add_configuration()
    for conic in (-0.5, -1.0):
        mc.set_surface_property(1, "geometry.k", conic)
        assert float(mc.current_config(1).surfaces[1].geometry.k) == conic


def test_setting_all_keeps_other_independent_values(set_test_backend):
    """The zoom gap of a configuration survives a change of another property."""
    mc = MultiConfiguration(CookeTriplet())
    mc.add_configuration()
    mc.set_thickness(2, 9.0, configurations=[1])

    mc.set_thickness(4, 5.5)
    mc.set_radius(1, 25.0)

    single = CookeTriplet()
    single.updater.set_thickness(9.0, 2)
    single.updater.set_thickness(5.5, 4)
    single.updater.set_radius(25.0, 1)
    config = mc.current_config(1)
    assert_allclose(config.surfaces.positions, single.surfaces.positions)
    assert_allclose(config.paraxial.f2(), single.paraxial.f2(), rtol=1e-12)


def test_set_generic_property(base_optic):
    """Test setting a generic property (e.g. asphere coefficient)."""
    # Use asphere coefficient on surface 1 (need to change type first?)
    # Or just use an existing property like 'material_post.n_p'? No, read-only mostly.
    # Let's use 'thickness' via generic path for test, or assign a dummy var?
    # Better: set 'geometry.radius' via generic path to prove generic logic works.

    mc = MultiConfiguration(base_optic)
    mc.add_configuration()

    # Set global generic
    mc.set_surface_property(1, "geometry.radius", 250, configurations="all")
    mc.current_config(0).updater.update()
    mc.current_config(1).updater.update()

    assert mc.current_config(0).surfaces[1].geometry.radius == 250
    assert mc.current_config(1).surfaces[1].geometry.radius == 250

    # Confirm pickup was created (since radius has standard pickup, but we used generic path)
    # Generic path 'surface_group.surfaces[1].geometry.radius'
    # Check Pickups
    # Note: `set_property` maps "radius" alias, but here we passed "geometry.radius" explicitly.
    # So it used _ensure_generic_pickup.

    has_generic_pickup = False
    target_path = "surfaces.surfaces[1].geometry.radius"
    for p in mc.current_config(1).pickups.pickups:
        if p.attr_type == target_path:
            has_generic_pickup = True
            break
    assert has_generic_pickup


def test_set_optic_property(base_optic):
    """Test setting an optic-level property."""
    mc = MultiConfiguration(base_optic)
    mc.add_configuration()

    # Set global field type? Or maybe just 'name'
    mc.set_optic_property("name", "TestOptic", configurations="all")

    assert mc.current_config(0).name == "TestOptic"
    # Config 1 initially copied name?
    # Generic pickup should handle future updates.

    mc.set_optic_property("name", "NewName", configurations="all")
    mc.current_config(0).updater.update()
    mc.current_config(1).updater.update()

    # Pickups apply on update().
    # Generic pickup sets attr on config 1 from config 0.
    assert mc.current_config(0).name == "NewName"
    assert mc.current_config(1).name == "NewName"


def test_optimization_updates_linked_configuration(set_test_backend):
    """An operand on a linked configuration without variables sees the update.

    The derived configuration owns no variable, so the optimization must
    update it (and its pickups) from its source configuration; otherwise the
    operand is constant and the optimizer leaves the system unchanged.
    """
    base = CookeTriplet()
    mc = MultiConfiguration(base)
    config = mc.add_configuration()

    problem = OptimizationProblem()
    problem.add_variable(base, "radius", surface_number=1)
    problem.add_operand("f2", target=45.0, weight=1.0, input_data={"optic": config})

    radius_before = float(be.to_numpy(base.surfaces[1].geometry.radius))
    LeastSquares(problem).optimize(maxiter=50)
    radius_after = float(be.to_numpy(base.surfaces[1].geometry.radius))

    assert radius_after != pytest.approx(radius_before)
    assert_allclose(config.surfaces[1].geometry.radius, radius_after)
    assert_allclose(problem.operands[0].value, 45.0, rtol=1e-6, atol=1e-9)


def test_multiconfig_draw(base_optic):
    """Test that the draw method runs and returns a figure."""
    mc = MultiConfiguration(base_optic)

    # Setup optic for drawing (needs aperture/fields)
    base_optic.set_aperture("EPD", 20)
    base_optic.fields.set_type("angle")
    base_optic.fields.add(0)
    base_optic.wavelengths.add(0.55, is_primary=True)
    base_optic.surfaces[1].is_stop = True

    mc.add_configuration()

    fig, axes = mc.draw(figsize=(5, 2))

    assert fig is not None
    assert len(axes) == 2

    plt.close(fig)


def test_gradient_through_a_derived_configuration(set_test_backend):
    """A derived configuration gives the gradient of its base lens.

    ``add_configuration`` turns every flat ``Plane`` of the copy into a
    ``StandardGeometry`` with an infinite radius. Their expressions in the
    radius used to give NaN gradients for other surfaces.
    """
    if be.get_backend() != "torch":
        pytest.skip("Gradients need the torch backend.")

    def singlet():
        optic = Optic()
        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(
            index=1,
            radius=20.0,
            thickness=3.0,
            material=IdealMaterial(n=1.5),
            is_stop=True,
        )
        optic.surfaces.add(index=2, radius=-30.0, thickness=40.0)
        optic.surfaces.add(index=3)
        optic.set_aperture("EPD", 6.0)
        optic.fields.set_type("angle")
        optic.fields.add(y=0.0)
        optic.fields.add(y=5.0)
        optic.wavelengths.add(0.55, is_primary=True)
        return optic

    def gradient(optic):
        radius = be.array(20.0)
        radius.requires_grad_(True)
        optic.updater.set_radius(radius, 1)
        rays = optic.ray_tracer.trace(
            0.0, 1.0, 0.55, num_rays=6, distribution="hexapolar"
        )
        (rays.x**2 + rays.y**2).mean().backward()
        return radius.grad

    configuration = MultiConfiguration(singlet()).add_configuration()
    assert type(configuration.surfaces[-1].geometry).__name__ == "StandardGeometry"
    assert_allclose(gradient(configuration), gradient(singlet()), rtol=1e-12, atol=0.0)
