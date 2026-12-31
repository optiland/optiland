"""Glass and shape coefficients of configuration 0 reach the other configurations."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.geometries import SagErrorGeometry
from optiland.materials import IdealMaterial
from optiland.multiconfig import MultiConfiguration
from optiland.optic import Optic
from tests.multiconfig.utils import deepcopy_safe
from tests.utils import assert_allclose


def _singlet(index=1.5, coefficients=(0.0, 1e-6), surface_type="even_asphere"):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        radius=50.0,
        thickness=5.0,
        material=IdealMaterial(n=index),
        is_stop=True,
        surface_type=surface_type,
        coefficients=coefficients,
    )
    lens.surfaces.add(index=2, radius=-50.0, thickness=45.0)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _marginal_height(lens):
    """Height of the real marginal ray on the image plane."""
    return lens.trace_generic(0.0, 0.0, 0.0, 1.0, 0.55).y[-1]


def _pair(**kwargs):
    with deepcopy_safe():
        mc = MultiConfiguration(_singlet(**kwargs))
        mc.add_configuration()
    return mc, *mc.configurations


def test_new_glass_in_configuration_0_reaches_the_others(set_test_backend):
    _, base, config = _pair()
    base.updater.set_material(IdealMaterial(n=1.7), 1)
    config.updater.update()
    reference = _singlet(index=1.7)
    assert_allclose(config.paraxial.f2(), reference.paraxial.f2())
    assert_allclose(_marginal_height(config), _marginal_height(reference))


def test_new_aspheric_coefficient_in_configuration_0_reaches_the_others(
    set_test_backend,
):
    _, base, config = _pair()
    base.updater.set_asphere_coeff(5e-5, 1, 1)
    config.updater.update()
    reference = _singlet(coefficients=(0.0, 5e-5))
    assert_allclose(_marginal_height(config), _marginal_height(reference))


def test_coefficient_added_later_reaches_the_others(set_test_backend):
    """The link covers the whole list, whatever its length."""
    _, base, config = _pair()
    base.surfaces[1].geometry.coefficients = [0.0, 1e-6, 2e-7]
    config.updater.update()
    reference = _singlet(coefficients=(0.0, 1e-6, 2e-7))
    assert_allclose(_marginal_height(config), _marginal_height(reference))


@pytest.mark.parametrize("surface_type", ["polynomial", "chebyshev"])
def test_two_dimensional_coefficients_are_linked(set_test_backend, surface_type):
    start = [[0.0, 0.0], [0.0, 0.0]]
    changed = [[0.0, 1e-3], [0.0, 2e-4]]
    _, base, config = _pair(coefficients=start, surface_type=surface_type)
    base.surfaces[1].geometry.coefficients = be.array(changed)
    config.updater.update()
    x, y = be.array([0.2, 0.6]), be.array([0.9, -0.4])
    reference = _singlet(coefficients=changed, surface_type=surface_type)
    reference.updater.update()
    assert_allclose(
        config.surfaces[1].geometry.sag(x, y), reference.surfaces[1].geometry.sag(x, y)
    )


def test_configuration_of_a_configuration_follows_configuration_0(set_test_backend):
    with deepcopy_safe():
        mc = MultiConfiguration(_singlet())
        mc.add_configuration()
        mc.add_configuration(1)
    base, *others = mc.configurations
    base.updater.set_material(IdealMaterial(n=1.7), 1)
    base.updater.set_asphere_coeff(5e-5, 1, 1)
    for config in others:
        config.updater.update()
    reference = _singlet(index=1.7, coefficients=(0.0, 5e-5))
    for config in others:
        assert_allclose(_marginal_height(config), _marginal_height(reference))


def test_coefficient_set_for_one_configuration_stays_there(set_test_backend):
    mc, base, config = _pair()
    mc.set_surface_property(1, "geometry.coefficients[1]", 3e-6, [1])
    config.updater.update()
    assert_allclose(config.surfaces[1].geometry.coefficients, [0.0, 3e-6])
    assert_allclose(base.surfaces[1].geometry.coefficients, [0.0, 1e-6])

    base.updater.set_asphere_coeff(5e-5, 1, 1)
    config.updater.update()
    assert_allclose(config.surfaces[1].geometry.coefficients, [0.0, 3e-6])


def test_glass_set_for_one_configuration_stays_there(set_test_backend):
    mc, base, config = _pair()
    mc.set_material(1, IdealMaterial(n=1.6), [1])
    base.updater.set_material(IdealMaterial(n=1.7), 1)
    config.updater.update()
    assert_allclose(config.paraxial.f2(), _singlet(index=1.6).paraxial.f2())
    assert_allclose(base.paraxial.f2(), _singlet(index=1.7).paraxial.f2())


def test_index_set_for_one_configuration_stays_there(set_test_backend):
    mc, base, config = _pair()
    mc.set_surface_property(1, "material_post.index", be.array([1.6]), [1])
    config.updater.update()
    assert_allclose(config.paraxial.f2(), _singlet(index=1.6).paraxial.f2())
    assert_allclose(base.paraxial.f2(), _singlet().paraxial.f2())


def test_surface_error_is_not_taken_for_the_designed_shape(set_test_backend):
    """The Zernike terms of a sag error are not aspheric coefficients."""
    _, base, config = _pair()
    for lens, error in ((base, [0.0, 1e-3]), (config, [0.0, 2e-3])):
        surface = lens.surfaces[1]
        surface.geometry = SagErrorGeometry(surface.geometry, error, norm_radius=5.0)
    base.surfaces[1].geometry.base.coefficients[1] = 5e-5
    config.updater.update()
    assert_allclose(config.surfaces[1].geometry.coefficients, [0.0, 2e-3])
    assert_allclose(config.surfaces[1].geometry.base.coefficients, [0.0, 5e-5])


def test_coefficient_link_survives_saving(set_test_backend):
    mc, *_ = _pair()
    base, config = MultiConfiguration.from_dict(mc.to_dict()).configurations
    base.updater.set_asphere_coeff(5e-5, 1, 1)
    config.updater.update()
    assert_allclose(config.surfaces[1].geometry.coefficients, [0.0, 5e-5])


def test_configuration_of_a_lens_with_a_surface_error(set_test_backend):
    """A spherical surface with a sag error has no coefficients to link."""
    lens = _singlet()
    surface = lens.surfaces[2]
    surface.geometry = SagErrorGeometry(surface.geometry, [0.0, 1e-3], norm_radius=5.0)
    with deepcopy_safe():
        config = MultiConfiguration(lens).add_configuration()
    config.updater.update()
    assert_allclose(_marginal_height(config), _marginal_height(lens))
