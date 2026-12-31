"""Field curvature when the image space is not air."""

import numpy as np
import pytest

from optiland.analysis import FieldCurvature
from optiland.materials import IdealMaterial
from optiland.materials.gradient_material import GradientMaterial
from optiland.optic import Optic

from tests.utils import assert_allclose

WATER = 1.33


def _lens_into(gap, medium, **image):
    """A biconvex lens whose image space is ``medium``."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(
        index=1, radius=50, thickness=5, material=IdealMaterial(1.5), is_stop=True
    )
    optic.surfaces.add(index=2, radius=-50, thickness=gap, material=medium)
    optic.surfaces.add(index=3, **image)
    optic.set_aperture("EPD", 2)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=10)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def _curves(optic):
    return FieldCurvature(optic, num_points=3).data[0]


@pytest.mark.parametrize("gap", [30.0, 60.0, 120.0])
def test_focus_in_water_is_where_the_beam_converges(set_test_backend, gap):
    """Gap plus delta is the back focal distance, wherever the image surface is."""
    slope_in_glass = -(1.5 - 1.0) / 50 / 1.5
    height = 1.0 + 5 * slope_in_glass
    slope_in_water = (1.5 * slope_in_glass - height * (WATER - 1.5) / -50) / WATER
    back_focal_distance = -height / slope_in_water

    tangential, sagittal = _curves(_lens_into(gap, IdealMaterial(WATER)))

    assert_allclose(gap + tangential[0], back_focal_distance, atol=1e-5)
    assert_allclose(gap + sagittal[0], back_focal_distance, atol=1e-5)


@pytest.mark.parametrize("radius", [np.inf, -80.0])
@pytest.mark.parametrize("image_index", [1.0, 1.7])
def test_material_behind_the_image_surface_does_not_matter(
    set_test_backend, radius, image_index
):
    """The rays focus in front of the image surface, not in what follows it."""
    water = IdealMaterial(WATER)
    matched = _curves(_lens_into(60.0, water, radius=radius, material=water))
    other = _curves(
        _lens_into(60.0, water, radius=radius, material=IdealMaterial(image_index))
    )
    for curve, expected in zip(other, matched):
        assert_allclose(curve, expected, atol=1e-6)


def test_focus_after_a_gradient_index_gap_follows_the_arriving_rays(set_test_backend):
    """A gradient medium bends the rays, so they arrive steeper than they left."""
    gap, n0, nr2 = 10.0, 1.6, -2e-3
    slope_in_glass = -(1.5 - 1.0) / 50 / 1.5
    height = 1.0 + 5 * slope_in_glass
    slope = (1.5 * slope_in_glass - height * (n0 - 1.5) / -50) / n0
    g = np.sqrt(-2 * nr2 / n0)
    arriving_height = height * np.cos(g * gap) + slope / g * np.sin(g * gap)
    arriving_slope = -height * g * np.sin(g * gap) + slope * np.cos(g * gap)

    tangential, sagittal = _curves(_lens_into(gap, GradientMaterial(n0=n0, nr2=nr2)))

    assert_allclose(tangential[0], -arriving_height / arriving_slope, atol=1e-4)
    assert_allclose(sagittal[0], -arriving_height / arriving_slope, atol=1e-4)


def test_uniform_gradient_medium_matches_the_plain_medium(set_test_backend):
    plain = _curves(_lens_into(10.0, IdealMaterial(1.6)))
    gradient = _curves(_lens_into(10.0, GradientMaterial(n0=1.6)))
    for curve, expected in zip(gradient, plain):
        assert_allclose(curve, expected, atol=1e-5)
