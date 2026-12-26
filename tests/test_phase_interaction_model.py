from __future__ import annotations

from unittest.mock import Mock

import pytest

from optiland import backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.even_asphere import EvenAsphere
from optiland.geometries.plane import Plane
from optiland.geometries.standard import StandardGeometry
from optiland.interactions.phase_interaction_model import PhaseInteractionModel
from optiland.interactions.refractive_reflective_model import (
    RefractiveReflectiveModel,
)
from optiland.materials.abbe import AbbeMaterial
from optiland.materials.ideal import IdealMaterial
from optiland.optic import Optic
from optiland.phase.height_profile import HeightProfile
from optiland.phase.linear_grating import LinearGratingPhaseProfile
from optiland.phase.radial import RadialPhaseProfile
from optiland.rays.paraxial_rays import ParaxialRays
from optiland.rays.real_rays import RealRays
from optiland.surfaces.standard_surface import Surface

from .utils import assert_allclose


@pytest.fixture
def mock_surface(set_test_backend):
    # Create a mock surface with the necessary attributes
    surface = Mock(spec=Surface)
    surface.geometry = Plane(CoordinateSystem())
    surface.material_pre = IdealMaterial(n=1.0)
    surface.material_post = IdealMaterial(n=1.5)
    # Mock methods that might be called
    surface.geometry.surface_normal = Mock(
        return_value=(be.zeros(1), be.zeros(1), be.ones(1))
    )
    return surface


def test_phase_interaction_model_init(mock_surface):
    phase_profile = RadialPhaseProfile(coefficients=[0.1])
    model = PhaseInteractionModel(mock_surface, phase_profile, is_reflective=False)
    assert model.phase_profile == phase_profile
    assert model.parent_surface == mock_surface


def test_interact_real_rays_transmission(mock_surface):
    # Metalens focusing at f=100mm
    # phi = -k0/(2f) * r^2
    f = 100.0
    w = 0.5
    k0 = 2 * be.pi / (w * 1e-3)  # w is in um, convert to mm for k0
    coeff = -k0 / (2 * f)
    phase_profile = RadialPhaseProfile(coefficients=[coeff])
    model = PhaseInteractionModel(mock_surface, phase_profile, is_reflective=False)

    rays = RealRays(
        x=be.array([1.0]),
        y=be.array([0.0]),
        z=be.array([0.0]),
        L=be.array([0.0]),
        M=be.array([0.0]),
        N=be.array([1.0]),
        wavelength=w,
        intensity=be.array([1.0]),
    )

    # Expected outgoing angle: L = -x / (n2 * f)
    expected_L = -1.0 / (mock_surface.material_post.n(w) * f)

    interacted_rays = model.interact_real_rays(rays)

    assert_allclose(interacted_rays.L, be.array([expected_L]), atol=1e-6)
    assert_allclose(interacted_rays.M, be.array([0.0]), atol=1e-6)


def test_interact_real_rays_reflection(mock_surface):
    f = 100.0
    w = 0.5
    k0 = 2 * be.pi / (w * 1e-3)
    coeff = -k0 / (2 * f)  # Same phase profile, different interaction
    phase_profile = RadialPhaseProfile(coefficients=[coeff])
    model = PhaseInteractionModel(mock_surface, phase_profile, is_reflective=True)

    rays = RealRays(
        x=be.array([1.0]),
        y=be.array([0.0]),
        z=be.array([0.0]),
        L=be.array([0.0]),
        M=be.array([0.0]),
        N=be.array([1.0]),
        wavelength=w,
        intensity=be.array([1.0]),
    )

    # Expected outgoing angle for reflection is more complex, but N should be negative
    interacted_rays = model.interact_real_rays(rays)
    assert be.all(interacted_rays.N < 0)


def test_interact_paraxial_rays(mock_surface):
    f = 100.0
    w = 0.5
    k0 = 2 * be.pi / (w * 1e-3)
    coeff = -k0 / (2 * f)
    phase_profile = RadialPhaseProfile(coefficients=[coeff])
    model = PhaseInteractionModel(mock_surface, phase_profile, is_reflective=False)

    rays = ParaxialRays(
        y=be.array([1.0]), u=be.array([0.0]), z=be.array([0.0]), wavelength=w
    )

    # Expected paraxial angle: u_out = u_in - y/f (for n2=1)
    # With n2 != 1, u_out = u_in/n2 - y/(n2*f)
    n2 = mock_surface.material_post.n(w)
    expected_u = -1.0 / (n2 * f)

    interacted_rays = model.interact_paraxial_rays(rays)

    assert_allclose(interacted_rays.u, be.array([expected_u]), atol=1e-6)


def test_height_profile_interact_paraxial_rays_uses_wavelength(mock_surface):
    mock_surface.material_post = AbbeMaterial(n=1.5, abbe=50, model="buchdahl")
    coords = be.linspace(-1.0, 1.0, 5)
    slope = 1e-3
    height_map = slope * (coords[:, None] + coords[None, :])
    profile = HeightProfile(coords, coords, height_map)
    model = PhaseInteractionModel(mock_surface, profile, is_reflective=False)

    wavelengths = be.array([0.48, 0.65])
    rays = ParaxialRays(
        y=be.array([0.1, 0.1]),
        u=be.array([0.0, 0.0]),
        z=be.array([0.0, 0.0]),
        wavelength=wavelengths,
    )

    n_pre = mock_surface.material_pre.n(wavelengths)
    n_post = mock_surface.material_post.n(wavelengths)
    expected_u = (n_post - n_pre) * slope / n_post

    interacted_rays = model.interact_paraxial_rays(rays)

    assert_allclose(interacted_rays.u, expected_u, atol=1e-9)


def test_tir_case(mock_surface):
    # Create a gradient so large it must cause TIR
    phase_profile = RadialPhaseProfile(coefficients=[1e6])
    model = PhaseInteractionModel(mock_surface, phase_profile, is_reflective=False)

    rays = RealRays(
        x=be.array([1.0]),
        y=be.array([0.0]),
        z=be.array([0.0]),
        L=be.array([0.0]),
        M=be.array([0.0]),
        N=be.array([1.0]),
        wavelength=0.5,
        intensity=be.array([1.0]),
    )

    interacted_rays = model.interact_real_rays(rays)
    # The ray should be clipped (intensity becomes zero)
    assert be.all(interacted_rays.i == 0)


def test_serialization(mock_surface):
    phase_profile = RadialPhaseProfile(coefficients=[0.1, 0.2])
    model = PhaseInteractionModel(mock_surface, phase_profile, is_reflective=False)

    data = model.to_dict()
    assert data["type"] == "PhaseInteractionModel"
    assert data["phase_profile"]["phase_type"] == "radial"

    new_model = PhaseInteractionModel.from_dict(data, mock_surface)
    assert isinstance(new_model, PhaseInteractionModel)
    assert isinstance(new_model.phase_profile, RadialPhaseProfile)
    assert new_model.phase_profile.coefficients == [0.1, 0.2]


def test_unit_conversion_mm_microns(mock_surface):
    # Explicit bug reproduction scenario
    # focal_distance = 24 mm
    # wavelength = 0.521 um = 0.000521 mm
    # k0 = 2*pi / 0.000521 rad/mm ~ 12060
    # coeff = -k0 / (2 * 24) ~ -251
    # RadialPhaseProfile with this coeff should produce expected focus

    f = 24.0
    w = 0.521  # microns
    k0 = 2 * be.pi / (w * 1e-3)  # rad/mm
    coeff = -k0 / (2 * f)

    phase_profile = RadialPhaseProfile(coefficients=[coeff])
    model = PhaseInteractionModel(mock_surface, phase_profile, is_reflective=False)

    # Ray at x=1.0 mm, parallel incoming
    rays = RealRays(
        x=be.array([1.0]),
        y=be.array([0.0]),
        z=be.array([0.0]),
        L=be.array([0.0]),
        M=be.array([0.0]),
        N=be.array([1.0]),
        wavelength=w,
        intensity=be.array([1.0]),
    )

    # Expected L = -x / (n2 * f)
    n2 = mock_surface.material_post.n(w)  # 1.5
    expected_L = -1.0 / (n2 * f)  # -1.0 / 36.0 ~ -0.0277

    interacted_rays = model.interact_real_rays(rays)

    assert_allclose(interacted_rays.L, be.array([expected_L]), atol=1e-6)


@pytest.mark.parametrize(
    "is_reflective, expected_u", [(False, -0.01 / 1.5), (True, -0.04)]
)
def test_interact_paraxial_rays_uses_asphere_r2_power(
    mock_surface, is_reflective, expected_u
):
    """The r^2 term of a flat asphere (paraxial radius 50) bends paraxial rays."""
    mock_surface.geometry = EvenAsphere(
        CoordinateSystem(), radius=be.inf, coefficients=[0.01]
    )
    phase_profile = RadialPhaseProfile(coefficients=[0.0])
    model = PhaseInteractionModel(mock_surface, phase_profile, is_reflective)

    rays = ParaxialRays(
        y=be.array([1.0]), u=be.array([0.0]), z=be.array([0.0]), wavelength=0.5
    )
    interacted_rays = model.interact_paraxial_rays(rays)

    assert_allclose(interacted_rays.u, be.array([expected_u]), atol=1e-12)


@pytest.mark.parametrize("n", [1.0, 1.5])
@pytest.mark.parametrize("radius", [be.inf, -100.0])
def test_zero_phase_mirror_matches_plain_mirror_paraxially(mock_surface, radius, n):
    """Without a phase gradient, the reflected slope is that of a plain mirror."""
    mock_surface.geometry = StandardGeometry(CoordinateSystem(), radius=radius)
    mock_surface.material_pre = IdealMaterial(n=n)
    phase_profile = RadialPhaseProfile(coefficients=[0.0])

    def reflected_slope(model):
        rays = ParaxialRays(
            y=be.array([1.0]), u=be.array([0.1]), z=be.array([0.0]), wavelength=0.5
        )
        return model.interact_paraxial_rays(rays).u

    phase_mirror = PhaseInteractionModel(mock_surface, phase_profile, True)
    plain_mirror = RefractiveReflectiveModel(mock_surface, is_reflective=True)

    u_phase = reflected_slope(phase_mirror)
    assert_allclose(u_phase, reflected_slope(plain_mirror), atol=1e-12)
    assert_allclose(u_phase, be.array([-0.1 - 2 / radius]), atol=1e-12)


@pytest.mark.parametrize("folds", [0, 1, 2])
@pytest.mark.parametrize("material", ["mirror", IdealMaterial(n=1.5)])
@pytest.mark.parametrize("kind", ["linear", "tilted", "radial", "height"])
def test_paraxial_slope_is_the_limit_of_the_real_ray(
    set_test_backend, kind, material, folds
):
    """The paraxial slope must be M / N of a real ray near the axis, also when
    mirrors before the surface (folds) reverse the direction of travel."""
    if kind == "radial":
        profile = RadialPhaseProfile(coefficients=[-5.0])
    elif kind == "height":
        coords = be.linspace(-1.0, 1.0, 5)
        height_map = 1e-4 * (coords[:, None] + 2 * coords[None, :])
        profile = HeightProfile(coords, coords, height_map)
    else:
        angle = be.pi / 2 if kind == "linear" else 1.0
        profile = LinearGratingPhaseProfile(period=2.0, angle=angle)

    optic = Optic()
    optic.surfaces.add(index=0, z=-10.0)
    z, direction = 0.0, 1
    for k in range(folds):
        optic.surfaces.add(index=1 + k, z=z, material="mirror")
        direction = -direction
        z += 20.0 * direction
    k = folds + 1
    optic.surfaces.add(
        index=k, z=z, material=material, is_stop=True, phase_profile=profile
    )
    direction = -direction if material == "mirror" else direction
    optic.surfaces.add(index=k + 1, z=z + 20.0 * direction)

    y = 0.1
    optic.surfaces.trace(RealRays(0.0, y, -10.0, 0.0, 0.0, 1.0, 1.0, 0.6))
    real = optic.surfaces.M[k] / optic.surfaces.N[k]
    optic.surfaces.trace(ParaxialRays(y, 0.0, -10.0, 0.6))
    # The slope is 3e-4 at most, so its cubic term is far below the tolerance.
    assert_allclose(optic.surfaces.u[k], real, rtol=0, atol=1e-10)
