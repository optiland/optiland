from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.physical_optics import (
    GaussianBeam,
    ScalarField,
    angular_spectrum,
    fresnel_transform,
    gaussian_field,
)
from tests.utils import assert_allclose

# Lengths in mm, so the field and GaussianBeam (which takes µm) agree.
WAVELENGTH = 0.00155


def _complex_array(values):
    # be.array casts to the real default dtype, so build complex data in parts.
    return be.array(np.real(values)) + 1j * be.array(np.imag(values))


def _relative_error(actual, expected) -> float:
    actual = be.to_numpy(actual)
    expected = be.to_numpy(expected)
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


@pytest.mark.parametrize("shape", [(31, 32), (32, 31), (40, 40)])
@pytest.mark.parametrize("distance", [12.0, -12.0])
def test_output_grid_spacing(set_test_backend, shape, distance):
    field = ScalarField(
        be.ones(shape),
        dx=0.02,
        dy=0.03,
        wavelength=WAVELENGTH,
        refractive_index=1.5,
    )
    ny, nx = shape

    propagated = fresnel_transform(field, distance)

    medium_wavelength = WAVELENGTH / 1.5
    assert propagated.shape == shape
    assert propagated.dx == pytest.approx(medium_wavelength * 12.0 / (nx * 0.02))
    assert propagated.dy == pytest.approx(medium_wavelength * 12.0 / (ny * 0.03))
    assert propagated.wavelength == field.wavelength
    assert propagated.refractive_index == field.refractive_index


@pytest.mark.parametrize(
    ("shape", "dx", "dy", "refractive_index"),
    [
        ((65, 65), 0.01, 0.01, 1.0),
        ((64, 64), 0.01, 0.01, 1.0),
        ((100, 64), 0.01, 0.008, 1.0),
        ((64, 64), 0.01, 0.01, 1.5),
    ],
)
def test_matches_angular_spectrum_at_critical_distance(
    set_test_backend, shape, dx, dy, refractive_index
):
    # At z = N dx^2 / (lambda / n) both methods use the input grid. Odd and
    # even sizes check the centering of the transform. The shapes and
    # spacings give the same critical distance along x and y.
    field = gaussian_field(
        shape,
        dx=dx,
        dy=dy,
        wavelength=WAVELENGTH,
        waist_radius=0.08,
        refractive_index=refractive_index,
    )
    distance = refractive_index * shape[1] * dx**2 / WAVELENGTH

    fresnel = fresnel_transform(field, distance)
    reference = angular_spectrum(field, distance)

    assert fresnel.dx == pytest.approx(field.dx, rel=1e-14)
    assert fresnel.dy == pytest.approx(field.dy, rel=1e-14)
    # The remaining difference is the paraxial error of the Fresnel transform.
    assert _relative_error(fresnel.data, reference.data) < 1e-5


@pytest.mark.parametrize("distance", [60.0, -60.0])
def test_gaussian_beam_matches_paraxial_solution(set_test_backend, distance):
    waist_radius = 0.1
    field = gaussian_field(
        (128, 96),
        dx=0.012,
        dy=0.015,
        wavelength=WAVELENGTH,
        waist_radius=waist_radius,
    )

    propagated = fresnel_transform(field, distance)

    beam = GaussianBeam.from_waist(waist_radius, wavelength=WAVELENGTH * 1e3)
    radius = float(be.to_numpy(beam.propagate(distance).beam_radius))
    curvature = float(be.to_numpy(beam.propagate(distance).curvature))
    gouy = float(be.to_numpy(beam.gouy_phase(distance)))
    wavenumber = 2 * np.pi / WAVELENGTH
    x, y = (be.to_numpy(axis) for axis in propagated.coordinates())
    x_grid, y_grid = np.meshgrid(x, y)
    r_squared = x_grid**2 + y_grid**2
    expected = (
        waist_radius
        / radius
        * np.exp(-r_squared / radius**2)
        * np.exp(
            1j * (wavenumber * distance + wavenumber * r_squared * curvature / 2 - gouy)
        )
    )

    assert _relative_error(propagated.data, expected) < 1e-9


def test_focused_circular_aperture_gives_airy_first_zero(set_test_backend):
    # A thin lens followed by its focal distance gives the Fraunhofer pattern,
    # whose first zero lies at 1.22 lambda f / D.
    size, dx, focal_length = 1024, 0.005, 50.0
    diameter = 64 * dx
    x = (np.arange(size) - (size - 1) / 2) * dx
    x_grid, y_grid = np.meshgrid(x, x)
    r_squared = x_grid**2 + y_grid**2
    wavenumber = 2 * np.pi / WAVELENGTH
    data = (r_squared <= (diameter / 2) ** 2) * np.exp(
        -1j * wavenumber * r_squared / (2 * focal_length)
    )
    field = ScalarField(_complex_array(data), dx=dx, wavelength=WAVELENGTH)

    focus = fresnel_transform(field, focal_length)

    intensity = be.to_numpy(focus.intensity)
    # Even size: the axis lies halfway between the two central rows.
    row = 0.5 * (intensity[size // 2 - 1] + intensity[size // 2])[size // 2 :]
    first_minimum = next(
        i for i in range(1, row.size - 1) if row[i] < row[i - 1] and row[i] <= row[i + 1]
    )
    x_out = be.to_numpy(focus.coordinates()[0])[size // 2 :]
    expected = 1.22 * WAVELENGTH * focal_length / diameter
    assert abs(x_out[first_minimum] - expected) <= focus.dx


@pytest.mark.parametrize("shape", [(33, 35), (32, 48)])
def test_conserves_power_and_inverts_with_negative_distance(set_test_backend, shape):
    rng = np.random.default_rng(1)
    data = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    field = ScalarField(
        _complex_array(data), dx=0.02, dy=0.015, wavelength=WAVELENGTH
    )

    forward = fresnel_transform(field, 25.0)
    round_trip = fresnel_transform(forward, -25.0)

    assert_allclose(forward.power, field.power, rtol=1e-12, atol=0.0)
    assert round_trip.dx == pytest.approx(field.dx, rel=1e-14)
    assert round_trip.dy == pytest.approx(field.dy, rel=1e-14)
    assert_allclose(round_trip.data, field.data, rtol=1e-11, atol=1e-11)


def test_preserves_field_precision(set_test_backend):
    # At the critical distance the chirps reach about pi N / 4 rad at the grid
    # edge. Evaluated in float32, they would give a relative error near 3e-5
    # here; in float64, the float32 result stays at float32 rounding.
    size, dx = 256, 0.01
    distance = size * dx**2 / WAVELENGTH
    try:
        be.set_precision("float32")
        field = gaussian_field(
            (size, size), dx=dx, wavelength=WAVELENGTH, waist_radius=0.04
        )
        field_dtype = field.data.dtype

        be.set_precision("float64")
        reference = gaussian_field(
            (size, size), dx=dx, wavelength=WAVELENGTH, waist_radius=0.04
        )
        propagated = fresnel_transform(field, distance)
        expected = fresnel_transform(reference, distance)

        assert propagated.data.dtype == field_dtype
        assert _relative_error(propagated.data, expected.data) < 1e-6
    finally:
        be.set_precision("float64")


def test_invalid_arguments(set_test_backend):
    field = ScalarField(be.ones((8, 8)), dx=1.0, wavelength=0.5)

    with pytest.raises(TypeError, match="ScalarField"):
        fresnel_transform(be.ones((8, 8)), 1.0)
    with pytest.raises(ValueError, match="nonzero"):
        fresnel_transform(field, 0.0)
    with pytest.raises(ValueError, match="finite"):
        fresnel_transform(field, float("nan"))
    with pytest.raises(ValueError, match="finite"):
        fresnel_transform(field, float("inf"))
    with pytest.raises(TypeError, match="real Python scalar"):
        fresnel_transform(field, be.array(1.0))
    with pytest.raises(TypeError, match="real Python scalar"):
        fresnel_transform(field, 1.0 + 1j)


def test_numpy_and_torch_results_match():
    if "torch" not in be.list_available_backends():
        pytest.skip("PyTorch is not available")

    def propagate():
        field = gaussian_field(
            (48, 52), dx=0.02, dy=0.015, wavelength=WAVELENGTH, waist_radius=0.15
        )
        return fresnel_transform(field, 80.0)

    try:
        be.set_backend("numpy")
        numpy_result = propagate()

        be.set_backend("torch")
        be.set_device("cpu")
        be.set_precision("float64")
        torch_result = propagate()
    finally:
        be.set_backend("numpy")

    assert torch_result.dx == numpy_result.dx
    assert torch_result.dy == numpy_result.dy
    assert np.allclose(
        be.to_numpy(torch_result.data),
        be.to_numpy(numpy_result.data),
        rtol=1e-11,
        atol=1e-13,
    )


def test_torch_autograd_flows_through_field():
    if "torch" not in be.list_available_backends():
        pytest.skip("PyTorch is not available")

    try:
        be.set_backend("torch")
        be.set_device("cpu")
        be.set_precision("float64")
        be.grad_mode.enable()
        rng = np.random.default_rng(2)
        values = rng.standard_normal((24, 20)) + 1j * rng.standard_normal((24, 20))
        data = _complex_array(values).detach().requires_grad_(True)
        field = ScalarField(data, dx=0.02, dy=0.03, wavelength=WAVELENGTH)

        fresnel_transform(field, 15.0).power.backward()

        # The transform is unitary, so the output power has the gradient of
        # the input power, 2 * data * dx * dy.
        expected = 2 * data.detach() * field.dx * field.dy
        assert np.allclose(
            be.to_numpy(data.grad), be.to_numpy(expected), rtol=1e-10, atol=1e-12
        )
    finally:
        be.grad_mode.disable()
        be.set_backend("numpy")
