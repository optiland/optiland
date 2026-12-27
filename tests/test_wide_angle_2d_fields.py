"""Two-dimensional angle fields at wide angles."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.paraxial_path import UnsupportedParaxialGeometryError
from optiland.samples.objectives import WideAngle170FOV

from .utils import assert_allclose, assert_bits_equal

WAVELENGTH = 0.55


def singlet(fx, fy):
    """Return a singlet whose only field is ``(fx, fy)`` degrees."""
    optic = Optic()
    optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    optic.surfaces.add(
        index=1, radius=25.84, thickness=4.0, material="N-BK7", is_stop=True
    )
    optic.surfaces.add(index=2, radius=be.inf, thickness=46.0)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 5.0)
    optic.fields.set_type("angle")
    optic.fields.add(x=fx, y=fy)
    optic.wavelengths.add(value=WAVELENGTH, is_primary=True)
    return optic


def generate(optic, Px=(0.0, 0.5), Py=(0.0, -0.5)):
    """Return the generated rays of the last field of ``optic``."""
    Hx, Hy = optic.fields.get_field_coords()[-1]
    return optic.ray_tracer.ray_generator.generate_rays(
        Hx, Hy, be.array(Px), be.array(Py), WAVELENGTH
    )


def direction(fx, fy):
    """Return the launch direction of the chief ray of field ``(fx, fy)``."""
    rays = generate(singlet(fx, fy))
    return [float(be.to_numpy(c)[0]) for c in (rays.L, rays.M, rays.N)]


@pytest.mark.parametrize(
    "fx, fy, off_axis",
    [(80.0, 80.0, 82.89292), (100.0, 30.0, 99.94961), (30.0, 100.0, 99.94961)],
)
@pytest.mark.parametrize("sx, sy", [(1, 1), (1, -1), (-1, 1), (-1, -1)])
def test_accepted_wide_field_direction(set_test_backend, fx, fy, off_axis, sx, sy):
    L, M, N = direction(sx * fx, sy * fy)

    assert_allclose(be.degrees(be.arccos(be.array(N))), off_axis)
    assert L * sx > 0
    assert M * sy > 0
    # The transverse components stand in the ratio of the tangents' sizes.
    ratio = abs(be.tan(be.radians(be.array(fy))) / be.tan(be.radians(be.array(fx))))
    assert_allclose(abs(M / L), ratio)


@pytest.mark.parametrize("other", [0.0, 30.0, -60.0])
def test_direction_is_continuous_across_90(set_test_backend, other):
    below = direction(89.999, other)
    above = direction(90.001, other)

    assert_allclose(below, above, atol=1e-4)


def test_fields_below_180_have_distinct_directions(set_test_backend):
    angles = [-135.0, -95.0, -60.0, -20.0, 20.0, 60.0, 95.0, 135.0]
    fields = [(x, y) for x in angles for y in angles if abs(x) + abs(y) < 180]
    directions = be.array([direction(x, y) for x, y in fields])

    gaps = be.to_numpy(directions)[:, None, :] - be.to_numpy(directions)[None, :, :]
    distances = ((gaps**2).sum(axis=-1)) ** 0.5
    distances += 10.0 * be.to_numpy(be.eye(len(fields)))
    assert distances.min() > 1e-3


@pytest.mark.parametrize("fx, fy", [(90.001, 90.0), (100.0, 80.0), (-179.0, 1.0)])
def test_sum_of_180_or_more_raises(set_test_backend, fx, fy):
    with pytest.raises(
        UnsupportedParaxialGeometryError, match="AMBIGUOUS_WIDE_ANGLE_FIELD"
    ):
        generate(singlet(fx, fy))


@pytest.mark.parametrize("fx, fy", [(90.0, 30.0), (30.0, -90.0), (0.0, 90.0)])
def test_component_of_exactly_90_raises(set_test_backend, fx, fy):
    with pytest.raises(UnsupportedParaxialGeometryError, match="89.999 or 90.001"):
        generate(singlet(fx, fy))


@pytest.mark.parametrize(
    "fx, fy",
    [(30.0, -40.0), (-60.0, 60.0), (0.0, 45.0), (0.0, 95.0), (-120.0, 0.0)]
    + [(0.0, 179.0), (179.0, 0.0)],
)
def test_launch_bits_match_the_polar_angle_rule(set_test_backend, fx, fy):
    """Fields below 90 degrees total, and all one-dimensional fields, keep the
    launch points given by ``-s * tan`` with ``s`` from the total angle."""
    optic = singlet(fx, fy)
    definition = optic.fields.field_definition
    Hx, Hy = optic.fields.get_field_coords()[-1]
    Px, Py = be.array([0.0, 0.5]), be.array([0.0, -0.5])

    x, y, z = definition.get_ray_origins(optic, Hx, Hy, Px, Py, 1.0, 1.0)

    max_field = be.array(optic.fields.max_field)
    field_x, field_y = max_field * be.array(Hx), max_field * be.array(Hy)
    total = be.sqrt(field_x**2 + field_y**2)
    s = be.where(be.cos(be.radians(total)) < 0, -1.0, 1.0)
    d = definition._get_starting_z_offset(optic) + optic.paraxial.EPL()
    EPD = optic.paraxial.EPD()
    z_pupil = optic.paraxial.entrance_pupil_axial_position()
    x_ref = Px * EPD / 2 * be.array(1.0) + -s * be.tan(be.radians(field_x)) * d
    y_ref = Py * EPD / 2 * be.array(1.0) + -s * be.tan(be.radians(field_y)) * d

    assert_bits_equal(x, x_ref)
    assert_bits_equal(y, y_ref)
    assert_bits_equal(z, be.zeros_like(Px) + (z_pupil - s * d))


@pytest.mark.parametrize("fx, fy", [(80.0, 80.0), (100.0, 30.0)])
def test_direction_gradient_matches_finite_difference(set_test_backend, fx, fy):
    if be.get_backend() != "torch":
        pytest.skip("gradients need the torch backend")
    optic = singlet(fx, fy)
    Hx, Hy = optic.fields.get_field_coords()[-1]
    zero = be.array([0.0])

    def m_of(h):
        rays = optic.ray_tracer.ray_generator.generate_rays(
            be.array(Hx), h, zero, zero, WAVELENGTH
        )
        return rays.M[0]

    h = be.array(Hy).detach().clone().requires_grad_(True)
    m_of(h).backward()
    step = 1e-6
    fd = (m_of(be.array(Hy + step)) - m_of(be.array(Hy - step))) / (2 * step)

    assert_allclose(h.grad, fd.detach(), rtol=1e-5)


def test_robust_aiming_traces_a_wide_2d_field(set_test_backend):
    """(80, 80) is 82.9 degrees off axis, inside this lens's 170 degree view."""
    lens = WideAngle170FOV()
    lens.fields.add(x=80.0, y=80.0)
    lens.ray_tracer.set_aiming("robust")
    rays = generate(lens, Px=(0.0, 0.0), Py=(0.0, 0.5))
    assert_allclose(be.degrees(be.arccos(rays.N[0])), 82.89292)

    lens.surfaces.trace(rays)

    assert be.all(rays.i > 0)
    # The chief ray passes through the center of the stop.
    stop = lens.surfaces.stop_index
    assert_allclose(lens.surfaces.x[stop, 0], 0.0, atol=1e-5)
    assert_allclose(lens.surfaces.y[stop, 0], 0.0, atol=1e-5)
