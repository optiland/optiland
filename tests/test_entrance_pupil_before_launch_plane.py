"""Paraxial aiming when the entrance pupil is in front of the launch plane.

The rays of an object at infinity start one entrance pupil diameter in front of the
lens. A virtual entrance pupil can lie further away than that: here a thin singlet
images its stop, beyond its focal length, far in front of it. Every ray must still
travel toward the lens, along the line through its point of the entrance pupil.

Before the fix each ray was sent from the launch plane back toward the pupil, away
from the lens: it ran backwards (N < 0), its optical path came out negative, and the
wavefront had the wrong sign.
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.wavefront import OPD

from .utils import assert_allclose

EPD = 10.0
FIELD_DEG = 2.0
WAVELENGTH_UM = 0.55
FIELD_TYPES = ["angle", "paraxial_image_height", "real_image_height"]


def _singlet(field_type: str = "angle", max_field: float = FIELD_DEG) -> Optic:
    """A biconvex singlet (f about 101 mm) with its stop 160 mm behind it."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(
        index=1, radius=100.0, thickness=4.0, material=IdealMaterial(1.5)
    )
    optic.surfaces.add(index=2, radius=-100.0, thickness=160.0)
    optic.surfaces.add(index=3, thickness=40.0, is_stop=True)
    optic.surfaces.add(index=4)
    optic.set_aperture("EPD", EPD)
    optic.fields.set_type(field_type)
    optic.fields.add(y=0.0)
    optic.fields.add(y=max_field)
    optic.wavelengths.add(WAVELENGTH_UM, is_primary=True)
    return optic


def _launch(optic: Optic, hy: float):
    px, py = np.meshgrid(np.linspace(-1.0, 1.0, 5), np.linspace(-1.0, 1.0, 5))
    keep = px**2 + py**2 <= 1.0
    px, py = px[keep], py[keep]
    rays = optic.ray_tracer.ray_generator.generate_rays(
        0.0, hy, be.array(px), be.array(py), WAVELENGTH_UM
    )
    return px, py, rays


def _pupil_z(optic: Optic) -> float:
    return float(be.to_numpy(optic.paraxial.entrance_pupil_axial_position()))


def test_the_entrance_pupil_is_in_front_of_the_launch_plane(set_test_backend):
    """The premise of the other tests."""
    optic = _singlet()
    _, _, rays = _launch(optic, 0.0)
    assert np.all(be.to_numpy(rays.z) > _pupil_z(optic) + 50.0)


@pytest.mark.parametrize("field_type", FIELD_TYPES)
@pytest.mark.parametrize("hy", [0.0, 1.0])
def test_every_ray_travels_toward_the_lens(set_test_backend, field_type, hy):
    _, _, rays = _launch(_singlet(field_type), hy)
    assert np.all(be.to_numpy(rays.N) > 0.0)


@pytest.mark.parametrize("field_type", FIELD_TYPES)
@pytest.mark.parametrize("hy", [0.0, 1.0])
def test_each_ray_lies_on_the_line_through_its_pupil_point(
    set_test_backend, field_type, hy
):
    optic = _singlet(field_type)
    px, py, rays = _launch(optic, hy)
    x, y, z = (be.to_numpy(v) for v in (rays.x, rays.y, rays.z))
    L, M, N = (be.to_numpy(v) for v in (rays.L, rays.M, rays.N))
    t = (_pupil_z(optic) - z) / N
    assert_allclose(x + t * L, px * EPD / 2, rtol=0, atol=1e-5)
    assert_allclose(y + t * M, py * EPD / 2, rtol=0, atol=1e-5)


def test_the_field_angle_keeps_its_sign(set_test_backend):
    _, _, rays = _launch(_singlet(), 1.0)
    slope = be.to_numpy(rays.M) / be.to_numpy(rays.N)
    assert_allclose(slope, np.tan(np.radians(FIELD_DEG)), rtol=1e-5)


def test_the_optical_path_to_the_image_is_positive(set_test_backend):
    rays = _singlet().trace_generic(0.0, 0.0, 0.0, 1.0, WAVELENGTH_UM)
    # From the launch plane, one EPD in front of the lens, to the image.
    axial = EPD + 4.0 * 1.5 + 160.0 + 40.0
    assert_allclose(be.to_numpy(rays.opd), axial, rtol=0.01)


def test_the_wavefront_does_not_depend_on_where_the_stop_is(set_test_backend):
    """On axis the same rays pass with the stop at the lens or behind it.

    So the wavefront against a plane is the same. (Against a sphere centred on the
    image it is not, as the image is out of focus and the sphere passes through the
    exit pupil.)

    The stop at the lens puts the entrance pupil behind the launch plane, where the
    launch was already right.
    """
    behind = _singlet()
    at_lens = _singlet()
    at_lens.surfaces[3].is_stop = False
    at_lens.surfaces[1].is_stop = True
    edge = []
    for optic in (behind, at_lens):
        data = OPD(optic, (0, 0), WAVELENGTH_UM, afocal=True).get_data(
            (0, 0), WAVELENGTH_UM
        )
        opd = be.to_numpy(data.opd)
        edge.append(opd[np.argmax(np.abs(opd))])
    assert abs(edge[1]) > 1.0
    assert_allclose(edge[0], edge[1], rtol=1e-4)


@pytest.mark.parametrize("angle", [30.0, 120.0])
def test_a_field_beyond_90_degrees_keeps_its_direction(set_test_backend, angle):
    """Beyond 90 degrees a ray travels against the axis, and is not turned round."""
    _, _, rays = _launch(_singlet(max_field=angle), 1.0)
    N = be.to_numpy(rays.N)
    assert_allclose(N, np.cos(np.radians(angle)), rtol=0, atol=1e-5)
