"""Telecentric object space of systems that light enters in any direction.

A system and the same system moved as a rigid body must give the same rays in
their own frames. The checks compare traced rays, not launch coordinates.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.paraxial_path import UnsupportedParaxialGeometryError
from tests.rays.ray_aiming.aiming_checks import robust_stop_radius, stop_miss
from tests.utils import assert_allclose

WAVELENGTH = 0.55
MODES = ("paraxial", "iterative", "robust")

# Tilts (rx, ry, rz) in radians.
TILTS = {
    "x": (0.4, 0.0, 0.0),
    "y": (0.0, -0.7, 0.0),
    "compound": (0.5, 0.3, 0.0),
    "compound_roll": (-0.6, 0.9, 0.35),
    "sideways": (0.0, math.pi / 2, 0.0),
    "pole": (-math.pi / 2, 0.0, 0.0),
    "half_turn_x": (math.pi, 0.0, 0.0),
    "half_turn_y": (0.0, math.pi, 0.0),
}
SHIFT = np.array([3.0, -2.0, 7.0])

PX = np.array([0.0, 0.0, 0.5, -0.7, 0.0, 1.0])
PY = np.array([0.0, 0.6, -0.3, 0.7, -1.0, 0.0])


def _finish(optic, aperture):
    optic.set_aperture(*aperture)
    optic.fields.set_type("object_height")
    optic.fields.add(y=0.0)
    optic.fields.add(x=0.6, y=0.8)
    optic.obj_space_telecentric = True
    optic.wavelengths.add(WAVELENGTH, is_primary=True)
    return optic


def _singlet(aperture=("objectNA", 0.05)):
    """A real singlet with aberrations, its stop near the back focal plane."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=20.0)
    optic.surfaces.add(
        index=1, radius=30.0, thickness=4.0, material=IdealMaterial(n=1.6)
    )
    optic.surfaces.add(index=2, radius=-40.0, thickness=26.0)
    optic.surfaces.add(index=3, thickness=15.0, is_stop=True)
    optic.surfaces.add(index=4)
    return _finish(optic, aperture)


def _ideal():
    """A thin lens with the stop exactly in its back focal plane.

    The paraxial mode takes the value of a float-by-stop aperture as the sine of
    the launch cone, the robust mode as the diameter of the stop. This focal
    length gives both the same marginal ray. The stop radius is then exact, and
    does not come from the entrance pupil, which rounding puts at plus or minus a
    huge distance or at infinity.
    """
    sine = 0.1
    f = 0.5 * math.sqrt(1 - sine**2)
    optic = Optic()
    optic.surfaces.add(index=0, thickness=0.4)
    optic.surfaces.add(index=1, surface_type="paraxial", f=f, thickness=f)
    optic.surfaces.add(index=2, thickness=0.3, is_stop=True)
    optic.surfaces.add(index=3)
    return _finish(optic, ("float_by_stop_size", sine))


def _rotation(tilt):
    """The matrix Rz @ Ry @ Rx of the coordinate systems."""
    (cx, cy, cz), (sx, sy, sz) = np.cos(tilt), np.sin(tilt)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _move(optic, tilt):
    """Turn a straight system around the global origin, then shift it."""
    rotation = _rotation(tilt)
    for surface in optic.surfaces:
        cs = surface.geometry.cs
        vertex = rotation[:, 2] * float(be.to_numpy(cs.z).item()) + SHIFT
        cs.x, cs.y, cs.z = (be.array(float(v)) for v in vertex)
        cs.rx, cs.ry, cs.rz = (be.array(angle) for angle in tilt)
    return optic


def _pupil(tilt):
    """Pupil coordinates that name the same rays as (PX, PY) before the move.

    The pupil axes of a launch follow global +y projected off the entry
    direction, or global +x for entry along y, so a system that rolls about its
    axis does not take them along.
    """
    rotation = _rotation(tilt)
    d = rotation[:, 2]
    if abs(d[1]) < 1 - 1e-9:
        v = np.array([0.0, 1.0, 0.0]) - d[1] * d
        v /= np.linalg.norm(v)
        u = np.cross(v, d)
    else:
        u = np.array([1.0, 0.0, 0.0])
        v = np.cross(d, u)
    offsets = PX[:, None] * rotation[:, 0] + PY[:, None] * rotation[:, 1]
    return offsets @ u, offsets @ v


def _trace(optic, mode, pupil=(PX, PY), field=(1.0, 1.0)):
    optic.ray_tracer.set_aiming(mode)
    px, py = (be.array(p) for p in pupil)
    hx, hy = (be.full_like(px, h) for h in field)
    return optic.trace_generic(hx, hy, px, py, WAVELENGTH)


def _local(rays, tilt):
    """Position, direction and path of the rays in the frame of the system."""
    rotation = _rotation(tilt)
    position = np.stack([be.to_numpy(c) for c in (rays.x, rays.y, rays.z)], axis=-1)
    direction = np.stack([be.to_numpy(c) for c in (rays.L, rays.M, rays.N)], axis=-1)
    return (
        (position - SHIFT) @ rotation,
        direction @ rotation,
        be.to_numpy(rays.opd),
    )


@pytest.mark.parametrize("tilt", TILTS.values(), ids=TILTS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("build", [_singlet, _ideal])
def test_rigid_motion_keeps_the_rays(set_test_backend, build, mode, tilt):
    still = _trace(build(), mode)
    # The iterative and robust modes aim in the frame of the stop, which turns
    # with the system. The paraxial mode aims on the axes of the entry frame.
    pupil = _pupil(tilt) if mode == "paraxial" else (PX, PY)
    moved = _trace(_move(build(), tilt), mode, pupil)

    position, direction, opd = _local(moved, tilt)
    assert_allclose(position[:, 0], still.x, atol=1e-8)
    assert_allclose(position[:, 1], still.y, atol=1e-8)
    assert_allclose(position[:, 2], still.z, atol=1e-8)
    assert_allclose(direction[:, 0], still.L, atol=1e-9)
    assert_allclose(direction[:, 1], still.M, atol=1e-9)
    assert_allclose(direction[:, 2], still.N, atol=1e-9)
    assert_allclose(opd, still.opd, atol=1e-8)


@pytest.mark.parametrize("tilt", TILTS.values(), ids=TILTS)
def test_float_by_stop_launch_follows_the_entry(set_test_backend, tilt):
    aperture = ("float_by_stop_size", 0.1)
    still = _trace(_singlet(aperture), "paraxial")
    moved = _trace(_move(_singlet(aperture), tilt), "paraxial", _pupil(tilt))

    position, direction, opd = _local(moved, tilt)
    assert_allclose(position[:, 0], still.x, atol=1e-9)
    assert_allclose(position[:, 1], still.y, atol=1e-9)
    assert_allclose(direction[:, 1], still.M, atol=1e-9)
    assert_allclose(opd, still.opd, atol=1e-9)


@pytest.mark.parametrize("tilt", TILTS.values(), ids=TILTS)
def test_paraxial_and_robust_agree_on_an_ideal_lens(set_test_backend, tilt):
    paraxial = _trace(_move(_ideal(), tilt), "paraxial", _pupil(tilt))
    robust = _trace(_move(_ideal(), tilt), "robust")
    # The paraxial launches are linear in the slope over the whole pupil, and so
    # are the heights on the stop of a thin lens.
    for name in ("x", "y", "z", "L", "M", "N", "opd"):
        assert_allclose(getattr(robust, name), getattr(paraxial, name), atol=1e-8)


@pytest.mark.parametrize("tilt", TILTS.values(), ids=TILTS)
@pytest.mark.parametrize("mode", ["iterative", "robust"])
def test_aimed_rays_hit_the_stop_target(set_test_backend, mode, tilt):
    optic = _move(_singlet(), tilt)
    optic.ray_tracer.set_aiming(mode)
    radius = robust_stop_radius(optic)
    assert_allclose(radius, robust_stop_radius(_singlet()), rtol=1e-8)

    ones = be.ones(len(PX))
    rays = optic.ray_tracer.ray_generator.generate_rays(
        ones, ones, be.array(PX), be.array(PY), WAVELENGTH * ones
    )
    launch = (rays.x, rays.y, rays.z, rays.L, rays.M, rays.N)
    miss = stop_miss(optic, launch, WAVELENGTH, (PX * radius, PY * radius))
    assert np.max(miss) < 2e-6


def _set_radius(optic, value):
    optic.surfaces[1].geometry.radius = value


def _set_object_na(optic, value):
    optic.set_aperture("objectNA", value)


def _set_object_x(optic, value):
    optic.object_surface.geometry.cs.x = value


@pytest.mark.parametrize(
    "mode, aperture, setter, value",
    [
        ("paraxial", ("objectNA", 0.05), _set_radius, 30.0),
        ("paraxial", ("objectNA", 0.05), _set_object_na, 0.05),
        # Moving the object vertex turns the entry direction.
        ("paraxial", ("objectNA", 0.05), _set_object_x, SHIFT[0]),
        ("paraxial", ("float_by_stop_size", 0.1), _set_object_x, SHIFT[0]),
        # The stop diameter fixes the targets, so only the solve has a gradient.
        ("iterative", ("float_by_stop_size", 0.1), _set_radius, 30.0),
        ("robust", ("float_by_stop_size", 0.1), _set_radius, 30.0),
    ],
)
def test_torch_gradients_of_traced_rays(
    set_test_backend, mode, aperture, setter, value
):
    if be.get_backend() != "torch":
        pytest.skip("gradients need PyTorch")
    import torch

    def outputs(parameter):
        optic = _move(_singlet(aperture), TILTS["compound"])
        setter(optic, parameter)
        optic.ray_tracer.set_aiming(mode, tol=1e-11)
        # One field and pupil point off both axes.
        rays = optic.trace_generic(1.0, 1.0, 0.5, -0.6, WAVELENGTH)
        return [getattr(rays, name)[0] for name in ("y", "M", "opd")]

    parameter = torch.tensor(float(value), dtype=torch.float64, requires_grad=True)
    gradients = [
        torch.autograd.grad(output, parameter, retain_graph=True)[0].item()
        for output in outputs(parameter)
    ]
    step = 1e-4 * max(abs(value), 1e-2)
    plus, minus = (outputs(be.array(value + s)) for s in (step, -step))
    differences = [
        (p - m).item() / (2 * step) for p, m in zip(plus, minus, strict=True)
    ]
    assert min(abs(d) for d in differences) > 1e-7
    assert_allclose(gradients, differences, rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("mode", MODES)
def test_other_telecentric_errors_stay(set_test_backend, mode):
    optic = _move(_singlet(), TILTS["x"])
    optic.fields.set_type("angle")
    with pytest.raises(ValueError, match='cannot be "angle"'):
        _trace(optic, mode)

    optic = _move(_singlet(("EPD", 2.0)), TILTS["x"])
    with pytest.raises(ValueError, match="not compatible with telecentric"):
        _trace(optic, mode)


def test_object_plane_along_the_entry_is_rejected(set_test_backend):
    """Heights in a plane that contains the entry direction slide along the ray."""
    optic = _move(_singlet(), TILTS["sideways"])
    optic.object_surface.geometry.cs.ry = be.array(0.0)
    with pytest.raises(UnsupportedParaxialGeometryError, match="object plane"):
        _trace(optic, "paraxial")


def test_object_heights_still_need_z_entry_without_telecentricity(set_test_backend):
    optic = _move(_singlet(), TILTS["x"])
    optic.obj_space_telecentric = False
    with pytest.raises(UnsupportedParaxialGeometryError, match="off the global"):
        _trace(optic, "paraxial")
