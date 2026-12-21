"""Aiming at the center of an offset aperture on the stop (issue #940)."""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.physical_apertures import (
    OffsetRadialAperture,
    RadialAperture,
    RectangularAperture,
)
from optiland.samples.objectives import CookeTriplet, WideAngle100FOV
from optiland.wavefront import OPD

from .utils import assert_allclose, assert_bits_equal

REAL_AIMERS = ["iterative", "robust"]


def _issue_940(aperture, aperture_type="EPD") -> Optic:
    """The system of the issue: a flat stop between two flat planes."""
    optic = Optic()
    optic.surfaces.add(index=0, radius=be.inf, thickness=100)
    optic.surfaces.add(
        index=1, radius=be.inf, thickness=100, is_stop=True, aperture=aperture
    )
    optic.surfaces.add(index=2)
    optic.set_aperture(aperture_type=aperture_type, value=10)
    optic.fields.set_type("object_height")
    optic.fields.add(y=0)
    optic.wavelengths.add(value=0.5, is_primary=True)
    return optic


def _singlet(aperture=None, stop_x=0.0, stop_y=0.0) -> Optic:
    """A flat stop in air, then a singlet, for an object at infinity."""
    optic = Optic()
    optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    optic.surfaces.add(
        index=1, thickness=5.0, is_stop=True, aperture=aperture, dx=stop_x, dy=stop_y
    )
    optic.surfaces.add(index=2, radius=50.0, thickness=4.0, material="N-BK7")
    optic.surfaces.add(index=3, radius=-50.0, thickness=45.0)
    optic.surfaces.add(index=4)
    optic.set_aperture("EPD", 6.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=5)
    optic.wavelengths.add(value=0.55, is_primary=True)
    return optic


def _aim(optic, mode, center=True, **kwargs) -> Optic:
    if center:
        kwargs["aim_at_aperture_center"] = True
    optic.ray_tracer.set_aiming(mode, tol=1e-10, max_iter=20, **kwargs)
    return optic


def _stop_points(optic, Hy=0.0) -> tuple:
    """Trace a cross of rays and return them with their points on the stop."""
    rays = optic.trace(0.0, Hy, 0.55, num_rays=5, distribution="cross")
    stop = optic.surfaces.stop_index
    return rays, optic.surfaces.x[stop], optic.surfaces.y[stop]


@pytest.mark.parametrize("aperture_type", ["EPD", "float_by_stop_size"])
@pytest.mark.parametrize("mode", REAL_AIMERS)
def test_rays_fill_the_offset_stop_aperture(set_test_backend, mode, aperture_type):
    aperture = OffsetRadialAperture(r_max=5, offset_x=-1, offset_y=3)
    optic = _aim(_issue_940(aperture, aperture_type), mode)
    rays, x, y = _stop_points(optic)

    x, y = be.to_numpy(x), be.to_numpy(y)
    assert_allclose([x.min(), x.max()], [-6.0, 4.0], atol=1e-8)
    assert_allclose([y.min(), y.max()], [-2.0, 8.0], atol=1e-8)
    # The outermost rays are on the aperture's edge, so test the inner ones.
    inner = np.hypot(x + 1, y - 3) < 4.9
    assert np.all(be.to_numpy(rays.i)[inner] == 1.0)


@pytest.mark.parametrize("mode", ["paraxial", *REAL_AIMERS])
def test_offset_aperture_only_clips_by_default(set_test_backend, mode):
    optic = _issue_940(OffsetRadialAperture(r_max=5, offset_y=3))
    _, _, y = _stop_points(_aim(optic, mode, center=False))
    assert_allclose([y.min(), y.max()], [-5.0, 5.0], atol=1e-8)


@pytest.mark.parametrize(
    "aperture",
    [
        None,
        RadialAperture(r_max=2.5),
        OffsetRadialAperture(r_max=2.5),
        # An off-center obscuration, not an opening to aim at.
        OffsetRadialAperture(r_max=float("inf"), r_min=0.5, offset_y=1.0),
        RectangularAperture(-1.0, 3.0, -1.0, 3.0),
    ],
    ids=["none", "radial", "zero-offset", "obscuration", "rectangular"],
)
@pytest.mark.parametrize("mode", REAL_AIMERS)
def test_other_apertures_are_unchanged(set_test_backend, mode, aperture):
    results = []
    for center in (False, True):
        optic = _aim(_singlet(aperture), mode, center=center)
        rays, _, _ = _stop_points(optic, Hy=1.0)
        results.append((rays.x, rays.y, rays.opd, rays.i))
    for off, on in zip(*results, strict=True):
        assert_bits_equal(off, on)


@pytest.mark.parametrize("mode", REAL_AIMERS)
def test_matches_a_decentered_stop_surface(set_test_backend, mode):
    """A flat stop with an offset aperture is a decentered stop surface."""
    offset = _singlet(OffsetRadialAperture(r_max=4, offset_x=1.0, offset_y=2.0))
    decentered = _singlet(RadialAperture(r_max=4), stop_x=1.0, stop_y=2.0)

    offset_opd = OPD(_aim(offset, mode), (0, 1), 0.55, num_rays=16)
    decentered_opd = OPD(_aim(decentered, mode, center=False), (0, 1), 0.55, 16)

    a = offset_opd.get_data((0, 1), 0.55)
    b = decentered_opd.get_data((0, 1), 0.55)
    assert_allclose(a.opd, b.opd, atol=1e-6)
    assert_allclose(a.pupil_y, b.pupil_y, atol=1e-6)
    assert_allclose(a.intensity, b.intensity)


@pytest.mark.parametrize("build, offset", [(CookeTriplet, 1.0), (WideAngle100FOV, 0.3)])
def test_offset_stop_behind_lenses(set_test_backend, build, offset):
    """The rays hit the shifted targets through real pupil aberration."""
    optic = build()
    stop = optic.surfaces.stop_index
    _, x0, y0 = _stop_points(_aim(optic, "robust", center=False), Hy=1.0)
    optic.surfaces[stop].aperture = OffsetRadialAperture(r_max=50, offset_y=offset)
    _, x1, y1 = _stop_points(_aim(optic, "robust"), Hy=1.0)
    assert_allclose(x1, x0, atol=1e-8)
    assert_allclose(y1, y0 + offset, atol=1e-8)


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("mode", REAL_AIMERS)
def test_aiming_follows_a_changed_offset(set_test_backend, monkeypatch, mode, cache):
    optic = _issue_940(OffsetRadialAperture(r_max=5, offset_y=3))
    _aim(optic, mode, cache=cache)
    if be.get_backend() == "torch":
        import torch

        # The cache is bypassed while gradients are tracked.
        monkeypatch.setattr(be.grad_mode, "requires_grad", False)
        no_grad = torch.no_grad()
    else:
        no_grad = nullcontext()
    with no_grad:
        for offset in (3.0, -2.0):
            optic.surfaces[1].aperture.offset_y = offset
            _, _, y = _stop_points(optic)
            assert_allclose(be.mean(y), offset, atol=1e-8)


def test_paraxial_mode_rejects_the_option(set_test_backend):
    optic = _aim(_issue_940(OffsetRadialAperture(r_max=5, offset_y=3)), "paraxial")
    with pytest.raises(ValueError, match="aim_at_aperture_center"):
        _stop_points(optic)


@pytest.mark.parametrize("mode", REAL_AIMERS)
def test_offset_gradient_matches_finite_difference(set_test_backend, mode):
    if be.get_backend() != "torch":
        pytest.skip("Autograd check only applies to the torch backend.")
    import torch

    def image_y(offset_y):
        aperture = OffsetRadialAperture(r_max=5, offset_y=offset_y)
        rays, _, _ = _stop_points(_aim(_singlet(aperture), mode), Hy=1.0)
        return rays.y.mean()

    p = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    (autograd,) = torch.autograd.grad(image_y(p), p)
    h = 1e-4
    with torch.no_grad():
        fd = (image_y(p + h) - image_y(p - h)) / (2 * h)
    assert_allclose(autograd, fd, rtol=1e-5)
