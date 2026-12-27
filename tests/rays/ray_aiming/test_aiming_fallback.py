"""Tests of the rays that a pupil map does not bring to their target."""

from __future__ import annotations

import numpy as np
import pytest

from optiland.rays.ray_aiming import _fallback
from optiland.rays.ray_aiming._engine import AimingEngine, RayStatus
from optiland.rays.ray_aiming._ray_bundle import RayBundle
from optiland.samples.objectives import CookeTriplet, PetzvalLens
from tests.rays.ray_aiming.aiming_checks import (
    fold_ratio,
    high_na_singlet,
    random_retrofocus_lenses,
    reachable,
    robust_stop_radius,
    stop_miss,
    tma_with_stop_on_m3,
)
from tests.rays.ray_aiming.test_aiming_engine import _aim, _pupil

FIELD = (0.0, 1.0)


def _high_na_singlet():
    return high_na_singlet(0.7)


def _check_solved(optic, result, launch, pupil):
    """The solved rays hit their target and are regular."""
    solved = result.status == RayStatus.SOLVED
    np.testing.assert_array_equal(np.isfinite(launch).all(axis=0), solved)
    radius, wavelength = robust_stop_radius(optic), optic.primary_wavelength
    rays = launch[:, solved]
    assert stop_miss(optic, rays, wavelength, pupil[:, solved] * radius).max() < (
        2e-10 * radius
    )
    _, chief = _aim(AimingEngine(optic), FIELD, np.zeros((2, 1)))
    assert (fold_ratio(optic, rays, chief, wavelength) > 0.0).all()
    return solved, chief


def _reachable(optic, chief, pupil):
    radius = robust_stop_radius(optic)
    return reachable(optic, chief, optic.primary_wavelength, pupil * radius, radius)


@pytest.mark.parametrize(
    "build, num_solved, order",
    [(PetzvalLens, 118, 3), (tma_with_stop_on_m3, 123, 5), (_high_na_singlet, 110, 3)],
)
def test_vignetted_pupils(set_test_backend, build, num_solved, order):
    """Calibration rays are missing here, and the map alone loses rays."""
    optic, pupil = build(), _pupil()
    result, launch = _aim(AimingEngine(optic), FIELD, pupil)
    solved, _ = _check_solved(optic, result, launch, pupil)
    assert solved.sum() == num_solved
    assert result.map_order[0] == order
    assert (result.status[~solved] == RayStatus.UNREACHABLE).all()


@pytest.mark.parametrize("build", [PetzvalLens, _high_na_singlet])
def test_no_reachable_ray_is_lost(build):
    """A dense scan of launches finds no regular ray to a target that is given up."""
    optic, pupil = build(), _pupil()
    result, launch = _aim(AimingEngine(optic), FIELD, pupil)
    solved, chief = _check_solved(optic, result, launch, pupil)
    assert not solved.all()
    assert not _reachable(optic, chief, pupil[:, ~solved]).any()


def test_rays_go_around_a_fold(set_test_backend):
    """The straight way from the chief ray is closed, but another one is open."""
    optic = list(random_retrofocus_lenses(71))[70]
    pupil = _pupil()
    result, launch = _aim(AimingEngine(optic), FIELD, pupil)
    solved, _ = _check_solved(optic, result, launch, pupil)
    assert solved.all()


@pytest.mark.parametrize("build", [PetzvalLens, tma_with_stop_on_m3])
def test_ray_near_the_edge_is_the_same_alone(set_test_backend, build):
    optic, pupil = build(), _pupil()
    result, launch = _aim(AimingEngine(optic), FIELD, pupil)
    lost = np.flatnonzero(result.status != RayStatus.SOLVED)
    distance = np.hypot(*(pupil[:, :, None] - pupil[:, None, lost])).min(axis=1)
    distance[lost] = np.inf
    # The solved rays next to the lost ones, and one lost ray.
    for ray in [*np.argsort(distance)[:3], lost[0]]:
        alone, single = _aim(AimingEngine(optic), FIELD, pupil[:, [ray]])
        assert alone.status[0] == result.status[ray]
        if alone.status[0] == RayStatus.SOLVED:
            difference = np.abs(single[:, 0] - launch[:, ray]).max()
            assert difference < 2e-10 * robust_stop_radius(optic)


def test_dense_bundle_goes_around_a_fold():
    """Some rays take many short steps along the fold."""
    optic = list(random_retrofocus_lenses(71))[70]
    pupil = _pupil(32)
    result, launch = _aim(AimingEngine(optic), FIELD, pupil)
    solved, _ = _check_solved(optic, result, launch, pupil)
    assert solved.all()


def _start_with_poor_maps(monkeypatch):
    """No ray is solved from its map, so that all of them need the fallback."""
    monkeypatch.setattr(RayBundle, "start", lambda self: None)


def test_fallback_alone_solves_a_regular_pupil(set_test_backend, monkeypatch):
    optic, pupil = CookeTriplet(), _pupil(3)
    _, expected = _aim(AimingEngine(optic), FIELD, pupil)
    _start_with_poor_maps(monkeypatch)
    result, launch = _aim(AimingEngine(optic), FIELD, pupil)
    assert (result.status == RayStatus.SOLVED).all()
    assert np.abs(launch - expected).max() < 1e-10 * robust_stop_radius(optic)


def test_out_of_steps_is_not_unreachable(set_test_backend, monkeypatch):
    """A ray that only needs more steps must not be called unreachable."""
    optic, pupil = PetzvalLens(), _pupil(3)
    _start_with_poor_maps(monkeypatch)
    monkeypatch.setattr(_fallback, "_MAX_STEPS", 1)
    result, launch = _aim(AimingEngine(optic), FIELD, pupil)
    assert (result.status == RayStatus.NOT_CONVERGED).any()
    lost = result.status != RayStatus.SOLVED
    np.testing.assert_array_equal(np.isnan(launch).all(axis=0), lost)


def test_failed_field_is_unreachable(set_test_backend):
    """The chief ray can be followed only up to a part of this field."""
    result, launch = _aim(AimingEngine(CookeTriplet()), (0.0, 3.5), _pupil(1))
    assert result.chief_strategy[0] == "failed"
    assert np.isnan(launch).all()
    assert (result.status == RayStatus.UNREACHABLE).all()


@pytest.mark.parametrize("index", [8, 33, 68])
def test_random_retrofocus_lenses(set_test_backend, index):
    """Strong pupil aberration at the edge of the field, up to folded pupils."""
    optic, pupil = list(random_retrofocus_lenses(index + 1))[index], _pupil(4)
    result, launch = _aim(AimingEngine(optic), FIELD, pupil)
    solved, chief = _check_solved(optic, result, launch, pupil)
    if not solved.all():
        assert not _reachable(optic, chief, pupil[:, ~solved]).any()
