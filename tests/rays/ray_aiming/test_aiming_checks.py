"""Tests of the aiming checks on known answers, and of ``"robust"`` with them."""

from __future__ import annotations

import os

import numpy as np
import pytest

import optiland.backend as be
from optiland.distribution import create_distribution
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.rays.ray_aiming import create_ray_aimer
from optiland.samples.objectives import CookeTriplet, PetzvalLens, WideAngle100FOV
from tests.rays.ray_aiming.aiming_checks import (
    fold_ratio,
    high_na_singlet,
    random_retrofocus_lenses,
    reachable,
    robust_stop_radius,
    stop_miss,
    tma_with_stop_on_m3,
    trace_to_stop,
)
from tests.utils import assert_allclose

# Lenses of the random test on NumPy. Set 150 by hand to check a change of an aimer.
RANDOM_LENSES = int(os.environ.get("OPTILAND_RANDOM_AIMING_LENSES", "20"))
# Torch runs the same solver, at more than a second per lens.
RANDOM_LENSES_TORCH = 4

# "robust" with the defaults of set_aiming.
MAX_ITER, TOL = 10, 1e-6


def _pupil(rings: int) -> tuple[np.ndarray, np.ndarray]:
    points = create_distribution("hexapolar")
    points.generate_points(rings)
    return be.to_numpy(points.x), be.to_numpy(points.y)


def _aim_robust(optic, field, Px, Py) -> list[np.ndarray]:
    aimer = create_ray_aimer("robust", optic, max_iter=MAX_ITER, tol=TOL)
    launch = aimer.aim_rays(
        field, optic.primary_wavelength, (be.array(Px), be.array(Py))
    )
    return [be.to_numpy(v) for v in launch]


def _chief(launch) -> list[np.ndarray]:
    """The first hexapolar point is the pupil center."""
    return [v[:1] for v in launch]


def _parallel_rays(x, y, z=-50.0, angle=0.0) -> tuple[np.ndarray, ...]:
    """Rays at ``angle`` degrees from the z axis, in the y direction."""
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    ones, angle = np.ones_like(x), np.radians(angle)
    return x, y, z * ones, 0 * ones, np.sin(angle) * ones, np.cos(angle) * ones


def _air_ball() -> Optic:
    """A sphere of radius 10 without a refractive index, then a flat stop.

    Rays go straight to the stop, but only if they hit the sphere.
    """
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(
        index=1, radius=10.0, thickness=30.0, material=IdealMaterial(n=1.0)
    )
    optic.surfaces.add(index=2, thickness=10.0, is_stop=True)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(value=0.55, is_primary=True)
    return optic


def _object_side_rays(optic, sines) -> tuple[np.ndarray, ...]:
    """Rays from the axial object point, in the y-z plane."""
    zeros = np.zeros_like(sines)
    z = zeros + float(be.to_numpy(optic.object_surface.geometry.cs.z))
    return zeros, zeros, z, zeros, sines, np.sqrt(1 - sines**2)


class TestStopMiss:
    def test_folded_decentered_stop(self, set_test_backend):
        """A mirror turned by 45 degrees about x is the plane z = 10 + y. It sends
        the ray at (x, y) along +y, so the ray meets the plane y = 20 at that z.
        The stop there is turned by 90 degrees: its local y axis is the global z
        axis."""
        optic = Optic()
        optic.surfaces.add(index=0, radius=np.inf, z=-np.inf)
        optic.surfaces.add(index=1, z=10.0, rx=np.pi / 4, material="mirror")
        optic.surfaces.add(index=2, x=0.5, y=20.0, z=11.0, rx=np.pi / 2, is_stop=True)
        optic.surfaces.add(index=3, y=30.0, z=10.0, rx=np.pi / 2)
        optic.set_aperture("EPD", 4.0)
        optic.fields.set_type("angle")
        optic.fields.add(y=0.0)
        optic.wavelengths.add(value=0.55, is_primary=True)
        x, y = np.array([0.0, 1.0, -2.0]), np.array([0.0, 2.0, 1.5])

        hit = trace_to_stop(optic, _parallel_rays(x, y), 0.55)
        assert_allclose(hit[0], x - 0.5, rtol=0, atol=1e-12)
        assert_allclose(hit[1], (10.0 + y) - 11.0, rtol=0, atol=1e-12)

    def test_finite_object(self, set_test_backend):
        """The object ray starts at the object, in the first medium."""
        optic = _air_ball()
        optic.updater.set_thickness(20.0, 0)
        sines = np.array([0.0, 0.1, -0.15])
        launch = _object_side_rays(optic, sines)
        height = 50.0 * np.tan(np.arcsin(sines))
        assert_allclose(
            stop_miss(optic, launch, 0.55, (0 * sines, height + [0, 0, 0.25])),
            [0.0, 0.0, 0.25],
            rtol=0,
            atol=1e-12,
        )

    def test_finds_a_wrong_launch_and_a_lost_ray(self, set_test_backend):
        optic = CookeTriplet()
        Px, Py = _pupil(2)
        radius = robust_stop_radius(optic)
        launch = _aim_robust(optic, (0.0, 1.0), Px, Py)
        launch[1][3] += 1e-3
        launch[1][5] = 1e3
        miss = stop_miss(
            optic, launch, optic.primary_wavelength, (Px * radius, Py * radius)
        )
        assert 1e-4 < miss[3] < 1e-2
        assert np.isnan(miss[5])
        assert np.delete(miss, [3, 5]).max() < 2 * TOL


class TestFoldRatio:
    def test_sign_changes_where_the_height_turns_back(self, set_test_backend):
        optic = high_na_singlet(0.5)
        sines = np.linspace(0.0, 0.76, 39)
        launch = _object_side_rays(optic, sines)
        _, height = trace_to_stop(optic, launch, 0.55)
        turn = np.argmax(height)
        assert 0 < turn < len(sines) - 1

        ratio = fold_ratio(optic, launch, _chief(launch), 0.55)
        assert ratio[0] == pytest.approx(1.0)
        assert (ratio[: turn - 1] > 0).all()
        assert (ratio[turn + 2 :] < 0).all()

    def test_straight_rays_and_the_edge_of_a_surface(self, set_test_backend):
        """The last ray grazes the ball: its outer neighbor is lost."""
        optic = _air_ball()
        launch = _parallel_rays([0.0, 5.0, 0.0, 0.0], [0.0, 0.0, -7.0, 10 - 1e-7])
        ratio = fold_ratio(optic, launch, _chief(launch), 0.55)
        assert_allclose(ratio, 1.0, rtol=0, atol=1e-6)

    def test_rejects_a_ray_of_another_field(self, set_test_backend):
        optic = _air_ball()
        launch, chief = _parallel_rays(0.0, 0.0, angle=1.0), _parallel_rays(0.0, 0.0)
        with pytest.raises(ValueError, match="does not belong"):
            fold_ratio(optic, launch, chief, 0.55)


class TestReachable:
    @pytest.mark.parametrize("angle", [0.0, 20.0])
    def test_edge_of_a_ball(self, set_test_backend, angle):
        """A beam at an angle to the axis covers an ellipse on the stop, with the
        semi-axes 10 / cos(angle) in y and 10 in x. The chief ray goes through the
        stop center, not the center of that ellipse."""
        optic = _air_ball()
        radius, tangent = 12.0, np.tan(np.radians(angle))
        # The stop is at z = 30 and the center of the ball at z = 10.
        chief = _parallel_rays(0.0, -80.0 * tangent, angle=angle)
        center, semi_axis = 20.0 * tangent, 10.0 / np.cos(np.radians(angle))
        turns = np.radians(np.arange(0, 360, 15))
        for scale, expected in ((0.94, True), (0.99, False), (1.02, False)):
            x = scale * 10.0 * np.cos(turns)
            y = center + scale * semi_axis * np.sin(turns)
            inside = np.hypot(x, y) < 1.04 * radius
            assert inside.sum() >= 10
            found = reachable(optic, chief, 0.55, (x[inside], y[inside]), radius)
            assert (found == expected).all(), scale

    def test_rays_behind_a_fold_do_not_count(self, set_test_backend):
        """The regular rays end at the greatest height on the stop."""
        optic = high_na_singlet(0.5)
        _, height = trace_to_stop(
            optic, _object_side_rays(optic, np.linspace(0, 0.77, 2001)), 0.55
        )
        edge, radius = np.nanmax(height), 7.5
        r = np.array([0.0, 0.5 * edge, edge - 0.05 * radius, edge - 0.01 * radius])
        chief = _object_side_rays(optic, np.zeros(1))
        found = reachable(optic, chief, 0.55, (0.6 * r, 0.8 * r), radius)
        assert found.tolist() == [True, True, True, False]


def _field_direction(optic, field) -> np.ndarray:
    tangents = np.tan(np.radians(np.array(field) * float(optic.fields.max_field)))
    return np.array([*tangents, 1.0]) / np.sqrt(1 + np.sum(tangents**2))


class TestRobust:
    """What ``"robust"`` gets right, by checks that do not use its solver."""

    @pytest.mark.parametrize(
        ("build", "field", "all_reachable"),
        [
            (CookeTriplet, (0.7, 0.7), True),
            (WideAngle100FOV, (0.0, 1.0), True),
            (PetzvalLens, (0.0, 1.0), False),
            (PetzvalLens, (0.7, 0.7), False),
            (tma_with_stop_on_m3, (0.0, 1.0), False),
            (tma_with_stop_on_m3, (0.7, 0.7), False),
        ],
    )
    def test_angle_field(self, set_test_backend, build, field, all_reachable):
        optic = build()
        launch = self._check(optic, field, all_reachable)
        solved = ~np.isnan(launch[0])
        assert_allclose(
            np.stack(launch[3:])[:, solved],
            _field_direction(optic, field)[:, None],
            rtol=0,
            atol=1e-12,
        )

    @pytest.mark.parametrize(("na", "all_reachable"), [(0.5, True), (0.7, False)])
    def test_high_na_object(self, set_test_backend, na, all_reachable):
        optic = high_na_singlet(na)
        launch = self._check(optic, (0.0, 1.0), all_reachable)
        solved = ~np.isnan(launch[0])
        assert_allclose(np.stack(launch[:2])[:, solved], np.array([[0.0], [1.0]]))

    @staticmethod
    def _check(optic, field, all_reachable) -> list[np.ndarray]:
        """Every ray that can reach its target does, from the regular side."""
        wavelength, radius = optic.primary_wavelength, robust_stop_radius(optic)
        Px, Py = _pupil(6)
        targets = (Px * radius, Py * radius)
        launch = _aim_robust(optic, field, Px, Py)
        miss = stop_miss(optic, launch, wavelength, targets)
        lost = np.isnan(miss)
        assert miss[~lost].max() < 2 * TOL
        assert (fold_ratio(optic, launch, _chief(launch), wavelength)[~lost] > 0).all()
        if all_reachable:
            assert not lost.any()
        else:
            can_reach = reachable(optic, _chief(launch), wavelength, targets, radius)
            assert not can_reach.all()
            assert not (lost & can_reach).any()
        return launch

    def test_random_retrofocus_lenses(self, set_test_backend):
        """No exception, no ray off its target and no ray from behind a fold."""
        Px, Py = _pupil(3)
        count = RANDOM_LENSES if be.get_backend() == "numpy" else RANDOM_LENSES_TORCH
        for index, optic in enumerate(random_retrofocus_lenses(count)):
            launch = _aim_robust(optic, (0.0, 1.0), Px, Py)
            wavelength, radius = optic.primary_wavelength, robust_stop_radius(optic)
            miss = stop_miss(optic, launch, wavelength, (Px * radius, Py * radius))
            lost = np.isnan(miss)
            assert not lost[0], index
            assert miss[~lost].max() < 2 * TOL, index
            ratio = fold_ratio(optic, launch, _chief(launch), wavelength)
            assert (ratio[~lost] > 0).all(), index


def test_random_lenses_repeat_and_have_wide_fields(set_test_backend):
    few = [lens.to_dict() for lens in random_retrofocus_lenses(3)]
    more = list(random_retrofocus_lenses(5))
    assert few == [lens.to_dict() for lens in more[:3]]
    assert all(45 <= float(lens.fields.max_field) <= 75 for lens in more)
