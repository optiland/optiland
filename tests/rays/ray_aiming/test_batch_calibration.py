"""Tests of the batched calibration of ray aiming.

A returned launch is never trusted: each test that asks whether a ray is right
traces it again and looks where it lands on the stop.
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.paraxial_path import paraxial_seed_scope
from optiland.rays.ray_aiming._aiming_call import AimingStop
from optiland.rays.ray_aiming._calibration import BatchCalibration
from optiland.rays.ray_aiming._stop_solver import StopSolver
from optiland.rays.ray_aiming.iterative import IterativeRayAimer
from optiland.rays.ray_aiming.paraxial import ParaxialRayAimer
from optiland.samples.objectives import (
    CookeTriplet,
    DoubleGauss,
    ProjectionLens160FOV,
    WideAngle100FOV,
    WideAngle170FOV,
)
from tests.rays.ray_aiming.aiming_checks import (
    random_retrofocus_lenses,
    trace_to_stop,
)
from tests.test_ray_aiming_finite_wide_angle import fisheye_projection_lens
from tests.utils import assert_allclose

TOL = 1e-6
EDGES = np.array([[1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]])


def _calibrate(optic, Hx, Hy, wavelengths=None, earlier_offset=None):
    """Calibrate cold. Returns the result and the stop radius."""
    Hx, Hy = np.array(Hx, dtype=float), np.array(Hy, dtype=float)
    if wavelengths is None:
        wavelengths = np.full(len(Hx), float(optic.primary_wavelength))
    with paraxial_seed_scope():
        stop = AimingStop.for_optic(optic)
    solver = StopSolver(optic, stop, max_iter=20, tol=TOL)
    calibration = BatchCalibration(solver, Hx, Hy, np.array(wavelengths))
    return calibration.run(earlier_offset), float(be.to_numpy(stop.radius))


def _hits(optic, launch, wavelengths):
    """Local x and y on the stop of launches of shape ``(6, n)``."""
    return np.stack(trace_to_stop(optic, launch, np.array(wavelengths)))


def _check_rays(optic, calibration, radius, wavelengths=None):
    """All chief and edge rays converged and land on their targets."""
    n = len(calibration.converged)
    if wavelengths is None:
        wavelengths = np.full(n, float(optic.primary_wavelength))
    assert calibration.converged.all()
    assert calibration.edges_converged.all()
    chief = _hits(optic, calibration.chief, wavelengths)
    assert np.abs(chief).max() < 1e-9
    edges = _hits(optic, calibration.edges.reshape(6, -1), np.repeat(wavelengths, 4))
    target = np.tile(EDGES * radius, n)
    assert np.hypot(*(edges - target)).max() < 2 * TOL


def _square_grid(num):
    """Fields of a square grid that fits in the unit circle."""
    side = np.linspace(-1.0, 1.0, num) * np.sqrt(0.5)
    Hx, Hy = np.meshgrid(side, side)
    return Hx.ravel(), Hy.ravel()


def _paraxial(optic, Hx, Hy):
    """Paraxial chief rays, shape ``(6, n)``."""
    zero = be.zeros(len(Hx))
    fields = (be.array(np.array(Hx)), be.array(np.array(Hy)))
    aimer = ParaxialRayAimer(optic)
    with paraxial_seed_scope():
        launch = aimer.aim_rays(fields, None, (zero, zero))
    return np.stack([be.to_numpy(v) for v in launch])


@pytest.mark.parametrize(
    "build", [CookeTriplet, DoubleGauss, WideAngle100FOV, WideAngle170FOV]
)
def test_225_fields_hit_their_targets(set_test_backend, build):
    optic = build()
    Hx, Hy = _square_grid(15)
    calibration, radius = _calibrate(optic, Hx, Hy)
    _check_rays(optic, calibration, radius)
    # The direction of a field is not a result: it must be that field's own.
    assert_allclose(calibration.chief[3:], _paraxial(optic, Hx, Hy)[3:], atol=1e-12)


def test_extreme_field_alone_is_followed_from_the_axis(set_test_backend):
    optic = WideAngle170FOV()
    assert np.isnan(_hits(optic, _paraxial(optic, [0.0], [1.0]), [0.5876])).any()
    calibration, radius = _calibrate(optic, [0.0], [1.0])
    _check_rays(optic, calibration, radius)
    assert calibration.strategy == ["marching"]
    assert_allclose(calibration.chief[4], np.sin(np.radians(85.0)), atol=1e-12)


@pytest.mark.parametrize("Hy", [0.8, 0.95])
def test_chief_ray_is_followed_again_in_shorter_steps(set_test_backend, Hy):
    """The first long step lands on a solution from behind a fold of the pupil."""
    *_, optic = random_retrofocus_lenses(9)
    calibration, radius = _calibrate(optic, [0.0], [Hy])
    assert calibration.strategy == ["marching"]
    _check_rays(optic, calibration, radius)


def _fisheye_past_90_degrees():
    """A fisheye for 85 degrees off axis, used up to 100 degrees."""
    optic = WideAngle170FOV()
    optic.fields.fields[-1].y = 100.0
    return optic


def test_fields_past_90_degrees(set_test_backend):
    """The launch plane is seen from behind there, which is not a pupil fold."""
    optic = _fisheye_past_90_degrees()
    calibration, radius = _calibrate(optic, [0.0] * 3, [0.85, 0.95, 1.0])
    _check_rays(optic, calibration, radius)
    assert calibration.fold_sign.tolist() == [1.0, -1.0, -1.0]


def test_finite_object(set_test_backend):
    optic = fisheye_projection_lens()
    Hy = np.linspace(-1.0, 1.0, 9)
    calibration, radius = _calibrate(optic, np.zeros(9), Hy)
    _check_rays(optic, calibration, radius)
    seed = _paraxial(optic, np.zeros(9), Hy)
    assert_allclose(calibration.chief[:3], seed[:3], atol=1e-12)


def _folded_lens():
    """A 45 degree mirror, then a lens and a stop that is off centre and tilted."""
    optic = Optic()
    glass = IdealMaterial(n=1.5)
    optic.surfaces.add(index=0, z=-be.inf)
    optic.surfaces.add(index=1, z=0, rx=-np.pi / 4, material="mirror")
    optic.surfaces.add(index=2, y=-20, z=0, rx=np.pi / 2, radius=30, material=glass)
    optic.surfaces.add(index=3, y=-24, z=0, rx=np.pi / 2, radius=-60)
    optic.surfaces.add(index=4, x=1, y=-30, z=2, rx=np.pi / 2 + 0.3, is_stop=True)
    optic.surfaces.add(index=5, y=-50, z=0, rx=np.pi / 2)
    optic.set_aperture("EPD", 6.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=8)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


@pytest.mark.filterwarnings("ignore")
def test_folded_system_with_tilted_and_decentred_stop(set_test_backend):
    optic = _folded_lens()
    calibration, radius = _calibrate(optic, *_square_grid(3))
    _check_rays(optic, calibration, radius)
    # All fields lie on one side of the fold, whichever sign that side has.
    assert len(set(calibration.fold_sign)) == 1
    assert calibration.fold_sign[0] != 0.0


def test_linear_map_and_fold_sign(set_test_backend):
    """The map must predict edge rays, and its sign must be that of the fold."""
    optic = CookeTriplet()
    calibration, radius = _calibrate(optic, [0.0, 0.0], [0.0, 1.0])
    for group in range(2):
        shift = calibration.linear_map[..., group] @ (0.5 * EDGES)
        launch = np.repeat(calibration.chief[:, [group]], 4, axis=1)
        launch[:2] += shift
        hits = _hits(optic, launch, np.full(4, 0.55))
        assert np.hypot(*(hits - 0.5 * EDGES * radius)).max() < 0.05 * radius
        determinant = np.linalg.det(calibration.linear_map[..., group])
        assert np.sign(determinant) == calibration.fold_sign[group]


def test_agrees_with_the_iterative_aimer(set_test_backend):
    optic = ProjectionLens160FOV()
    Hy = np.array([0.3, 1.0])
    calibration, _ = _calibrate(optic, np.zeros(2), Hy)
    # A start 0.02 mm away: the iterative aimer has no way to find it by itself.
    x, y, *rest = (be.array(v) for v in calibration.chief)
    chief = IterativeRayAimer(optic, tol=TOL).aim_rays(
        (be.zeros(2), be.array(Hy)),
        optic.primary_wavelength,
        (be.zeros(2),) * 2,
        initial_guess=(x + 0.02, y - 0.02, *rest),
    )
    chief = np.stack([be.to_numpy(v) for v in chief])
    assert_allclose(calibration.chief, chief, rtol=0.0, atol=10 * TOL)


def test_result_does_not_depend_on_the_batch(set_test_backend):
    """Other fields, other wavelengths, a lost field and the order must not matter."""
    optic = WideAngle170FOV()
    Hx, Hy = np.array([0.0, 0.3, 0.0, 0.5]), np.array([0.2, 0.4, 1.0, -0.5])
    wavelengths = np.array([0.4861, 0.5876, 0.6563, 0.4861])
    together, radius = _calibrate(optic, Hx, Hy, wavelengths)
    _check_rays(optic, together, radius, wavelengths)

    # 1.0588 of 85 degrees is 90.0 degrees up to 0.002, which no ray can follow.
    order = [3, 1, 0, 2]
    more = [np.append(v[order], extra) for v, extra in ((Hx, 0.0), (Hy, 1.0588))]
    mixed, _ = _calibrate(optic, *more, np.append(wavelengths[order], 1.0))
    alone = [
        _calibrate(optic, [x], [y], [w])[0]
        for x, y, w in zip(Hx, Hy, wavelengths, strict=True)
    ]
    for group in range(4):
        same = order.index(group)
        for other, i in ((mixed, same), (alone[group], 0)):
            assert_allclose(
                other.chief[:, i], together.chief[:, group], rtol=0.0, atol=1e-9
            )
            assert_allclose(
                other.linear_map[..., i],
                together.linear_map[..., group],
                rtol=0.0,
                atol=20 * TOL,
            )


def test_unreachable_field_is_reported(set_test_backend):
    """A lost field must not raise, hide the others or borrow their result."""
    optic = CookeTriplet()
    calibration, _ = _calibrate(optic, [0.0, 0.0], [1.0, 3.5])
    assert calibration.converged.tolist() == [True, False]
    assert calibration.strategy == ["direct_paraxial", "failed"]
    assert np.isnan(calibration.chief[:, 1]).all()
    assert not calibration.edges_converged[1].any()
    # It was followed beyond the design field, but not to the end.
    assert 1.0 / 3.5 < calibration.reach[1] < 1.0


def test_nearly_grazing_solution_is_rejected(set_test_backend):
    """The paraxial ray of this field leads to a second ray through the stop centre.

    That ray nearly grazes a surface and is not the chief ray: it lies far from
    the chief rays of the fields next to it, which lie close together.
    """
    optic = ProjectionLens160FOV()
    Hy = 139 / 224 + np.array([-1e-3, 0.0, 1e-3])
    calibration, radius = _calibrate(optic, np.zeros(3), Hy)
    _check_rays(optic, calibration, radius)
    y = calibration.chief[1]
    assert_allclose(y[1], (y[0] + y[2]) / 2, rtol=0.0, atol=1e-3)


def test_starts_from_an_earlier_calibration(set_test_backend):
    optic = WideAngle170FOV()
    fields = (np.zeros(3), np.array([0.0, 0.7, 1.0]))
    before, _ = _calibrate(optic, *fields)
    optic.updater.set_radius(optic.surfaces[1].geometry.radius * 1.01, 1)
    earlier = before.chief_offset.copy()
    earlier[:, 0] = np.nan
    warm, radius = _calibrate(optic, *fields, earlier_offset=earlier)
    _check_rays(optic, warm, radius)
    assert warm.strategy == ["warm_map"] * 3
    cold, _ = _calibrate(optic, *fields)
    assert_allclose(warm.chief, cold.chief, rtol=0.0, atol=1e-9)


def test_stop_points_and_jacobian_from_one_trace(set_test_backend):
    """Equal to a trace of the rays alone and differences of larger steps."""
    optic = _folded_lens()
    calibration, radius = _calibrate(optic, [0.3], [0.8])
    with paraxial_seed_scope():
        stop = AimingStop.for_optic(optic)
    solver = StopSolver(optic, stop, max_iter=20, tol=TOL)
    launch = calibration.edges.reshape(6, -1)
    wavelength = np.full(4, float(optic.primary_wavelength))
    point, jacobian, determinant = solver.measure(launch, wavelength, EDGES * radius)
    assert_allclose(point, _hits(optic, launch, wavelength), atol=1e-12)
    bound = solver.stop.param.bind(*(be.array(v) for v in launch))
    step, columns = 1e-3, []
    for axis in np.eye(2):
        ends = [
            np.stack(
                [
                    be.to_numpy(v)
                    for v in bound.launch(*(be.array(np.full(4, a)) for a in s * axis))
                ]
            )
            for s in (step, -step)
        ]
        high, low = (_hits(optic, end, wavelength) for end in ends)
        columns.append((high - low) / (2 * step))
    expected = np.stack(columns, axis=1)
    assert_allclose(jacobian.reshape(2, 2, 4), expected, rtol=1e-4, atol=1e-6)
    expected = np.linalg.det(expected.transpose(2, 0, 1))
    assert_allclose(determinant, expected, rtol=1e-4)
