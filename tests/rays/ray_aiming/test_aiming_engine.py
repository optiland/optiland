"""Tests of ray aiming with fitted pupil maps.

A returned launch is never trusted: :func:`_check` traces each ray again, without
the solver, and looks where it lands on the stop.
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.distribution import create_distribution
from optiland.optic import Optic
from optiland.rays.ray_aiming._engine import AimingEngine, RayStatus
from optiland.rays.ray_aiming._pupil_poly import evaluate_maps
from optiland.rays.ray_aiming.iterative import IterativeRayAimer
from optiland.rays.ray_aiming.robust import RobustRayAimer
from optiland.samples.objectives import (
    CookeTriplet,
    DoubleGauss,
    PetzvalLens,
    ProjectionLens160FOV,
    ReverseTelephoto,
    WideAngle100FOV,
    WideAngle170FOV,
)
from tests.rays.ray_aiming.aiming_checks import (
    fold_ratio,
    robust_stop_radius,
    stop_miss,
)
from tests.rays.ray_aiming.test_batch_calibration import (
    _fisheye_past_90_degrees,
    _folded_lens,
)
from tests.test_ray_aiming_finite_wide_angle import fisheye_projection_lens
from tests.utils import assert_allclose


def _pupil(rings=6):
    points = create_distribution("hexapolar")
    points.generate_points(rings)
    return np.stack([be.to_numpy(points.x), be.to_numpy(points.y)])


def _aim(engine, field, pupil, wavelength=None):
    """Aim rays. Returns the result and the launches as one NumPy array."""
    if wavelength is None:
        wavelength = engine.optic.primary_wavelength
    Hx, Hy = (be.array(np.atleast_1d(np.array(h, dtype=float))) for h in field)
    result = engine.aim((Hx, Hy), wavelength, tuple(be.array(p) for p in pupil))
    return result, np.stack([be.to_numpy(v) for v in result.launch])


def _check(optic, field, pupil, engine=None):
    """All rays are solved, hit their target and are regular. Returns the launches."""
    engine = engine or AimingEngine(optic)
    result, launch = _aim(engine, field, pupil)
    radius, wavelength = robust_stop_radius(optic), optic.primary_wavelength
    assert (result.status == RayStatus.SOLVED).all()
    miss = stop_miss(optic, launch, wavelength, pupil * radius)
    assert miss.max() < 2e-10 * radius
    assert_allclose(result.miss, miss, rtol=0.0, atol=1e-11 * radius)
    _, chief = _aim(engine, field, np.zeros((2, 1)))
    assert (fold_ratio(optic, launch, chief, wavelength) > 0.0).all()
    return launch


# Largest miss of a ray that starts from the map, in stop radii.
MAP_MISS = {
    CookeTriplet: 2e-5,
    DoubleGauss: 1e-6,
    ReverseTelephoto: 5e-6,
    WideAngle100FOV: 5e-7,
    ProjectionLens160FOV: 2e-5,
    WideAngle170FOV: 3e-4,
}


@pytest.mark.parametrize("build", MAP_MISS)
def test_map_is_close_and_rays_are_exact(set_test_backend, build):
    optic, pupil = build(), _pupil()
    engine = AimingEngine(optic)
    launch = _check(optic, (0.0, 1.0), pupil, engine)

    maps, fresh = engine._store.find(
        np.array([[0.0, 1.0, float(optic.primary_wavelength)]])
    )
    assert fresh.all() and maps["order"][0] == 5
    # For an object at infinity the launch parameters are the launch x and y.
    group, radius = np.zeros(pupil.shape[1], dtype=int), robust_stop_radius(optic)
    offset, _ = evaluate_maps(maps, group, pupil * radius)
    start = np.repeat(maps["chief"].T, pupil.shape[1], axis=1)
    start[:2] += offset
    miss = stop_miss(optic, start, optic.primary_wavelength, pupil * radius)
    assert miss.max() < MAP_MISS[build] * radius
    # The field direction is not a result: it must be that of the chief ray.
    assert_allclose(launch[3:], start[3:], atol=1e-15)


@pytest.mark.parametrize(
    "build, field",
    [
        (fisheye_projection_lens, (0.0, 1.0)),
        (_fisheye_past_90_degrees, (0.0, 1.0)),
        (_folded_lens, (0.5, -0.7)),
    ],
    ids=["finite object", "100 degrees", "tilted and decentred stop"],
)
@pytest.mark.filterwarnings("ignore")
def test_special_systems(set_test_backend, build, field):
    _check(build(), field, _pupil())


@pytest.mark.parametrize("build", [CookeTriplet, ProjectionLens160FOV, _folded_lens])
@pytest.mark.filterwarnings("ignore")
def test_agrees_with_the_iterative_aimer(set_test_backend, build):
    optic, pupil, tol = build(), _pupil(4), 1e-6
    _, launch = _aim(AimingEngine(optic), (0.3, 0.8), pupil)
    # A start 0.01 mm away: the iterative aimer has no way to find it by itself.
    x, y, *rest = (be.array(v) for v in launch)
    iterative = IterativeRayAimer(optic, max_iter=20, tol=tol).aim_rays(
        (0.3, 0.8),
        optic.primary_wavelength,
        tuple(be.array(p) for p in pupil),
        initial_guess=(x + 0.01, y - 0.01, *rest),
    )
    iterative = np.stack([be.to_numpy(v) for v in iterative])
    # The tolerance holds at the stop. The pupil is up to about 5 times larger.
    assert_allclose(launch, iterative, rtol=0.0, atol=10 * tol)


@pytest.mark.filterwarnings("ignore")
def test_wide_field_in_two_dimensions(set_test_backend):
    """The field (100, 30) is a turned field in y, with the same rays turned."""
    pupil = np.array([[0.0, 0.0, 0.4, -0.6], [0.0, 0.5, -0.3, 0.1]])

    def solve(field, points):
        optic = WideAngle170FOV()
        optic.fields.fields.clear()
        optic.fields.add(x=field[0], y=field[1])
        return _check(optic, optic.fields.get_field_coords()[0], points)

    # The direction of the field, and the turn about the axis that it needs.
    slope = np.tan(np.radians([100.0, 30.0]))
    polar = 180.0 - np.degrees(np.arctan(np.hypot(*slope)))
    turn = np.arctan2(abs(slope[1]), abs(slope[0])) - np.pi / 2
    turn = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])

    along_y, both = solve((0.0, polar), pupil), solve((100.0, 30.0), turn @ pupil)
    assert_allclose(both[3:5], turn @ along_y[3:5], atol=1e-12)
    assert_allclose(both[5], along_y[5], atol=1e-12)
    # The launch points may differ along the beam.
    apart = np.vstack([turn @ along_y[:2], along_y[2]]) - both[:3]
    assert np.linalg.norm(np.cross(apart.T, both[3:].T), axis=1).max() < 1e-9


def test_stop_in_front_near_90_degrees(set_test_backend):
    """The beam is 600 times narrower than the stop, which is no wrong solution."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(index=1, radius=100.0, thickness=10.0, is_stop=True)
    optic.surfaces.add(index=2)
    optic.set_aperture("EPD", 1.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=89.9)
    optic.wavelengths.add(0.55, is_primary=True)
    result, _ = _aim(AimingEngine(optic), (0.0, 1.0), np.zeros((2, 1)))
    assert result.status[0] == RayStatus.SOLVED
    assert result.chief_strategy.tolist() == ["direct_paraxial"]


def test_repeated_request_gives_the_same_rays(set_test_backend, monkeypatch):
    """The fallback runs once for the lost rays of a request, until the system or
    the request changes."""
    from optiland.rays.ray_aiming import _engine

    runs, solve_lost = [], _engine.solve_lost
    monkeypatch.setattr(
        _engine, "solve_lost", lambda *a: runs.append(1) or solve_lost(*a)
    )
    optic, pupil = PetzvalLens(), _pupil()
    engine = AimingEngine(optic)
    first, launch = _aim(engine, (0.0, 1.0), pupil)
    assert (first.status != RayStatus.SOLVED).any()
    again, repeated = _aim(engine, (0.0, 1.0), pupil)
    assert len(runs) == 1
    np.testing.assert_array_equal(first.status, again.status)
    radius, solved = robust_stop_radius(optic), first.status == RayStatus.SOLVED
    assert np.isnan(repeated[:, ~solved]).all()
    assert_allclose(
        repeated[:, solved], launch[:, solved], rtol=0.0, atol=1e-10 * radius
    )
    miss = stop_miss(
        optic, repeated[:, solved], optic.primary_wavelength, pupil[:, solved] * radius
    )
    assert miss.max() < 2e-10 * radius

    _aim(engine, (0.0, 1.0), -pupil)
    assert len(runs) == 2
    optic.updater.set_radius(optic.surfaces[1].geometry.radius * 1.001, 1)
    _aim(engine, (0.0, 1.0), -pupil)
    assert len(runs) == 3


def test_field_where_the_paraxial_start_leads_to_a_wrong_chief_ray(set_test_backend):
    """All rays of the full pupil are solved. A chief ray behind a pupil fold loses
    most of them."""
    optic, pupil = ProjectionLens160FOV(), _pupil(4)
    aimer = RobustRayAimer(optic)
    aimer.aim_rays(
        (0.0, 139 / 224), optic.primary_wavelength, tuple(be.array(p) for p in pupil)
    )
    assert aimer.last_report.converged
    _check(optic, (0.0, 139 / 224), pupil)


def test_fields_and_wavelengths_in_one_call(set_test_backend):
    """Each ray is what it is alone, whatever else is in the call."""
    optic = WideAngle170FOV()
    pupil = _pupil(4)
    groups = [(0.0, 0.2, 0.4861), (0.3, 0.4, 0.5876), (0.0, 1.0, 0.6563)]
    n = pupil.shape[1]
    request = np.concatenate([np.repeat(groups, n, axis=0).T, np.tile(pupil, 3)])
    # A fourth group is too small for a fit.
    request = np.append(request, [[0.5], [-0.5], [0.4861], [0.6], [0.7]], axis=1)
    order = np.random.default_rng(0).permutation(request.shape[1])
    Hx, Hy, wavelength, Px, Py = request[:, order]
    result, launch = _aim(
        AimingEngine(optic), (Hx, Hy), np.stack([Px, Py]), be.array(wavelength)
    )
    assert (result.status == RayStatus.SOLVED).all()
    assert sorted(result.map_order) == [0, 5, 5, 5]
    assert_allclose(result.field[result.group], np.stack([Hx, Hy, wavelength]).T)
    radius = robust_stop_radius(optic)
    for group in range(4):
        rows = result.group == group
        x, y, w = result.field[group]
        miss = stop_miss(
            optic, launch[:, rows], w, np.stack([Px, Py])[:, rows] * radius
        )
        assert miss.max() < 2e-10 * radius
        _, alone = _aim(
            AimingEngine(optic), (x, y), np.stack([Px, Py])[:, rows], float(w)
        )
        assert_allclose(launch[:, rows], alone, rtol=0.0, atol=1e-10 * radius)


def test_result_does_not_depend_on_earlier_calls(set_test_backend):
    # The hard lens takes seconds per call on PyTorch, which runs the same solver.
    hard = be.get_backend() == "numpy"
    optic = WideAngle170FOV() if hard else CookeTriplet()
    pupil, field = _pupil(4), (0.0, 0.9)
    radius = robust_stop_radius(optic)
    front = optic.surfaces[1].geometry.radius

    def after(*calls):
        engine = AimingEngine(optic)
        for call in calls:
            call(engine)
        result, launch = _aim(engine, field, pupil)
        return result.chief_strategy[0], launch

    def changed_lens(engine):
        optic.updater.set_radius(1.01 * front, 1)
        _aim(engine, field, pupil)
        optic.updater.set_radius(front, 1)

    _, first = after()
    calls = {
        "same": (lambda e: _aim(e, field, pupil), True),
        "chief ray only": (lambda e: _aim(e, field, np.zeros((2, 1))), True),
        "next field": (lambda e: _aim(e, (0.0, 0.88), pupil), False),
        "other colour": (lambda e: _aim(e, field, pupil, 0.4861), False),
        "changed lens": (changed_lens, False),
    }
    for name, (call, is_fresh) in calls.items():
        strategy, launch = after(call)
        assert (strategy == "cached_map") == is_fresh, name
        assert np.abs(launch - first).max() < 1e-10 * radius, name


def test_stored_map_serves_another_stop_radius(set_test_backend):
    """The radius can depend on surfaces behind the stop, which leave a map fresh."""
    optic, pupil = CookeTriplet(), _pupil(4)
    engine = AimingEngine(optic)
    _aim(engine, (0.0, 1.0), pupil)
    stored = engine._store._maps
    for scale, strategy in ((1.02, "cached_map"), (3.0, "warm_map")):
        # As if the map had been fitted at another radius. It is then off by the
        # same factor, which the correction has to absorb.
        stored["radius"] = robust_stop_radius(optic) / scale
        result, launch = _aim(engine, (0.0, 1.0), pupil)
        assert result.chief_strategy[0] == strategy
        assert (result.status == RayStatus.SOLVED).all()
        radius = robust_stop_radius(optic)
        miss = stop_miss(optic, launch, optic.primary_wavelength, pupil * radius)
        assert miss.max() < 2e-10 * radius


@pytest.mark.parametrize("radius", [0.025, 500.0])
def test_tiny_and_huge_stops(set_test_backend, radius):
    optic = CookeTriplet()
    optic.updater.scale_system(radius / robust_stop_radius(optic))
    assert_allclose(robust_stop_radius(optic), radius, rtol=1e-6)
    _check(optic, (0.0, 1.0), _pupil(4))


def test_limits_of_the_miss():
    engine = AimingEngine(CookeTriplet())
    # The default is relative for a small stop, and never above 1e-6 mm.
    assert engine._limits(2.0).accept == pytest.approx(2e-7)
    assert engine._limits(500.0).accept == 1e-6
    assert engine._limits(2.0).refine == pytest.approx(2e-11)
    # Any other tolerance is absolute, in mm.
    engine.tol = 1e-4
    assert engine._limits(2.0).accept == 1e-4
    engine.tol = 1e-12
    assert engine._limits(2.0).refine == engine._limits(2.0).accept == 1e-12


def test_vignetted_rays_are_nan_and_the_others_exact(set_test_backend):
    """The map comes from fewer calibration rays here."""
    optic, pupil = PetzvalLens(), _pupil()
    result, launch = _aim(AimingEngine(optic), (0.0, 1.0), pupil)
    solved = result.status == RayStatus.SOLVED
    assert 100 < solved.sum() < pupil.shape[1]
    np.testing.assert_array_equal(np.isfinite(launch), np.tile(solved, (6, 1)))
    radius = robust_stop_radius(optic)
    miss = stop_miss(
        optic, launch[:, solved], optic.primary_wavelength, pupil[:, solved] * radius
    )
    assert miss.max() < 2e-10 * radius


def test_unreachable_field_is_nan_and_hides_no_other(set_test_backend):
    pupil = np.array([[0.0, 0.5, 0.0, 0.5], [0.0, 0.0, 0.0, 0.0]])
    result, launch = _aim(
        AimingEngine(CookeTriplet()), ([0.0] * 4, [1.0, 1.0, 3.5, 3.5]), pupil
    )
    assert np.isnan(launch).all(axis=0).tolist() == [False, False, True, True]
    assert result.chief_strategy.tolist() == ["direct_paraxial", "failed"]
    assert (result.status == RayStatus.SOLVED).tolist() == [True, True, False, False]


@pytest.mark.parametrize("bad", [(np.nan, 0.55), (1.0, np.nan), (np.inf, 0.55)])
@pytest.mark.parametrize("warm", [False, True])
def test_field_that_is_not_a_number(set_test_backend, warm, bad):
    """It is lost, whether or not there are maps, and the other field is not."""
    engine = AimingEngine(CookeTriplet())
    if warm:
        _aim(engine, (0.0, 1.0), np.zeros((2, 1)))
    Hy, wavelength = bad
    result, launch = _aim(
        engine,
        ([0.0, 0.0], [1.0, Hy]),
        np.array([[0.5, 0.5], [0.0, 0.0]]),
        be.array(np.array([0.55, wavelength])),
    )
    assert result.status.tolist() == [RayStatus.SOLVED, RayStatus.NOT_CONVERGED]
    assert np.isnan(launch).all(axis=0).tolist() == [False, True]


def _single_precision():
    be.set_backend("torch")
    be.set_device("cpu")
    be.set_precision("float32")


@pytest.mark.parametrize("build", [CookeTriplet, WideAngle170FOV])
def test_single_precision(build):
    pytest.importorskip("torch")
    pupil = _pupil(4)
    try:
        _single_precision()
        result, launch = _aim(AimingEngine(build()), (0.0, 1.0), pupil)
        assert result.launch[0].dtype == be.zeros(1).dtype
    finally:
        be.set_precision("float64")
        be.set_backend("numpy")
    optic = build()
    assert (result.status == RayStatus.SOLVED).all()
    radius = robust_stop_radius(optic)
    # Traced in double precision. The rounded launch adds to the miss.
    miss = stop_miss(optic, launch, optic.primary_wavelength, pupil * radius)
    assert miss.max() < 1e-4 * radius


def _finite_object_lens():
    optic = fisheye_projection_lens()
    optic.fields.fields = optic.fields.fields[:2]
    return optic


def _set(optic, name, value):
    if name == "curvature":
        optic.surfaces[1].geometry.radius = 1.0 / value
    elif name == "stop decentre":
        optic.surfaces[optic.surfaces.stop_index].geometry.cs.y = value
    elif name == "object distance":
        optic.object_surface.geometry.cs.z = -value
    else:
        optic.set_aperture("EPD", value)


@pytest.mark.parametrize(
    "build, name, value, step",
    [
        (WideAngle170FOV, "curvature", None, 1e-6),
        (CookeTriplet, "stop decentre", 0.05, 1e-4),
        (CookeTriplet, "aperture", 10.0, 1e-3),
        (_finite_object_lens, "object distance", 300.0, 1e-2),
        (_finite_object_lens, "curvature", None, 1e-6),
    ],
)
def test_gradient_equals_finite_differences(set_test_backend, build, name, value, step):
    if be.get_backend() != "torch":
        pytest.skip("Gradients need PyTorch.")
    if value is None:
        value = 1.0 / float(build().surfaces[1].geometry.radius)
    pupil = np.array([[0.0, 0.7, 0.0, -0.5], [0.0, 0.0, 1.0, 0.5]])
    weight = be.array(np.linspace(0.5, 1.7, 24).reshape(6, 4))

    def aimed(parameter):
        optic = build()
        _set(optic, name, parameter)
        result, _ = _aim(AimingEngine(optic), (0.0, 0.9), pupil)
        assert (result.status == RayStatus.SOLVED).all()
        return be.sum(be.stack(list(result.launch)) * weight)

    parameter = be.array(value)
    parameter.requires_grad_(True)
    aimed(parameter).backward()
    upper, lower = (float(aimed(be.array(value + h))) for h in (step, -step))
    expected = (upper - lower) / (2 * step)
    assert_allclose(parameter.grad, expected, rtol=1e-5, atol=1e-8)
