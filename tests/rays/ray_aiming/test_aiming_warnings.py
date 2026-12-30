"""Tests of the warnings of ray aiming."""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import pytest

import optiland.backend as be
from optiland.analysis import SpotDiagram
from optiland.mtf import FFTMTF
from optiland.optimization import OptimizationProblem, OptimizerGeneric, minimize
from optiland.psf import FFTPSF
from optiland.rays.ray_aiming import RayAimingWarning, _check, _warnings
from optiland.rays.ray_aiming._check import (
    PARAXIAL_MISS_LIMIT,
    ParaxialCheck,
    check_paraxial_aiming,
)
from optiland.rays.ray_aiming._warnings import silence_aiming_warnings
from optiland.rays.ray_aiming.initialization import _WARNED
from optiland.samples.objectives import CookeTriplet, ReverseTelephoto
from optiland.tolerancing import RangeSampler, SensitivityAnalysis, Tolerancing
from optiland.wavefront import Wavefront


def _aiming_warnings(function) -> list[str]:
    """The texts of the ray aiming warnings of a call."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function()
    return [str(w.message) for w in caught if w.category is RayAimingWarning]


def _lose_rays(optic) -> list[str]:
    """Trace a ray far outside the pupil with robust aiming."""
    zero = be.zeros(3)
    pupil_y = be.array([0.0, 1.0, 20.0])
    return _aiming_warnings(
        lambda: optic.ray_tracer.ray_generator.generate_rays(
            zero, zero + 1.0, zero, pupil_y, optic.primary_wavelength
        )
    )


def test_check_result_is_good():
    assert ParaxialCheck(PARAXIAL_MISS_LIMIT, 0, (0.0, 1.0), 2).is_good
    assert not ParaxialCheck(0.21, 0, (0.0, 1.0), 2).is_good
    assert not ParaxialCheck(0.0, 1, (0.0, 1.0), 2).is_good


def test_check(set_test_backend):
    good = check_paraxial_aiming(CookeTriplet())
    bad = check_paraxial_aiming(ReverseTelephoto())

    assert good.is_good and good.lost == 0
    assert not bad.is_good and bad.miss > PARAXIAL_MISS_LIMIT
    assert bad.field == (0.0, 1.0) and bad.field_index == 2


def test_check_changes_no_state(set_test_backend):
    lens = ReverseTelephoto()
    lens.ray_tracer.set_aiming("robust")
    lens.trace(0, 1, lens.primary_wavelength, 3, "hexapolar")
    records = [be.to_numpy(s.y).copy() for s in lens.surfaces]
    config = dict(lens.ray_tracer.ray_aiming_config)
    warned = _WARNED.get(lens)

    check_paraxial_aiming(lens)

    assert lens.ray_tracer.ray_aiming_config == config
    assert _WARNED.get(lens) == warned
    for surface, record in zip(lens.surfaces, records, strict=True):
        assert be.to_numpy(surface.y) == pytest.approx(record, nan_ok=True)


def test_check_never_raises(monkeypatch):
    monkeypatch.setattr(_check, "_check", lambda optic: 1 / 0)

    assert check_paraxial_aiming(CookeTriplet()) is None
    assert _aiming_warnings(lambda: SpotDiagram(ReverseTelephoto())) == []


def test_analysis_warns_once_per_state(set_test_backend):
    lens = ReverseTelephoto()

    first = _aiming_warnings(lambda: SpotDiagram(lens))
    second = _aiming_warnings(lambda: SpotDiagram(lens))
    lens.updater.set_thickness(float(lens.surfaces.get_thickness(1)[0]) + 0.01, 1)
    changed = _aiming_warnings(lambda: SpotDiagram(lens))

    assert len(first) == 1 and "misses the stop by" in first[0]
    assert 'set_aiming("robust")' in first[0]
    assert second == []
    assert len(changed) == 1


@pytest.mark.parametrize(
    "create",
    [
        lambda lens: Wavefront(lens, fields=[(0, 1)]),
        lambda lens: FFTPSF(lens, (0, 1), lens.primary_wavelength),
        lambda lens: FFTMTF(lens),
        lambda lens: plt.close(lens.draw(show=False)[0]),
    ],
    ids=["wavefront", "psf", "mtf", "draw"],
)
def test_other_entry_points_warn(set_test_backend, create):
    assert len(_aiming_warnings(lambda: create(ReverseTelephoto()))) == 1


def test_good_lens_and_real_aiming_are_silent(set_test_backend):
    real = ReverseTelephoto()
    real.ray_tracer.set_aiming("robust")

    assert _aiming_warnings(lambda: SpotDiagram(CookeTriplet())) == []
    assert _aiming_warnings(lambda: SpotDiagram(real)) == []


def test_bare_trace_does_not_check(set_test_backend):
    lens = ReverseTelephoto()

    trace = lambda: lens.trace(0, 1, lens.primary_wavelength, 3, "hexapolar")  # noqa: E731

    assert _aiming_warnings(trace) == []


def _problem(lens) -> OptimizationProblem:
    problem = OptimizationProblem()
    problem.add_operand(
        operand_type="OPD_difference",
        target=0,
        input_data={
            "optic": lens,
            "Hx": 0,
            "Hy": 1,
            "num_rays": 3,
            "wavelength": lens.primary_wavelength,
        },
    )
    problem.add_variable(lens, "thickness", surface_number=2)
    return problem


def test_optimization_is_silent():
    lens = ReverseTelephoto()

    def run():
        problem = _problem(lens)
        problem.sum_squared()
        OptimizerGeneric(problem).optimize(maxiter=2, disp=False)

    assert _aiming_warnings(run) == []
    assert len(_aiming_warnings(lambda: SpotDiagram(lens))) == 1


def test_minimize_accepts_the_problem_by_keyword():
    lens, problem = CookeTriplet(), OptimizationProblem()
    problem.add_operand("f2", 50.0, weight=1, input_data={"optic": lens})
    problem.add_variable(lens, "radius", surface_number=1)
    assert minimize(problem=problem) is not None


def test_lenses_are_checked_for_lost_rays_after_a_run(monkeypatch):
    checked = []
    monkeypatch.setattr(
        _warnings, "_warn_if_robust_aiming_loses_rays", checked.append
    )
    lens = CookeTriplet()

    OptimizerGeneric(_problem(lens)).optimize(maxiter=1, disp=False)

    assert checked == [lens]


def test_tolerancing_is_silent():
    lens = ReverseTelephoto()
    tolerancing = Tolerancing(lens)
    tolerancing.add_operand(
        "OPD_difference",
        {
            "optic": lens,
            "Hx": 0,
            "Hy": 1,
            "num_rays": 3,
            "wavelength": lens.primary_wavelength,
        },
    )
    start = float(lens.surfaces.get_thickness(2)[0])
    tolerancing.add_perturbation(
        "thickness", RangeSampler(start, start + 0.01, 2), surface_number=2
    )

    assert _aiming_warnings(lambda: SensitivityAnalysis(tolerancing).run()) == []


def test_lost_rays_warn_once_per_state(set_test_backend):
    lens = CookeTriplet()
    lens.ray_tracer.set_aiming("robust")

    first = _lose_rays(lens)
    second = _lose_rays(lens)
    lens.updater.set_thickness(float(lens.surfaces.get_thickness(1)[0]) + 0.01, 1)
    changed = _lose_rays(lens)

    assert first == [
        "Ray aiming: 1 of 3 rays at field (0, 1) cannot reach the stop (blocked "
        "by total internal reflection or a missed surface). They are treated as "
        "vignetted."
    ]
    assert second == []
    assert len(changed) == 1


def test_lost_rays_are_silent_in_a_silent_scope(set_test_backend):
    lens = CookeTriplet()
    lens.ray_tracer.set_aiming("robust")

    with silence_aiming_warnings():
        assert _lose_rays(lens) == []
    assert len(_lose_rays(lens)) == 1


def test_report_counts_and_text(set_test_backend):
    lens = CookeTriplet()
    lens.ray_tracer.set_aiming("robust")
    _lose_rays(lens)

    report = lens.ray_tracer.ray_generator.aimer.last_report

    assert report.num_unreachable == 1 and report.num_not_converged == 0
    assert report.field_reports[0].num_unreachable == 1
    assert "2 of 3 rays solved" in str(report)
    assert "1 unreachable" in str(report)
