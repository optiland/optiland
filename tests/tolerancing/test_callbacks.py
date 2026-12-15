"""Tests for the ``callback`` argument of the tolerancing analyses."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import optiland.backend as be
from optiland.samples.objectives import CookeTriplet
from optiland.tolerancing import (
    InverseSensitivity,
    RangeSampler,
    SensitivityAnalysis,
    Tolerancing,
)
from optiland.tolerancing.monte_carlo import MonteCarlo


class Cancelled(Exception):
    """Raised by a callback to stop a run."""


def _system() -> Tolerancing:
    lens = CookeTriplet()
    tol = Tolerancing(lens)
    tol.add_operand("f2", {"optic": lens})
    tol.add_tolerance("radius", surface_number=1, limit=0.2)
    tol.add_tolerance("thickness", surface_number=2, limit=0.05)
    tol.add_compensator("quick_focus")
    return tol


def _state(tolerancing: Tolerancing) -> np.ndarray:
    """Radii and vertex positions, to check that the design is at nominal."""
    return np.array(
        [
            [
                float(np.ravel(be.to_numpy(s.geometry.radius))[0]),
                float(np.ravel(be.to_numpy(s.geometry.cs.z))[0]),
            ]
            for s in tolerancing.optic.surfaces
        ]
    )


def _recorder(calls: list):
    def callback(index, total, row):
        calls.append((index, total, row))

    return callback


def _cancel_at(n: int, calls: list):
    def callback(index, total, row):
        calls.append(index)
        if len(calls) == n:
            raise Cancelled

    return callback


def test_monte_carlo_callback(set_test_backend):
    tol = _system()
    mc = MonteCarlo(tol)
    mc.run(5, seed=3)
    plain = mc.get_results()

    calls = []
    mc.run(5, seed=3, callback=_recorder(calls))

    pd.testing.assert_frame_equal(mc.get_results(), plain)
    assert [(i, n) for i, n, _ in calls] == [(i, 5) for i in range(5)]
    pd.testing.assert_frame_equal(pd.DataFrame([row for *_, row in calls]), plain)


def test_monte_carlo_row_is_a_copy(set_test_backend):
    mc = MonteCarlo(_system())
    mc.run(3, seed=3)
    plain = mc.get_results()
    mc.run(3, seed=3, callback=lambda index, total, row: row.clear())
    pd.testing.assert_frame_equal(mc.get_results(), plain)


def test_monte_carlo_cancel(set_test_backend):
    tol = _system()
    nominal = _state(tol)
    mc = MonteCarlo(tol)
    mc.run(2, seed=0)
    completed = mc.get_results()

    calls = []
    with pytest.raises(Cancelled):
        mc.run(10, seed=0, callback=_cancel_at(3, calls))

    assert calls == [0, 1, 2]
    assert mc.get_results() is completed
    np.testing.assert_allclose(_state(tol), nominal)


@pytest.mark.parametrize("num_iterations", [3, 20])
def test_monte_carlo_parallel_callback(num_iterations):
    be.set_backend("numpy")
    mc = MonteCarlo(_system())
    mc.run(num_iterations, seed=11)
    serial = mc.get_results()

    calls = []
    mc.run(num_iterations, seed=11, workers=2, callback=_recorder(calls))

    pd.testing.assert_frame_equal(mc.get_results(), serial)
    assert sorted(i for i, *_ in calls) == list(range(num_iterations))
    assert {n for _, n, _ in calls} == {num_iterations}
    for index, _, row in calls:
        pd.testing.assert_series_equal(
            pd.Series(row), serial.iloc[index], check_names=False
        )


def test_monte_carlo_parallel_cancel():
    be.set_backend("numpy")
    tol = _system()
    nominal = _state(tol)
    mc = MonteCarlo(tol)
    mc.run(2, seed=0)
    completed = mc.get_results()

    calls = []
    with pytest.raises(Cancelled):
        mc.run(20, seed=0, workers=2, callback=_cancel_at(1, calls))

    assert len(calls) == 1
    assert mc.get_results() is completed
    np.testing.assert_array_equal(_state(tol), nominal)


def test_sensitivity_callback(set_test_backend):
    tol = _system()
    analysis = SensitivityAnalysis(tol)
    analysis.run()
    plain = analysis.get_results()

    calls = []
    analysis.run(callback=_recorder(calls))

    pd.testing.assert_frame_equal(analysis.get_results(), plain)
    assert [(i, n) for i, n, _ in calls] == [(i, 4) for i in range(4)]
    pd.testing.assert_frame_equal(pd.DataFrame([row for *_, row in calls]), plain)


def test_sensitivity_total_includes_perturbation_sweeps(set_test_backend):
    tol = _system()
    tol.add_perturbation("thickness", RangeSampler(4.0, 4.2, 3), surface_number=4)
    calls = []
    SensitivityAnalysis(tol).run(callback=_recorder(calls))
    assert [(i, n) for i, n, _ in calls] == [(i, 7) for i in range(7)]


def test_sensitivity_cancel(set_test_backend):
    tol = _system()
    nominal = _state(tol)
    analysis = SensitivityAnalysis(tol)
    analysis.run()
    completed = analysis.get_results()

    calls = []
    with pytest.raises(Cancelled):
        analysis.run(callback=_cancel_at(2, calls))

    assert calls == [0, 1]
    assert analysis.get_results() is completed
    np.testing.assert_allclose(_state(tol), nominal)


def test_inverse_callback(set_test_backend):
    tol = _system()
    inverse = InverseSensitivity(tol, max_change={0: 0.2})
    inverse.run()
    plain = inverse.get_results()

    calls = []
    inverse.run(callback=_recorder(calls))

    pd.testing.assert_frame_equal(inverse.get_results(), plain)
    assert [(i, n) for i, n, _ in calls] == [(i, 4) for i in range(4)]
    assert [
        (r["tolerance"], r["side"], r["limit"], r["capped"]) for *_, r in calls
    ] == [
        (row["tolerance"], side, row[f"inverse_{side}"], row[f"capped_{side}"])
        for _, row in plain.iterrows()
        for side in ("minus", "plus")
    ]


def test_inverse_cancel(set_test_backend):
    tol = _system()
    nominal = _state(tol)
    inverse = InverseSensitivity(tol, max_change={0: 0.2})
    inverse.run()
    completed = inverse.get_results()

    calls = []
    with pytest.raises(Cancelled):
        inverse.run(callback=_cancel_at(1, calls))

    assert calls == [0]
    assert inverse.get_results() is completed
    np.testing.assert_allclose(_state(tol), nominal)
