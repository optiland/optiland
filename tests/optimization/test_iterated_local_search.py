"""Iterated local search optimizer."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.optimization import (
    CancelToken,
    ConfigurationError,
    IteratedLocalSearch,
    OptimizationProblem,
    OptimizationResult,
    minimize,
)
from optiland.samples import CementedAchromat

pytestmark = pytest.mark.filterwarnings("ignore")


def _achromat_from_poor_start():
    """A cemented achromat with its radii tripled, far from its design."""
    optic = CementedAchromat()
    problem = OptimizationProblem()
    problem.add_operand(
        "f2",
        target=float(be.to_numpy(optic.paraxial.f2())),
        weight=1.0,
        input_data={"optic": optic},
    )
    for hy in (0.0, 1.0):
        problem.add_operand(
            "rms_spot_size",
            target=0.0,
            weight=10.0,
            input_data={
                "optic": optic,
                "surface_number": -1,
                "Hx": 0.0,
                "Hy": hy,
                "num_rays": 5,
                "wavelength": optic.primary_wavelength,
                "distribution": "hexapolar",
            },
        )
    for s in (1, 2, 3):
        problem.add_variable(
            optic, "radius", surface_number=s, min_val=-500, max_val=500
        )
    for var in problem.variables:
        var.update(float(be.to_numpy(var.value)) * 3.0)
    problem.update_optics()
    return optic, problem


def _merit(problem):
    return float(be.to_numpy(problem.sum_squared()))


def _x(problem):
    return np.array([float(be.to_numpy(v.value)) for v in problem.variables])


def test_finds_a_lower_merit_than_a_single_local_solve():
    # A search-quality check: it needs full local solves, so it runs on NumPy
    # only. The backend-dependent paths are covered by the tests below.
    _, problem = _achromat_from_poor_start()
    single = minimize(problem, "dls")

    _, problem = _achromat_from_poor_start()
    result = IteratedLocalSearch(problem).optimize(n_kicks=8, kick_strength=0.2, seed=0)

    assert isinstance(result, OptimizationResult)
    assert result.fun < single.fun
    assert result.n_accepted >= 1
    assert len(result.merit_history) == 9
    assert result.fun == pytest.approx(min(result.merit_history))


def test_optic_ends_in_the_best_design(set_test_backend):
    _, problem = _achromat_from_poor_start()
    # Short local solves keep this fast; it checks the bookkeeping, not quality.
    result = IteratedLocalSearch(problem).optimize(
        n_kicks=4, kick_strength=0.2, seed=0, maxiter=20
    )

    np.testing.assert_allclose(_x(problem), result.x)
    assert _merit(problem) == pytest.approx(result.fun)


def test_same_seed_same_result_other_seed_differs():
    runs = []
    for seed in (0, 0, 1):
        _, problem = _achromat_from_poor_start()
        runs.append(
            IteratedLocalSearch(problem).optimize(
                n_kicks=4, kick_strength=0.2, seed=seed, maxiter=20
            )
        )

    assert runs[0].merit_history == runs[1].merit_history
    np.testing.assert_array_equal(runs[0].x, runs[1].x)
    assert runs[0].merit_history != runs[2].merit_history


def test_each_kick_draws_from_its_own_stream(monkeypatch):
    _, problem = _achromat_from_poor_start()
    first_draws = []

    def kick(self, rng, x, scale, lower, upper, max_redraws):
        first_draws.append(rng.random())
        # Use a different amount of each stream, like kicks that needed redraws.
        rng.random(len(first_draws))
        return False

    monkeypatch.setattr(IteratedLocalSearch, "_kick", kick)
    IteratedLocalSearch(problem).optimize(n_kicks=3, seed=7)

    expected = [
        np.random.default_rng(s).random() for s in np.random.SeedSequence(7).spawn(3)
    ]
    assert first_draws == expected


def test_never_ends_worse_than_it_started():
    _, problem = _achromat_from_poor_start()
    minimize(problem, "dls")
    # From a converged design, kicks over the whole bound width followed by a
    # one-evaluation local solve land on worse designs, which must be undone.
    start_merit = _merit(problem)
    result = IteratedLocalSearch(problem).optimize(
        n_kicks=3, kick_strength=1.0, seed=0, maxiter=1
    )

    assert result.n_accepted == 0
    assert result.fun <= start_merit
    assert max(result.merit_history[1:]) > result.fun
    assert _merit(problem) == pytest.approx(result.fun)
    np.testing.assert_allclose(_x(problem), result.x)


def test_kicks_stay_within_the_bounds():
    _, problem = _achromat_from_poor_start()
    search = IteratedLocalSearch(problem)
    lower, upper = search._bounds()
    x = search._read_x()
    rng = np.random.default_rng(0)
    scale = np.where(np.isfinite(lower) & np.isfinite(upper), upper - lower, 1.0)

    for _ in range(20):
        assert search._kick(rng, x, scale, lower, upper, max_redraws=10)
        kicked = search._read_x()
        assert np.all(kicked >= lower) and np.all(kicked <= upper)


def test_cancel_before_the_first_kick():
    _, problem = _achromat_from_poor_start()
    token = CancelToken()
    token.cancel()
    result = IteratedLocalSearch(problem).optimize(
        n_kicks=5, seed=0, cancel_token=token
    )

    assert result.stop_reason == "cancelled"
    assert result.nit == 0
    assert result.fun <= _merit(problem) + 1e-12


def test_cancel_during_the_last_local_solve_is_reported():
    _, problem = _achromat_from_poor_start()
    token = CancelToken()

    class CancelAfterSolves:
        def __init__(self, n):
            self.remaining = n

        def on_start(self, state):
            pass

        def on_step(self, state):
            pass

        def on_end(self, state, result):
            self.remaining -= 1
            if self.remaining == 0:
                token.cancel()

    # The first solve plus two kicks: the token is set as the last solve ends.
    result = IteratedLocalSearch(problem).optimize(
        n_kicks=2,
        seed=0,
        maxiter=10,
        observers=[CancelAfterSolves(3)],
        cancel_token=token,
    )

    assert result.nit == 2
    assert result.stop_reason == "cancelled"


def test_local_method_and_options_are_passed_through():
    _, problem = _achromat_from_poor_start()
    result = IteratedLocalSearch(problem).optimize(
        n_kicks=2, seed=0, method="dls", maxiter=5, options={"scheme": "central"}
    )
    assert result.local_method == "dls"
    assert result.method == "ils"

    with pytest.raises(ConfigurationError, match="Unknown option"):
        IteratedLocalSearch(problem).optimize(
            n_kicks=1, seed=0, options={"not_an_option": 1}
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_kicks": -1}, "n_kicks"),
        ({"kick_strength": 0.0}, "kick_strength"),
        ({"max_redraws": -1}, "max_redraws"),
    ],
)
def test_argument_validation(kwargs, match):
    _, problem = _achromat_from_poor_start()
    with pytest.raises(ConfigurationError, match=match):
        IteratedLocalSearch(problem).optimize(**kwargs)


def test_no_variables_raises():
    with pytest.raises(ConfigurationError, match="no variables"):
        IteratedLocalSearch(OptimizationProblem()).optimize()
