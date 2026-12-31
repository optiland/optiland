"""A run whose final lens has no finite merit does not report a success."""

from __future__ import annotations

import math

import pytest
from scipy import optimize

import optiland.backend as be
from optiland.optimization import (
    SHGO,
    BasinHopping,
    DifferentialEvolution,
    DualAnnealing,
    LeastSquares,
    OptimizationProblem,
    OptimizerGeneric,
    minimize,
)
from optiland.optimization.operand.operand import operand_registry
from optiland.optimization.stopping import MaxIter
from optiland.samples.objectives import CookeTriplet

pytestmark = pytest.mark.filterwarnings("ignore")

REASON = "The merit of the final lens is not finite"

BOUNDED = {
    "DualAnnealing": lambda p: DualAnnealing(p).optimize(maxiter=2, disp=False),
    "DifferentialEvolution": lambda p: DifferentialEvolution(p).optimize(
        maxiter=2, disp=False, workers=1
    ),
    "SHGO": lambda p: SHGO(p).optimize(workers=1),
}
UNBOUNDED = {
    "OptimizerGeneric": lambda p: OptimizerGeneric(p).optimize(disp=False),
    "OptimizerGeneric-powell": lambda p: OptimizerGeneric(p).optimize(
        method="powell", disp=False
    ),
    "BasinHopping": lambda p: BasinHopping(p).optimize(niter=1),
    "LeastSquares-lm": lambda p: LeastSquares(p).optimize(method_choice="lm"),
    "LeastSquares-trf": lambda p: LeastSquares(p).optimize(method_choice="trf"),
}
FLAT = {
    "OptimizerGeneric": lambda p: OptimizerGeneric(p).optimize(maxiter=5, disp=False),
    "l-bfgs-b": lambda p: minimize(p, "l-bfgs-b", maxiter=5),
    # SciPy itself reports no success here; the reason has to be named all the same.
    "tnc": lambda p: minimize(p, "tnc", maxiter=5),
}


def _merit(problem):
    return be.to_numpy(problem.sum_squared()).item()


def _radius_problem(valid, bounded=False):
    """One radius of a Cooke triplet; its operand is NaN unless ``valid(radius)``."""

    def radius(optic):
        value = optic.surfaces[1].geometry.radius
        ok = valid(float(be.to_numpy(value).item()))
        return value * 1.0 if ok else value * float("nan")

    operand_registry.register("maybe_radius", radius, overwrite=True)
    lens = CookeTriplet()
    start = float(be.to_numpy(lens.surfaces[1].geometry.radius).item())
    limits = {"min_val": 0.8 * start, "max_val": 1.5 * start} if bounded else {}
    problem = OptimizationProblem()
    problem.add_variable(lens, "radius", surface_number=1, **limits)
    problem.add_operand(
        "maybe_radius", target=1.2 * start, weight=1.0, input_data={"optic": lens}
    )
    return problem


def _traceable_then_bad_problem():
    """A traceable lens whose finite-variable run can land on a failing radius."""
    start = float(be.to_numpy(CookeTriplet().surfaces[1].geometry.radius).item())
    return _radius_problem(lambda radius: abs(radius - start) < 0.1 * abs(start))


@pytest.fixture(autouse=True)
def _unregister():
    yield
    operand_registry._registry.pop("maybe_radius", None)


def _assert_no_success(problem, result):
    assert not math.isfinite(_merit(problem))
    assert result.success is False
    assert result.message.startswith(REASON)
    assert result.message.split("The run ended with: ")[1]


@pytest.mark.parametrize("run", FLAT)
def test_traceable_start_that_ends_at_nan(set_test_backend, monkeypatch, run):
    problem = _traceable_then_bad_problem()
    assert math.isfinite(_merit(problem))
    solver = optimize.minimize

    def ends_at_bad(fun, x0, **kwargs):
        result = solver(fun, x0, **kwargs)
        result.x = result.x + 10.0 * abs(result.x) + 10.0
        result.fun = fun(result.x)
        return result

    monkeypatch.setattr(optimize, "minimize", ends_at_bad)
    _assert_no_success(problem, FLAT[run](problem))


@pytest.mark.parametrize("run", [*UNBOUNDED, *BOUNDED])
def test_no_evaluation_succeeds(set_test_backend, run):
    problem = _radius_problem(lambda radius: False, bounded=run in BOUNDED)
    _assert_no_success(problem, {**UNBOUNDED, **BOUNDED}[run](problem))


# With only 2 generations, DE relies on L-BFGS-B polishing; if polishing exits
# abnormally it keeps the unpolished point and can miss the merit threshold.
GOOD = {
    **UNBOUNDED,
    **BOUNDED,
    "DifferentialEvolution": lambda p: DifferentialEvolution(p).optimize(
        maxiter=15, disp=False, workers=1
    ),
    "minimize-powell": lambda p: minimize(p, "powell"),
}


@pytest.mark.parametrize("run", GOOD)
def test_good_run_keeps_the_answer_of_scipy(set_test_backend, monkeypatch, run):
    """Same success and message, and no evaluation after the solver is done."""
    radii = []
    answers = []
    stochastic = {"basinhopping", "dual_annealing", "differential_evolution"}

    def valid(radius):
        radii.append(radius)
        return True

    def recorded(name, solver):
        def solve(*args, **kwargs):
            # Seed stochastic solvers for determinism; use `seed` for SciPy < 1.15.
            if name in stochastic:
                kwargs.setdefault("seed", 0)
            result = solver(*args, **kwargs)
            answers.append((bool(result.success), result.message, len(radii)))
            return result

        return solve

    for name in (
        "minimize",
        "least_squares",
        "basinhopping",
        "dual_annealing",
        "differential_evolution",
        "shgo",
    ):
        monkeypatch.setattr(optimize, name, recorded(name, getattr(optimize, name)))
    problem = _radius_problem(valid, bounded=run in BOUNDED)
    result = GOOD[run](problem)
    evaluations = len(radii)
    if run.startswith("LeastSquares"):
        evaluations -= 1  # it has always evaluated the solution once more
    assert (result.success, result.message, evaluations) == answers[-1]
    assert _merit(problem) < 1e-3


WITH_FAILURES = {
    "powell": lambda p: minimize(p, "powell"),
    "OptimizerGeneric-powell": UNBOUNDED["OptimizerGeneric-powell"],
}


@pytest.mark.parametrize("run", WITH_FAILURES)
def test_failed_evaluations_on_the_way_do_not_matter(set_test_backend, run):
    """Only the final lens counts: failures further out leave the success alone."""
    start = float(be.to_numpy(CookeTriplet().surfaces[1].geometry.radius).item())
    failed = []

    def valid(radius):
        failed.append(not 0.9 * start < radius < 1.2000001 * start)
        return not failed[-1]

    problem = _radius_problem(valid)
    result = WITH_FAILURES[run](problem)
    assert any(failed)
    assert result.success
    assert _merit(problem) < 1e-3
    assert REASON not in result.message


def test_least_squares_that_restores_the_best_lens(set_test_backend, monkeypatch):
    """A solver that ends at a failed point, but the best lens is put back."""
    start = float(be.to_numpy(CookeTriplet().surfaces[1].geometry.radius).item())
    problem = _radius_problem(lambda radius: abs(radius) < 1.5 * abs(start))
    solver = optimize.least_squares

    def ends_outside(fun, x0, **kwargs):
        result = solver(fun, x0, **kwargs)
        result.x = 10.0 * result.x
        return result

    monkeypatch.setattr(optimize, "least_squares", ends_outside)
    result = LeastSquares(problem).optimize(method_choice="trf")
    assert result.success
    assert _merit(problem) < 1e-3


@pytest.mark.parametrize("run", ["l-bfgs-b", "OptimizerGeneric"])
def test_stand_in_beside_a_good_lens(set_test_backend, monkeypatch, run):
    """SciPy's L-BFGS-B can return the last trial's value with an earlier ``x``."""
    start = float(be.to_numpy(CookeTriplet().surfaces[1].geometry.radius).item())
    problem = _radius_problem(lambda radius: abs(radius - start) < 0.1 * abs(start))
    solver = optimize.minimize

    def stale(fun, x0, **kwargs):
        result = solver(fun, x0, **kwargs)
        result.fun = fun(result.x + 10.0 * abs(result.x) + 10.0)
        result.success = True
        result.message = "ABNORMAL"
        return result

    monkeypatch.setattr(optimize, "minimize", stale)
    result = FLAT[run](problem)
    assert result.fun > 90.0  # the stand-in, not the merit of the lens
    assert math.isfinite(_merit(problem))
    assert result.success
    assert result.message == "ABNORMAL"


@pytest.fixture
def torch_backend():
    pytest.importorskip("torch")
    previous = be.get_backend()
    be.set_backend("torch")
    with be.grad_mode.temporary_enable():
        yield
    be.set_backend(previous)


@pytest.mark.parametrize("method", ["adam", "sgd"])
@pytest.mark.parametrize(
    "options, ending",
    [
        ({"maxiter": 1}, "1 steps completed"),
        ({"maxiter": 3}, "3 steps completed"),
        ({"maxiter": 9, "stop": MaxIter(1)}, "max_iter=1 reached"),
    ],
)
def test_torch_methods(torch_backend, method, options, ending):
    problem = _radius_problem(lambda radius: False)
    result = minimize(problem, method, **options)
    _assert_no_success(problem, result)
    assert ending in result.message

    result = minimize(_radius_problem(lambda radius: True), method, **options)
    assert result.success
    assert REASON not in result.message
    assert ending in result.message
