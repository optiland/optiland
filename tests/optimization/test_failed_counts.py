"""``n_failed``: how many evaluations of a run failed."""

from __future__ import annotations

import math

import numpy as np
import pytest

import optiland.backend as be
from optiland.optimization import (
    BasinHopping,
    IteratedLocalSearch,
    LeastSquares,
    OptimizationProblem,
    OptimizerGeneric,
    minimize,
)
from optiland.optimization.evaluators import AutogradEvaluator, FiniteDiffEvaluator
from optiland.optimization.native import dls
from optiland.optimization.operand.operand import operand_registry
from optiland.samples.objectives import CookeTriplet

from .validation.problems import CallableEvaluator

pytestmark = pytest.mark.filterwarnings("ignore")

START = 22.01359  # radius of surface 1 of the Cooke triplet
NAMES = ("windowed_radius", "windowed_limit")


class Window:
    """Radius operand that fails, and tallies it, outside ``(low, high) * START``."""

    def __init__(self, low=0.9, high=1.1, raises=False):
        self.low, self.high, self.raises = low, high, raises
        self.failed = 0

    def __call__(self, optic):
        value = optic.surfaces[1].geometry.radius
        if self.low * START < float(be.to_numpy(value).item()) < self.high * START:
            return value * 1.0
        self.failed += 1
        if self.raises:
            raise ValueError("outside the window")
        return value * float("nan")


def _problem(window, limit=None):
    """One radius with a target outside the window; ``limit`` is a hard constraint."""
    lens = CookeTriplet()
    data = {"optic": lens}
    operand_registry.register(NAMES[0], window, overwrite=True)
    problem = OptimizationProblem()
    problem.add_variable(lens, "radius", surface_number=1)
    problem.add_operand(NAMES[0], target=1.2 * START, input_data=data)
    if limit is not None:
        operand_registry.register(NAMES[1], limit, overwrite=True)
        problem.add_constraint(NAMES[1], max_val=2.0 * START, input_data=data)
    return problem


@pytest.fixture(autouse=True)
def _unregister():
    yield
    for name in NAMES:
        operand_registry._registry.pop(name, None)


@pytest.fixture
def torch_backend():
    pytest.importorskip("torch")
    previous = be.get_backend()
    be.set_backend("torch")
    with be.grad_mode.temporary_enable():
        yield
    be.set_backend(previous)


RUNS = {
    "dls": lambda p: minimize(p, "dls"),
    "least_squares": lambda p: minimize(p, "least_squares"),
    "l-bfgs-b": lambda p: minimize(p, "l-bfgs-b"),
    "nelder-mead": lambda p: minimize(p, "nelder-mead"),
    "OptimizerGeneric": lambda p: OptimizerGeneric(p).optimize(disp=False),
    "LeastSquares-lm": lambda p: LeastSquares(p).optimize(method_choice="lm"),
    "LeastSquares-trf": lambda p: LeastSquares(p).optimize(method_choice="trf"),
}


@pytest.mark.parametrize("raises", [False, True], ids=["nan", "exception"])
@pytest.mark.parametrize("run", RUNS)
def test_counts_the_failed_evaluations(set_test_backend, run, raises):
    window = Window(raises=raises)
    problem = _problem(window)
    result = RUNS[run](problem)
    assert result.n_failed == window.failed > 0
    assert result.n_failed <= result.get("n_evals", math.inf)


@pytest.mark.parametrize("run", RUNS)
def test_nothing_fails(set_test_backend, run):
    assert RUNS[run](_problem(Window(0.0, math.inf))).n_failed == 0


@pytest.mark.parametrize("stops", [False, True], ids=["all-steps", "stopped"])
def test_adam_counts_the_failed_steps(torch_backend, stops):
    values = []

    class Watch:
        def on_start(self, state):
            pass

        def on_step(self, state):
            values.append(state.value)

        def on_end(self, state, result):
            pass

        def reset(self, state):
            pass

        def should_stop(self, state):
            return stops and not math.isfinite(state.value), "failed step"

    watch = Watch()
    problem = _problem(Window(0.999, 1.001))
    result = minimize(problem, "adam", maxiter=4, observers=[watch], stop=watch)
    failed = sum(not math.isfinite(value) for value in values)
    # the run also ends by itself at the first step that is not finite
    assert result.n_failed == failed == 1
    assert result.n_failed <= result.n_evals


@pytest.mark.parametrize("optimizer", [OptimizerGeneric, LeastSquares])
def test_second_run_starts_from_zero(set_test_backend, optimizer):
    window = Window()
    run = optimizer(_problem(window))
    assert run.optimize(disp=False).n_failed > 0
    window.low, window.high = 0.0, math.inf
    assert run.optimize(disp=False).n_failed == 0


def test_local_search_sums_its_solves(set_test_backend):
    solves = []

    class Watch:
        def on_start(self, state):
            pass

        def on_step(self, state):
            pass

        def on_end(self, state, result):
            solves.append(result.n_failed)

    search = IteratedLocalSearch(_problem(Window()))
    result = search.optimize(n_kicks=3, kick_strength=0.01, seed=0, observers=[Watch()])
    assert sum(n > 0 for n in solves) >= 2
    assert result.n_failed == sum(solves)


def test_dls_counts_only_its_own_run(set_test_backend):
    window = Window(high=0.0)
    evaluator = FiniteDiffEvaluator(_problem(window))
    evaluator.residuals(evaluator.read_x())
    window.high, window.failed = 1.1, 0
    result = dls(evaluator)
    assert result.n_failed == window.failed > 0
    assert evaluator.n_failed == result.n_failed + 1


def test_dls_with_an_evaluator_that_does_not_count():
    failed = []

    class Exact(CallableEvaluator):
        def jacobian(self, x, r0=None):
            return np.ones((1, 1))  # so that every call of ``fun`` is a residual call

    def fun(x):
        failed.append(x[0] >= 1.0)
        return np.where(x < 1.0, x - 2.0, np.nan)

    result = dls(Exact(fun, np.array([0.0])))
    assert result.n_failed == sum(failed) > 0


@pytest.mark.parametrize("both", [False, True], ids=["constraint", "constraint+merit"])
def test_one_per_evaluation_with_a_constraint(set_test_backend, both):
    merit = Window() if both else Window(0.0, math.inf)
    limit = Window()
    result = minimize(_problem(merit, limit), "dls")
    assert result.n_failed == limit.failed > 0
    assert merit.failed == (limit.failed if both else 0)


# The second entry counts the evaluations SciPy did not ask for: the check of the
# end, and for LeastSquares also the seed of its penalty.
SOLVERS = {
    "OptimizerGeneric": (OptimizerGeneric, 1),
    "LeastSquares": (LeastSquares, 2),
}


@pytest.mark.parametrize("raises", [False, True], ids=["nan", "exception"])
@pytest.mark.parametrize("solver", SOLVERS)
def test_every_evaluation_fails(set_test_backend, solver, raises):
    optimizer, not_asked_for = SOLVERS[solver]
    window = Window(high=0.0, raises=raises)
    problem = _problem(Window())
    run = optimizer(problem)
    operand_registry.register(NAMES[0], window, overwrite=True)
    result = run.optimize(disp=False)
    assert result.n_failed == window.failed - not_asked_for > 0


def test_failed_jacobian_columns_count(set_test_backend):
    window = Window(0.99, 1.001)
    result = minimize(_problem(window), "dls", rel_step=0.05)
    assert result.n_failed == window.failed > 0


@pytest.mark.parametrize("raises", [False, True], ids=["nan", "exception"])
def test_autograd_evaluator(torch_backend, raises):
    merit, limit = Window(raises=raises), Window(raises=raises)
    evaluator = AutogradEvaluator(_problem(merit, limit))
    x = evaluator.read_x()
    evaluator.residuals(x)
    assert evaluator.n_failed == 0
    merit.high = 0.0
    evaluator.residuals(x)
    assert evaluator.n_failed == 1
    limit.high = 0.0  # a merit row and a constraint row
    evaluator.residuals(x)
    assert evaluator.n_failed == 2
    evaluator.jacobian(x)
    assert evaluator.n_failed == 3


@pytest.mark.parametrize("raises", [False, True], ids=["nan", "exception"])
def test_dls_with_the_autograd_evaluator(torch_backend, raises):
    window = Window(raises=raises)
    result = dls(AutogradEvaluator(_problem(window)))
    assert result.n_failed == window.failed > 0


def test_optimizer_without_a_count_still_evaluates(set_test_backend):
    window = Window()
    problem = _problem(window)
    optimizer = BasinHopping(problem)
    window.high = 0.0
    assert optimizer._fun([problem.variables[0].value]) == 1e10
    assert window.failed > 0
