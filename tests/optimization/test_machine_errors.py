"""A machine error during an evaluation stops the run; a bad design does not."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.optimization import (
    BundleRequest,
    LeastSquares,
    OptimizationProblem,
    OrthogonalDescent,
    ResidualBlock,
    minimize,
)
from optiland.optimization.evaluators import AutogradEvaluator, FiniteDiffEvaluator
from optiland.optimization.failure import OptimizationFailure
from optiland.optimization.operand.operand import operand_registry
from optiland.samples.objectives import CookeTriplet

pytestmark = pytest.mark.filterwarnings("ignore")

ERRORS = (MemoryError, OSError, ImportError)

RUNS = {
    "LeastSquares-lm": lambda p: LeastSquares(p).optimize(method_choice="lm"),
    "LeastSquares-trf": lambda p: LeastSquares(p).optimize(method_choice="trf"),
    "OrthogonalDescent": lambda p: OrthogonalDescent(p).optimize(max_iter=1),
    "dls": lambda p: minimize(p, "dls", maxiter=20),
    "l-bfgs-b": lambda p: minimize(p, "l-bfgs-b", maxiter=5),
    "least_squares": lambda p: minimize(p, "least_squares", maxiter=20),
}


class Fault:
    """Raise ``error`` once, on call number ``at`` after :meth:`arm`."""

    def __init__(self, error):
        self.error = error
        self.left = None
        self.raised = False

    def arm(self, at=1):
        self.left = at

    def __call__(self):
        if self.left is None:
            return
        self.left -= 1
        if self.left == 0:
            self.left = None
            self.raised = True
            raise self.error("injected")


def _problem(fault, batching=True):
    """A Cooke triplet with one radius and an operand that calls ``fault``."""

    def faulty_focal_length(optic):
        fault()
        return optic.paraxial.f2()

    operand_registry.register("faulty_f2", faulty_focal_length, overwrite=True)
    lens = CookeTriplet()
    problem = OptimizationProblem(batching=batching)
    problem.add_variable(lens, "radius", surface_number=1)
    for target in (52.0, 53.0):
        problem.add_operand(
            "faulty_f2", target=target, weight=1.0, input_data={"optic": lens}
        )
    return lens, problem


@pytest.fixture(autouse=True)
def _unregister():
    yield
    operand_registry._registry.pop("faulty_f2", None)


def _fail_trace(monkeypatch, lens, fault):
    """Let ``fault`` act on every trace of ``lens``."""
    trace = lens.trace_generic

    def faulty_trace(*args, **kwargs):
        fault()
        return trace(*args, **kwargs)

    monkeypatch.setattr(lens, "trace_generic", faulty_trace)


@pytest.mark.parametrize("error", ERRORS)
@pytest.mark.parametrize("run", RUNS.values(), ids=RUNS)
def test_a_machine_error_stops_the_run(set_test_backend, run, error):
    fault = Fault(error)
    _, problem = _problem(fault)
    fault.arm(at=9)
    with pytest.raises(error, match="injected"):
        run(problem)


@pytest.mark.parametrize("run", RUNS.values(), ids=RUNS)
def test_a_bad_design_does_not_stop_the_run(set_test_backend, run):
    fault = Fault(ValueError)
    _, problem = _problem(fault)
    fault.arm(at=9)
    run(problem)
    assert fault.raised


@pytest.mark.parametrize("error", (*ERRORS, FileNotFoundError, ModuleNotFoundError))
@pytest.mark.parametrize("policy", ["reject", "raise"])
def test_finite_difference_evaluator(set_test_backend, error, policy):
    fault = Fault(error)
    _, problem = _problem(fault)
    evaluator = FiniteDiffEvaluator(problem, on_failure=policy)
    fault.arm()
    with pytest.raises(error, match="injected"):
        evaluator.residuals(evaluator.read_x())


@pytest.mark.parametrize("method", ["dls", "l-bfgs-b", "least_squares"])
def test_on_failure_raise_keeps_the_machine_error(set_test_backend, method):
    for raised, expected in (
        (MemoryError, MemoryError),
        (ValueError, OptimizationFailure),
    ):
        fault = Fault(raised)
        _, problem = _problem(fault)
        fault.arm(at=9)
        with pytest.raises(expected):
            minimize(problem, method, on_failure="raise")


def test_failure_policies_of_a_bad_design_are_unchanged(set_test_backend):
    fault = Fault(ValueError)
    _, problem = _problem(fault)
    evaluator = FiniteDiffEvaluator(problem)
    fault.arm()
    assert np.all(np.isnan(evaluator.residuals(evaluator.read_x())))
    evaluator = FiniteDiffEvaluator(problem, on_failure="raise")
    fault.arm()
    with pytest.raises(OptimizationFailure):
        evaluator.residuals(evaluator.read_x())


@pytest.mark.parametrize("error", ERRORS)
@pytest.mark.parametrize("policy", ["reject", "raise"])
def test_autograd_evaluator(set_test_backend, error, policy):
    if be.get_backend() != "torch":
        pytest.skip("autograd needs torch")
    fault = Fault(error)
    _, problem = _problem(fault)
    evaluator = AutogradEvaluator(problem, on_failure=policy)
    fault.arm()
    with pytest.raises(error, match="injected"):
        evaluator.residuals(evaluator.read_x())


def test_autograd_evaluator_with_a_bad_design(set_test_backend):
    if be.get_backend() != "torch":
        pytest.skip("autograd needs torch")
    fault = Fault(ValueError)
    _, problem = _problem(fault)
    evaluator = AutogradEvaluator(problem)
    fault.arm()
    assert np.all(np.isnan(be.to_numpy(evaluator.residuals(evaluator.read_x()))))
    evaluator = AutogradEvaluator(problem, on_failure="raise")
    fault.arm()
    with pytest.raises(OptimizationFailure):
        evaluator.residuals(evaluator.read_x())


@pytest.mark.parametrize("error", ERRORS)
def test_batched_trace(set_test_backend, monkeypatch, error):
    # The evaluator traces a failed bundle again, part by part, so an error
    # that happens once would leave no sign at all.
    fault = Fault(error)
    lens, problem = _problem(lambda: None)
    spot = {"optic": lens, "surface_number": -1, "Hx": 0.0, "wavelength": 0.55}
    for Hy in (0.0, 0.7):
        problem.add_operand(
            "rms_spot_size",
            target=0.0,
            weight=1.0,
            input_data={**spot, "Hy": Hy, "num_rays": 3},
        )
    problem.sum_squared()
    _fail_trace(monkeypatch, lens, fault)
    fault.arm()
    with pytest.raises(error, match="injected"):
        problem.residual_vector()


class _Heights(ResidualBlock):
    """Two ray heights on the image; ``fault`` acts while they are read."""

    def __init__(self, optic, fault=lambda: None):
        self.optic = optic
        self.fault = fault

    def size(self):
        return 2

    def trace_requests(self):
        Py = be.array([0.25, 0.75])
        return [BundleRequest(self.optic, 0.55, 0.0, 0.7, be.zeros_like(Py), Py)]

    def residuals(self, context):
        self.fault()
        return context.read(self.trace_requests()[0], "y")

    def describe(self):
        return {"Note": "heights"}


@pytest.mark.parametrize("batching", [True, False])
@pytest.mark.parametrize("error", ERRORS)
def test_residual_block(set_test_backend, error, batching):
    fault = Fault(error)
    lens, problem = _problem(lambda: None, batching)
    problem.add_residual_block(_Heights(lens, fault))
    fault.arm()
    with pytest.raises(error, match="injected"):
        problem.residual_vector()


@pytest.mark.parametrize("error", ERRORS)
def test_trace_of_an_unbatched_residual_block(set_test_backend, monkeypatch, error):
    fault = Fault(error)
    lens, problem = _problem(lambda: None, batching=False)
    problem.add_residual_block(_Heights(lens))
    _fail_trace(monkeypatch, lens, fault)
    fault.arm()
    with pytest.raises(error, match="injected"):
        problem.residual_vector()


def test_a_failed_trace_of_an_unbatched_block_gives_nan_rows(
    set_test_backend, monkeypatch
):
    fault = Fault(ValueError)
    lens, problem = _problem(lambda: None, batching=False)
    problem.add_residual_block(_Heights(lens))
    _fail_trace(monkeypatch, lens, fault)
    fault.arm()
    rows = be.to_numpy(problem.residual_vector())
    assert np.isfinite(rows).tolist() == [True, True, False, False]
