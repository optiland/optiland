"""Non-finite and diverging runs of the torch optimizers."""

from __future__ import annotations

import math
import warnings

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402

import optiland.backend as be  # noqa: E402
from optiland import optic  # noqa: E402
from optiland.optimization import (  # noqa: E402
    OptimizationProblem,
    TorchAdamOptimizer,
    TorchSGDOptimizer,
    minimize,
)

from ..utils import assert_allclose  # noqa: E402

OPTIMIZERS = [TorchAdamOptimizer, TorchSGDOptimizer]


@pytest.fixture
def set_torch_backend():
    """Run a test on the torch backend, then restore the previous one."""
    original = be.get_backend()
    be.set_backend("torch")
    be.grad_mode.enable()
    yield
    be.set_backend(original)


def _singlet_problem(max_radius: float | None = None) -> OptimizationProblem:
    """A fast singlet whose rays are lost if a radius gets too small.

    Args:
        max_radius: Upper bound of the first radius, which starts at 30.
    """
    lens = optic.Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, radius=30, thickness=5, material="N-BK7", is_stop=True)
    lens.surfaces.add(index=2, radius=-30, thickness=45)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 24)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)

    problem = OptimizationProblem()
    problem.add_operand("f2", target=12, weight=1, input_data={"optic": lens})
    problem.add_operand(
        "rms_spot_size",
        target=0,
        weight=1,
        input_data={
            "optic": lens,
            "surface_number": -1,
            "Hx": 0,
            "Hy": 0,
            "num_rays": 5,
            "wavelength": 0.55,
            "distribution": "hexapolar",
        },
    )
    problem.add_variable(lens, "radius", surface_number=1, max_val=max_radius)
    problem.add_variable(lens, "radius", surface_number=2)
    return problem


def _quadratic_problem(
    monkeypatch: pytest.MonkeyPatch,
    bad_call: int | None = None,
    bad: str = "loss",
    max_radius: float | None = None,
) -> tuple[OptimizationProblem, list, list[int]]:
    """A two-radius problem with a simple merit that can go non-finite.

    Args:
        monkeypatch: The pytest fixture.
        bad_call: The evaluation, counted from 0, that is made non-finite.
        bad: ``"loss"`` for a NaN merit, ``"gradient"`` for a finite merit
            with a NaN gradient.

    Returns:
        The problem, a list to fill with the parameters the merit reads, and a
        one-item list that counts the merit evaluations.
    """
    problem = _singlet_problem(max_radius)
    calls = [0]
    holder: list = []

    def sum_squared():
        first, second = holder
        value = ((first - 1.0) ** 2 + (second + 1.0) ** 2).sum()
        if calls[0] == bad_call:
            if bad == "loss":
                value = value * float("nan")
            else:
                # sqrt(0) has an infinite slope, and 0 * inf is NaN.
                value = value + torch.sqrt((first - first.detach()) * 0.0).sum()
        calls[0] += 1
        return value

    monkeypatch.setattr(problem, "sum_squared", sum_squared)
    return problem, holder, calls


def _build(cls, monkeypatch, bad_call=None, bad="loss", max_radius=None):
    problem, holder, calls = _quadratic_problem(monkeypatch, bad_call, bad, max_radius)
    optimizer = cls(problem)
    holder.extend(optimizer.params)
    return optimizer, calls


def _values(params) -> list[float]:
    return [p.item() for p in params]


@pytest.mark.usefixtures("set_torch_backend")
class TestNonFiniteRuns:
    @pytest.mark.parametrize("lr, n_warnings", [(0.1, 1), (1.0, 1), (3.0, 0)])
    def test_divergent_singlet_keeps_the_best_lens(self, lr, n_warnings):
        problem = _singlet_problem()
        start = problem.sum_squared().item()

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            result = TorchAdamOptimizer(problem).optimize(n_steps=60, lr=lr, disp=False)

        found = [w for w in record if "non-finite" in str(w.message)]
        assert len(found) == n_warnings
        assert all(w.filename == __file__ for w in found)
        assert all(math.isfinite(v) for v in result.x)
        assert all(math.isfinite(float(problem.variables[k].value)) for k in range(2))
        assert result.fun <= start * (1 + 1e-9)
        assert_allclose(problem.sum_squared(), result.fun, rtol=1e-9)

    @pytest.mark.parametrize("cls", OPTIMIZERS)
    @pytest.mark.parametrize("bad", ["loss", "gradient"])
    def test_stops_and_restores_the_best_parameters(self, cls, bad, monkeypatch):
        optimizer, calls = _build(cls, monkeypatch, bad_call=3, bad=bad)
        seen: list[tuple[int, float, list[float]]] = []

        with pytest.warns(UserWarning, match=f"non-finite {bad} at step 4"):
            result = optimizer.optimize(
                n_steps=20,
                lr=1e-2,
                disp=False,
                callback=lambda i, v: seen.append((i, v, _values(optimizer.params))),
            )

        assert calls[0] == 4
        assert [i for i, _, _ in seen] == [0, 1, 2, 3]
        assert math.isnan(seen[-1][1]) == (bad == "loss")
        # The failed step was not applied.
        assert seen[-1][2] == seen[-2][2]
        losses = [v for _, v, _ in seen if math.isfinite(v)]
        assert result.fun == min(losses)
        assert result.x == _values(optimizer.params)
        first, second = result.x
        assert_allclose((first - 1.0) ** 2 + (second + 1.0) ** 2, result.fun)
        # The lens holds the returned parameters, not those of the failed step.
        variables = optimizer.problem.variables
        assert_allclose([v.value for v in variables], result.x)

    def test_nan_from_the_first_step_keeps_the_start(self, monkeypatch):
        optimizer, calls = _build(TorchAdamOptimizer, monkeypatch, bad_call=0)
        start = _values(optimizer.params)

        with pytest.warns(UserWarning, match="No finite loss was seen") as record:
            result = optimizer.optimize(n_steps=5, disp=False)

        assert len(record) == 1
        assert calls[0] == 1
        assert math.isnan(result.fun)
        assert result.x == start

    def test_non_finite_parameters_are_not_kept(self):
        problem = _singlet_problem()
        start = [float(v.value) for v in problem.variables]

        with pytest.warns(UserWarning, match="non-finite parameters at step 1"):
            result = TorchSGDOptimizer(problem).optimize(
                n_steps=5, lr=float("nan"), disp=False
            )

        assert result.x == start

    def test_non_finite_final_merit_restores_the_best(self, monkeypatch):
        optimizer, calls = _build(TorchAdamOptimizer, monkeypatch, bad_call=5)

        with pytest.warns(UserWarning, match="non-finite loss at step 5"):
            result = optimizer.optimize(n_steps=5, disp=False)

        assert calls[0] == 6
        assert math.isfinite(result.fun)

    @pytest.mark.parametrize("cls", OPTIMIZERS)
    def test_improving_run_matches_the_plain_loop(self, cls, monkeypatch):
        optimizer, calls = _build(cls, monkeypatch)
        reference, _ = _build(cls, monkeypatch)
        torch_optimizer, scheduler = reference._create_optimizer_and_scheduler(
            1e-2, 0.99
        )
        for _ in range(10):
            torch_optimizer.zero_grad()
            reference.problem.sum_squared().backward()
            torch_optimizer.step()
            reference._apply_bounds()
            scheduler.step()

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = optimizer.optimize(n_steps=10, lr=1e-2, disp=False)

        assert calls[0] == 11
        assert result.x == _values(reference.params)
        assert result.fun == reference.problem.sum_squared().item()

    def test_worse_final_point_is_replaced_without_a_warning(self, monkeypatch):
        optimizer, calls = _build(TorchSGDOptimizer, monkeypatch)
        start = _values(optimizer.params)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # A learning rate above 1 overshoots a quadratic further each step.
            result = optimizer.optimize(n_steps=5, lr=1.5, gamma=1.0, disp=False)

        assert calls[0] == 6
        assert result.x == start

    @pytest.mark.parametrize("n_steps", [1, 5])
    def test_start_outside_bounds_is_not_restored(self, n_steps, monkeypatch):
        # The merit falls toward a larger first radius, so the start at 30 beats
        # every point under a bound of 20.
        optimizer, _ = _build(TorchAdamOptimizer, monkeypatch, max_radius=20)
        reference, _ = _build(TorchAdamOptimizer, monkeypatch, max_radius=20)
        start_loss = optimizer.problem.sum_squared().item()
        torch_optimizer, scheduler = reference._create_optimizer_and_scheduler(
            1e-2, 0.99
        )
        for _ in range(n_steps):
            torch_optimizer.zero_grad()
            reference.problem.sum_squared().backward()
            torch_optimizer.step()
            reference._apply_bounds()
            scheduler.step()

        result = optimizer.optimize(n_steps=n_steps, lr=1e-2, disp=False)

        assert result.fun > start_loss
        assert result.x == _values(reference.params)
        assert result.x[0] <= optimizer.problem.variables[0].bounds[1]

    def test_stop_restores_a_feasible_point_over_the_start(self, monkeypatch):
        optimizer, _ = _build(
            TorchAdamOptimizer, monkeypatch, bad_call=2, max_radius=20
        )
        points = [_values(optimizer.params)]
        losses: list[float] = []

        def callback(step: int, loss: float) -> None:
            points.append(_values(optimizer.params))
            losses.append(loss)

        with pytest.warns(UserWarning, match="non-finite loss at step 3"):
            result = optimizer.optimize(n_steps=10, disp=False, callback=callback)

        assert losses[1] > losses[0]
        assert result.fun == losses[1]
        assert result.x == points[1]
        assert result.x[0] <= optimizer.problem.variables[0].bounds[1]

    def test_stop_iteration_from_the_callback_propagates(self, monkeypatch):
        optimizer, _ = _build(TorchAdamOptimizer, monkeypatch)
        start = _values(optimizer.params)

        def callback(step: int, loss: float) -> None:
            if step == 2:
                raise StopIteration

        with pytest.raises(StopIteration):
            optimizer.optimize(n_steps=10, disp=False, callback=callback)

        assert _values(optimizer.params) != start

    def test_minimize_returns_a_finite_merit(self):
        problem = _singlet_problem()

        with pytest.warns(UserWarning, match="non-finite"):
            result = minimize(problem, "adam", maxiter=60, lr=1.0)

        assert math.isfinite(result.fun)
        assert_allclose(problem.sum_squared(), result.fun, rtol=1e-9)
