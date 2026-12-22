"""Tests for merit sensitivity colors on the Cooke triplet."""

import matplotlib.pyplot as plt
import pytest

import optiland.backend as be
from optiland.optimization import OptimizationProblem
from optiland.optimization.evaluators.autograd import AutogradEvaluator
from optiland.optimization.evaluators.finite_difference import FiniteDiffEvaluator
from optiland.samples import CookeTriplet
from optiland.visualization.coloring import (
    ColorScale,
    ComponentRef,
    MeritSensitivityColorizer,
)
from tests.utils import assert_allclose


def _triplet() -> tuple[CookeTriplet, OptimizationProblem]:
    lens = CookeTriplet()
    lens.updater.set_radius(22.5, surface_number=1)
    problem = OptimizationProblem()
    problem.add_operand("f2", target=50, weight=1, input_data={"optic": lens})
    for field in (0, 0.7, 1):
        problem.add_operand(
            "rms_spot_size",
            target=0,
            weight=10,
            input_data=dict(
                optic=lens,
                surface_number=-1,
                Hx=0,
                Hy=field,
                wavelength="all",
                num_rays=5,
            ),
        )
    for i in (1, 3, 6):
        problem.add_variable(lens, "radius", surface_number=i)
    problem.add_variable(lens, "thickness", surface_number=6)
    return lens, problem


def _state(problem: OptimizationProblem) -> list[tuple[float, float]]:
    return [
        (float(be.to_numpy(v.variable.get_value())), float(be.to_numpy(v.value)))
        for v in problem.variables
    ]


@pytest.fixture(scope="module")
def numpy_reference() -> list[float]:
    """Compute one central-difference reference before backend parametrization."""
    previous = be.get_backend()
    try:
        be.set_backend("numpy")
        _, problem = _triplet()
        evaluator = FiniteDiffEvaluator(problem, scheme="central")
        x = evaluator.read_x()
        r = evaluator.residuals(x)
        return abs(2 * evaluator.jacobian(x).T @ r).tolist()
    finally:
        be.set_backend(previous)


@pytest.mark.parametrize("aggregate", ["max", "sum"])
def test_layout(
    set_test_backend: None, aggregate: str, numpy_reference: list[float]
) -> None:
    """Compare drawn faces with explicit derivatives on an independent triplet."""
    lens, problem = _triplet()
    initial = _state(problem)
    colors = MeritSensitivityColorizer(problem, aggregate)
    fig, ax = lens.draw(show=False, show_apertures=False, component_colorizer=colors)
    try:
        assert _state(problem) == initial
        assert fig.axes[-1].get_ylabel() == "|dMF/dx|"
        _, reference = _triplet()
        evaluator = (
            AutogradEvaluator(reference)
            if be.get_backend() == "torch"
            else FiniteDiffEvaluator(reference, scheme="central")
        )
        x = evaluator.read_x()
        r = evaluator.residuals(x)
        g = be.abs(2 * evaluator.jacobian(x).T @ r)
        assert_allclose(g, be.array(numpy_reference), rtol=1e-4, atol=0)
        a, b, c, d = be.to_numpy(g)
        scores = [a, b, max(c, d) if aggregate == "max" else c + d]
        expected = ColorScale(cmap="magma").resolved(scores)
        assert colors.scale == ColorScale(cmap="magma", label="|dMF/dx|").resolved(
            scores
        )
        faces = [p.get_facecolor() for p in ax.patches]
        assert_allclose(be.array(faces), be.array(expected.to_rgba(scores)))
    finally:
        plt.close(fig)


def test_component_types(set_test_backend: None) -> None:
    """Combine both boundaries and leave unparameterized components alone."""
    lens, problem = _triplet()
    problem.add_variable(lens, "radius", surface_number=5)
    scale = ColorScale(vmin=0, vmax=6000)
    colors = MeritSensitivityColorizer(problem, "sum", scale)
    refs = [
        ComponentRef("lens_element", (5, 6)),
        ComponentRef("mirror", (5,)),
        ComponentRef("surface", (6,)),
        ComponentRef("surface", (2,)),
    ]
    colors.prepare(lens, refs)
    assert colors.color_for(refs[3]) is None
    evaluator = FiniteDiffEvaluator(problem, scheme="central")
    x = evaluator.read_x()
    r = evaluator.residuals(x)
    _, _, c, d, e = abs(2 * evaluator.jacobian(x).T @ r)
    assert_allclose(
        be.array([colors.color_for(ref) for ref in refs[:3]]),
        be.array(scale.to_rgba([c + d + e, e, c + d])),
    )
    colors.prepare(lens, [])
    assert colors.scale is None
    assert colors.color_for(refs[0]) is None


def test_disabled_gradients(
    set_test_backend: None, numpy_reference: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compute sensitivities without leaving gradient tracking enabled."""
    lens, problem = _triplet()
    colors = MeritSensitivityColorizer(problem)
    ref = ComponentRef("lens_element", (1, 2))
    if be.get_backend() == "torch":
        monkeypatch.setattr(be.grad_mode, "requires_grad", False)
    colors.prepare(lens, [ref])
    if be.get_backend() == "torch":
        assert not be.grad_mode.requires_grad
    assert_allclose(colors.scale.vmax, numpy_reference[0], rtol=1e-4, atol=0)


def test_restore_on_failure(
    set_test_backend: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restore raw and scaled values even if a trial evaluation aborts."""
    lens, problem = _triplet()
    initial = _state(problem)
    colors = MeritSensitivityColorizer(problem)
    evaluator = (
        AutogradEvaluator if be.get_backend() == "torch" else FiniteDiffEvaluator
    )

    def fail(self, x, r):
        self.write_x(x + 0.001)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(evaluator, "jacobian", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        colors.prepare(lens, [ComponentRef("lens_element", (1, 2))])
    assert _state(problem) == initial
