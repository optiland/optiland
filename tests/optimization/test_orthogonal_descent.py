from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.optimization import OrthogonalDescent
from optiland.optimization.problem import OptimizationProblem
from optiland.samples.objectives import CookeTriplet
from optiland.samples.simple import AsphericSinglet
from tests.utils import assert_allclose


class MockVariable:
    def __init__(self, value=0.0):
        self._value = value
        self.min_val = -10.0
        self.max_val = 10.0
        self.value = value  # This is the scaled value property in real GenericVariable

    def update(self, val):
        self.value = val
        self._value = val

    def apply(self):
        pass


def test_orthogonal_descent_simple_quadratic():
    # Minimizing f(x, y) = (x-1)^2 + (y+2)^2
    # Solution: x=1, y=-2

    # Mock Problem
    problem = MagicMock(spec=OptimizationProblem)
    problem.variables = []

    # Mock Variables
    var_x = MagicMock()
    var_x.value = np.array(0.0)  # Initial value
    var_x.min_val = -5.0
    var_x.max_val = 5.0
    var_x.bounds = (-5.0, 5.0)

    var_y = MagicMock()
    var_y.value = np.array(0.0)
    var_y.min_val = -5.0
    var_y.max_val = 5.0
    var_y.bounds = (-5.0, 5.0)

    def update_x(val):
        var_x.value = np.array(val)

    def update_y(val):
        var_y.value = np.array(val)

    var_x.update = SideEffect(update_x)
    var_y.update = SideEffect(update_y)

    problem.variables = [var_x, var_y]
    problem.initial_value = 5.0  # (0-1)^2 + (0+2)^2 = 1 + 4 = 5

    def calculate_rss():
        vx = var_x.value.item()
        vy = var_y.value.item()
        return MagicMock(item=lambda: (vx - 1) ** 2 + (vy + 2) ** 2)

    problem.rss.side_effect = calculate_rss

    optimizer = OrthogonalDescent(problem)
    optimizer.optimize(max_iter=10, tol=1e-6)

    final_x = var_x.value.item()
    final_y = var_y.value.item()

    assert np.isclose(final_x, 1.0, atol=1e-4)
    assert np.isclose(final_y, -2.0, atol=1e-4)


def test_orthogonal_descent_uses_scaled_variable_bounds():
    """Search in the same scaled coordinate system used by Variable.update."""
    problem = MagicMock(spec=OptimizationProblem)
    variable = MagicMock()
    variable.value = np.array(-0.5)
    variable.min_val = 1.0
    variable.max_val = 10.0
    variable.bounds = (-0.9, 0.0)

    def update(value):
        variable.value = np.array(value)

    variable.update.side_effect = update
    problem.rss.side_effect = lambda: MagicMock(
        item=lambda: (variable.value.item() + 0.7) ** 2
    )

    optimizer = OrthogonalDescent(problem)
    optimizer._optimize_variable(variable)

    assert np.isclose(variable.value.item(), -0.7, atol=1e-4)


class SideEffect:
    def __init__(self, func):
        self.func = func

    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)


def test_every_variable_is_optimized_in_each_cycle(set_test_backend, monkeypatch):
    """Updating the optics inside the loop must not end the loop early."""
    optic = CookeTriplet()
    problem = OptimizationProblem()
    problem.add_operand("f2", 52.0, input_data={"optic": optic})
    marginal_ray = {
        "optic": optic,
        "surface_number": -1,
        "Hx": 0,
        "Hy": 0,
        "Px": 0,
        "Py": 1,
        "wavelength": 0.55,
    }
    problem.add_operand("real_y_intercept", 0.0, weight=10, input_data=marginal_ray)
    for number in (1, 2, 3):
        radius = float(be.to_numpy(optic.surfaces[number].geometry.radius))
        low, high = sorted((0.5 * radius, 2.0 * radius))
        problem.add_variable(
            optic, "radius", surface_number=number, min_val=low, max_val=high
        )

    optimizer = OrthogonalDescent(problem)
    visited = []
    line_search = optimizer._optimize_variable

    def record(variable):
        visited.append(variable.variable.surface_number)
        line_search(variable)

    monkeypatch.setattr(optimizer, "_optimize_variable", record)
    start = [float(be.to_numpy(v.value)) for v in problem.variables]
    before = problem.rss().item()
    # A negative tolerance never counts as converged, so both cycles run.
    optimizer.optimize(max_iter=2, tol=-1.0)

    assert visited == [1, 2, 3, 1, 2, 3]
    end = [float(be.to_numpy(v.value)) for v in problem.variables]
    # Every radius moved by more than 10 um (the scaled unit is 100 mm).
    assert all(abs(a - b) > 1e-4 for a, b in zip(start, end, strict=True))
    assert problem.rss().item() < 0.9 * before


def test_plain_float_asphere_coefficient(set_test_backend):
    """The coefficients of a restored lens are plain floats, not arrays."""
    optic = Optic.from_dict(AsphericSinglet().to_dict())
    problem = OptimizationProblem()
    problem.add_operand(
        "OPD_difference",
        0.0,
        input_data={
            "optic": optic,
            "Hx": 0,
            "Hy": 0,
            "num_rays": 3,
            "wavelength": 0.587,
            "distribution": "gaussian_quad",
        },
    )
    start = float(optic.surfaces[1].geometry.coefficients[0]) + 1e-5
    optic.surfaces[1].geometry.coefficients[0] = start
    problem.add_variable(
        optic,
        "asphere_coeff",
        surface_number=1,
        coeff_number=0,
        min_val=start - 1e-4,
        max_val=start + 1e-4,
    )
    variable = problem.variables[0]
    assert isinstance(variable.value, float)

    before = problem.rss().item()
    OrthogonalDescent(problem).optimize(max_iter=1)

    assert problem.rss().item() < before


@pytest.mark.parametrize("shape", [(), (1,)])
def test_array_value_is_read_as_a_scalar(set_test_backend, shape):
    """Backend arrays with one element still work as the start of the search."""
    variable = MagicMock()
    variable.value = be.reshape(be.array([0.5]), shape)
    variable.bounds = (None, None)
    problem = MagicMock(spec=OptimizationProblem)
    # A flat merit function never improves, so the start value is restored.
    problem.rss.side_effect = lambda: MagicMock(item=lambda: 1.0)

    OrthogonalDescent(problem)._optimize_variable(variable)

    assert_allclose(variable.update.call_args.args[0], 0.5)
