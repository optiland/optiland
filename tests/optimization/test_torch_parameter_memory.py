"""A Torch optimizer steps its parameters in place: nothing else may move with them.

The parameters used to share memory with the value that an element variable
applied last, so the element never moved, and with the initial value of a
variable, so ``reset`` restored the optimized lens.
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.ml import OpticalSystemModule
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem, minimize
from optiland.samples.objectives import CookeTriplet
from optiland.tolerancing.perturbation import take_as_nominal

torch = pytest.importorskip("torch")

ELEMENT_VARIABLES = [
    ("element_decenter", {"axis": "x"}, "x"),
    ("element_decenter", {"axis": "y"}, "y"),
    ("element_tilt", {"axis": "x"}, "rx"),
    ("element_tilt", {"axis": "y"}, "ry"),
    ("element_roll", {}, "rz"),
]

GRID = [[0.0, 1e-3, 2e-4], [3e-3, 1e-4, 0.0], [2e-4, 0.0, 1e-5]]
NURBS_NET = {
    "surface_type": "nurbs",
    "radius": 50.0,
    "n_points_u": 4,
    "n_points_v": 4,
    "nurbs_norm_x": 12.0,
    "nurbs_norm_y": 12.0,
}
SURFACE_VARIABLES = {
    "radius": ({}, {}),
    "conic": ({}, {}),
    "decenter": ({}, {"axis": "y"}),
    "tilt": ({}, {"axis": "x"}),
    "polynomial_coeff": (
        {"surface_type": "polynomial", "coefficients": GRID},
        {"coeff_index": (2, 0)},
    ),
    "chebyshev_coeff": (
        {
            "surface_type": "chebyshev",
            "coefficients": GRID,
            "norm_x": 9,
            "norm_y": 11,
        },
        {"coeff_index": (2, 0)},
    ),
    "zernike_coeff": (
        {
            "surface_type": "zernike",
            "coefficients": [0, 1e-3, 2e-3, 3e-3, 2e-3, 1e-3],
            "norm_radius": 12,
        },
        {"coeff_index": 4},
    ),
    "nurbs_control_point": (NURBS_NET, {"coeff_index": (2, 1, 1)}),
    "nurbs_weight": (NURBS_NET, {"coeff_index": (1, 1)}),
}


@pytest.fixture
def torch_backend():
    """Torch in double precision with gradients; the old state comes back."""
    backend = be.get_backend()
    be.set_backend("torch")
    precision, grad = be.get_precision(), be.grad_mode.requires_grad
    be.set_precision("float64")
    be.grad_mode.enable()
    yield
    be.set_precision("float64" if precision == torch.float64 else "float32")
    if not grad:
        be.grad_mode.disable()
    be.set_backend(backend)


def _number(value) -> float:
    return float(np.ravel(be.to_numpy(value))[0])


def _spot_operand(problem, optic, field) -> None:
    problem.add_operand(
        "rms_spot_size",
        target=0,
        weight=1,
        input_data={
            "optic": optic,
            "surface_number": -1,
            "Hx": 0,
            "Hy": field,
            "num_rays": 3,
            "wavelength": 0.55,
            "distribution": "hexapolar",
        },
    )


def _surface_variable(name):
    """Return the problem and the variable of a singlet with a spot operand."""
    front, options = SURFACE_VARIABLES[name]
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(
        index=1, thickness=5, material="N-BK7", is_stop=True, **{"radius": 50, **front}
    )
    optic.surfaces.add(index=2, radius=-80, thickness=60)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 10)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=5)
    optic.wavelengths.add(0.55, is_primary=True)
    if name.startswith("nurbs"):
        optic.surfaces[1].geometry.fit_surface()
    problem = OptimizationProblem()
    _spot_operand(problem, optic, 0.7)
    problem.add_variable(optic, name, surface_number=1, **options)
    return problem, problem.variables[0]


@pytest.mark.parametrize(("kind", "options", "coordinate"), ELEMENT_VARIABLES)
def test_element_follows_gradient_descent_on_its_position(
    torch_backend, kind, options, coordinate
):
    """Descent on (x - 0.3)^2 with rate 1/4 halves the distance at each step."""
    optic = CookeTriplet()
    problem = OptimizationProblem()
    problem.add_variable(optic, kind, first=3, last=4, **options)

    def position():
        return getattr(optic.surfaces[3].geometry.cs, coordinate)

    def distance_squared():
        return torch.sum((position() - 0.3) ** 2)

    module = OpticalSystemModule(optic, problem, distance_squared)
    optimizer = torch.optim.SGD(module.parameters(), lr=0.25)
    for step in range(4):
        optimizer.zero_grad()
        loss = module()
        expected = 0.3 * (1 - 0.5**step)
        assert _number(position()) == pytest.approx(expected, abs=1e-12)
        assert _number(problem.variables[0].value) == pytest.approx(expected, abs=1e-12)
        loss.backward()
        optimizer.step()


@pytest.mark.parametrize(
    ("kind", "axis", "coordinate"),
    [("element_decenter", "y", "y"), ("element_tilt", "x", "rx")],
)
@pytest.mark.parametrize(("method", "rate"), [("adam", 5e-3), ("sgd", 1e-2)])
def test_minimize_centers_a_displaced_element(
    torch_backend, kind, axis, coordinate, method, rate
):
    optic = CookeTriplet()
    problem = OptimizationProblem()
    for field in (-0.7, 0, 0.7):
        _spot_operand(problem, optic, field)
    problem.add_variable(optic, kind, axis=axis, first=3, last=4)
    problem.variables[0].update(be.array(0.05))
    problem.update_optics()
    start = _number(problem.sum_squared())

    result = minimize(problem, method, maxiter=8, lr=rate)

    position = _number(getattr(optic.surfaces[3].geometry.cs, coordinate))
    assert abs(position) < 0.05 - 1e-5
    assert position == pytest.approx(result.x[0], abs=1e-12)
    assert result.fun < start


def test_a_second_update_keeps_the_gradient_of_the_total_move(torch_backend):
    optic = CookeTriplet()
    problem = OptimizationProblem()
    problem.add_variable(optic, "element_decenter", axis="y", first=3, last=4)
    parameter = torch.nn.Parameter(torch.tensor(0.1, dtype=torch.float64))
    problem.variables[0].update(parameter)
    with torch.no_grad():
        parameter.fill_(0.2)
    problem.variables[0].update(parameter)

    position = optic.surfaces[3].geometry.cs.y
    position.sum().backward()

    assert _number(position) == pytest.approx(0.2, abs=1e-12)
    assert _number(parameter.grad) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("name", SURFACE_VARIABLES)
@pytest.mark.parametrize("wrapper", ["adam", "module"])
def test_reset_after_a_torch_run_restores_the_start(torch_backend, name, wrapper):
    problem, variable = _surface_variable(name)
    start, merit = _number(variable.value), _number(problem.sum_squared())

    if wrapper == "adam":
        minimize(problem, "adam", maxiter=2, lr=1e-3)
    else:
        module = OpticalSystemModule(variable.optic, problem)
        optimizer = torch.optim.Adam(module.parameters(), lr=1e-3)
        for _ in range(2):
            optimizer.zero_grad()
            module().backward()
            optimizer.step()
        module()
    assert abs(_number(variable.value) - start) > 1e-4

    variable.reset()
    problem.update_optics()
    assert _number(variable.value) == pytest.approx(start, abs=1e-12)
    assert _number(problem.sum_squared()) == pytest.approx(merit, rel=1e-9)


@pytest.mark.parametrize("name", SURFACE_VARIABLES)
def test_reset_after_a_plain_update_restores_the_start(set_test_backend, name):
    _, variable = _surface_variable(name)
    start = _number(variable.value)
    variable.update(be.array(start + 0.01))
    assert _number(variable.value) == pytest.approx(start + 0.01, rel=1e-6)
    variable.reset()
    assert _number(variable.value) == pytest.approx(start, rel=1e-6, abs=1e-12)


def test_new_nominal_stays_when_the_optimizer_goes_on(torch_backend):
    problem, variable = _surface_variable("decenter")
    module = OpticalSystemModule(variable.optic, problem)
    with torch.no_grad():
        module.params[0].fill_(0.02)
    module()
    take_as_nominal(variable)
    with torch.no_grad():
        module.params[0].fill_(0.07)
    module()

    variable.reset()

    assert _number(variable.optic.surfaces[1].geometry.cs.y) == pytest.approx(
        0.02, abs=1e-12
    )
