"""Third-order aberrations warn about surface shapes that they leave out."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem, OptimizerGeneric
from optiland.rays.ray_aiming._warnings import silence_aiming_warnings
from optiland.tolerancing import Tolerancing
from optiland.tolerancing.monte_carlo import MonteCarlo
from optiland.tolerancing.perturbation import DistributionSampler

TEXT = "use only the base conic"


def _lens(**front) -> Optic:
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    if front.get("surface_type") not in ("biconic", "toroidal", "paraxial"):
        front.setdefault("radius", 50)
    optic.surfaces.add(index=1, thickness=5, material="N-BK7", is_stop=True, **front)
    optic.surfaces.add(index=2, radius=-50, thickness=45)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 10)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=5)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def _odd(*coefficients) -> dict:
    return {"surface_type": "odd_asphere", "coefficients": list(coefficients)}


LEFT_OUT = {
    "odd r1": (_odd(1e-5), "Odd Asphere"),
    "odd r3": (_odd(0, 0, 1e-5), "Odd Asphere"),
    "odd r5": (_odd(0, 0, 0, 0, 1e-5), "Odd Asphere"),
    "polynomial x4": (
        {"surface_type": "polynomial", "coefficients": [[0], [0], [0], [0], [1e-5]]},
        "Polynomial XY",
    ),
    "zernike": (
        {
            "surface_type": "zernike",
            "coefficients": [0, 0, 0, 0, 0, 0, 0, 0, 1e-3],
            "norm_radius": 10,
        },
        "Zernike",
    ),
    "chebyshev": (
        {
            "surface_type": "chebyshev",
            "coefficients": [[0, 0], [0, 1e-3]],
            "norm_x": 10,
            "norm_y": 10,
        },
        "Chebyshev",
    ),
    "chebyshev smaller than the beam": (
        {
            "surface_type": "chebyshev",
            "coefficients": [[0, 0], [0, 1e-3]],
            "norm_x": 2,
            "norm_y": 2,
        },
        "Chebyshev",
    ),
    "biconic": (
        {"surface_type": "biconic", "radius_x": 40, "radius_y": 50},
        "Biconic",
    ),
}

REPRESENTED = {
    "sphere": {},
    "conic": {"conic": -1.0},
    "even asphere": {
        "surface_type": "even_asphere",
        "coefficients": [1e-4, 1e-5, 1e-7],
    },
    "odd all zero": _odd(0, 0, 0, 0),
    "odd r4": _odd(0, 0, 0, 1e-5),
    "odd r4 under a larger r6": _odd(0, 0, 0, 1e-6, 0, 1e-5),
    "odd r2 and r4": _odd(0, 1e-4, 0, 1e-5),
    "odd r6": _odd(0, 0, 0, 0, 0, 1e-7),
    "polynomial all zero": {"surface_type": "polynomial", "coefficients": [[0]]},
    "zernike all zero": {
        "surface_type": "zernike",
        "coefficients": [0, 0],
        "norm_radius": 10,
    },
    "toroid that is a sphere": {
        "surface_type": "toroidal",
        "radius_x": 50,
        "radius_y": 50,
    },
    "ideal lens": {"surface_type": "paraxial", "f": 100},
}


def _messages(call) -> list[warnings.WarningMessage]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [w for w in caught if TEXT in str(w.message)]


@pytest.mark.parametrize("case", LEFT_OUT)
def test_warns_about_ignored_terms(set_test_backend, case):
    front, name = LEFT_OUT[case]
    optic = _lens(**front)

    (warning,) = _messages(optic.aberrations.seidels)

    assert f"surface 1 ({name}" in str(warning.message)
    assert "surface 2" not in str(warning.message)
    assert warning.filename == __file__


@pytest.mark.parametrize("case", REPRESENTED)
def test_silent_for_represented_shapes(set_test_backend, case):
    optic = _lens(**REPRESENTED[case])

    assert not _messages(optic.aberrations.seidels)


@pytest.mark.parametrize(
    "method",
    [
        "third_order",
        "TSC",
        "SC",
        "CC",
        "TCC",
        "TAC",
        "AC",
        "DC",
        "seidels",
        "seidels_per_surface",
    ],
)
def test_each_public_call_warns(set_test_backend, method):
    optic = _lens(**_odd(0, 0, 1e-5))

    (warning,) = _messages(getattr(optic.aberrations, method))

    assert warning.filename == __file__


@pytest.mark.parametrize("method", ["TPC", "PC", "TAchC", "LchC", "TchC"])
def test_paraxial_terms_are_silent(set_test_backend, method):
    optic = _lens(**_odd(0, 0, 1e-5))

    assert not _messages(getattr(optic.aberrations, method))


def test_once_per_state_of_the_lens(set_test_backend):
    optic = _lens(**_odd(0, 0, 1e-5))

    assert len(_messages(optic.aberrations.seidels)) == 1
    assert not _messages(optic.aberrations.seidels)
    optic.surfaces[2].geometry.radius = be.array(-60.0)
    assert len(_messages(optic.aberrations.seidels)) == 1


def test_silent_scope_keeps_values_and_the_later_warning(set_test_backend):
    optic = _lens(**_odd(0, 0, 1e-5))
    with silence_aiming_warnings():
        silent = []
        assert not _messages(lambda: silent.append(optic.aberrations.seidels()))

    loud = []
    assert len(_messages(lambda: loud.append(optic.aberrations.seidels()))) == 1
    np.testing.assert_array_equal(be.to_numpy(silent[0]), be.to_numpy(loud[0]))


def test_silent_in_optimization_and_tolerancing(set_test_backend):
    optic = _lens(**_odd(0, 0, 1e-5))
    problem = OptimizationProblem()
    problem.add_operand("seidel", 0, input_data={"optic": optic, "seidel_number": 1})
    problem.add_variable(optic, "thickness", surface_number=2)
    tolerancing = Tolerancing(optic)
    tolerancing.add_operand(
        "seidel", input_data={"optic": optic, "seidel_number": 1}
    )
    tolerancing.add_perturbation(
        "thickness", DistributionSampler("normal", loc=45, scale=0.1), surface_number=2
    )

    # The constructor evaluates the merit once, before the run begins.
    optimizer = OptimizerGeneric(problem)

    def run():
        optimizer.optimize(maxiter=1, disp=False)
        MonteCarlo(tolerancing).run(2)

    assert not _messages(run)
