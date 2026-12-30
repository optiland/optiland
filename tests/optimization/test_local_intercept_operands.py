"""Local intercept operands must use the full surface coordinate system."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem
from optiland.optimization.operand.ray import RayOperand
from optiland.rays import RealRays
from tests.utils import assert_allclose


def _tilted_singlet(**surface_1):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        radius=50,
        thickness=5,
        material="N-BK7",
        is_stop=True,
        **surface_1,
    )
    lens.surfaces.add(index=2, radius=-50, thickness=45)
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=10)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(x=0, y=0)
    lens.fields.add(x=0, y=5)
    lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


@pytest.mark.parametrize(
    "surface_kwargs",
    [
        {"rx": 0.2, "dy": 1.0},
        {"ry": 0.15, "dx": -0.7},
        {"rz": 0.25, "dy": 0.5},
    ],
)
def test_local_intercepts_follow_surface_frame(set_test_backend, surface_kwargs):
    """Tilted and decentered surfaces report coordinates in their own frame."""
    lens = _tilted_singlet(**surface_kwargs)
    args = (lens, 1, 0.0, 1.0, 0.0, 0.5, 0.55)
    operand = [getattr(RayOperand, f"{axis}_intercept_lcs")(*args) for axis in "xyz"]

    s = lens.surfaces
    rays = RealRays(*[getattr(s, k)[1] for k in "xyzLMN"], [1.0], [0.55])
    s[1].geometry.cs.localize(rays)
    expected = [getattr(rays, k)[0] for k in "xyz"]

    for actual, target in zip(operand, expected, strict=True):
        assert actual.shape == ()
        assert_allclose(actual, target)


@pytest.mark.parametrize("batching", [False, True])
def test_tilted_local_intercepts_match_batched_and_unbatched(
    set_test_backend, batching
):
    """The batched evaluator uses the same surface-frame transform."""
    lens = _tilted_singlet(rx=0.2, dy=1.0)
    data = {
        "optic": lens,
        "surface_number": 1,
        "Hx": 0.0,
        "Hy": 1.0,
        "Px": 0.0,
        "Py": 0.5,
        "wavelength": 0.55,
    }
    expected = [getattr(RayOperand, f"{axis}_intercept_lcs")(**data) for axis in "xyz"]

    problem = OptimizationProblem(batching=batching)
    for axis in "xyz":
        problem.add_operand(f"real_{axis}_intercept_lcs", target=0.0, input_data=data)

    assert_allclose(problem.residual_vector(), be.array(expected))
