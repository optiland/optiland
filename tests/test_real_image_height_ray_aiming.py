"""Real-image-height fields with non-paraxial ray aiming.

The field solve must use the chief ray that is traced. With iterative or robust
aiming that ray crosses the center of the stop, not the center of the paraxial
entrance pupil, and the two differ when the pupil is aberrated.
"""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland._epoch import evaluation_epoch
from optiland.optic import Optic
from optiland.samples import objectives

from .nr_implicit_test_utils import backend_state
from .utils import assert_allclose

WAVELENGTH = 0.55
MAX_HEIGHT = 6.0
STOP_INDEX = 3
AIMING_MODES = ["iterative", "robust"]


def build_rear_stop_singlet(mode: str, *, finite: bool = False, tol: float = 1e-6):
    """Singlet with the stop 20 mm behind it, so its entrance pupil is aberrated."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=200.0 if finite else be.inf)
    optic.surfaces.add(index=1, radius=50.0, thickness=5.0, material="N-BK7")
    optic.surfaces.add(index=2, radius=-50.0, thickness=20.0)
    optic.surfaces.add(index=STOP_INDEX, thickness=60.0, is_stop=True)
    optic.surfaces.add(index=4)
    optic.set_aperture("EPD", 6.0)
    optic.fields.set_type("real_image_height")
    optic.fields.add(y=0.0)
    optic.fields.add(y=MAX_HEIGHT)
    optic.wavelengths.add(WAVELENGTH, is_primary=True)
    optic.ray_tracer.set_aiming(mode, tol=tol)
    return optic


@pytest.mark.parametrize("finite", [False, True], ids=["infinite", "finite"])
@pytest.mark.parametrize("mode", AIMING_MODES)
def test_traced_chief_ray_reaches_requested_height(set_test_backend, mode, finite):
    optic = build_rear_stop_singlet(mode, finite=finite)
    Hx = be.array([0.0, 0.0, 0.3])
    Hy = be.array([0.0, 1.0, -0.8])

    rays = optic.trace_generic(Hx, Hy, 0.0, 0.0, WAVELENGTH)

    # The paraxial chief ray would miss the last two heights by 0.01 mm or more.
    assert_allclose(rays.x, MAX_HEIGHT * Hx, atol=5e-6)
    assert_allclose(rays.y, MAX_HEIGHT * Hy, atol=5e-6)
    stop = optic.surfaces[STOP_INDEX]
    assert_allclose(stop.x, be.zeros_like(Hx), atol=2e-6)
    assert_allclose(stop.y, be.zeros_like(Hy), atol=2e-6)


@pytest.mark.parametrize("cache", [False, True])
def test_changing_the_aiming_mode_changes_the_field_solve(set_test_backend, cache):
    """The field follows the mode in use, and paraxial aiming keeps its own ray."""
    optic = build_rear_stop_singlet("paraxial")
    before = optic.trace_generic(0.0, 1.0, 0.0, 0.0, WAVELENGTH)
    assert_allclose(before.y, [MAX_HEIGHT], atol=1e-9)
    paraxial_stop_y = be.to_numpy(optic.surfaces[STOP_INDEX].y)
    assert abs(paraxial_stop_y[0]) > 0.01

    optic.ray_tracer.set_aiming("robust", cache=cache)
    aimed = optic.trace_generic(0.0, 1.0, 0.0, 0.0, WAVELENGTH)
    assert_allclose(aimed.y, [MAX_HEIGHT], atol=5e-6)

    optic.ray_tracer.set_aiming("paraxial")
    after = optic.trace_generic(0.0, 1.0, 0.0, 0.0, WAVELENGTH)
    assert be.to_numpy(after.y)[0] == be.to_numpy(before.y)[0]
    assert be.to_numpy(optic.surfaces[STOP_INDEX].y)[0] == paraxial_stop_y[0]


def test_robust_fallback_solves_where_the_paraxial_chief_ray_fails(set_test_backend):
    """The robust aimer's march over the field works on trial field parameters."""
    optic = objectives.WideAngle170FOV()
    optic.fields.set_type("real_image_height")
    optic.fields.fields = []
    optic.fields.add(y=0.0)
    optic.fields.add(y=0.15)
    optic.ray_tracer.set_aiming("robust")

    # Solve the field alone: tracing would march to it several times.
    field = optic.fields.field_definition
    with evaluation_epoch():
        qx, qy = field._field_parameters(optic, be.array([0.0]), be.array([1.0]))
        _, y_image = field._trace_chief_to_image(optic, qx, qy)

    assert_allclose(y_image, [0.15], atol=5e-6)


@pytest.mark.parametrize("finite", [False, True], ids=["infinite", "finite"])
@pytest.mark.parametrize("mode", AIMING_MODES)
def test_field_parameter_gradient_matches_finite_difference(mode, finite):
    torch = pytest.importorskip("torch")

    def solved_parameter(radius):
        optic = build_rear_stop_singlet(mode, finite=finite, tol=1e-9)
        optic.surfaces[1].geometry.radius = radius
        field = optic.fields.field_definition
        _, qy = field._field_parameters(optic, be.array([0.3]), be.array([0.8]))
        return qy.sum()

    with backend_state("torch"):
        radius = torch.tensor(50.0, dtype=torch.float64, requires_grad=True)
        (gradient,) = torch.autograd.grad(solved_parameter(radius), radius)

        step = 1e-2
        with torch.no_grad():
            plus = solved_parameter(radius.detach() + step)
            minus = solved_parameter(radius.detach() - step)
        expected = float(plus - minus) / (2.0 * step)

    assert float(gradient) == pytest.approx(expected, rel=1e-5)
