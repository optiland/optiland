"""RMS spot size on an image surface that is not perpendicular to the z axis.

A flat mirror in the converging beam turns the image but does not change it, so
the unfolded lens gives the expected values.
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.design import metric_registry
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem
from optiland.optimization.operand.ray import RayOperand
from optiland.samples.objectives import CookeTriplet

from ..utils import assert_allclose

FIELD = (0.4, 1.0)
WAVELENGTH = 0.55
MIRROR_Z = 20.0
TO_IMAGE = 30.0


def _singlet(fold: str | None) -> Optic:
    """A singlet, straight or with a 45 degree mirror behind it."""
    lens = Optic()
    lens.surfaces.add(index=0, z=-be.inf)
    lens.surfaces.add(index=1, z=0.0, radius=50.0, material="N-BK7", is_stop=True)
    lens.surfaces.add(index=2, z=4.0, radius=-50.0)
    if fold is None:
        lens.surfaces.add(index=3, z=MIRROR_Z)
        lens.surfaces.add(index=4, z=MIRROR_Z + TO_IMAGE)
    elif fold == "y":
        lens.surfaces.add(index=3, z=MIRROR_Z, rx=np.pi / 4, material="mirror")
        lens.surfaces.add(index=4, z=MIRROR_Z, y=TO_IMAGE, rx=-np.pi / 2)
    else:
        lens.surfaces.add(index=3, z=MIRROR_Z, ry=np.pi / 4, material="mirror")
        lens.surfaces.add(index=4, z=MIRROR_Z, x=-TO_IMAGE, ry=-np.pi / 2)
    lens.set_aperture(aperture_type="EPD", value=8.0)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(x=4, y=10)
    lens.wavelengths.add(value=0.4861)
    lens.wavelengths.add(value=WAVELENGTH, is_primary=True)
    return lens


def _data(lens: Optic, wavelength) -> dict:
    return {
        "optic": lens,
        "surface_number": -1,
        "Hx": FIELD[0],
        "Hy": FIELD[1],
        "num_rays": 5,
        "wavelength": wavelength,
    }


def _in_optimizer(lens: Optic, wavelength) -> float:
    """The operand as the batched merit function sees it."""
    problem = OptimizationProblem()
    problem.add_operand("rms_spot_size", target=0.0, input_data=_data(lens, wavelength))
    return float(be.to_numpy(problem.residual_vector())[0])


def _points(lens: Optic) -> np.ndarray:
    lens.trace(*FIELD, WAVELENGTH, 5, "hexapolar")
    surfaces = lens.surfaces
    return np.stack([be.to_numpy(v[-1]) for v in (surfaces.x, surfaces.y, surfaces.z)])


@pytest.mark.parametrize("wavelength", [WAVELENGTH, "all"])
@pytest.mark.parametrize("fold", ["x", "y"])
def test_fold_mirror_keeps_the_rms_spot_size(set_test_backend, fold, wavelength):
    straight = RayOperand.rms_spot_size(**_data(_singlet(None), wavelength))
    folded = _singlet(fold)
    operand = RayOperand.rms_spot_size(**_data(folded, wavelength))
    assert_allclose(operand, straight, rtol=1e-5)
    assert_allclose(_in_optimizer(folded, wavelength), straight, rtol=1e-5)


def test_tilted_flat_image_gives_the_distance_from_the_centroid(set_test_backend):
    # On a flat surface the 3D distance does not depend on any choice of axes.
    lens = _singlet(None)
    lens.image_surface.geometry.cs.rx = 0.5
    points = _points(lens)
    offsets = points - points.mean(axis=1, keepdims=True)
    expected = np.sqrt(np.mean(np.sum(offsets**2, axis=0)))
    operand = RayOperand.rms_spot_size(**_data(lens, WAVELENGTH))
    assert_allclose(operand, expected, rtol=1e-5)
    assert_allclose(_in_optimizer(lens, WAVELENGTH), expected, rtol=1e-5)


def test_curved_image_without_tilt_leaves_the_sag_out(set_test_backend):
    lens = _singlet(None)
    lens.updater.set_radius(-20.0, 4)
    x, y, z = _points(lens)
    assert np.std(z) > 0.01 * np.std(y)
    expected = np.sqrt(np.var(x) + np.var(y))
    operand = RayOperand.rms_spot_size(**_data(lens, WAVELENGTH))
    assert_allclose(operand, expected, rtol=1e-5)
    assert_allclose(_in_optimizer(lens, WAVELENGTH), expected, rtol=1e-5)


@pytest.mark.parametrize("fold", ["x", "y"])
def test_fold_mirror_keeps_the_spot_metric(set_test_backend, fold):
    def measure(lens: Optic) -> float:
        return metric_registry.get("rms_spot_um").measure(lens)[0].value

    assert measure(_singlet(fold)) == pytest.approx(measure(_singlet(None)), rel=1e-4)


def test_decentered_lens_keeps_the_rms_spot_size(set_test_backend):
    lens = CookeTriplet()
    expected = RayOperand.rms_spot_size(**_data(lens, WAVELENGTH))
    lens.image_surface.geometry.cs.y = 2.5
    assert_allclose(RayOperand.rms_spot_size(**_data(lens, WAVELENGTH)), expected)


def test_fold_mirror_keeps_the_gradient(set_test_backend):
    if be.get_backend() != "torch":
        pytest.skip("gradients need the torch backend")
    gradients = []
    for fold in (None, "y"):
        lens = _singlet(fold)
        radius = be.array(50.0)
        lens.surfaces[1].geometry.radius = radius
        RayOperand.rms_spot_size(**_data(lens, WAVELENGTH)).backward()
        gradients.append(float(radius.grad))
    assert gradients[0] != 0.0
    assert gradients[1] == pytest.approx(gradients[0], rel=1e-6)
