"""Gradients through the max/min reductions of analysis and surface code.

On the torch backend ``be.max`` and ``be.min`` return detached Python floats,
so a call site that uses the result in a differentiable expression loses that
term of the gradient (issue #1265; see also #853 for ``total_track``). Each
test compares ``torch.autograd.grad`` with a central difference on the
CookeTriplet.
"""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.analysis import Distortion, RelativeIllumination
from optiland.samples.objectives import CookeTriplet

torch = pytest.importorskip("torch")

H = 1e-6


@pytest.fixture
def torch_float64():
    be.set_backend("torch")
    be.set_device("cpu")
    be.set_precision("float64")
    be.grad_mode.enable()
    yield
    be.set_backend("numpy")


def _curvature_change(p):
    """CookeTriplet with the curvature of surface 5 (after the stop) shifted by p."""
    optic = CookeTriplet()
    geometry = optic.surfaces.surfaces[5].geometry
    geometry.radius = 1.0 / (1.0 / geometry.radius + p)
    return optic


def _later_thickness_change(p):
    """CookeTriplet with the thickness after surface 3 increased by p."""
    optic = CookeTriplet()
    optic.updater.set_thickness(optic.surfaces[3].thickness + p, 3)
    return optic


def _relative_illumination_last_field(p):
    analysis = RelativeIllumination(_curvature_change(p), num_fields=5, num_pupil=16)
    return analysis.data["relative_illumination"][0][-1]


def _nonparaxial_distortion_last_field(p):
    analysis = Distortion(_curvature_change(p), method="nonparaxial")
    return analysis.data[0][-1]


def _global_z_span(p):
    return _later_thickness_change(p).surfaces.global_z_span


def _autograd_and_central_difference(func):
    p = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    result = func(p)
    assert isinstance(result, torch.Tensor)
    assert result.requires_grad, "the result is cut out of the autograd graph"
    (ad,) = torch.autograd.grad(result, p)
    with torch.no_grad():
        upper = func(torch.tensor(H, dtype=torch.float64))
        lower = func(torch.tensor(-H, dtype=torch.float64))
    return ad.item(), ((upper - lower) / (2 * H)).item()


@pytest.mark.parametrize(
    "func",
    [
        _relative_illumination_last_field,
        _nonparaxial_distortion_last_field,
        _global_z_span,
    ],
    ids=["relative_illumination", "nonparaxial_distortion", "global_z_span"],
)
def test_gradient_matches_central_difference(torch_float64, func):
    ad, fd = _autograd_and_central_difference(func)
    assert ad == pytest.approx(fd, rel=1e-5, abs=1e-6)


def test_global_z_span_is_tensor_with_graph(torch_float64):
    p = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    span = _global_z_span(p)
    assert isinstance(span, torch.Tensor)
    assert span.requires_grad
    # Moving every later surface by p lengthens the span by p.
    (grad,) = torch.autograd.grad(span, p)
    assert grad.item() == pytest.approx(1.0, abs=1e-12)


def test_global_z_span_value_matches_numpy(set_test_backend):
    optic = CookeTriplet()
    z = be.to_numpy(optic.surfaces.global_z_positions)[1:]
    assert float(be.to_numpy(optic.surfaces.global_z_span)) == pytest.approx(
        float(z.max() - z.min())
    )
