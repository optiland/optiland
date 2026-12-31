"""Tests of first-order results for surfaces with a paraxial step of their own.

A phase surface or a custom interaction model has no radius or focal length that
describes it, so these results must come from ``interact_paraxial_rays``.
"""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.interactions.base import BaseInteractionModel
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.phase import LinearGratingPhaseProfile, RadialPhaseProfile
from optiland.raytrace import paraxial_ray_tracer
from optiland.samples.objectives import CookeTriplet
from optiland.samples.telescopes import HubbleTelescope

from .utils import assert_allclose

WAVELENGTH = 0.55
FOCAL = 10.0


def _focusing_phase(f=FOCAL, extra=()):
    """Phase -k r^2 / (2 f), which focuses at f, with optional higher orders."""
    return RadialPhaseProfile([-be.pi / (WAVELENGTH * 1e-3 * f), *extra])


def _system(surface, *, thickness=FOCAL, media=("air", "air"), mirror_first=False):
    """A stop, optionally a plane mirror, the surface under test and the image."""
    before, after = media
    direction = -1.0 if mirror_first else 1.0
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(index=1, thickness=8.0, is_stop=True, material=before)
    index = 2
    if mirror_first:
        optic.surfaces.add(index=2, thickness=-5.0, material="mirror")
        index = 3
    optic.surfaces.add(
        index=index, thickness=direction * thickness, material=after, **surface
    )
    optic.surfaces.add(index=index + 1)
    optic.set_aperture("EPD", 5.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(WAVELENGTH, is_primary=True)
    return optic


def _assert_same_first_order(optic, reference):
    """Compare focal lengths, pupils, matrix and explicit traces both ways."""
    for name in ("f1", "f2", "FNO", "EPL", "XPL", "XPD"):
        assert_allclose(
            getattr(optic.paraxial, name)(), getattr(reference.paraxial, name)()
        )
    last = optic.surfaces.num_surfaces - 1
    assert_allclose(
        optic.paraxial.ray_transfer_matrix(1, last),
        reference.paraxial.ray_transfer_matrix(1, last),
        atol=1e-7,
    )
    for reverse in (False, True):
        for y, u in ((1.0, 0.0), (0.3, 0.02)):
            args = (y, u, 0.0, WAVELENGTH, reverse)
            heights, slopes = optic.paraxial.trace_generic(*args)
            expected_heights, expected_slopes = reference.paraxial.trace_generic(*args)
            assert_allclose(heights, expected_heights, atol=1e-7)
            assert_allclose(slopes, expected_slopes, atol=1e-7)


class MatrixModel(BaseInteractionModel):
    """A custom model that applies any 2x2 matrix and a constant deflection."""

    interaction_type = "test_matrix"
    matrix = (0.9, 2.0, -0.05, 1.1)
    deflection = 0.01

    def interact_real_rays(self, rays):
        return rays

    def interact_paraxial_rays(self, rays):
        A, B, C, D = self.matrix
        rays.y, rays.u = (
            A * rays.y + B * rays.u,
            C * rays.y + D * rays.u + self.deflection,
        )
        return rays

    def flip(self):
        pass


@pytest.mark.parametrize(
    ("indices", "mirror_first"),
    [
        ((1.0, 1.0), False),
        ((1.0, 1.5), False),
        ((1.33, 1.5), False),
        ((1.0, 1.0), True),
    ],
)
def test_focusing_phase_equals_ideal_lens(set_test_backend, indices, mirror_first):
    options = {
        "media": tuple(IdealMaterial(n) for n in indices),
        "mirror_first": mirror_first,
    }
    phase = _system({"phase_profile": _focusing_phase()}, **options)
    ideal = _system({"surface_type": "paraxial", "f": FOCAL}, **options)
    _assert_same_first_order(phase, ideal)


def test_focusing_phase_values(set_test_backend):
    paraxial = _system({"phase_profile": _focusing_phase()}).paraxial
    assert_allclose(paraxial.f2(), FOCAL)
    assert_allclose(paraxial.FNO(), 2.0)
    assert_allclose(paraxial.XPL(), -50.0)


def test_flipped_phase_surface_still_focuses(set_test_backend):
    phase = _system({"phase_profile": _focusing_phase()})
    phase.surfaces[2].geometry.cs.rx = be.array(be.pi)
    assert_allclose(phase.paraxial.f2(), FOCAL)
    heights, _ = phase.paraxial.trace_generic(0.01, 0.0, 0.0, WAVELENGTH)
    real = phase.trace_generic(0.0, 0.0, 0.0, 0.004, WAVELENGTH)
    assert_allclose(heights[-1], be.zeros(1), atol=1e-7)
    assert_allclose(real.y, be.zeros(1), atol=1e-6)


def test_phase_mirror_equals_curved_mirror(set_test_backend):
    phase = _system(
        {"phase_profile": _focusing_phase()},
        thickness=-FOCAL,
        media=("air", "mirror"),
    )
    curved = _system({"radius": -2 * FOCAL}, thickness=-FOCAL, media=("air", "mirror"))
    _assert_same_first_order(phase, curved)


def test_higher_orders_of_the_phase_do_not_change_the_focal_length(set_test_backend):
    phase = _system({"phase_profile": _focusing_phase(extra=(50.0, 10.0))})
    assert_allclose(phase.paraxial.f2(), FOCAL)


def test_linear_phase_has_no_power(set_test_backend):
    profile = LinearGratingPhaseProfile(period=0.01, angle=be.pi / 2)
    matrix = _system({"phase_profile": profile}).paraxial.ray_transfer_matrix(2, 2)
    assert_allclose(matrix, be.array([[1.0, 0.0], [0.0, 1.0]]), atol=1e-7)


def test_custom_model_matrix_forward_and_reverse(set_test_backend):
    optic = _system({})
    surface = optic.surfaces[2]
    surface.interaction_model = MatrixModel(surface, is_reflective=False)
    A, B, C, D = MatrixModel.matrix

    matrix = optic.paraxial.ray_transfer_matrix(2, 2)
    # float32 keeps fewer digits of the differences beside the deflection.
    assert_allclose(matrix, be.array([[A, B], [C, D]]), rtol=1e-5, atol=1e-5)

    y, u = 0.5, 0.02
    heights, slopes = optic.paraxial.trace_generic(y, u, 0.0, WAVELENGTH)
    y_in = y + 8.0 * u
    assert_allclose(heights[2, 0], A * y_in + B * u, rtol=1e-5)
    assert_allclose(slopes[2, 0], C * y_in + D * u, rtol=1e-5, atol=1e-6)

    # The ray that leaves the image backwards retraces the same path.
    back_heights, back_slopes = optic.paraxial.trace_generic(
        heights[-1], -slopes[-1], 0.0, WAVELENGTH, reverse=True
    )
    assert_allclose(back_heights[2, 0], y, rtol=1e-5, atol=1e-5)
    assert_allclose(back_slopes[2, 0], -u, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("sample", [CookeTriplet, HubbleTelescope])
def test_ordinary_surfaces_do_not_sample_the_model(
    set_test_backend, monkeypatch, sample
):
    def fail(*args, **kwargs):
        raise AssertionError("an ordinary surface sampled its interaction model")

    monkeypatch.setattr(paraxial_ray_tracer, "_model_ray_matrix", fail)
    optic = sample()
    optic.paraxial.f1()
    optic.paraxial.ray_transfer_matrix(1, optic.surfaces.num_surfaces - 1)
