"""A wave plate or diattenuator on a mirror acts along its own axis."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.coatings import BaseCoatingPolarized, RetarderCoating
from optiland.jones import JonesLinearDiattenuator
from optiland.optic import Optic
from optiland.rays import PolarizedRays

from .utils import assert_allclose

AZIMUTHS = np.radians([0.0, 30.0, 45.0, 90.0, 135.0, 250.0])


class DiattenuatorCoating(BaseCoatingPolarized):
    """A linear diattenuator as a coating."""

    def __init__(self, t_min, t_max, axis):
        self._jones = JonesLinearDiattenuator(t_min, t_max, axis)

    @property
    def jones(self):
        return self._jones


def _retarder(retardance, axis):
    coating = RetarderCoating(retardance, axis)
    return coating, np.exp(-0.5j * retardance), np.exp(0.5j * retardance)


def _diattenuator(t_min, t_max, axis):
    return DiattenuatorCoating(t_min, t_max, axis), t_max, t_min


def _trace(coating, aoi, field, material="mirror"):
    """Output field of six rays that hit a plane at one angle in six planes."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=1)
    optic.surfaces.add(index=1, material=material, coating=coating)
    k = np.stack(
        [
            np.sin(aoi) * np.cos(AZIMUTHS),
            np.sin(aoi) * np.sin(AZIMUTHS),
            np.full(6, np.cos(aoi)),
        ],
        axis=1,
    )
    zero, one = be.array(np.zeros(6)), be.array(np.ones(6))
    rays = PolarizedRays(zero, zero, zero, *(be.array(c) for c in k.T), one, one * 0.55)
    optic.surfaces[1].trace(rays)
    transverse = field - k * (k @ field)[:, None]
    out = rays.get_output_field(be.to_complex(be.array(transverse)))
    return transverse, be.to_numpy(out)


@pytest.mark.parametrize("material,sign", [("mirror", -1.0), ("air", 1.0)])
@pytest.mark.parametrize("axis_angle", [0.0, 23.0, 45.0, 90.0])
@pytest.mark.parametrize(
    "element", [_retarder, _diattenuator], ids=["retarder", "diattenuator"]
)
def test_axis_components_at_normal_incidence(
    set_test_backend, element, axis_angle, material, sign
):
    """Each component keeps its direction; an ideal mirror reverses the field."""
    c, s = np.cos(np.radians(axis_angle)), np.sin(np.radians(axis_angle))
    along, across = np.array([c, s, 0.0]), np.array([-s, c, 0.0])
    args = (np.pi / 2,) if element is _retarder else (0.3, 0.9)
    coating, a_along, a_across = element(*args, tuple(along))

    for field in (along, across, np.array([0.3, 1.0, 0.0])):
        _, out = _trace(coating, 0.0, field, material)
        expected = sign * (
            a_along * (field @ along) * along + a_across * (field @ across) * across
        )
        assert_allclose(be.array(out.real), be.array(np.tile(expected.real, (6, 1))))
        assert_allclose(be.array(out.imag), be.array(np.tile(expected.imag, (6, 1))))


@pytest.mark.parametrize("aoi", [0.0, 0.1, np.pi / 4, 1.2])
@pytest.mark.parametrize(
    "element,args",
    [(RetarderCoating, (0.0,)), (DiattenuatorCoating, (1.0, 1.0))],
    ids=["retarder", "diattenuator"],
)
def test_element_without_effect_leaves_an_ideal_mirror(
    set_test_backend, element, args, aoi
):
    coating = element(*args, (0.6, 0.8, 0.0))
    field, out = _trace(coating, aoi, np.array([0.3, 1.0, 0.2]))

    # E' = 2 (n . E) n - E with n along z.
    assert_allclose(be.array(out.real), be.array(field * [-1.0, -1.0, 1.0]))
    assert_allclose(be.array(out.imag), 0.0)


@pytest.mark.parametrize("retardance", [np.pi / 2, np.pi])
def test_fold_mirror_keeps_the_retardance(set_test_backend, retardance):
    """At a 45 degree fold with the axis along s, s leads p by the retardance."""
    coating, a_s, a_p = _retarder(retardance, (0.0, 1.0, 0.0))
    _, out = _trace(coating, np.pi / 4, np.array([1.0, 1.0, 0.0]))

    # First ray: k = (1, 0, 1) / sqrt(2), s along y, incident p field
    # (0.5, 0, -0.5), which an ideal mirror turns into (-0.5, 0, -0.5).
    expected = np.array([-0.5 * a_p, -a_s, -0.5 * a_p])
    assert_allclose(be.array(out[0].real), be.array(expected.real))
    assert_allclose(be.array(out[0].imag), be.array(expected.imag))
