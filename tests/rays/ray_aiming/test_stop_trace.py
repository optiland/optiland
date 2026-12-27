"""Ray aiming traces trial rays and leaves the records of the surfaces alone."""

from __future__ import annotations

import pytest

import optiland.backend as be
import optiland.surfaces._trace_plan as plan
from optiland.rays import RealRays
from optiland.rays.ray_aiming import create_ray_aimer
from optiland.rays.ray_aiming._stop_trace import trace_to_stop
from optiland.samples.objectives import CookeTriplet
from optiland.surfaces import Surface
from tests.utils import assert_bits_equal


def _coated():
    """The Cooke triplet with coatings, which the compiled trace does not take."""
    optic = CookeTriplet()
    optic.surfaces.set_fresnel_coatings()
    return optic


def _records(optic):
    """The record arrays of all surfaces, and copies of their values."""
    arrays = [
        getattr(surface, name) for surface in optic.surfaces for name in plan._CLEARED
    ]
    return arrays, [be.copy(array) for array in arrays]


def _assert_records(optic, records):
    """Assert that the surfaces hold the same arrays with the same values."""
    arrays, values = records
    for before, value, after in zip(arrays, values, _records(optic)[0], strict=True):
        assert after is before
        assert_bits_equal(after, value)


@pytest.mark.parametrize("mode", ["iterative", "robust"])
@pytest.mark.parametrize("build", [CookeTriplet, _coated])
def test_aiming_keeps_the_records_of_a_trace(set_test_backend, build, mode):
    """The records of a trace stay, also when the aimer finds the stop radius.

    An entrance pupil diameter gives the stop radius from a traced ray.
    """
    optic = build()
    rays = [be.array([0.0, 1.0, -2.0]) for _ in range(2)]
    zero, one = be.zeros(3), be.ones(3)
    optic.surfaces.trace(RealRays(*rays, zero, zero, zero, one, one, 0.55 * one))
    records = _records(optic)
    aimer = create_ray_aimer(mode, optic)
    x = aimer.aim_rays((zero, one), 0.55, (zero, be.array([0.0, 0.5, -0.5])))[0]
    assert not be.any(be.isnan(x))
    _assert_records(optic, records)


def test_a_failed_trace_keeps_the_records(set_test_backend, monkeypatch):
    """An error between two surfaces does not lose the records."""
    optic = _coated()
    one = be.ones(3)
    launch = (one, one, 0.0 * one, 0.0 * one, 0.0 * one, one, one, 0.55 * one)
    optic.surfaces.trace(RealRays(*launch))
    records = _records(optic)
    trace = Surface.trace

    def failing(surface, *args, **kwargs):
        if surface is optic.surfaces[2]:
            raise ValueError("no trace")
        return trace(surface, *args, **kwargs)

    monkeypatch.setattr(Surface, "trace", failing)
    with pytest.raises(ValueError, match="no trace"):
        trace_to_stop(optic, RealRays(*launch), 1, optic.surfaces.stop_index)
    _assert_records(optic, records)
