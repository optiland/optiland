"""Distortion and field curvature warn about fields whose rays fail to trace."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import optiland.backend as be
from optiland.analysis import Distortion, FieldCurvature
from optiland.analysis._lost_fields import (
    silence_lost_field_warnings,
    warn_lost_fields,
)
from optiland.design._metrics import metric_registry
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem, OptimizerGeneric
from optiland.rays.ray_aiming._warnings import silence_aiming_warnings
from optiland.samples.objectives import DoubleGauss
from optiland.samples.simple import AsphericSinglet
from optiland.samples.telescopes import HubbleTelescope
from optiland.tolerancing import Tolerancing
from optiland.tolerancing.monte_carlo import MonteCarlo
from optiland.tolerancing.perturbation import DistributionSampler
from optiland.wavelength import Wavelength

ANALYSES = [Distortion, FieldCurvature]


def _lossy_lens() -> Optic:
    """A singlet whose steep back surface reflects the outer fields totally."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(
        index=1, radius=np.inf, thickness=4, material="N-BK7", is_stop=True
    )
    optic.surfaces.add(index=2, radius=8, thickness=20)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 4)
    optic.fields.set_type("angle")
    for angle in (0, 30, 60):
        optic.fields.add(y=angle)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def _run(analysis, optic, **kwargs):
    """Run an analysis and return it with its lost field warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = analysis(optic, num_points=16, **kwargs)
    return result, [w for w in caught if "field points cannot" in str(w.message)]


def _values(result) -> np.ndarray:
    data = result.data
    if isinstance(result, FieldCurvature):
        data = [curve for pair in data for curve in pair]
    return np.concatenate([np.ravel(be.to_numpy(curve)) for curve in data])


@pytest.mark.parametrize("analysis", ANALYSES)
def test_warns_once_with_count_and_range(set_test_backend, analysis):
    result, caught = _run(analysis, _lossy_lens())

    values = _values(result)
    curves = 2 if analysis is FieldCurvature else 1
    lost = int(np.sum(~np.isfinite(values))) // curves
    assert 0 < lost < 16
    (warning,) = caught
    message = str(warning.message)
    assert f"{lost} of 16 field points" in message
    assert "and (0, 1)" in message
    assert "µm" not in message  # every wavelength is affected
    assert warning.filename == __file__


def test_names_the_affected_wavelengths(set_test_backend):
    Hy = be.linspace(0, 1, 5)
    none, one = Hy > 2, Hy > 0.9
    wavelengths = [Wavelength(0.48), Wavelength(0.55), Wavelength(0.65)]

    with pytest.warns(UserWarning) as caught:
        warn_lost_fields("Distortion", Hy, [none, one, none], wavelengths)

    message = str(caught[0].message)
    assert "1 of 5 field points" in message
    assert "The lost field is (0, 1), at 0.55 µm." in message


@pytest.mark.parametrize("analysis", ANALYSES)
def test_results_do_not_change(set_test_backend, analysis):
    loud, _ = _run(analysis, _lossy_lens())
    with silence_aiming_warnings():
        silent, caught = _run(analysis, _lossy_lens())

    assert not caught
    np.testing.assert_array_equal(_values(loud), _values(silent))


@pytest.mark.parametrize("analysis", ANALYSES)
def test_no_additional_traces(set_test_backend, analysis, monkeypatch):
    def count() -> int:
        optic = _lossy_lens()
        calls = []
        trace = optic.trace_generic
        monkeypatch.setattr(
            optic,
            "trace_generic",
            lambda *a, **k: calls.append(1) or trace(*a, **k),
        )
        _run(analysis, optic)
        return len(calls)

    loud = count()
    with silence_aiming_warnings():
        assert count() == loud


@pytest.mark.parametrize("analysis", ANALYSES)
@pytest.mark.parametrize("lens", [AsphericSinglet, DoubleGauss, HubbleTelescope])
def test_sample_lenses_are_silent(set_test_backend, analysis, lens):
    _, caught = _run(analysis, lens())

    assert not caught


def test_non_paraxial_distortion_warns(set_test_backend):
    _, caught = _run(Distortion, _lossy_lens(), method="nonparaxial")

    assert len(caught) == 1


def test_silence_of_lost_fields_only(set_test_backend):
    with silence_lost_field_warnings():
        _, caught = _run(Distortion, _lossy_lens())

    assert not caught


def test_design_metric_reports_without_a_warning(set_test_backend):
    metric = metric_registry.get("max_distortion_pct")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        samples = metric.measure(_lossy_lens())

    assert any(sample.detail for sample in samples)
    assert not [w for w in caught if "field points cannot" in str(w.message)]


def _operand(optic):
    """An operand that runs both analyses."""
    Distortion(optic, num_points=8)
    FieldCurvature(optic, num_points=8)
    return 0.0


def test_silent_in_optimization_and_tolerancing(set_test_backend):
    from optiland.optimization.operand.operand import operand_registry

    operand_registry.register("lost_fields_test", _operand, overwrite=True)

    problem = OptimizationProblem()
    optic = _lossy_lens()
    problem.add_operand("lost_fields_test", target=0, input_data={"optic": optic})
    problem.add_variable(optic, "thickness", surface_number=2)
    tolerancing = Tolerancing(optic)
    tolerancing.add_operand("lost_fields_test", input_data={"optic": optic})
    tolerancing.add_perturbation(
        "thickness", DistributionSampler("normal", loc=20, scale=0.1), surface_number=2
    )

    # The constructor evaluates the merit once, before the run begins.
    optimizer = OptimizerGeneric(problem)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        optimizer.optimize(maxiter=1, disp=False)
        MonteCarlo(tolerancing).run(2)

    assert not [w for w in caught if "field points cannot" in str(w.message)]
