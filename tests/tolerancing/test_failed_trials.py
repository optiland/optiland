"""Tests for tolerancing runs that contain trials whose rays fail."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import optiland.backend as be
from optiland import optic
from optiland.tolerancing import InverseSensitivity, SensitivityAnalysis, Tolerancing
from optiland.tolerancing.monte_carlo import MonteCarlo
from tests.utils import assert_allclose

SPOT = "0: rms spot size"


def _lens():
    lens = optic.Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, thickness=5, material="N-BK7", is_stop=True)
    lens.surfaces.add(index=2, radius=-9, thickness=15)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 8)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _system(plus=4.5, cls=Tolerancing):
    """A lens whose rms spot size is NaN from radius deviations of about +3."""
    lens = _lens()
    tol = cls(lens)
    spot = {
        "optic": lens,
        "surface_number": -1,
        "Hx": 0,
        "Hy": 0,
        "num_rays": 6,
        "wavelength": 0.55,
        "distribution": "hexapolar",
    }
    tol.add_operand("rms_spot_size", spot)
    tol.add_tolerance("radius", surface_number=2, minus=-0.5, plus=plus)
    return tol


def _deviation(tol):
    return float(np.ravel(be.to_numpy(tol.optic.surfaces[2].geometry.radius))[0]) + 9


def _raise_above(tol, monkeypatch, threshold=0.0, error=ValueError):
    """Make evaluate raise when the radius deviation exceeds ``threshold``."""
    original = tol.evaluate

    def evaluate():
        if _deviation(tol) > threshold:
            raise error("cannot trace")
        return original()

    monkeypatch.setattr(tol, "evaluate", evaluate)


class _RaisingTolerancing(Tolerancing):
    """Picklable system that fails for positive deviations, for workers."""

    def evaluate(self):
        if _deviation(self) > 0:
            raise ValueError("cannot trace")
        return super().evaluate()


def _user_warnings(run):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run()
    messages = [str(w.message) for w in caught if w.category is UserWarning]
    # the torch backend has unrelated warnings of its own
    return [m for m in messages if "trials" in m]


def test_sensitivity_lost_rays_warns_once(set_test_backend):
    analysis = SensitivityAnalysis(_system())
    messages = _user_warnings(analysis.run)
    assert len(messages) == 1
    assert "1 of 2 trials" in messages[0]
    values = analysis.get_results()[SPOT].to_numpy(dtype=float)
    assert np.isfinite(values[0]) and np.isnan(values[1])


def test_sensitivity_raising_trial_is_nan_row(set_test_backend, monkeypatch):
    tol = _system(plus=0.5)
    tol.add_compensator("thickness", surface_number=2)
    _raise_above(tol, monkeypatch, error=np.linalg.LinAlgError)
    analysis = SensitivityAnalysis(tol)
    calls = []
    messages = _user_warnings(
        lambda: analysis.run(callback=lambda i, n, row: calls.append((i, row)))
    )
    assert len(messages) == 1
    assert "1 of 2 trials" in messages[0] and "cannot trace" in messages[0]
    results = analysis.get_results()
    compensator = next(c for c in results.columns if c.startswith("C0"))
    assert list(results.columns)[-2:] == [SPOT, compensator]
    assert np.isnan(results[SPOT][1]) and np.isnan(results[compensator][1])
    assert np.isfinite(results[compensator][0])
    assert [i for i, _ in calls] == [0, 1]
    assert compensator not in calls[1][1]
    assert_allclose(_deviation(tol), 0.0)


def test_sensitivity_nominal_failure_raises(set_test_backend, monkeypatch):
    tol = _system(plus=0.5)
    _raise_above(tol, monkeypatch, threshold=-np.inf)
    with pytest.raises(ValueError, match="cannot trace"):
        SensitivityAnalysis(tol).run()


@pytest.mark.parametrize("runner", [SensitivityAnalysis, MonteCarlo])
def test_perturbation_error_propagates(set_test_backend, runner, monkeypatch):
    tol = _system()

    def fail(*args):
        raise ValueError("bad perturbation")

    perturbation = tol.perturbations[0]
    monkeypatch.setattr(perturbation, "apply", fail)
    monkeypatch.setattr(perturbation, "apply_value", fail)
    analysis = runner(tol)
    with pytest.raises(ValueError, match="bad perturbation"):
        analysis.run(*([3] if runner is MonteCarlo else []))


def test_monte_carlo_raising_trials(set_test_backend, monkeypatch):
    tol = _system(plus=0.5)
    mc = MonteCarlo(tol)
    mc.run(20, seed=1)
    plain = mc.get_results()
    _raise_above(tol, monkeypatch)
    messages = _user_warnings(lambda: mc.run(20, seed=1))
    results = mc.get_results()
    failed = plain[tol.perturbations[0].label].to_numpy() > 0
    assert 0 < failed.sum() < 20
    assert len(messages) == 1
    assert f"{failed.sum()} of 20 trials" in messages[0]
    assert "cannot trace" in messages[0]
    assert list(results.columns) == list(plain.columns)
    np.testing.assert_array_equal(np.isnan(results[SPOT].to_numpy(float)), failed)


def test_monte_carlo_all_raising_reraises(set_test_backend, monkeypatch):
    tol = _system(plus=0.5)
    mc = MonteCarlo(tol)
    mc.run(2, seed=1)
    completed = mc.get_results()
    errors = []

    def evaluate():
        errors.append(ValueError(f"trial {len(errors)}"))
        raise errors[-1]

    monkeypatch.setattr(tol, "evaluate", evaluate)
    with pytest.raises(ValueError) as caught:
        mc.run(3, seed=1)
    assert caught.value is errors[0]
    assert mc.get_results() is completed
    assert_allclose(_deviation(tol), 0.0)


def test_monte_carlo_no_failures_no_warning(set_test_backend):
    mc = MonteCarlo(_system(plus=0.5))
    assert _user_warnings(lambda: mc.run(5, seed=1)) == []
    assert _user_warnings(lambda: mc.run(0, seed=1)) == []


def test_monte_carlo_parallel_failures():
    be.set_backend("numpy")
    mc = MonteCarlo(_system(plus=0.5, cls=_RaisingTolerancing))
    serial_messages = _user_warnings(lambda: mc.run(20, seed=1))
    serial = mc.get_results()
    messages = _user_warnings(lambda: mc.run(20, seed=1, workers=2))
    assert len(messages) == 1
    assert messages == serial_messages
    np.testing.assert_array_equal(
        mc.get_results().to_numpy(float), serial.to_numpy(float)
    )


def test_monte_carlo_parallel_all_raising():
    be.set_backend("numpy")
    tol = _system(plus=0.5, cls=_RaisingTolerancing)
    # every sample of this tolerance is a positive deviation
    tol.perturbations.clear()
    tol.add_tolerance("radius", surface_number=2, minus=0.1, plus=0.5)
    with pytest.raises(ValueError, match="cannot trace"):
        MonteCarlo(tol).run(20, seed=1, workers=2)


@pytest.mark.parametrize("plus", [4.5, 1.0])
def test_inverse_stops_at_ray_failure(set_test_backend, plus):
    tol = _system(plus=plus)
    inverse = InverseSensitivity(tol, max_change={0: 1e3})
    inverse.run()
    row = inverse.get_results().iloc[0]
    limit = row["inverse_plus"]
    assert row["limiting_plus"] == "ray failure"
    assert not row["capped_plus"]

    def spot(delta):
        return inverse._trial(tol.perturbations[0], delta)[0][0]

    assert np.isfinite(spot(limit))
    assert not np.isfinite(spot(limit + 1.01e-4 * plus))
    tol.reset()


def test_inverse_raising_trial_is_over_limit(set_test_backend, monkeypatch):
    tol = _system(plus=1.0)
    _raise_above(tol, monkeypatch, threshold=1.5)
    inverse = InverseSensitivity(tol, max_change={0: 1e3})
    inverse.run()
    row = inverse.get_results().iloc[0]
    assert row["limiting_plus"] == "ray failure"
    assert_allclose(row["inverse_plus"], 1.5, rtol=0, atol=1e-4)


def _fake_response(tol, monkeypatch, response):
    monkeypatch.setattr(tol, "evaluate", lambda: response(_deviation(tol)))


def test_inverse_failure_inside_brent(set_test_backend, monkeypatch):
    tol = _system(plus=4.0)
    _fake_response(tol, monkeypatch, lambda d: [np.nan if 0.5 < d < 2 else d])
    inverse = InverseSensitivity(tol, max_change={0: 1.0})
    inverse.run()
    row = inverse.get_results().iloc[0]
    assert row["limiting_plus"] == "ray failure"
    assert not row["capped_plus"]
    assert_allclose(row["inverse_plus"], 0.5, rtol=0, atol=4e-4)


@pytest.mark.parametrize("bad", [0, 1])
def test_inverse_any_non_finite_operand_counts(set_test_backend, bad, monkeypatch):
    tol = _system(plus=4.0)
    tol.add_operand("f2", {"optic": tol.optic})

    def response(d):
        values = [d, d]
        if d > 1:
            values[bad] = np.nan
        return values

    _fake_response(tol, monkeypatch, response)
    inverse = InverseSensitivity(tol, max_change={0: 100.0, 1: 100.0})
    inverse.run()
    row = inverse.get_results().iloc[0]
    assert row["limiting_plus"] == "ray failure"
    assert_allclose(row["inverse_plus"], 1.0, rtol=0, atol=4e-4)


def test_inverse_nominal_failures_raise(set_test_backend, monkeypatch):
    tol = _system()
    inverse = InverseSensitivity(tol, max_change={0: 1.0})
    _fake_response(tol, monkeypatch, lambda d: [np.nan])
    with pytest.raises(ValueError, match="nominal.*rms spot size"):
        inverse.run()
    _raise_above(tol, monkeypatch, threshold=-np.inf)
    with pytest.raises(ValueError, match="cannot trace"):
        inverse.run()
