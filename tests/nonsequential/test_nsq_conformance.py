"""C1d: the conformance kit (``optiland.nonsequential.testing``).

Kramer Harrison, 2026
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.testing import (
    compare_gradients,
    compare_results,
    conformance_scenes,
    run_conformance,
)
from optiland.nonsequential.testing.gradients import active_engine

SCENES = conformance_scenes()
N_BINS = 5000


def _result(flux, var, ledger=0.0, name="D"):
    det = SimpleNamespace(flux=np.asarray(flux), variance=np.asarray(var))
    return SimpleNamespace(detectors={name: det}, flux_conservation_error=ledger)


def _gaussian_pair(seed=0, mu=100.0, var=4.0):
    rng = np.random.default_rng(seed)
    a = mu + np.sqrt(var) * rng.standard_normal(N_BINS)
    b = mu + np.sqrt(var) * rng.standard_normal(N_BINS)
    v = np.full(N_BINS, var)
    return a, b, v


class TestCompareResults:
    def test_identical_results_pass(self):
        a, _, v = _gaussian_pair()
        report = compare_results(_result(a, v), _result(a, v))
        assert report.passed and report.n_lit == N_BINS
        assert report.n_exceed == 0 and report.chi2 == 0.0

    def test_independent_draws_with_correct_variances_pass(self):
        a, b, v = _gaussian_pair()
        # Each draw has variance `var`, so the difference has 2 * var.
        report = compare_results(_result(a, v), _result(b, v))
        assert report.passed, report.failures
        assert 1e-4 <= report.chi2_p

    def test_six_sigma_shift_in_two_percent_of_bins_fails(self):
        a, b, v = _gaussian_pair()
        shifted = b.copy()
        idx = np.random.default_rng(1).choice(N_BINS, N_BINS // 50, replace=False)
        shifted[idx] += 6.0 * np.sqrt(2 * v[idx])
        report = compare_results(_result(a, v), _result(shifted, v))
        assert not report.passed
        assert report.exceed_fraction > report.exceed_limit

    def test_ledger_error_of_1e8_fails_and_1e10_passes(self):
        a, b, v = _gaussian_pair()
        assert not compare_results(_result(a, v), _result(b, v, ledger=1e-8)).passed
        assert compare_results(_result(a, v), _result(b, v, ledger=1e-10)).passed

    def test_unlit_bins_are_skipped(self):
        a, b, v = _gaussian_pair()
        a[:100] = b[:100] = 0.0
        report = compare_results(_result(a, v), _result(b, v))
        assert report.n_lit == N_BINS - 100

    def test_zero_variance_bins(self):
        flux, zero = np.array([1.0, 2.0]), np.zeros(2)
        assert compare_results(_result(flux, zero), _result(flux, zero)).passed
        bad = compare_results(_result(flux, zero), _result(flux + [0.0, 0.5], zero))
        assert not bad.passed
        assert bad.detectors[0].n_zero_variance_mismatch == 1

    def test_missing_detector_fails(self):
        a, _, v = _gaussian_pair()
        test = _result(a, v, name="other")
        assert not compare_results(_result(a, v), test).passed

    def test_threshold_constants_are_fixed(self):
        from optiland.nonsequential.testing import compare

        assert compare.Z_EXCEED == 4.0
        assert compare.EXCEED_FRACTION == 1e-3
        assert compare.CHI2_P_MIN == 1e-4
        assert compare.LEDGER_TOL == 1e-9


class TestSceneList:
    def test_scene_list_is_well_formed(self):
        names = [s.name for s in SCENES]
        assert len(names) == len(set(names))
        assert {"absorbing_slab", "ar_coating", "fresnel_sweep", "inverse_square",
                "lambertian_cos4", "thin_lens_focus", "tir_critical_angle",
                "window_transmittance", "bench_surface_count", "bench_cavity",
                "bench_lens"} <= set(names)
        for s in SCENES:
            assert s.level in ("forward", "gradient")
            assert 0 < s.num_rays <= 50_000
            if s.level == "gradient":
                assert s.params and s.metric is not None

    def test_gradient_scenes_cover_the_validation_gradients(self):
        gradient = {s.name for s in SCENES if s.level == "gradient"}
        assert gradient == {
            "gradient_absorption_k",
            "gradient_scatter_refractive",
            "gradient_scatter_reflective",
        }

    @pytest.mark.parametrize("conf", SCENES, ids=lambda c: c.name)
    def test_every_scene_traces_on_numpy(self, conf):
        result = conf.build().trace(
            num_rays=500, max_depth=conf.max_depth, seed=conf.seed,
            backend=NumpyBackend(),
        )
        assert result.flux_conservation_error <= 1e-9

    @pytest.mark.parametrize("conf", SCENES, ids=lambda c: c.name)
    def test_every_scene_traces_on_torch(self, conf):
        pytest.importorskip("torch")
        from optiland.nonsequential.backends.torch_backend import TorchBackend

        backend = TorchBackend()
        with active_engine(backend):
            result = conf.build().trace(
                num_rays=500, max_depth=conf.max_depth, seed=conf.seed,
                backend=backend,
            )
        assert result.flux_conservation_error <= 1e-9

    def test_benchmark_scenes_have_one_copy(self):
        from benchmarks.nonsequential import scenes as bench
        from optiland.nonsequential.testing import scenes

        for name in ("surface_count_scene", "cavity_scene", "lens_scene"):
            assert getattr(bench, name) is getattr(scenes, name)


class TestRunConformance:
    def test_numpy_against_itself_on_independent_samples(self):
        report = run_conformance("numpy", "forward", seed_offset=1)
        assert report.passed, report.summary()
        assert len(report.scenes) == sum(s.level == "forward" for s in SCENES)

    def test_torch_against_numpy_same_seed(self):
        pytest.importorskip("torch")
        report = run_conformance("torch", "forward")
        assert report.passed, report.summary()

    def test_torch_against_numpy_independent_samples(self):
        pytest.importorskip("torch")
        report = run_conformance("torch", "forward", seed_offset=1)
        assert report.passed, report.summary()

    def test_torch_against_itself_forward(self):
        pytest.importorskip("torch")
        report = run_conformance("torch", "forward", reference="torch", seed_offset=1)
        assert report.passed, report.summary()

    @pytest.mark.parametrize("seed_offset", [0, 1])
    def test_torch_gradients_against_finite_differences(self, seed_offset):
        pytest.importorskip("torch")
        report = run_conformance("torch", "gradient", seed_offset=seed_offset)
        assert report.passed, report.summary()
        assert {p.name for _, r in report.scenes for p in r.parameters} == {
            "k",
            "scatter_fraction",
        }

    def test_backend_without_gradients_fails_the_gradient_level(self):
        pytest.importorskip("torch")
        report = run_conformance("numpy", "gradient")
        assert not report.passed
        assert "no analytic gradients" in report.summary()

    def test_compare_gradients_requires_a_metric(self):
        forward = next(s for s in SCENES if s.level == "forward")
        with pytest.raises(ValueError, match="no metric"):
            compare_gradients("numpy", "numpy", forward, ())

    def test_bad_level_and_unknown_backend(self):
        with pytest.raises(ValueError, match="level"):
            run_conformance("numpy", "sideways")
        with pytest.raises(ValueError, match="Unknown NSQ backend"):
            run_conformance("nonesuch", "forward")

    def test_summary_lists_every_scene(self):
        report = run_conformance("numpy", "forward", seed_offset=1)
        text = report.summary()
        assert all(name in text for name, _ in report.scenes)
        assert text.rstrip().endswith("PASSED")
