"""Tests for :func:`optiland.design.explore`."""

from __future__ import annotations

import json
import warnings

import pytest

import optiland.backend as be
from optiland.design import (
    Exploration,
    ExploreOptions,
    ExploreProgress,
    LensSpec,
    StartingPointError,
    _explore,
    explore,
)
from optiland.design._explore import _rank_key
from optiland.design._spec_problem import metric_label
from optiland.optic import Optic
from optiland.optimization import CancelToken, ConfigurationError, perturbed_starts
from optiland.samples.objectives import CookeTriplet

pytestmark = pytest.mark.filterwarnings("ignore:Gradient tracking")

FAST = ExploreOptions(maxiter=30)


def cooke_spec():
    spec = LensSpec(efl=50, fno=5, hfov=20)
    return spec.require("rms_spot_um", max=15, num_rings=3)


def triplet():
    """A Cooke triplet with two fields and one wavelength, to be quick."""
    lens = CookeTriplet()
    del lens.fields.fields[1]
    lens.wavelengths.wavelengths[:] = [lens.wavelengths.primary_wavelength]
    return lens


def perturbed(n=2):
    return perturbed_starts(triplet(), cooke_spec().problem, n, spread=0.02, seed=3)


def snapshot(lens):
    return json.dumps(lens.to_dict(), default=str, sort_keys=True)


def keys(result):
    return [_rank_key(c.report) for c in result]


def test_ranks_and_reports(set_test_backend):
    starts = perturbed()
    before = [snapshot(s) for s in starts]
    spec = cooke_spec()
    result = explore(spec, FAST, starts=starts)

    assert isinstance(result, Exploration)
    assert result.spec is spec
    assert not result.cancelled
    assert len(result) == 2
    assert [c.rank for c in result] == [1, 2]
    assert {c.source for c in result} == {"start"}
    assert result.best is result[0]
    assert result.passed is result.best.report.passed
    assert keys(result) == sorted(keys(result))
    assert [snapshot(s) for s in starts] == before
    for candidate in result:
        assert all(candidate.optic is not s for s in starts)
        again = spec.evaluate(candidate.optic)
        assert again.to_dict() == candidate.report.to_dict()


def test_optimizing_never_makes_a_candidate_worse(set_test_backend):
    starts = perturbed()
    spec = cooke_spec()
    untouched = sorted(_rank_key(spec.evaluate(s)) for s in starts)
    result = explore(spec, ExploreOptions(maxiter=3), starts=starts)
    for found, start in zip(keys(result), untouched, strict=True):
        assert found <= start


def test_a_harmful_solve_is_discarded(set_test_backend, monkeypatch):
    """Every version is judged; a worse one does not replace the start."""

    def spoil(starts, build, options, *, callback, cancel_token):
        runs = real(
            starts, build, options, callback=callback, cancel_token=cancel_token
        )
        for run in runs:
            run.optic.updater.set_thickness(60.0, 6)
        return runs

    real = _explore.multi_start
    monkeypatch.setattr(_explore, "multi_start", spoil)
    lens = triplet()
    result = explore(cooke_spec(), ExploreOptions(maxiter=2), starts=[lens])
    assert snapshot(result.best.optic) == snapshot(lens)


def test_failed_runs_keep_their_place(set_test_backend, monkeypatch):
    """Results go to their own start, though multi_start sorts them."""
    starts = perturbed(3)
    for i, lens in enumerate(starts):
        lens.name = f"lens {i}"
    real_builder = _explore.BaseBuilder.__call__

    def build(self, optic):
        if optic.name == "lens 1":
            raise ValueError("marked as bad")
        return real_builder(self, optic)

    monkeypatch.setattr(_explore.BaseBuilder, "__call__", build)
    search = _explore._Search(cooke_spec(), ExploreOptions(maxiter=3), None, None)
    search.generate(starts)
    optimized = search.solve(
        "optimize", search.solvable(), _explore.BaseBuilder(cooke_spec())
    )
    assert [t.versions[0].name for t in optimized] == ["lens 0", "lens 2"]
    search.solve("refine", optimized, _explore.SpecBuilder(cooke_spec()))
    assert [len(t.versions) for t in search.tracks] == [3, 1, 3]
    for i, track in enumerate(search.tracks):
        assert {v.name for v in track.versions} == {f"lens {i}"}
    assert len(search.evaluate()) == 3


def test_impossible_spec_is_not_an_error(set_test_backend):
    spec = LensSpec(efl=50, fno=5, hfov=20, max_ttl=5).require("rms_spot_um", max=1e-3)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=UserWarning, module="optiland.design")
        result = explore(spec, ExploreOptions(maxiter=5), starts=[triplet()])
    assert not result.passed
    assert len(result) == 1
    assert "0 meet the spec" in repr(result)


def test_unusable_starts_rank_last(set_test_backend):
    result = explore(
        cooke_spec(), ExploreOptions(maxiter=3), starts=[Optic(), triplet()]
    )
    assert len(result) == 2
    assert not result[1].report.diagnostics.ok
    assert result[0].report.diagnostics.ok


def test_no_candidate_at_all(set_test_backend):
    with pytest.raises(StartingPointError):
        explore(cooke_spec(), FAST, starts=[])


def test_progress(set_test_backend):
    calls = []
    options = ExploreOptions(maxiter=3, kicks=1, seed=1)
    explore(cooke_spec(), options, starts=perturbed(), callback=calls.append)
    assert all(isinstance(c, ExploreProgress) for c in calls)
    seen = [(c.stage, c.done, c.total) for c in calls]
    assert seen == (
        [("optimize", i, 2) for i in range(3)]
        + [("refine", i, 3) for i in range(4)]
        + [("evaluate", i, 2) for i in range(3)]
    )


def test_kicks_do_not_hurt(set_test_backend):
    starts = perturbed(1)
    spec = cooke_spec()
    plain = explore(spec, ExploreOptions(maxiter=5), starts=starts)
    kicked = explore(spec, ExploreOptions(maxiter=5, kicks=2, seed=0), starts=starts)
    assert keys(kicked)[0] <= keys(plain)[0]
    assert spec.evaluate(kicked.best.optic).to_dict() == kicked.best.report.to_dict()


@pytest.mark.parametrize(
    ("stage", "done", "versions"),
    [("optimize", 0, 1), ("optimize", 1, 2), ("refine", 1, 3), ("evaluate", 1, 3)],
)
def test_cancel_keeps_what_there_is(
    set_test_backend, monkeypatch, stage, done, versions
):
    token = CancelToken()
    counts = []
    real = _explore._Search.evaluate

    def spy(self):
        counts.extend(len(t.versions) for t in self.tracks)
        return real(self)

    def stop(progress):
        if (progress.stage, progress.done) == (stage, done):
            token.cancel()

    monkeypatch.setattr(_explore._Search, "evaluate", spy)
    result = explore(
        cooke_spec(),
        ExploreOptions(maxiter=3, kicks=1),
        starts=perturbed(),
        callback=stop,
        cancel_token=token,
    )
    assert result.cancelled
    assert len(result) == 2
    assert all(len(c.report) == 4 for c in result)
    assert counts[0] >= versions


def test_cancelled_before_the_start(fake_protolens):
    token = CancelToken()
    token.cancel()
    result = explore(cooke_spec(), FAST, starts=[triplet()], cancel_token=token)
    assert result.cancelled
    assert len(result) == 1

    empty = explore(cooke_spec(), FAST, cancel_token=token)
    assert fake_protolens.calls == []
    assert empty.cancelled
    assert not empty.passed
    assert len(empty) == len(empty.summary()) == 0
    with pytest.raises(IndexError, match="cancelled"):
        _ = empty.best


def test_generates_with_protolens(fake_protolens):
    spec = LensSpec(efl=50, fno=5, hfov=20, max_ttl=90, min_bfd=10)
    options = ExploreOptions(
        n=2,
        n_elements=(3, 6),
        catalogs=["schott"],
        effort="fast",
        seed=4,
        device="cpu",
        maxiter=2,
    )
    calls = []
    result = explore(spec, options, callback=calls.append)
    assert [(c.stage, c.done, c.total) for c in calls[:2]] == [
        ("generate", 0, 1),
        ("generate", 1, 1),
    ]
    assert {c.source for c in result} == {"protolens"}
    assert len(result) == 2
    (call,) = fake_protolens.calls
    assert [c.lower() for c in call.pop("catalogs")] == ["schott"]
    assert call == {
        "fno": 5.0,
        "hfov": 20.0,
        "efl": 50.0,
        "n": 2,
        "n_elements": (3, 6),
        "max_ttl": 90.0,
        "min_bfd": 10.0,
        "effort": "fast",
        "seed": 4,
        "device": "cpu",
    }


@pytest.mark.parametrize("bad", [{"maxiter": 0}, {"workers": 9}, {"kicks": -1}])
def test_bad_options_fail_before_generating(fake_protolens, bad):
    with pytest.raises(ValueError):
        explore(cooke_spec(), ExploreOptions(**bad))
    assert fake_protolens.calls == []


def test_warns_once_per_requirement(set_test_backend):
    spec = cooke_spec().require("lateral_color_um", max=50)
    with pytest.warns(UserWarning) as caught:
        explore(spec, ExploreOptions(maxiter=2), starts=perturbed())
    ours = [w for w in caught if "no optimization operand" in str(w.message)]
    assert len(ours) == 1
    assert ours[0].filename == __file__


def test_summary(set_test_backend):
    spec = cooke_spec().require("rms_wfe_waves", max=1)
    result = explore(spec, ExploreOptions(maxiter=2), starts=[triplet()])
    table = result.summary()
    assert table.index.name == "rank"
    assert list(table.columns) == [
        "source",
        "passed",
        "errors",
        "violation",
        *map(metric_label, ("efl_mm", "fno", "hfov_deg")),
        metric_label("rms_spot_um"),
        metric_label("rms_wfe_waves"),
    ]
    assert table.loc[1, metric_label("rms_spot_um")] == result.best.report[3].value


def test_passing_lenses_rank_by_margin_not_by_field(set_test_backend):
    spec = LensSpec(efl=50, fno=5, hfov=20).require("ttl_mm", max=100)
    report = spec.evaluate(triplet())
    assert report.passed
    errors, violation, spare = _rank_key(report)
    assert (errors, violation) == (0, 0.0)
    assert spare == -min(r.relative_margin for r in report if r.unit != "deg")
    assert spare < -0.1


def test_two_workers_give_the_same_result():
    be.set_backend("numpy")
    starts = perturbed()
    spec = cooke_spec().require("mtf", min=0.3, frequency=20)
    one = explore(spec, ExploreOptions(maxiter=5), starts=starts)
    two = explore(spec, ExploreOptions(maxiter=5, workers=2), starts=starts)
    assert [c.report.to_dict() for c in one] == [c.report.to_dict() for c in two]


def test_workers_need_numpy():
    be.set_backend("torch")
    with pytest.raises(ConfigurationError, match="NumPy"):
        explore(cooke_spec(), ExploreOptions(workers=2), starts=[triplet()])
