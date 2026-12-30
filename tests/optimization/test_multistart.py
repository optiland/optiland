"""Multi-start optimization."""

from __future__ import annotations

import multiprocessing
import os
import subprocess
import sys
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pytest

import optiland.backend as be
from optiland.optimization import (
    CancelToken,
    ConfigurationError,
    MultiStartOptions,
    MultiStartResult,
    MultiStartRun,
    OptimizationProblem,
    multi_start,
    perturbed_starts,
)
from optiland.samples import CementedAchromat
from tests.utils import assert_allclose

pytestmark = pytest.mark.filterwarnings("ignore")

FAST = MultiStartOptions(maxiter=8)
_F2 = 49.99  # about the focal length of the sample


def _radii(optic):
    return [float(be.to_numpy(s.geometry.radius)) for s in optic.surfaces][1:4]


def build(optic):
    """Module level, so that worker processes can import it."""
    problem = OptimizationProblem()
    problem.add_operand("f2", target=_F2, weight=1.0, input_data={"optic": optic})
    problem.add_operand(
        "rms_spot_size",
        target=0.0,
        weight=10.0,
        input_data={
            "optic": optic,
            "surface_number": -1,
            "Hx": 0.0,
            "Hy": 0.0,
            "num_rays": 3,
            "wavelength": optic.primary_wavelength,
            "distribution": "hexapolar",
        },
    )
    for surface in (1, 2, 3):
        problem.add_variable(
            optic, "radius", surface_number=surface, min_val=-500, max_val=500
        )
    return problem


def build_unless_marked(optic):
    """Fails on the start named "bad"."""
    if optic.name == "bad":
        raise ValueError("marked as bad")
    return build(optic)


def build_constrained(optic):
    """A limit on a thickness that is no variable: only some starts meet it."""
    problem = build(optic)
    problem.add_constraint(
        "center_thickness",
        max_val=12.0,
        input_data={"optic": optic, "surface_number": 1},
    )
    return problem


def build_without_variables(optic):
    problem = OptimizationProblem()
    problem.add_operand("f2", target=_F2, input_data={"optic": optic})
    return problem


def build_and_die_in_a_worker(optic):
    if multiprocessing.parent_process() is not None:
        os._exit(1)
    return build(optic)


def _poor(factor):
    optic = CementedAchromat()
    problem = build(optic)
    for variable in problem.variables:
        variable.update(float(be.to_numpy(variable.value)) * factor)
    problem.update_optics()
    return optic


def _starts():
    return [_poor(2.0), CementedAchromat(), _poor(1.4)]


class TestMultiStart:
    def test_ranked_best_first(self, set_test_backend):
        result = multi_start(_starts(), build, FAST)
        assert isinstance(result, MultiStartResult)
        assert len(result) == 3
        assert sorted(run.index for run in result) == [0, 1, 2]
        merits = [run.merit for run in result]
        assert merits == sorted(merits)
        assert result.best is result[0]
        for run in result:
            assert isinstance(run, MultiStartRun)
            assert run.merit <= run.initial_merit
            assert run.n_evals > 0
            assert run.stop_reason
            assert_allclose(
                run.merit, float(be.to_numpy(build(run.optic).sum_squared())), rtol=1e-4
            )

    def test_starts_are_not_changed(self, set_test_backend):
        starts = _starts()
        before = [_radii(optic) for optic in starts]
        result = multi_start(starts, build, FAST)
        for optic, radii in zip(starts, before, strict=True):
            assert_allclose(_radii(optic), radii)
        assert all(run.optic is not starts[run.index] for run in result)

    def test_summary_has_one_row_per_run(self, set_test_backend):
        result = multi_start(_starts(), build, FAST)
        table = result.summary()
        assert list(table.index) == [1, 2, 3]
        assert list(table["start"]) == [run.index for run in result]
        assert list(table["merit"]) == [run.merit for run in result]

    def test_a_failing_start_is_recorded_and_last(self, set_test_backend):
        bad = CementedAchromat()
        bad.name = "bad"
        result = multi_start([bad, CementedAchromat()], build_unless_marked, FAST)
        failed = result[-1]
        assert failed.index == 0
        assert failed.optic is None
        assert np.isnan(failed.merit)
        assert np.isnan(failed.initial_merit)
        assert not failed.success
        assert failed.stop_reason == "ValueError: marked as bad"
        assert result.best.index == 1

    def test_a_problem_without_variables_is_a_failed_run(self, set_test_backend):
        result = multi_start([CementedAchromat()], build_without_variables, FAST)
        assert result.best.optic is None
        assert "ConfigurationError" in result.best.stop_reason
        assert np.isfinite(result.best.initial_merit)

    def test_violated_constraints_rank_last(self, set_test_backend):
        thick = CementedAchromat()
        thick.updater.set_thickness(14.0, 1)
        poor = _poor(3.0)
        result = multi_start([thick, poor], build_constrained, FAST)
        assert [run.index for run in result] == [1, 0]
        assert result[0].merit > result[1].merit  # the case that needs the rule
        assert not result[1].success
        assert "constraints violated" in result[1].stop_reason

    def test_callback_runs_once_per_start(self, set_test_backend):
        seen = []
        result = multi_start(
            _starts(), build, FAST, callback=lambda i, n, run: seen.append((i, n, run))
        )
        assert [(i, n) for i, n, _ in seen] == [(0, 3), (1, 3), (2, 3)]
        assert {id(run) for *_, run in seen} == {id(run) for run in result}

    def test_cancel_keeps_the_finished_runs(self, set_test_backend):
        token = CancelToken()
        result = multi_start(
            _starts(),
            build,
            FAST,
            callback=lambda *_: token.cancel(),
            cancel_token=token,
        )
        assert [run.index for run in result] == [0]

    def test_cancel_before_the_first_run(self, set_test_backend):
        token = CancelToken()
        token.cancel()
        result = multi_start(_starts(), build, FAST, cancel_token=token)
        assert len(result) == 0
        with pytest.raises(IndexError, match="no runs"):
            _ = result.best

    @pytest.mark.parametrize(
        ("options", "match"),
        [
            ({"method": "nope"}, "Unknown method"),
            ({"method_options": {"nope": 1}}, "nope"),
            ({"method": "bfgs", "method_options": {"scheme": "central"}}, "scheme"),
            ({"method_options": {"scheme": "sideways"}}, "scheme"),
            ({"method_options": {"aim_policy": "nope"}}, "aim_policy"),
            ({"method_options": {"jacobian_update": "nope"}}, "jacobian_update"),
            ({"method_options": {"on_failure": "nope"}}, "on_failure"),
            (
                {
                    "method": "least_squares",
                    "method_options": {"method_choice": "nope"},
                },
                "method_choice",
            ),
            ({"maxiter": 0}, "maxiter"),
            ({"tol": 0.0}, "tol"),
            ({"workers": 0}, "workers"),
            ({"workers": 9}, "workers"),
            ({"workers": 1.5}, "workers"),
        ],
    )
    def test_invalid_options_raise_before_any_run(
        self, set_test_backend, options, match
    ):
        calls = []
        with pytest.raises(ValueError, match=match):
            multi_start(
                [CementedAchromat()],
                lambda optic: calls.append(optic),
                MultiStartOptions(**options),
            )
        assert not calls

    def test_no_starts(self, set_test_backend):
        with pytest.raises(ConfigurationError, match="starts"):
            multi_start([], build)

    def test_torch_first_order_needs_torch(self):
        be.set_backend("numpy")
        with pytest.raises(ConfigurationError, match="torch"):
            multi_start([CementedAchromat()], build, MultiStartOptions(method="adam"))


class TestParallel:
    def test_two_workers_match_one(self):
        be.set_backend("numpy")
        starts = _starts()[:2]
        seen = []
        serial = multi_start(starts, build, FAST)
        parallel = multi_start(
            starts,
            build,
            MultiStartOptions(maxiter=8, workers=2),
            callback=lambda i, n, run: seen.append((i, n)),
        )
        assert [run.index for run in parallel] == [run.index for run in serial]
        assert_allclose(
            [run.merit for run in parallel], [run.merit for run in serial]
        )
        for one, two in zip(serial, parallel, strict=True):
            assert_allclose(_radii(two.optic), _radii(one.optic))
        assert sorted(seen) == [(0, 2), (1, 2)]

    def test_cancel_drops_only_the_queued_starts(self):
        be.set_backend("numpy")
        token = CancelToken()
        result = multi_start(
            _starts(),
            build,
            MultiStartOptions(maxiter=8, workers=2),
            callback=lambda *_: token.cancel(),
            cancel_token=token,
        )
        assert sorted(run.index for run in result) == [0, 1]

    def test_unpicklable_builder(self):
        be.set_backend("numpy")
        with pytest.raises(ConfigurationError, match="picklable"):
            multi_start(
                _starts(), lambda optic: build(optic), MultiStartOptions(workers=2)
            )

    def test_builder_of_an_interactive_main(self):
        script = textwrap.dedent(
            """
            from optiland.optimization import MultiStartOptions, multi_start
            from optiland.samples import CementedAchromat

            def build(optic):
                raise AssertionError("must not run")

            multi_start([CementedAchromat()], build, MultiStartOptions(workers=2))
            """
        )
        done = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        )
        assert done.returncode != 0
        assert "ConfigurationError: workers > 1 cannot use" in done.stderr
        assert "BrokenProcessPool" not in done.stderr

    def test_a_dead_worker_is_a_configuration_error(self):
        be.set_backend("numpy")
        with pytest.raises(ConfigurationError, match="worker process died"):
            multi_start(
                _starts(), build_and_die_in_a_worker, MultiStartOptions(workers=2)
            )

    def test_needs_numpy(self):
        pytest.importorskip("torch")
        be.set_backend("torch")
        try:
            with pytest.raises(ConfigurationError, match="NumPy"):
                multi_start(_starts(), build, MultiStartOptions(workers=2))
        finally:
            be.set_backend("numpy")


class TestPerturbedStarts:
    def test_first_is_an_unperturbed_copy(self, set_test_backend):
        optic = CementedAchromat()
        starts = perturbed_starts(optic, build, 3, seed=1)
        assert len(starts) == 3
        assert all(start is not optic for start in starts)
        assert_allclose(_radii(starts[0]), _radii(optic))
        assert_allclose(_radii(optic), _radii(CementedAchromat()))
        for start in starts[1:]:
            assert not np.allclose(_radii(start), _radii(optic))

    def test_start_i_depends_only_on_the_seed_and_i(self, set_test_backend):
        few = perturbed_starts(CementedAchromat(), build, 2, seed=4)
        many = perturbed_starts(CementedAchromat(), build, 4, seed=4)
        other = perturbed_starts(CementedAchromat(), build, 2, seed=5)
        assert_allclose(_radii(few[1]), _radii(many[1]))
        assert not np.allclose(_radii(many[1]), _radii(many[2]))
        assert not np.allclose(_radii(few[1]), _radii(other[1]))

    def test_kicks_stay_within_spread_of_the_bounds(self, set_test_backend):
        optic = CementedAchromat()
        lower, upper = build(optic).variables[0].bounds
        limit = 0.05 * float(be.to_numpy(upper - lower))
        values = [float(be.to_numpy(v.value)) for v in build(optic).variables]
        for start in perturbed_starts(optic, build, 4, spread=0.05, seed=0)[1:]:
            kicked = [float(be.to_numpy(v.value)) for v in build(start).variables]
            assert np.all(np.abs(np.subtract(kicked, values)) <= limit + 1e-6)

    def test_no_finite_kick_raises(self, set_test_backend):
        def never_finite(optic):
            problem = build(optic)
            problem.sum_squared = lambda: be.array(float("nan"))
            return problem

        with pytest.raises(ConfigurationError, match="start 1"):
            perturbed_starts(CementedAchromat(), never_finite, 2, seed=0)

    @pytest.mark.parametrize(("n", "spread"), [(0, 0.1), (2, 0.0), (2, -1.0)])
    def test_invalid_arguments(self, set_test_backend, n, spread):
        with pytest.raises(ConfigurationError):
            perturbed_starts(CementedAchromat(), build, n, spread=spread)

    def test_needs_variables(self, set_test_backend):
        with pytest.raises(ConfigurationError, match="no variables"):
            perturbed_starts(CementedAchromat(), build_without_variables, 2)


class TestApply:
    def test_writes_the_run_into_the_users_optic(self, set_test_backend):
        optic = _poor(2.0)
        problem = build(optic)
        result = multi_start([optic, CementedAchromat()], build, FAST)
        result.apply(problem)
        assert_allclose(_radii(optic), _radii(result[0].optic), rtol=1e-5)
        assert_allclose(
            float(be.to_numpy(problem.sum_squared())), result[0].merit, rtol=1e-4
        )
        result.apply(problem, rank=2)
        assert_allclose(_radii(optic), _radii(result[1].optic), rtol=1e-5)

    def test_rejects_bad_input_and_leaves_the_optic(self, set_test_backend):
        bad = CementedAchromat()
        bad.name = "bad"
        result = multi_start([CementedAchromat(), bad], build_unless_marked, FAST)
        optic = _poor(2.0)
        before = _radii(optic)
        problem = build(optic)
        for rank, match in ((0, "rank"), (3, "rank"), (2, "failed")):
            with pytest.raises(ValueError, match=match):
                result.apply(problem, rank=rank)
        problem.add_variable(optic, "conic", surface_number=1)
        with pytest.raises(ValueError, match="variables"):
            result.apply(problem)
        other = OptimizationProblem()
        for surface in (1, 2, 3):
            other.add_variable(optic, "conic", surface_number=surface)
        with pytest.raises(ValueError, match="variables"):
            result.apply(other)
        assert_allclose(_radii(optic), before)


def test_view_returns_a_figure(set_test_backend):
    bad = CementedAchromat()
    bad.name = "bad"
    result = multi_start([CementedAchromat(), bad], build_unless_marked, FAST)
    fig, ax = result.view(show=False)
    try:
        assert ax.figure is fig
        assert_allclose(ax.lines[-1].get_ydata()[0], result[0].merit)
    finally:
        plt.close(fig)
