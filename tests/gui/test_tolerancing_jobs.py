"""Tolerancing worker handlers, run in process."""

from __future__ import annotations

import pytest

from optiland.iso10110 import DrawingSpec
from optiland.optic import Optic
from optiland.tolerancing.monte_carlo import MonteCarlo
from optiland_gui.services import tolerancing_jobs
from optiland_gui.services.job_records import CalculationCancelled, OpticSnapshot
from optiland_gui.services.tolerancing_model import build_tolerancing
from tests.gui.tolerancing_fixtures import Recorder, setup, singlet
from tests.utils import assert_allclose


def run(handler, parameters, optic=None, recorder=None):
    recorder = recorder or Recorder()
    snapshot = OpticSnapshot.capture(optic or singlet())
    result = handler(snapshot, parameters, recorder, recorder.cancelled)
    return result, recorder


def test_monte_carlo_equals_core_run_and_streams_every_trial(set_test_backend):
    problem = setup()
    result, recorder = run(tolerancing_jobs.monte_carlo, {"setup": problem.to_dict()})

    built = build_tolerancing(singlet(), problem)
    core = MonteCarlo(built.tolerancing)
    core.run(12, seed=7)
    frame = core.get_results()
    assert result["complete"] and result["seed"] == 7 and result["n_failed"] == 0
    assert [r["index"] for r in result["records"]] == list(range(12))
    for name, uid in zip(core.operand_names, built.criterion_uids, strict=True):
        assert_allclose(
            [r["criteria"][uid] for r in result["records"]], frame[name].to_numpy()
        )
    assert set(result["records"][0]["perturbations"]) == {"r1", "t1", "r1b"}
    assert set(result["records"][0]["compensators"]) == {"quick_focus"}
    assert recorder.rows() == result["records"]
    assert recorder.messages[1]["details"]["meta"]["seed"] == 7
    assert set(result["nominal"]) == {"efl", "spot"}


def test_monte_carlo_draws_and_returns_a_seed():
    problem = setup(trials=10, seed=None)
    first, _ = run(tolerancing_jobs.monte_carlo, {"setup": problem.to_dict()})
    problem.mc.seed = first["seed"]
    again, _ = run(tolerancing_jobs.monte_carlo, {"setup": problem.to_dict()})
    assert again["records"] == first["records"]


@pytest.mark.parametrize("workers", [1, 2])
def test_reproduced_trial_matches_its_row(workers, monkeypatch):
    monkeypatch.setattr(tolerancing_jobs.os, "cpu_count", lambda: 3)
    problem = setup(trials=10, workers=workers)
    result, _ = run(tolerancing_jobs.monte_carlo, {"setup": problem.to_dict()})
    assert result["workers"] == workers and result["complete"], result["error"]

    record = result["records"][6]
    trial, _ = run(
        tolerancing_jobs.reproduce,
        {"setup": problem.to_dict(), "index": 6, "seed": 7, "total": 10},
    )
    assert trial["criteria"] == pytest.approx(record["criteria"], rel=1e-9)
    assert trial["compensators"] == pytest.approx(record["compensators"], rel=1e-9)
    rebuilt = Optic.from_dict(trial["optic"])
    assert_allclose(
        rebuilt.surfaces[1].geometry.radius,
        50.0 + record["perturbations"]["r1b"],
    )


def test_optimizer_compensator_values_are_keyed_by_uid():
    from optiland_gui.services.tolerancing_model import Compensator

    problem = setup(trials=10)
    problem.quick_focus = False
    problem.compensators = [Compensator("c1", "thickness", {"surface_number": 2})]
    result, _ = run(tolerancing_jobs.monte_carlo, {"setup": problem.to_dict()})
    assert set(result["records"][0]["compensators"]) == {"c1"}
    assert result["meta"]["compensators"][0]["key"] == "c1"


def test_monte_carlo_keeps_finished_trials_when_a_trial_raises(monkeypatch):
    from optiland.tolerancing.core import Tolerancing

    original = Tolerancing.apply_compensators
    calls = []

    def failing(self):
        calls.append(None)
        if len(calls) > 4:
            raise RuntimeError("compensator broke")
        return original(self)

    monkeypatch.setattr(Tolerancing, "apply_compensators", failing)
    result, _ = run(tolerancing_jobs.monte_carlo, {"setup": setup().to_dict()})
    assert not result["complete"]
    assert result["error"] == "compensator broke"
    # the nominal evaluation used the first of the four good calls
    assert len(result["records"]) == 3


def test_monte_carlo_cancel_propagates():
    recorder = Recorder()

    def progress(stage, completed=None, total=None, *, details=None):
        if details and "meta" in details:
            recorder.cancelled.set()

    with pytest.raises(CalculationCancelled):
        tolerancing_jobs.monte_carlo(
            OpticSnapshot.capture(singlet()),
            {"setup": setup().to_dict()},
            progress,
            recorder.cancelled,
        )


def test_sensitivity_batches_beyond_the_core_limits(set_test_backend):
    from optiland_gui.services.tolerancing_model import Criterion, ToleranceRow

    problem = setup()
    problem.rows += [
        ToleranceRow(f"x{i}", "thickness", {"surface_number": 1}, -0.01, 0.01 + i / 100)
        for i in range(5)
    ]
    problem.criteria += [Criterion(f"f{i}", "f2", {}, f"EFL {i}") for i in range(5)]
    assert len(problem.rows) == 8 and len(problem.criteria) == 7
    result, recorder = run(tolerancing_jobs.sensitivity, {"setup": problem.to_dict()})
    rows = result["rows"]
    assert len(rows) == 16
    assert [(r["uid"], r["side"]) for r in rows[:2]] == [
        ("r1", "minus"),
        ("r1", "plus"),
    ]
    assert_allclose(rows[1]["value"], 0.5)
    assert all(len(r["criteria"]) == 7 for r in rows)
    assert recorder.messages[-1]["completed"] == recorder.messages[-1]["total"] == 32
    assert recorder.rows() == rows
    assert result["seconds_per_trial"] > 0

    # RSS over all batches equals the definition over all rows
    for uid, nominal in result["nominal"].items():
        worst = {}
        for row in rows:
            change = abs(row["criteria"][uid] - nominal)
            worst[row["uid"]] = max(worst.get(row["uid"], 0.0), change)
        assert_allclose(result["rss"][uid], sum(v**2 for v in worst.values()) ** 0.5)

    # a row of a later batch equals the unbatched problem
    for row in (rows[1], rows[-1]):
        trial, _ = run(
            tolerancing_jobs.reproduce,
            {"setup": problem.to_dict(), "row_uid": row["uid"], "side": row["side"]},
        )
        assert trial["criteria"] == pytest.approx(row["criteria"], rel=1e-9)


def test_sensitivity_compensates_against_every_criterion_batch():
    from optiland_gui.services.tolerancing_model import Compensator, Criterion

    problem = setup()
    problem.quick_focus = False
    problem.compensators = [Compensator("c1", "thickness", {"surface_number": 2})]
    # only the last criterion batch holds the spot, which drives compensation
    problem.criteria = [
        Criterion(f"f{i}", "f2", {}, f"EFL {i}") for i in range(6)
    ] + problem.criteria[1:]
    result, _ = run(tolerancing_jobs.sensitivity, {"setup": problem.to_dict()})
    row = result["rows"][0]
    trial, _ = run(
        tolerancing_jobs.reproduce,
        {"setup": problem.to_dict(), "row_uid": row["uid"], "side": row["side"]},
    )
    assert trial["compensators"] == pytest.approx(row["compensators"], rel=1e-9)
    assert trial["criteria"] == pytest.approx(row["criteria"], rel=1e-9)


def test_inverse_returns_limits_per_row():
    problem = setup()
    result, recorder = run(tolerancing_jobs.inverse, {"setup": problem.to_dict()})
    limit = result["limits"]["t1"]
    assert limit["minus"] < 0 < limit["plus"]
    assert limit["capped_plus"] or limit["limiting_plus"] == "efl"
    assert any(m["stage"] == "Searching limits" for m in recorder.messages)


def test_inverse_reports_ray_failure(monkeypatch):
    monkeypatch.setattr(
        tolerancing_jobs.InverseSensitivity,
        "_search",
        lambda *args: (0.5, "ray failure", False),
    )
    result, _ = run(tolerancing_jobs.inverse, {"setup": setup().to_dict()})
    limit = result["limits"]["t1"]
    assert limit["plus"] == 0.5
    assert limit["limiting_plus"] == "ray failure"


def test_expand_table_places_values_in_core_units():
    table = {
        "name": "Test",
        "values": {
            "radius": {"limit": 0.5},
            "thickness": 0.05,
            "surface_tilt": {"limit": 0.02, "display_unit": "arcmin"},
            "fringes": 2,
            "nonsense": 1,
        },
    }
    result, _ = run(
        tolerancing_jobs.expand_table, {"table": table, "test_wavelength": 0.6328}
    )
    by_type: dict = {}
    for row in result["rows"]:
        by_type.setdefault(row["type"], []).append(row)
    assert [r["plus"] for r in by_type["radius"]] == pytest.approx([0.5, 0.5])
    assert by_type["thickness"][0]["target"] == {"surface_number": 1}
    assert len(by_type["surface_tilt"]) == 4
    assert by_type["fringes"][0]["target"]["test_wavelength"] == 0.6328
    assert result["skipped"][0].startswith("nonsense:")


def test_drawing_import_reads_rows_and_lists_skips(tmp_path):
    optic = singlet()
    drawing = DrawingSpec(optic)
    drawing.set_surface(1, r_tolerance=0.2, sag_tolerance=3)
    path = tmp_path / "lens.yaml"
    drawing.save_yaml(path)
    broken = tmp_path / "broken.yaml"
    broken.write_text("[", encoding="utf-8")

    result, _ = run(
        tolerancing_jobs.drawing_import,
        {"paths": [str(path), str(broken)]},
        optic=optic,
    )
    assert {r["type"] for r in result["rows"]} == {"radius", "fringes"}
    assert {r["source_name"] for r in result["rows"]} == {"lens.yaml"}
    assert result["skipped"][0].startswith("broken.yaml:")
