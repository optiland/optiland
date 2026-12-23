"""Tests of the GUI tolerancing model."""

from __future__ import annotations

import json

import pytest

from optiland.samples.objectives import CookeTriplet
from optiland_gui.services.tolerancing_model import (
    Compensator,
    Criterion,
    MonteCarloSettings,
    ToleranceRow,
    ToleranceSetup,
    build_tolerancing,
    validate_row,
)


def _row(uid, kind="thickness", target=None, minus=-0.05, plus=0.05, **kwargs):
    return ToleranceRow(
        uid, kind, target or {"surface_number": 1}, minus, plus, **kwargs
    )


def _setup():
    return ToleranceSetup(
        rows=[
            _row("a"),
            _row("b", "element_tilt", {"first": 3, "last": 4, "axis": "x"}),
            _row("c", "thickness", {"surface_number": 5, "adjust": 6}),
        ],
        criteria=[Criterion("k", "f2", {}, limit_op="<=", limit=51.0)],
        compensators=[Compensator("m", "thickness", {"surface_number": 6})],
        mc=MonteCarloSettings(trials=20, seed=3),
    )


def test_round_trip():
    setup = _setup()
    data = json.loads(json.dumps(setup.to_dict()))
    restored = ToleranceSetup.from_dict(data)
    assert restored == setup
    assert restored.load_warnings == []


def test_from_dict_drops_bad_entries_and_ignores_unknown_keys():
    data = _setup().to_dict()
    data["unknown"] = 1
    data["rows"][0]["unknown"] = 1
    data["rows"].append({"uid": "x"})
    data["rows"].append({**data["rows"][0], "minus": "abc"})
    data["mc"] = "bad"
    restored = ToleranceSetup.from_dict(data)
    assert [r.uid for r in restored.rows] == ["a", "b", "c"]
    assert len(restored.load_warnings) == 3
    assert restored.mc == MonteCarloSettings()


def test_from_dict_rejects_non_mapping():
    with pytest.raises(ValueError):
        ToleranceSetup.from_dict([])


def test_remap_insert_shifts_rows():
    setup = _setup()
    mapping = {k: k + 1 for k in range(1, 8)}
    assert setup.remap_surfaces(mapping) == []
    assert setup.rows[0].target == {"surface_number": 2}
    assert setup.rows[1].target == {"first": 4, "last": 5, "axis": "x"}
    assert setup.rows[2].target == {"surface_number": 6, "adjust": 7}
    assert setup.compensators[0].kwargs == {"surface_number": 7}


def test_remap_delete_removes_rows_and_compensators():
    setup = _setup()
    removed = setup.remap_surfaces({1: None, 2: 1, 3: 2, 4: 3, 5: 4, 6: None})
    assert [r.uid for r in removed] == ["a"]
    assert setup.rows[0].target == {"first": 2, "last": 3, "axis": "x"}
    assert setup.rows[1].target == {"surface_number": 4}
    assert setup.compensators == []


def test_remap_removes_collapsed_element():
    setup = _setup()
    removed = setup.remap_surfaces({3: None, 4: None})
    assert [r.uid for r in removed] == ["b"]


def test_fingerprint_tracks_numerics_only():
    setup = _setup()
    start = setup.fingerprint()
    setup.criteria[0].label = "EFL"
    setup.criteria[0].limit = 99.0
    setup.mc.workers = 2
    setup.rows[0].source = "table"
    assert setup.fingerprint() == start
    setup.rows[0].plus = 0.06
    assert setup.fingerprint() != start


def test_build_maps_uids_and_reports_invalid_rows():
    optic = CookeTriplet()
    setup = _setup()
    setup.rows.append(_row("zero", minus=0.0, plus=0.0))
    setup.rows.append(_row("off", enabled=False))
    result = build_tolerancing(optic, setup)
    assert result.row_uids == ["a", "b", "c"]
    assert result.criterion_uids == ["k"]
    assert [uid for uid, _ in result.invalid] == ["zero"]
    assert len(result.tolerancing.perturbations) == 3
    assert result.tolerancing.quick_focus is not None
    assert result.tolerancing.compensator.has_variables


def test_build_resolves_primary_wavelength():
    optic = CookeTriplet()
    setup = ToleranceSetup(
        criteria=[
            Criterion(
                "s",
                "rms_spot_size",
                {
                    "surface_number": -1,
                    "Hx": 0.0,
                    "Hy": 0.0,
                    "num_rays": 3,
                    "wavelength": "primary",
                    "distribution": "hexapolar",
                },
            )
        ]
    )
    result = build_tolerancing(optic, setup)
    assert result.tolerancing.evaluate()[0] > 0


def test_validate_row():
    optic = CookeTriplet()
    assert validate_row(optic, _row("a")) is None
    assert validate_row(optic, _row("a", minus=0.1, plus=-0.1))
    assert validate_row(optic, _row("a", "nope"))
    assert optic.surfaces[1].thickness == CookeTriplet().surfaces[1].thickness
