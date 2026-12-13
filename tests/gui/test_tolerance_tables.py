"""Grade tables, targets and the bulk merge rules."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QSettings

from optiland.samples.objectives import CookeTriplet
from optiland.tolerancing import Tolerancing
from optiland_gui.services import tolerance_tables as tables
from optiland_gui.services.tolerancing_model import ToleranceRow, ToleranceSetup


def row(uid, number=1, limit=0.1, kind="thickness", source="manual", **kwargs):
    return ToleranceRow(
        uid,
        kind,
        {"surface_number": number},
        -limit,
        limit,
        source=source,
        **kwargs,
    )


def test_example_tables_match_the_cited_chart():
    examples = {t.name: t for t in tables.load_example_tables()}
    assert list(examples) == [
        "Commercial (example)",
        "Precision (example)",
        "High precision (example)",
    ]
    columns = [
        (5, 2, 0.15, 0.001, 0.8),
        (3, 0.5, 0.05, 0.0005, 0.5),
        (1, 0.1, 0.02, None, None),
    ]
    for table, (fringes, irregularity, thickness, index, abbe) in zip(
        examples.values(), columns, strict=True
    ):
        assert table.builtin
        assert table.source["url"].startswith("https://www.optimaxsi.com/")
        assert table.source["accessed"] == "2026-12-13"
        assert "replace with your vendor's values" in table.banner
        values = table.values
        assert values["fringes"] == fringes
        assert values["irregularity"] == irregularity
        assert values["thickness"] == thickness
        assert values.get("index") == index
        assert values.get("abbe", {}).get("limit") == abbe


def test_examples_expand_on_the_core_and_scale_percentages():
    optic = CookeTriplet()
    for table in tables.load_example_tables():
        core, percents = tables.prepare_table(table.values)
        added = Tolerancing(optic).add_default_tolerances(core)
        assert added
    core, percents = tables.prepare_table({"abbe": {"limit": 1, "display_unit": "pct"}})
    assert percents == {"abbe": (-1.0, 1.0)}
    nominal = tables.nominal_value(optic, "abbe", {"surface_number": 1})
    rows, skipped = tables.scale_percent_rows(
        [row("a", 1, 1.0, "abbe")], optic, percents
    )
    assert not skipped
    assert rows[0].plus == pytest.approx(nominal / 100)
    assert rows[0].minus == pytest.approx(-nominal / 100)
    flat = [row("b", 99, 1.0, "abbe")]
    rows, skipped = tables.scale_percent_rows(flat, optic, percents)
    assert rows == [] and len(skipped) == 1


def test_targets_and_row_errors():
    optic = CookeTriplet()
    assert tables.elements(optic) == [(1, 2), (3, 4), (5, 6)]
    radius = [t for _, t in tables.valid_targets(optic, "radius")]
    assert {t["surface_number"] for t in radius} == {1, 2, 3, 4, 5, 6}
    glass = [t["surface_number"] for _, t in tables.valid_targets(optic, "index")]
    assert glass == [1, 3, 5]
    assert len(tables.valid_targets(optic, "element_tilt")) == 6
    assert tables.row_error(optic, row("a")) is None
    assert "exceeds" in tables.row_error(
        optic, ToleranceRow("b", "thickness", {"surface_number": 1}, 0.1, -0.1)
    )
    assert "zero" in tables.row_error(optic, row("c", limit=0))
    assert "air" in tables.row_error(optic, row("d", 2, kind="index"))
    image = optic.surfaces.num_surfaces - 1
    assert tables.row_error(optic, row("e", image, kind="radius"))
    gap = ToleranceRow("f", "element_roll", {"first": 2, "last": 3}, -1, 1)
    assert "no glass" in tables.row_error(optic, gap)


def test_merge_buckets_and_apply():
    existing = [
        row("manual", 1, 0.1),
        row("table", 2, 0.1, source="table", source_name="A"),
        row("edited", 3, 0.1, source="table", source_name="A", edited=True),
        row("same", 4, 0.1),
        row("gone", 5, 0.1, source="table", source_name="A"),
    ]
    incoming = [
        row(f"new{n}", n, limit, source="table", source_name="A")
        for n, limit in ((1, 0.2), (2, 0.2), (3, 0.2), (4, 0.1), (6, 0.2))
    ]
    entries = tables.compute_merge(existing, incoming)
    assert [e.bucket for e in entries] == [
        "conflict",
        "update",
        "conflict",
        "unchanged",
        "add",
    ]
    assert not any(e.take_incoming for e in entries)  # keep mine by default
    missing = tables.rows_missing_from(existing, entries, "table", "A")
    assert [r.uid for r in missing] == ["gone"]

    setup = ToleranceSetup(
        rows=[
            row(
                r.uid,
                r.target["surface_number"],
                r.plus,
                source=r.source,
                source_name=r.source_name,
                edited=r.edited,
            )
            for r in existing
        ]
    )
    entries = tables.compute_merge(setup.rows, incoming)
    entries[2].take_incoming = True
    tables.apply_merge(setup, entries, "table", "A", remove_missing=True)
    result = {r.uid: r for r in setup.rows}
    assert set(result) == {"manual", "table", "edited", "same", "new6"}
    assert result["manual"].plus == 0.1
    assert result["table"].plus == 0.2
    assert result["edited"].plus == 0.2 and not result["edited"].edited


def test_user_tables_round_trip(tmp_path):
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    mine = tables.GradeTable("Mine", {"thickness": 0.1})
    tables.save_user_tables(settings, [mine])
    assert tables.load_user_tables(settings) == [mine]
    settings.setValue(tables.USER_TABLES_KEY, "not json")
    assert tables.load_user_tables(settings) == []
    for bad in (
        {},
        {"name": "x", "values": {"nope": 1}},
        {"name": "x", "values": {"thickness": {"minus": -1}}},
    ):
        with pytest.raises(ValueError):
            tables.parse_table(bad)
