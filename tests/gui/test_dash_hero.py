"""Dash hero strip: formatting, change semantics, baseline, health checks, reflow."""

from __future__ import annotations

import copy
import threading

import pytest
from PySide6.QtCore import QCoreApplication, QEvent

from optiland.samples.objectives import CookeTriplet
from optiland_gui.dash_panel import HERO_SPECS, DashPanel
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.services import dash_tasks
from optiland_gui.services.job_records import OpticSnapshot
from optiland_gui.widgets.metric_tile import (
    MetricSpec,
    MetricTile,
    ReflowGrid,
    delta_info,
    format_value,
)
from tests.gui.test_calculation_jobs import wait_for


def run_dash(optic):
    return dash_tasks.prepare_dash(
        OpticSnapshot.capture(optic),
        {"operands": [], "operand_metadata": {}},
        lambda *args, **kwargs: None,
        threading.Event(),
    )


def health(optic) -> dict[str, dict]:
    return {c["key"]: c for c in dash_tasks.health_summary(optic)}


# ----------------------------------------------------------------------
# Value formatting and change semantics
# ----------------------------------------------------------------------
def test_format_value():
    assert format_value(None) == "—"
    assert format_value(float("nan")) == "—"
    assert format_value(49.99978, 2) == "50.00"
    assert format_value(0.76511, 3) == "0.765"
    assert format_value(0.0, 2) == "0.00"
    assert format_value(12345.678, 2) == "12,346"
    assert "e" in format_value(2.5e7, 2)
    assert "e" in format_value(1e-6, 2)


@pytest.mark.parametrize(
    ("better", "value", "baseline", "verdict", "arrow"),
    [
        ("lower", 9.0, 10.0, "good", "▼"),  # RMS spot shrinks: good
        ("lower", 11.0, 10.0, "bad", "▲"),
        ("higher", 0.8, 0.7, "good", "▲"),  # MTF rises: good
        ("higher", 0.6, 0.7, "bad", "▼"),  # MTF falls: bad, despite ▼ being "down"
        (None, 55.0, 50.0, "neutral", "▲"),  # EFL: a spec, neither good nor bad
        (None, 45.0, 50.0, "neutral", "▼"),
    ],
)
def test_delta_follows_better_direction_not_sign(
    better, value, baseline, verdict, arrow
):
    delta = delta_info(value, baseline, better)
    assert delta.verdict == verdict
    assert delta.arrow == arrow
    assert delta.text.startswith(arrow)


def test_delta_percent_and_flat():
    delta = delta_info(55.0, 50.0, "lower")
    assert delta.pct == pytest.approx(10.0)
    assert delta.text == "▲ 10.0%"
    same = delta_info(50.0, 50.0, "lower")
    assert same.verdict == "flat" and same.arrow == "•"
    tiny = delta_info(50.0 * (1 + 1e-5), 50.0, "higher")
    assert tiny.verdict == "flat"
    assert delta_info(None, 1.0) is None and delta_info(1.0, None) is None
    assert delta_info(float("inf"), 1.0) is None
    from_zero = delta_info(2.0, 0.0, "lower")
    assert from_zero.pct is None and from_zero.verdict == "bad"
    assert delta_info(0.0, 0.0, "lower").verdict == "flat"
    assert delta_info(1500.0, 1.0, "lower").text == "▲ >999%"


def test_hero_spec_semantics():
    better = {spec.key: spec.better for spec in HERO_SPECS}
    assert better["rms_axis"] == better["rms_edge"] == "lower"
    assert better["mtf"] == "higher" and better["ttl"] == "lower"
    assert better["efl"] is None and better["fno"] is None


# ----------------------------------------------------------------------
# Tile: counting animation
# ----------------------------------------------------------------------
def test_tile_counts_to_new_value(qapp):
    tile = MetricTile(MetricSpec("efl", "EFL", "mm", 2))
    tile.resize(200, 100)
    tile.show()
    tile.update_metric(50.0, 50.0, [50.0], animate=False)
    assert tile.text() == "50.00" and not tile.animating
    tile.update_metric(60.0, 50.0, [50.0, 60.0])
    assert tile.animating and tile.target_text == "60.00"
    assert tile.chip.text() == "▲ 20.0%"
    tile.finish_animation()
    assert tile.text() == "60.00" and tile.displayed == 60.0
    tile.update_metric(None, 50.0, [], animate=False)
    assert tile.text() == "—" and tile.chip.text() == ""
    tile.close()


def test_tile_does_not_animate_when_hidden_or_unchanged(qapp):
    tile = MetricTile(MetricSpec("efl", "EFL", "mm", 2))
    tile.update_metric(50.0, 50.0, [], animate=False)
    tile.update_metric(60.0, 50.0, [])  # hidden: set at once
    assert not tile.animating and tile.text() == "60.00"
    tile.show()
    tile.update_metric(60.001, 50.0, [])  # below display resolution
    assert not tile.animating
    tile.close()


def test_reflow_grid_columns(qapp):
    grid = ReflowGrid(min_cell=150, allowed=(2, 4, 8), spacing=10)
    assert grid.columns_for(1400) == 8
    assert grid.columns_for(1000) == 4
    assert grid.columns_for(700) == 4
    assert grid.columns_for(330) == 2
    assert grid.columns_for(100) == 2
    chips = ReflowGrid(min_cell=125, max_columns=5)
    assert [chips.columns_for(w) for w in (100, 400, 700, 2000)] == [1, 3, 5, 5]


# ----------------------------------------------------------------------
# Worker-side numbers
# ----------------------------------------------------------------------
def test_hero_summary_matches_sections(set_test_backend):
    result = run_dash(CookeTriplet())
    assert result["errors"] == {}
    hero = result["hero"]
    first = result["first_order"]
    assert hero["efl"] == first["efl"] and hero["bfl"] == first["bfl"]
    assert hero["rms_axis"] == result["spot"]["fields"][0]["rms"]
    assert hero["rms_edge"] == result["spot"]["fields"][-1]["rms"]
    assert 0.0 < hero["mtf"] < 1.0


def test_hero_survives_a_failed_section(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(dash_tasks, "spot_summary", broken)
    hero = run_dash(CookeTriplet())["hero"]
    assert hero["rms_axis"] is None and hero["efl"] > 0 and hero["mtf"] is not None


def test_health_all_green_for_cooke_triplet(set_test_backend):
    checks = health(CookeTriplet())
    assert set(checks) == {"vignetting", "rays", "thickness", "edge", "glass"}
    assert all(c["level"] == "ok" for c in checks.values())


def test_health_flags_negative_thickness(set_test_backend):
    optic = CookeTriplet()
    optic.set_thickness(-1.0, 1)
    optic.updater.update()
    check = health(optic)["thickness"]
    assert check["level"] == "bad" and "1→2" in check["detail"]


def test_health_flags_thin_edge(set_test_backend):
    optic = CookeTriplet()
    optic.set_thickness(0.05, 1)  # a very thin first element
    optic.updater.update()
    edge = health(optic)["edge"]
    assert edge["level"] in {"warn", "bad"} and "1→2" in edge["detail"]


def test_health_flags_glass_outside_data_range(set_test_backend):
    optic = CookeTriplet()
    optic.add_wavelength(value=8.0)
    check = health(optic)["glass"]
    assert check["level"] == "bad" and "8" in check["detail"]


def test_health_flags_clipped_rays(set_test_backend):
    optic = CookeTriplet()
    optic.surfaces.surfaces[2].aperture = None
    from optiland.physical_apertures import RadialAperture

    optic.surfaces.surfaces[2].aperture = RadialAperture(r_max=2.0)
    optic.updater.update()
    check = health(optic)["vignetting"]
    assert check["level"] in {"warn", "bad"} and "blocked" in check["detail"]


def test_thickness_checks_skipped_for_mirror_systems(set_test_backend):
    from optiland.samples.telescopes import HubbleTelescope

    checks = health(HubbleTelescope())
    assert "thickness" not in checks and "edge" not in checks


# ----------------------------------------------------------------------
# Panel: baseline, history, health chips, off-thread work
# ----------------------------------------------------------------------
@pytest.fixture
def dash(qapp):
    connector = OptilandConnector()
    connector.load_optic_from_object(CookeTriplet())
    panel = DashPanel(connector)
    panel.resize(1400, 900)
    yield panel
    panel.hide()
    panel.deleteLater()
    connector.calculation_jobs.shutdown()
    wait_for(qapp, lambda: connector.calculation_jobs._process is None)
    connector.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture(scope="module")
def cooke_result():
    return run_dash(CookeTriplet())


def edited(result, **changes):
    data = copy.deepcopy(result)
    data["hero"].update(changes)
    return data


def test_baseline_is_first_result_and_deltas_follow(qapp, dash, cooke_result):
    dash.present(cooke_result)
    rms = dash.tiles["rms_axis"]
    assert dash.baseline["rms_axis"] == cooke_result["hero"]["rms_axis"]
    assert rms.chip.delta.verdict == "flat"
    worse = cooke_result["hero"]["rms_axis"] * 1.5
    dash.present(edited(cooke_result, rms_axis=worse))
    assert rms.chip.delta.verdict == "bad" and rms.chip.text() == "▲ 50.0%"
    assert dash.baseline["rms_axis"] == cooke_result["hero"]["rms_axis"]
    better = cooke_result["hero"]["mtf"] * 1.2
    dash.present(edited(cooke_result, mtf=better))
    assert dash.tiles["mtf"].chip.delta.verdict == "good"
    assert dash.tiles["efl"].chip.delta.verdict == "flat"
    dash.present(edited(cooke_result, efl=cooke_result["hero"]["efl"] * 1.1))
    assert dash.tiles["efl"].chip.delta.verdict == "neutral"


def test_history_records_changes_only_and_is_bounded(qapp, dash, cooke_result):
    dash.present(cooke_result)
    dash.present(cooke_result)  # identical: no new sample
    assert dash.history["efl"] == [cooke_result["hero"]["efl"]]
    for step in range(60):
        dash.present(edited(cooke_result, efl=50.0 + step))
    series = dash.history["efl"]
    assert len(series) == 40 and series[-1] == 109.0
    assert dash.tiles["efl"].spark.values == series


def test_reset_baseline_flattens_deltas(qapp, dash, cooke_result):
    dash.present(cooke_result)
    dash.present(edited(cooke_result, ttl=cooke_result["hero"]["ttl"] * 2))
    tile = dash.tiles["ttl"]
    assert tile.chip.delta.verdict == "bad"
    dash.reset_baseline()
    assert tile.chip.delta.verdict == "flat"
    assert dash.baseline["ttl"] == cooke_result["hero"]["ttl"] * 2
    dash.present(edited(cooke_result, ttl=cooke_result["hero"]["ttl"]))
    assert tile.chip.delta.verdict == "good"  # track shrank vs the new baseline


def test_opening_a_document_resets_baseline_and_history(qapp, dash, cooke_result):
    dash.present(cooke_result)
    dash.present(edited(cooke_result, efl=99.0))
    dash._on_optic_loaded()
    dash.present(edited(cooke_result, efl=75.0))
    assert dash.baseline["efl"] == 75.0
    assert dash.history["efl"] == [75.0]
    assert dash.tiles["efl"].chip.delta.verdict == "flat"


def test_health_chips_show_only_applicable_checks(qapp, dash, cooke_result):
    dash.show()
    dash.present(cooke_result)
    assert all(not dash.chips[k].isHidden() for k in dash.chips)
    assert all(chip.level == "ok" for chip in dash.chips.values())
    data = copy.deepcopy(cooke_result)
    data["health"] = [
        {"key": "edge", "label": "Thin edge", "level": "warn", "detail": "0.2 mm"},
    ]
    dash.present(data)
    assert dash.chips["edge"].level == "warn"
    assert dash.chips["edge"].toolTip() == "0.2 mm"
    assert dash.chips["vignetting"].isHidden()
    assert dash.health.items == [dash.chips["edge"]]
    dash.present({**data, "health": None})
    assert not dash.health.isVisible()


def test_hero_and_health_are_computed_off_the_main_thread(qapp, dash, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("calculated on the Qt main thread")

    for name in ("hero_summary", "health_summary"):
        monkeypatch.setattr(dash_tasks, name, forbidden)
    dash.show()
    dash.refresh(immediate=True)
    assert dash.state == "loading"
    wait_for(qapp, lambda: dash.state == "ready", timeout=60)
    assert dash.last_result["errors"] == {}
    optic = dash.connector.get_optic()
    assert dash.tiles["efl"].target_text == f"{float(optic.paraxial.f2()):.2f}"
    assert dash.tiles["mtf"].value is not None
    assert not dash.chips["vignetting"].isHidden()


def test_first_load_shows_skeletons_then_fades_in(qapp, dash, cooke_result):
    dash.show()
    dash.refresh()
    assert all(c.state == "skeleton" for c in dash.cards.values() if c.wanted)
    dash.present(cooke_result)
    assert dash.cards["spot"].state == "body"
    assert dash.cards["spot"]._fade is not None  # fade-in started


def test_card_action_requests_analysis(qapp, dash):
    seen = []
    dash.analysisRequested.connect(seen.append)
    dash.cards["spot"].action.click()
    dash.cards["mtf"].action.click()
    assert seen == ["spot", "mtf"]
    assert dash.cards["system"].action.isHidden()


def test_hero_and_chips_reflow_with_width(qapp, dash, cooke_result):
    dash.show()
    dash.present(cooke_result)
    dash.resize(1400, 900)
    qapp.processEvents()
    assert dash.hero.columns == 8
    dash.resize(700, 900)
    qapp.processEvents()
    assert dash.hero.columns == 4
    dash.resize(340, 900)
    qapp.processEvents()
    assert dash.hero.columns == 2
    assert dash.health.columns <= 2
    for tile in dash.tiles.values():
        assert tile.width() >= tile.minimumWidth()
