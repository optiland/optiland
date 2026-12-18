"""Tests for WP3.2: analysis auto-run on pick, duration tracking, and freshness."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QSettings, QVariantAnimation
from PySide6.QtWidgets import QGraphicsOpacityEffect

from optiland_gui.analysis_panel import AnalysisPanel
from optiland_gui.services.preferences import (
    Preferences,
    get_pref,
    preferences,
    set_preferences,
)
from optiland_gui.theme.engine import current_theme
from optiland_gui.widgets.ring_spinner import RingSpinner
from tests.gui.analysis_job_fakes import connector_for, result_data


@pytest.fixture()
def isolated_prefs(tmp_path):
    """Provide an isolated Preferences instance backed by a temporary ini file."""
    previous = preferences()
    settings = QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)
    settings.clear()
    instance = Preferences(settings=settings)
    set_preferences(instance)
    try:
        yield instance
    finally:
        set_preferences(previous)


@pytest.fixture()
def panel(minimal_optic, qapp, isolated_prefs):
    connector = connector_for(minimal_optic)
    widget = AnalysisPanel(connector)
    widget.resize(900, 650)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def test_auto_refresh_preferences_registered(isolated_prefs):
    auto_pref = get_pref("compute/auto_refresh_analyses")
    assert auto_pref.type is bool
    assert auto_pref.default is True
    assert auto_pref.label == "Auto-refresh analyses"
    assert auto_pref.section == "Compute"
    assert isolated_prefs.get("compute/auto_refresh_analyses") is True

    thresh_pref = get_pref("compute/auto_refresh_threshold_s")
    assert thresh_pref.type is float
    assert thresh_pref.default == 1.0
    assert thresh_pref.minimum == 0.1
    assert thresh_pref.maximum == 30.0
    assert thresh_pref.suffix == " s"
    assert thresh_pref.label == "Auto-refresh threshold"
    assert thresh_pref.section == "Compute"
    assert thresh_pref.enabled_by == "compute/auto_refresh_analyses"
    assert isolated_prefs.get("compute/auto_refresh_threshold_s") == 1.0


def test_auto_run_on_pick_and_ring_spinner_running_state(panel, qapp):
    jobs = panel.connector.calculation_jobs
    assert len(jobs.submissions) == 0

    panel.analysisTypeCombo.setCurrentText("Ray Fan")
    qapp.processEvents()

    assert len(jobs.submissions) == 1
    assert jobs.submissions[0].parameters["name"] == "Ray Fan"
    assert panel.current_plot_page_index == 0
    page = panel.analysis_results_pages[0]
    assert page["name"] == "Ray Fan"
    assert page["state"] == "queued"

    spinner = panel.findChild(RingSpinner)
    assert spinner is not None
    assert spinner.isVisible()
    assert panel.running_state_label is not None
    assert panel.running_state_label.text() == "Running Ray Fan\u2026"

    # Picking another analysis cancels the in-flight auto-run and starts the new one.
    panel.analysisTypeCombo.setCurrentText("Spot Diagram")
    qapp.processEvents()
    assert page["page_id"] in jobs.cancelled
    assert len(jobs.submissions) == 2
    assert jobs.submissions[1].parameters["name"] == "Spot Diagram"
    assert panel.running_state_label.text() == "Running Spot Diagram\u2026"


def test_ring_spinner_respects_reduce_motion(panel, qapp):
    theme = current_theme()
    prev_reduce = theme.reduce_motion
    try:
        theme.set_reduce_motion(False)
        panel.analysisTypeCombo.setCurrentText("Ray Fan")
        qapp.processEvents()
        spinner = panel.running_spinner
        assert spinner is not None
        assert not spinner.is_static()

        theme.set_reduce_motion(True)
        qapp.processEvents()
        assert spinner.is_static()
        assert spinner.animation.state() != QVariantAnimation.State.Running
    finally:
        theme.set_reduce_motion(prev_reduce)


def test_fast_analysis_auto_refreshes_on_document_change(panel, qapp, monkeypatch):
    clock = iter([10.0, 10.2])
    monkeypatch.setattr(
        "optiland_gui.analysis_panel.time.monotonic", lambda: next(clock)
    )

    jobs = panel.connector.calculation_jobs
    panel.analysisTypeCombo.setCurrentText("Ray Fan")
    page = panel.analysis_results_pages[0]
    jobs.complete(page["page_id"], result_data())
    qapp.processEvents()

    assert panel.get_last_duration("Ray Fan") == pytest.approx(0.2)
    assert not panel.stale_rerun_chip.isVisible()

    # Document change with duration (0.2s) < threshold (1.0s) triggers auto-refresh.
    clock = iter([20.0, 20.15])
    panel.connector.document_state.change()
    qapp.processEvents()

    assert len(jobs.submissions) == 2
    assert page["prepared"] is not None
    assert not panel.stale_rerun_chip.isVisible()


def test_slow_analysis_shows_stale_chip_and_dims_plot_until_rerun(
    panel, qapp, monkeypatch
):
    clock = iter([10.0, 12.5])
    monkeypatch.setattr(
        "optiland_gui.analysis_panel.time.monotonic", lambda: next(clock)
    )

    jobs = panel.connector.calculation_jobs
    panel.analysisTypeCombo.setCurrentText("Ray Fan")
    page = panel.analysis_results_pages[0]
    jobs.complete(page["page_id"], result_data())
    qapp.processEvents()

    assert panel.get_last_duration("Ray Fan") == pytest.approx(2.5)

    # Document change with duration (2.5s) >= threshold (1.0s) shows stale chip & dims.
    panel.connector.document_state.change()
    qapp.processEvents()

    assert len(jobs.submissions) == 1
    assert panel.stale_rerun_chip.isVisible()
    assert panel.stale_rerun_chip.text() == "Out of date \u00b7 Rerun"
    effect = panel._plot_content_widget.graphicsEffect()
    assert isinstance(effect, QGraphicsOpacityEffect)
    assert effect.opacity() == pytest.approx(0.6)

    # Clicking the chip triggers a rerun and clears the stale chip & dimming.
    clock = iter([30.0, 30.5])
    panel.stale_rerun_chip.click()
    qapp.processEvents()

    assert len(jobs.submissions) == 2
    assert not panel.stale_rerun_chip.isVisible()
    assert panel._plot_content_widget.graphicsEffect() is None

    jobs.complete(page["page_id"], result_data())
    qapp.processEvents()
    assert not panel.stale_rerun_chip.isVisible()


def test_auto_refresh_disabled_pref_marks_stale_instead_of_rerunning(
    panel, qapp, isolated_prefs, monkeypatch
):
    isolated_prefs.set("compute/auto_refresh_analyses", False)
    clock = iter([10.0, 10.1])
    monkeypatch.setattr(
        "optiland_gui.analysis_panel.time.monotonic", lambda: next(clock)
    )

    jobs = panel.connector.calculation_jobs
    panel.analysisTypeCombo.setCurrentText("Ray Fan")
    page = panel.analysis_results_pages[0]
    jobs.complete(page["page_id"], result_data())
    qapp.processEvents()

    panel.connector.document_state.change()
    qapp.processEvents()

    assert len(jobs.submissions) == 1
    assert panel.stale_rerun_chip.isVisible()


def test_newer_edit_cancels_in_flight_auto_run(panel, qapp, monkeypatch):
    clock = iter([10.0, 10.1, 20.0, 30.0, 30.1])
    monkeypatch.setattr(
        "optiland_gui.analysis_panel.time.monotonic", lambda: next(clock)
    )

    jobs = panel.connector.calculation_jobs
    panel.analysisTypeCombo.setCurrentText("Ray Fan")
    page = panel.analysis_results_pages[0]
    jobs.complete(page["page_id"], result_data())
    qapp.processEvents()

    # Edit 1 starts an auto-refresh.
    panel.connector.document_state.change()
    assert len(jobs.submissions) == 2
    first_auto_req = jobs.submissions[1]

    # Edit 2 while Edit 1's auto-refresh is in-flight cancels Edit 1 and starts Edit 2.
    panel.connector.document_state.change()
    assert page["page_id"] in jobs.cancelled
    assert len(jobs.submissions) == 3
    second_auto_req = jobs.submissions[2]
    assert second_auto_req.document != first_auto_req.document

    # Late completion of Edit 1 must be ignored and not overwrite result_token.
    from optiland_gui.services.job_records import JobResult

    assert first_auto_req.cancel_on_document_change is True
    panel._analysis_finished(
        page["page_id"],
        JobResult(first_auto_req, "succeeded", data=result_data()),
    )
    assert page.get("result_token") != first_auto_req.document


def test_interrupted_pick_auto_run_reruns_and_auto_refresh_preserves_draft(
    panel, qapp, monkeypatch
):
    clock = iter([10.0, 10.1, 10.2, 20.0, 20.1])
    monkeypatch.setattr(
        "optiland_gui.analysis_panel.time.monotonic", lambda: next(clock)
    )
    jobs = panel.connector.calculation_jobs
    panel.analysisTypeCombo.setCurrentText("Ray Fan")
    page = panel.analysis_results_pages[0]

    # Edit before initial auto-pick finishes triggers a rerun instead of empty state.
    panel.connector.document_state.change()
    assert len(jobs.submissions) == 2
    jobs.complete(page["page_id"], result_data())
    qapp.processEvents()

    # Unapplied draft settings survive auto-refresh.
    page["settings_dirty"] = True
    page["draft_settings"] = {"num_rays": 99}
    panel.connector.document_state.change()
    assert len(jobs.submissions) == 3
    assert page["settings_dirty"] is True
    assert page["draft_settings"] == {"num_rays": 99}
