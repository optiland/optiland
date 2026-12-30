"""The Requirements panel: rows, gauge, editing in place, and its main window."""

from __future__ import annotations

import json

import pytest
from PySide6.QtCore import QEvent, QPoint, QSettings, Qt
from PySide6.QtGui import QColor, QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QTabBar, QWidget

from optiland.design import LensSpec
from optiland_gui import requirements_panel as module
from optiland_gui.requirements_panel import RequirementsPanel
from optiland_gui.services.thumbnails import ThumbnailService
from optiland_gui.theme.engine import current_theme
from optiland_gui.widgets.margin_gauge import MarginGauge, gauge_position
from tests.gui.test_requirements_service import Bench, submitted


@pytest.fixture
def bench(qapp):
    bench = Bench()
    bench.panel = RequirementsPanel(bench.service)
    bench.panel.resize(1000, 640)
    bench.panel.show()
    bench.service.set_active(True)
    qapp.processEvents()
    yield bench
    bench.panel.close()
    bench.panel.deleteLater()
    bench.connector.calculation_jobs.shutdown()
    bench.connector.tolerancing_lane.shutdown()
    qapp.processEvents()


def answered(qapp, bench, spec=None):
    """Install a spec and deliver its report."""
    count = len(bench.jobs.submitted)
    bench.service.edit(spec or bench.spec(), "Start")
    submitted(qapp, bench, count + 1)
    data = bench.jobs.answer()
    qapp.processEvents()
    return data


def texts(widget: QWidget) -> list[str]:
    return [
        label.text()
        for label in widget.findChildren(QLabel)
        if label.isVisibleTo(widget) and label.text()
    ]


def row_of(panel, title):
    return next(row for row in panel.rows if row.row.title == title)


def press(widget, key):
    QTest.keyClick(widget, key)


# ----------------------------------------------------------- empty state


def test_empty_state_explains_and_starts_from_the_lens(qapp, bench):
    panel = bench.panel
    assert "requirements" in " ".join(texts(panel)).lower()
    assert not panel.start_page.start_button.isEnabled(), "nothing to start from yet"
    submitted(qapp, bench, 1)
    bench.jobs.answer()
    assert panel.start_page.start_button.isEnabled()
    shown = " ".join(texts(panel))
    assert "50 mm" in shown and "20°" in shown
    panel.start_page.start_button.click()
    assert bench.service.spec == LensSpec(50, 5, 20)
    assert [row.row.title for row in panel.rows] == [
        "Focal length",
        "F-number",
        "Half field of view",
    ]
    bench.connector.undo()
    assert panel.rows == [] and panel.start_page.start_button.isVisibleTo(panel)


def test_start_asks_for_what_the_lens_cannot_tell(qapp, bench):
    submitted(qapp, bench, 1)
    bench.jobs.finish({"efl": 50.0, "fno": 5.0, "hfov": None})
    panel = bench.panel
    panel.start_page.start_button.click()
    assert bench.service.spec is None
    assert panel.form is not None
    panel.form.save_button.click()
    assert panel.form.error_for("hfov").startswith("Enter a number")
    panel.form.edits["hfov"].setText("12")
    panel.form.save_button.click()
    assert bench.service.spec == LensSpec(50, 5, 12)
    assert panel.form is None


# ------------------------------------------------------------------ rows


def test_rows_show_words_and_symbols_never_keys(qapp, bench):
    answered(qapp, bench, bench.spec().require("mtf", min=0.3, frequency=20))
    shown = texts(bench.panel)
    for expected in ("RMS spot radius", "at most 20 µm", "MTF at 20 cycles/mm"):
        assert expected in shown
    joined = " ".join(shown)
    assert "_" not in joined and " um" not in joined and " deg" not in joined
    assert " of " not in bench.panel.header.title.text()
    row = row_of(bench.panel, "RMS spot radius")
    name = row.accessibleName()
    assert "RMS spot radius, at most 20 µm" in name and "to spare" in name
    assert "Met" in name


def test_a_failing_row_and_the_verdict_agree(qapp, bench):
    answered(qapp, bench, LensSpec(50, 5, 20).require("rms_spot_um", max=8))
    row = row_of(bench.panel, "RMS spot radius")
    assert "over" in " ".join(texts(row))
    assert row.gauge.position > 0.5 and "Not met" in row.accessibleName()
    assert bench.panel.header.title.text() == "The lens does not meet its requirements"


def test_an_error_row_says_why_in_words(qapp, bench):
    data = answered(qapp, bench)
    count = len(bench.jobs.submitted)
    entry = data["results"][-1]
    entry |= {
        "status": "error", "value": None, "margin": None, "relative_margin": None,
        "message": "rays fail to trace (field (0, 1), 0.55 um)",
        "worst": {"value": None, "field": [0.0, 1.0], "wavelength": 0.55,
                  "detail": "rays fail to trace"},
    }  # fmt: skip
    bench.service.refresh()
    submitted(qapp, bench, count + 1)
    bench.jobs.finish(json.loads(json.dumps(data)))
    row = row_of(bench.panel, "RMS spot radius")
    assert "Rays fail to trace at the 20° field." in texts(row)
    assert not row.gauge.isVisibleTo(row)
    assert "Could not be checked" in row.accessibleName()


def test_rows_stay_and_dim_while_the_lens_is_checked_again(qapp, bench):
    answered(qapp, bench)
    row = row_of(bench.panel, "RMS spot radius")
    before = texts(row)
    assert not row.property("stale")
    bench.touch_lens()
    assert row_of(bench.panel, "RMS spot radius") is row, "rows are not rebuilt"
    assert row.property("stale") and texts(row) == before
    assert bench.panel.header.status.text() == "Updating…"
    submitted(qapp, bench, 2)
    bench.jobs.answer()
    assert not row.property("stale") and bench.panel.header.status.text() == ""


def test_pause_and_failure_are_said(qapp, bench):
    answered(qapp, bench)
    bench.set_optimizing(True)
    bench.touch_lens()
    assert bench.panel.header.status.text() == "Paused while the optimization runs"
    bench.set_optimizing(False)
    submitted(qapp, bench, 2)
    bench.jobs.finish(status="failed", error="MemoryError: no room")
    assert bench.panel.retry_button.isVisibleTo(bench.panel)
    assert "The calculation failed: no room." in " ".join(texts(bench.panel))
    # The old verdict belongs to another lens.
    assert bench.panel.header.title.text() == "The lens could not be checked"
    assert all("Out of date" in row.accessibleName() for row in bench.panel.rows)
    bench.panel.retry_button.click()
    assert len(bench.jobs.submitted) == 3


def test_single_precision_is_pointed_out(qapp, bench):
    data = answered(qapp, bench)
    assert "precision" not in " ".join(texts(bench.panel))
    bench.service.refresh()
    bench.jobs.finish({**data, "precision": 32})
    assert "single precision" in " ".join(texts(bench.panel))


# --------------------------------------------------------------- editing


def test_add_a_requirement(qapp, bench):
    answered(qapp, bench)
    panel = bench.panel
    panel.header.add_button.click()
    form = panel.form
    names = [form.metric_box.itemText(i) for i in range(form.metric_box.count())]
    assert "RMS wavefront error" in names and not any("_" in name for name in names)
    form.metric_box.setCurrentText("MTF")
    assert form.bound_box.currentData() == "min", "a high MTF is good"
    assert form.frequency_edit.isVisibleTo(form)
    form.value_edit.setText("0.4")
    form.frequency_edit.setText("30")
    form.wavelength_box.setCurrentIndex(form.wavelength_box.findData("all"))
    press(form.value_edit, Qt.Key.Key_Return)
    added = bench.service.spec.requirements[-1]
    assert (added.metric, added.min, added.max) == ("mtf", 0.4, None)
    assert added.options == {"frequency": 30.0, "wavelength": "all"}
    assert panel.form is None
    assert panel.current_key == panel.rows[-1].row.key


def test_a_form_below_the_fold_scrolls_into_view(qapp, bench):
    answered(qapp, bench, bench.spec().require("rms_wfe_waves", max=1))
    panel = bench.panel
    panel.resize(1000, 320)
    panel.header.add_button.click()
    for _ in range(4):
        qapp.processEvents()
    button = panel.form.save_button
    bottom = button.mapTo(panel, QPoint(0, button.height())).y()
    assert 0 < bottom <= panel.height()
    assert not button.visibleRegion().isEmpty()


def test_the_unit_and_the_options_follow_the_metric(qapp, bench):
    answered(qapp, bench)
    bench.panel.header.add_button.click()
    form = bench.panel.form
    form.metric_box.setCurrentText("Lateral color")
    assert "µm" in texts(form)
    assert not form.frequency_edit.isVisibleTo(form)
    assert not form.wavelength_box.isVisibleTo(form)
    assert form.bound_box.currentData() == "max"


@pytest.mark.parametrize(
    ("typed", "field", "message"),
    [
        ({"value": ""}, "value", "Enter a number"),
        ({"value": "abc"}, "value", "Enter a number"),
        ({"value": "0.3", "frequency": "0"}, "frequency", "more than 0"),
        ({"value": "0.3", "frequency": ""}, "frequency", "Enter a number"),
        ({"bound": "range", "value": "2", "second": "1"}, "second", "lower limit"),
    ],
)
def test_invalid_input_is_explained_next_to_the_field(
    qapp, bench, typed, field, message
):
    answered(qapp, bench)
    before = bench.service.spec
    bench.panel.header.add_button.click()
    form = bench.panel.form
    form.metric_box.setCurrentText("MTF")
    form.frequency_edit.setText("50")
    form.bound_box.setCurrentIndex(form.bound_box.findData(typed.pop("bound", "min")))
    for name, text in typed.items():
        form.edits[name].setText(text)
    form.save_button.click()
    assert message in form.error_for(field)
    assert form.edits[field].property("invalid")
    assert bench.service.spec is before and bench.panel.form is form
    form.edits[field].setText("3")
    assert form.error_for(field) == "", "the message goes when the text changes"


def test_edit_in_place_keeps_other_options(qapp, bench):
    spec = LensSpec(50, 5, 20).require("rms_spot_um", max=20, num_rings=8)
    answered(qapp, bench, spec)
    panel = bench.panel
    row = row_of(panel, "RMS spot radius")
    panel.edit_row(row.row.key)
    assert panel.form.value_edit.text() == "20"
    assert not row.isVisibleTo(panel), "the form takes the place of the row"
    panel.form.value_edit.setText("15")
    panel.form.save_button.click()
    changed = bench.service.spec.requirements[0]
    assert (changed.max, changed.options) == (15.0, {"num_rings": 8})
    bench.connector.undo()
    assert bench.service.spec == spec
    assert "at most 20 µm" in texts(bench.panel)


def test_edit_a_goal(qapp, bench):
    answered(qapp, bench)
    panel = bench.panel
    panel.edit_row("efl")
    assert [panel.form.edits[k].text() for k in ("value", "tolerance")] == ["50", "1"]
    panel.form.edits["value"].setText("60")
    panel.form.edits["tolerance"].setText("2")
    panel.form.save_button.click()
    assert (bench.service.spec.efl, bench.service.spec.efl_tol) == (60.0, 0.02)
    panel.edit_row("hfov")
    panel.form.edits["value"].setText("95")
    panel.form.save_button.click()
    assert "90°" in panel.form.error_for("value")


def test_keyboard_moves_edits_and_deletes(qapp, bench):
    answered(qapp, bench)
    panel = bench.panel
    panel.select_row("efl")
    press(panel.rows[0], Qt.Key.Key_Down)
    assert panel.current_key == "fno"
    press(panel.rows[1], Qt.Key.Key_Delete)
    assert len(panel.rows) == 4, "a goal cannot be deleted"
    press(panel.rows[1], Qt.Key.Key_End)
    assert panel.current_key == "0"
    press(panel.rows[3], Qt.Key.Key_F2)
    assert panel.form is not None
    QTest.keyClick(panel.form.value_edit, Qt.Key.Key_Escape)
    assert panel.form is None and panel.current_key == "0"
    press(panel.rows[3], Qt.Key.Key_Delete)
    assert bench.service.spec.requirements == []
    assert panel.current_key == "hfov", "the selection moves to the neighbour"
    bench.connector.undo()
    assert len(panel.rows) == 4


def test_a_goal_has_no_delete_button(qapp, bench):
    answered(qapp, bench)
    assert not bench.panel.rows[0].delete_button.isEnabled()
    assert bench.panel.rows[-1].delete_button.isEnabled()
    for row in bench.panel.rows:
        assert row.edit_button.accessibleName().startswith("Edit ")


def test_open_save_and_clear(qapp, bench, monkeypatch, tmp_path):
    panel = bench.panel
    path = tmp_path / "spec.json"
    bench.spec().save(path)
    monkeypatch.setattr(
        module.QFileDialog, "getOpenFileName", lambda *_: (str(path), "")
    )
    panel.open_file()
    assert bench.service.spec == bench.spec()
    copy = tmp_path / "copy.json"
    monkeypatch.setattr(
        module.QFileDialog, "getSaveFileName", lambda *_: (str(copy), "")
    )
    panel.save_file()
    assert LensSpec.load(copy) == bench.spec()
    path.write_text('{"efl": 1}', encoding="utf-8")
    panel.open_file()
    assert "does not contain requirements" in " ".join(texts(panel))
    assert bench.service.spec == bench.spec()
    panel.clear()
    assert bench.service.spec is None
    bench.connector.undo()
    assert bench.service.spec == bench.spec()


# ----------------------------------------------------------------- gauge


@pytest.mark.parametrize(
    ("low", "high", "value", "relative", "position"),
    [
        (None, 8, 4, 0.5, -0.5),
        (None, 8, 8, 0.0, 0.0),
        (None, 8, 12, -0.5, 0.5),
        (None, 8, 80, -9.0, 1.0),
        (0.3, None, 0.45, 0.5, 0.5),
        (0.3, None, 0.15, -0.5, -0.5),
        (4, 8, 6, 1.0, 0.0),
        (4, 8, 8, 0.0, 0.5),
        (4, 8, 4, 0.0, -0.5),
        (4, 8, 1, -1.5, -1.0),
    ],
)
def test_gauge_position_keeps_the_order_of_the_numbers(
    low, high, value, relative, position
):
    entry = {"min": low, "max": high, "value": value, "relative_margin": relative}
    assert gauge_position(entry) == pytest.approx(position)


def grabbed(gauge, background: str) -> list[QColor]:
    host = QWidget()
    host.setStyleSheet(f"background: {background}")
    gauge.setParent(host)
    gauge.resize(160, 20)
    host.resize(160, 20)
    image = host.grab().toImage()
    ratio = image.devicePixelRatio()
    row = int(10 * ratio)
    return [image.pixelColor(x, row) for x in range(image.width())]


def test_the_gauge_differs_in_shape_and_not_only_in_color(qapp):
    def lightness(passes):
        gauge = MarginGauge()
        value, relative = (4, 0.5) if passes else (12, -0.5)
        gauge.set_result(
            {
                "min": None, "max": 8, "value": value, "relative_margin": relative,
                "status": "pass" if passes else "fail",
            }
        )  # fmt: skip
        return [c.lightness() for c in grabbed(gauge, "#202020")]

    met, missed = lightness(True), lightness(False)
    assert met != missed
    assert met != missed[::-1], "a miss is not the mirror image of a pass"


def test_the_marker_shows_on_a_selected_row(qapp):
    theme = current_theme()
    background = theme.color("selection-bg")
    gauge = MarginGauge()
    gauge.set_result(
        {"min": None, "max": 8, "value": 12, "relative_margin": -0.5, "status": "fail"}
    )
    pixels = grabbed(gauge, background.name())
    contrast = max(abs(p.lightness() - background.lightness()) for p in pixels)
    assert contrast > 60
    marker = theme.color("danger")
    assert abs(marker.hslHue() - background.hslHue()) > 40


# ----------------------------------------------------------- main window


@pytest.fixture
def window(qapp, tmp_path):
    """A real main window that keeps its settings in a temporary file.

    ``QSettings(organization, application)`` always uses the native store, whatever
    the default format is, so without this the layouts saved here would replace
    those of the person who runs the tests.
    """
    from optiland_gui import main_window

    path = str(tmp_path / "window.ini")

    class FileSettings(QSettings):
        def __init__(self, *_args):
            super().__init__(path, QSettings.Format.IniFormat)

    patch = pytest.MonkeyPatch()
    patch.setattr("PySide6.QtCore.QSettings", FileSettings)
    patch.setattr(main_window, "QSettings", FileSettings)
    window = main_window.MainWindow()
    window.resize(1280, 720)
    window.show()
    qapp.processEvents()
    yield window
    window.panel_manager.python_terminal.shutdown_kernel()
    # The destructor of its thread pool would wait for a thread that needs the GIL.
    for thumbnails in window.findChildren(ThumbnailService):
        thumbnails.shutdown()
    for lane in (window.connector.calculation_jobs, window.connector.tolerancing_lane):
        lane.shutdown()
    window._calculation_shutdown_complete = True
    window.connector.set_modified(False)
    window.close()
    window.deleteLater()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()
    patch.undo()


def visible_tabs(window) -> list[str]:
    bars = [bar for bar in window.findChildren(QTabBar) if bar.isVisible()]
    return [bar.tabText(i) for bar in bars for i in range(bar.count())]


def test_the_panel_is_a_tab_next_to_dash(qapp, window):
    manager = window.panel_manager
    manager.activate_workspace("dash")
    qapp.processEvents()
    dash, dock = manager.dash_dock, manager.requirements_dock
    assert dock in window.tabifiedDockWidgets(dash)
    assert "Requirements" in visible_tabs(window), "the tab can be clicked"
    assert not manager.requirements_service.is_active, "Dash is the tab in front"
    dock.raise_()
    qapp.processEvents()
    assert manager.requirements_service.is_active
    dash.raise_()
    qapp.processEvents()
    assert not manager.requirements_service.is_active


@pytest.mark.parametrize("workspace", ["dash", "design"])
def test_a_layout_saved_before_the_panel_existed_gets_the_tab(qapp, window, workspace):
    manager = window.panel_manager
    dash, dock = manager.dash_dock, manager.requirements_dock
    manager.activate_workspace(workspace)
    dock.setObjectName("Unknown")
    manager.save_current_auto_layout(force=True)
    dock.setObjectName("RequirementsDock")
    manager.activate_workspace("scripts")
    manager.activate_workspace(workspace)
    qapp.processEvents()
    assert dock.isHidden() == (workspace == "design")
    assert ("Requirements" in visible_tabs(window)) == (workspace == "dash")
    assert not manager.requirements_service.is_active
    dash.show()
    dock.show()
    assert dock in window.tabifiedDockWidgets(dash)


def test_the_panel_fits_a_small_window(qapp, window):
    manager = window.panel_manager
    manager.activate_workspace("dash")
    spec = LensSpec(50, 5, 20, max_ttl=80).require("mtf", min=0.3, frequency=50)
    manager.requirements_service.edit(spec, "Start")
    manager.requirements_dock.raise_()
    qapp.processEvents()
    window.resize(1280, 720)
    qapp.processEvents()
    assert (window.width(), window.height()) == (1280, 720)
    panel = manager.requirements_panel
    assert panel.isVisible() and panel.minimumSizeHint().width() <= 640
    for row in panel.rows:
        assert row.minimumSizeHint().width() <= row.width()


@pytest.mark.parametrize("width", [560, 900, 2000])
def test_nothing_is_cut_off_at_any_width(qapp, bench, width):
    spec = LensSpec(50, 5, 20).require("min_relative_illumination", min=0.3)
    answered(qapp, bench, spec)
    panel = bench.panel
    # In steps, as a dragged edge moves: the panel stacks its parts on the way.
    for step in (700, width) if width < 700 else (width,):
        panel.resize(step, 640)
        for _ in range(3):  # each level of the layout settles in its own event
            qapp.processEvents()
    assert panel.width() == width
    for row in panel.rows:
        for label in row.findChildren(QLabel):
            if label.isVisibleTo(row) and label.text() and not label.wordWrap():
                assert label.sizeHint().width() <= label.width() + 1, label.text()
        assert row.mapTo(panel, QPoint(row.width(), 0)).x() <= width


def test_opening_another_lens_replaces_the_rows(qapp, bench):
    answered(qapp, bench)
    bench.connector.new_system()
    qapp.processEvents()
    assert bench.panel.rows == []


def test_help_is_attached(qapp, bench):
    from optiland_gui.help.registry import get_help

    answered(qapp, bench)
    keys = {
        widget.property("helpKey")
        for widget in bench.panel.findChildren(QWidget)
        if widget.property("helpKey")
    }
    assert keys and all(get_help(key) is not None for key in keys)


def test_escape_event_does_not_leave_the_form(qapp, bench):
    """Escape closes the form only; it must not reach the main window."""
    answered(qapp, bench)
    bench.panel.header.add_button.click()
    event = QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier
    )
    qapp.sendEvent(bench.panel.form, event)
    assert event.isAccepted() and bench.panel.form is None
