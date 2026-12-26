"""The Live Tune panel, its slider, and the preview in the 2D view."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QScrollArea

from optiland.samples.objectives import CookeTriplet
from optiland_gui.dash_panel import SpotPlot
from optiland_gui.surface_interaction import SurfaceInteractionState
from optiland_gui.tune_panel import TunePanel
from optiland_gui.viewer_panel import MatplotlibViewer
from optiland_gui.widgets.tune_readout import TuneReadout, frame_values
from optiland_gui.widgets.tune_slider import TuneSlider
from tests.gui.test_calculation_jobs import wait_for
from tests.gui.test_tune_service import TuneBench

LEFT = Qt.MouseButton.LeftButton
SHIFT = Qt.KeyboardModifier.ShiftModifier
PLAIN = Qt.KeyboardModifier.NoModifier


@pytest.fixture
def bench(qapp):
    bench = TuneBench()
    state = SurfaceInteractionState()
    state.sync_document(bench.optic)
    bench.state = state
    bench.panel = TunePanel(bench.connector, bench.service, state)
    bench.panel.resize(900, 320)
    bench.panel.show()
    qapp.processEvents()
    yield bench
    bench.panel.close()
    bench.panel.deleteLater()
    bench.close()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def slider(qapp):
    slider = TuneSlider()
    slider.resize(220, 26)
    slider.show()
    slider.show_position(0.5, 0.5)
    slider.log = []
    slider.moved.connect(lambda p: slider.log.append(round(p, 4)))
    slider.released.connect(lambda: slider.log.append("released"))
    slider.resetRequested.connect(lambda: slider.log.append("reset"))
    slider.cancelled.connect(lambda: slider.log.append("cancelled"))
    yield slider
    slider.close()
    slider.deleteLater()


def drag(slider, start, *points, modifier=PLAIN):
    QTest.mousePress(slider, LEFT, modifier, QPoint(start, 13))
    for x in points:
        move(slider, x, modifier)
    QTest.mouseRelease(slider, LEFT, modifier, QPoint((start, *points)[-1], 13))


def move(slider, x, modifier=PLAIN):
    slider.mouseMoveEvent(
        QMouseEvent(
            QEvent.Type.MouseMove, QPointF(x, 13), QPointF(x, 13), LEFT, LEFT, modifier
        )
    )


# --------------------------------------------------------------------- slider


def test_a_drag_moves_relative_to_the_handle(slider):
    drag(slider, 112, 130, 150)  # grabbed two pixels beside its center
    assert slider.log == [0.59, 0.69, "released"]


def test_shift_moves_ten_times_finer(slider):
    drag(slider, 110, 150, modifier=SHIFT)
    assert slider.log == [0.52, "released"]


def test_a_click_on_the_track_brings_the_handle(slider):
    drag(slider, 160)
    assert slider.log == [0.75, "released"]


def test_a_double_click_resets_only_on_the_handle(slider):
    QTest.mouseDClick(slider, LEFT, PLAIN, QPoint(110, 13))
    assert "reset" in slider.log
    slider.log.clear()
    drag(slider, 160)
    QTest.mouseDClick(slider, LEFT, PLAIN, QPoint(40, 13))
    assert "reset" not in slider.log


def test_keys_move_in_steps_and_release_after_a_rest(qapp, slider):
    slider.setFocus()
    QTest.keyClick(slider, Qt.Key.Key_Right)
    QTest.keyClick(slider, Qt.Key.Key_Left, SHIFT)
    assert slider.log == [0.51, 0.509]
    wait_for(qapp, lambda: "released" in slider.log, 3)
    slider.log.clear()
    QTest.keyClick(slider, Qt.Key.Key_Home)
    assert slider.log == ["reset"]


def test_escape_gives_up_a_drag(slider):
    QTest.mousePress(slider, LEFT, PLAIN, QPoint(110, 13))
    move(slider, 150)
    QTest.keyClick(slider, Qt.Key.Key_Escape)
    QTest.mouseRelease(slider, LEFT, PLAIN, QPoint(150, 13))
    assert slider.log == [0.7, "cancelled"]


def test_the_ends_stop_the_handle(slider):
    drag(slider, 110, 400, 900)
    assert slider.log == [1.0, "released"]


# ---------------------------------------------------------------------- panel


def menu_texts(panel):
    panel.add_menu.aboutToShow.emit()
    return [action.text() for action in panel.add_menu.actions()]


def test_the_empty_panel_offers_the_selected_surface_first(bench):
    panel = bench.panel
    assert panel.empty.isVisible() and not panel.session.isVisible()
    assert not panel.variables_button.isVisible()
    bench.state.set_selected_indices([3])
    texts = menu_texts(panel)
    assert texts[0] == "Surface 3, selected" and "Radius" in texts[1:4]
    assert texts[-1] == "Surface 6"  # the image has nothing to tune
    action = next(a for a in panel.add_menu.actions() if a.text() == "Radius")
    action.trigger()
    assert [(row.knob.row, row.knob.key) for row in panel.rows] == [(3, "radius")]
    assert panel.session.isVisible() and not panel.empty.isVisible()


def test_free_variables_can_be_used_at_once(bench):
    bench.connector.add_optimization_variable(
        {"type": "radius", "surface_number": 1, "min_val": None, "max_val": None}
    )
    bench.service.knobsChanged.emit()
    assert bench.panel.variables_button.isVisible()
    bench.panel.variables_button.click()
    assert len(bench.panel.rows) == 1


def test_a_full_panel_says_so(bench):
    for row in range(1, 7):
        bench.service.add(row, "radius")
    assert menu_texts(bench.panel) == ["At most 6 parameters"]


def test_dragging_a_row_shows_changes_and_release_applies_them(bench):
    bench.pin()
    panel = bench.panel
    (row,) = panel.rows
    old = bench.value(1, "radius")
    x = int(row.slider._x(row.slider.position))
    QTest.mousePress(row.slider, LEFT, PLAIN, QPoint(x, 13))
    move(row.slider, x + 12)
    bench.jobs.settle()
    assert bench.value(1, "radius") == old
    assert "S6 thickness" in panel.note.text()
    metrics = panel.readout.metrics
    assert metrics["efl"].chip.isVisible() and metrics["rms"].chip.isVisible()
    assert not panel.back_button.isEnabled()
    QTest.mouseRelease(row.slider, LEFT, PLAIN, QPoint(x + 12, 13))
    assert bench.value(1, "radius") == row.knob.value != old
    assert panel.back_button.isEnabled() and panel.note.text() == ""
    panel.back_button.click()
    assert bench.value(1, "radius") == pytest.approx(old, rel=1e-12)
    assert not panel.back_button.isEnabled()


def test_a_value_can_be_typed(bench):
    bench.pin()
    (row,) = bench.panel.rows
    shown = row.edit.text()
    exact = bench.value(1, "radius")
    row.edit.editingFinished.emit()  # passing through must not round the value
    assert bench.value(1, "radius") == exact

    def enter(text):
        row.edit.setFocus()
        row.edit.selectAll()
        QTest.keyClicks(row.edit, text)
        QTest.keyClick(row.edit, Qt.Key.Key_Return)

    enter("23,5")
    assert bench.value(1, "radius") == 23.5
    enter("wide")
    assert bench.value(1, "radius") == 23.5
    assert bench.panel.rows[0].edit.text() == "23.5" != shown


def test_an_impossible_value_is_explained(bench):
    bench.pin((6, "radius"))
    (row,) = bench.panel.rows
    row.valueMoved.emit(20.0)
    row.released.emit()
    assert "inside the lens" in bench.panel.note.text()
    assert bench.panel.note.property("state") == "error"


def test_holds_show_what_is_possible(bench):
    bench.pin((6, "thickness"))
    panel = bench.panel
    assert not panel.focus_box.isEnabled() and not panel.focus_box.isChecked()
    assert "being tuned" in panel.focus_box.toolTip()
    assert not panel.efl_combo.isVisible()
    panel.efl_box.click()
    assert bench.service.holds.efl and panel.efl_combo.isVisible()
    assert panel.efl_combo.currentData() == 6
    panel.efl_combo.activated.emit(0)
    assert bench.service.holds.efl_row == 1


def test_a_docked_panel_stacks_when_it_gets_narrow(qapp, bench):
    bench.pin()
    panel = bench.panel
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(panel)
    area.resize(1200, 500)
    area.show()
    try:
        qapp.processEvents()
        assert panel.readout.x() >= panel.rows[0].width()
        narrow = panel.minimumSizeHint().width() + 30
        area.resize(narrow, 500)
        qapp.processEvents()
        assert panel.width() <= narrow
        assert panel.readout.x() < 20 and panel.readout.y() > 0
        area.resize(1200, 500)
        qapp.processEvents()
        assert panel.readout.x() >= panel.rows[0].width()
    finally:
        area.takeWidget()
        area.deleteLater()


def test_the_readout_tolerates_missing_parts(qapp):
    readout = TuneReadout()
    first = {"efl": 50.0, "fno": None, "ttl": 60.0}
    lost = {"first_order": first, "spots": None, "merit": None, "requirements": None}
    assert frame_values(lost)["rms"] is None
    readout.show_frames(lost, lost)
    readout.show_frames(None, None)
    assert readout.metrics["merit"].isHidden()
    nothing = {"rms": float("nan"), "x": [], "y": [], "field": (0, 0)}
    assert frame_values({**lost, "spots": [nothing]})["rms"] is None
    readout.deleteLater()


def test_spots_are_drawn_when_a_field_lost_its_rays(qapp):
    lost = {"field": (0, 1), "rms": float("nan"), "x": np.array([]), "y": np.array([])}
    blocked = {**lost, "x": np.full(3, np.nan), "y": np.full(3, np.nan)}
    good = {**lost, "field": (0, 0), "rms": 5.0, "x": np.ones(3), "y": np.ones(3)}
    plot = SpotPlot()
    plot.resize(300, 120)
    texts = []
    plot._text = lambda _painter, _x, _y, text, *_: texts.append(text)
    plot.set_data({"fields": [good, lost, blocked], "start": [good, good, lost]})
    plot.grab()
    assert texts.count("no rays") == 2
    assert texts[-1].startswith("±1 µm box")
    plot.deleteLater()


# --------------------------------------------------------------------- viewer


def test_the_view_keeps_the_tuned_lens_until_its_layout_is_ready(qapp):
    bench = TuneBench()
    bench.connector.load_optic_from_object(CookeTriplet())
    viewer = MatplotlibViewer(bench.connector)
    viewer.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    viewer.resize(600, 400)
    viewer.follow_tuning(bench.service)
    viewer.show()
    shown = []
    present = viewer._present_layout

    def record(data, context, restyle=False, **options):
        present(data, context, restyle, **options)
        shown.append(viewer._preview_active)

    viewer.layout_job.present = record
    try:
        wait_for(qapp, lambda: viewer.layout_job.data, 90)
        bench.pin()
        shown.clear()
        bench.service.set_value(0, 23.0)
        bench.jobs.settle()
        assert viewer._preview_active and viewer.preview_badge.isVisible()
        assert viewer._preview_ghost is bench.service.frames.start["scene"]
        bench.service.commit()
        qapp.processEvents()
        assert viewer._preview_active, "no return to the old lens"
        assert not viewer.preview_badge.isVisible()
        wait_for(qapp, lambda: not viewer._preview_active, 30)
        assert shown[-1] is False

        bench.service.set_value(0, 24.0)
        bench.jobs.settle()
        bench.service.cancel()
        assert not viewer._preview_active
    finally:
        viewer.close()
        bench.close()
        viewer.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
