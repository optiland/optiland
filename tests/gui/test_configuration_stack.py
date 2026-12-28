"""The "All" view: the stacked layouts in the 2D viewer, driven by mouse and keys."""

from __future__ import annotations

from dataclasses import replace

import pytest
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QComboBox

from optiland.samples.objectives import CookeTriplet
from optiland_gui.configuration_stack import (
    GUIDE,
    MAX_SHOWN,
    StackView,
    shown_ids,
)
from optiland_gui.widgets.configuration_strip import ConfigurationStrip
from tests.utils import assert_allclose
from tests.gui.test_calculation_jobs import wait_for
from tests.gui.test_configurations_dock import window  # noqa: F401


@pytest.fixture()
def stack(qapp, window):  # noqa: F811
    """A triplet with three positions and the viewer in front; "All" is off."""
    window.connector.load_optic_from_object(CookeTriplet())
    service = window.connector.configurations
    service.add()
    service.add()
    manager = window.panel_manager
    manager.activate_workspace("configurations")
    panel = manager.viewer_panel
    panel.tabWidget.setCurrentIndex(0)
    window.resize(1400, 900)
    qapp.processEvents()
    strip = manager.viewer_dock.titleBarWidget().findChild(ConfigurationStrip)
    view = panel.findChild(StackView)
    stack = Stack(qapp, window, service, panel, strip, view)
    stack.wait()  # A cancelled job restarts the worker, which takes seconds.
    yield stack
    strip.set_stacked(False)
    while not service.configurations.is_single:
        service.remove(service.configurations.configurations[-1].id)


class Stack:
    def __init__(self, qapp, window, service, panel, strip, view):
        self.qapp, self.window, self.service = qapp, window, service
        self.panel, self.strip, self.view = panel, strip, view
        self.viewer = panel.viewer2D
        self.job = panel.viewer2D.layout_job

    def click_tab(self, index):
        QTest.mouseClick(
            self.strip,
            Qt.MouseButton.LeftButton,
            pos=self.strip.tabRect(index).center(),
        )

    def show_all(self):
        self.click_tab(self.strip.count() - 1)
        self.wait()

    def wait(self):
        """Wait until the canvas shows the present lens and table."""
        self.qapp.processEvents()
        wait_for(
            self.qapp,
            lambda: (
                self.job.label.text() == "Layout is up to date."
                and self.job.data is not None
                and ("layouts" in self.job.data) == self.strip.stacked
            ),
            60,
        )
        self.qapp.processEvents()

    def shown(self):
        return [layout["label"] for layout in self.job.data["layouts"]]

    def point_in(self, configuration_id):
        """A canvas position on the axis of one layout."""
        layout = next(
            x for x in self.job.data["layouts"] if x["id"] == configuration_id
        )
        self.viewer.canvas.draw()
        z = (layout["bounds"][0] + layout["bounds"][1]) / 2
        x, y = self.viewer.ax.transData.transform((z, layout["y"]))
        ratio = self.viewer.canvas.device_pixel_ratio
        height = self.viewer.canvas.height()
        return QPoint(round(x / ratio), round(height - y / ratio))

    def click_layout(self, configuration_id):
        QTest.mouseClick(
            self.viewer.canvas,
            Qt.MouseButton.LeftButton,
            pos=self.point_in(configuration_id),
        )
        self.qapp.processEvents()

    def names(self):
        return [t.get_text() for t in self.viewer.ax.texts if t.get_text()]

    def ids(self):
        return [c.id for c in self.service.configurations.configurations]

    def active(self):
        return self.service.configurations.active_id


def test_all_is_the_last_tab_and_changes_nothing_in_the_document(stack):
    active, token = stack.active(), stack.window.connector.document_state.token
    assert stack.strip.tabText(stack.strip.count() - 1) == "All"
    stack.show_all()
    assert stack.active() == active
    assert stack.window.connector.document_state.token == token
    assert len(stack.job.data["layouts"]) == 3
    assert stack.names() == stack.shown()
    ys = [layout["y"] for layout in stack.job.data["layouts"]]
    assert ys == sorted(ys, reverse=True)


def test_the_stack_is_prepared_in_the_worker(stack, monkeypatch):
    from optiland_gui.services import configuration_tasks

    def refuse(*args, **kwargs):
        raise AssertionError("traced on the GUI thread")

    monkeypatch.setattr(configuration_tasks, "prepare_stack", refuse)
    stack.show_all()
    assert stack.job.handler.endswith("configuration_tasks:prepare_stack")


def test_a_click_on_a_layout_opens_it_and_keeps_all(stack):
    stack.show_all()
    target = stack.ids()[2]
    stack.click_layout(target)
    assert stack.active() == target
    assert stack.strip.stacked and stack.strip.currentIndex() == 3
    stack.wait()
    bold = [t.get_text() for t in stack.viewer.ax.texts if t.get_fontweight() == "bold"]
    assert bold == [stack.shown()[2]]


def test_a_drag_opens_nothing(stack):
    stack.show_all()
    active = stack.active()
    start = stack.point_in(stack.ids()[2])
    canvas = stack.viewer.canvas
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=start + QPoint(40, 0))
    stack.qapp.processEvents()
    assert stack.active() == active


def test_a_click_opens_nothing_without_all(stack):
    stack.show_all()
    target = stack.point_in(stack.ids()[2])
    stack.click_tab(0)
    stack.wait()
    active = stack.active()
    QTest.mouseClick(stack.viewer.canvas, Qt.MouseButton.LeftButton, pos=target)
    stack.qapp.processEvents()
    assert stack.active() == active and stack.names() == []


def test_a_tab_of_the_strip_ends_all(stack):
    stack.show_all()
    single = stack.strip.tabRect(stack.strip.currentIndex())
    assert not single.isNull()
    for index in (0, 1):  # the open configuration, then another one
        stack.show_all()
        stack.click_tab(index)
        stack.wait()
        assert not stack.strip.stacked and "layouts" not in stack.job.data
        assert stack.active() == stack.ids()[index]


def test_the_arrow_keys_reach_all(stack):
    stack.strip.setFocus()
    QTest.keyClick(stack.strip, Qt.Key.Key_Right)
    QTest.keyClick(stack.strip, Qt.Key.Key_Right)
    QTest.keyClick(stack.strip, Qt.Key.Key_Right)
    assert stack.strip.stacked


def test_all_in_3d_shows_the_2d_tab_and_3d_ends_all(stack):
    if stack.panel.tabWidget.count() < 3:
        pytest.skip("VTK is not installed")
    stack.panel.tabWidget.setCurrentIndex(2)
    stack.show_all()
    assert stack.panel.tabWidget.currentIndex() == 0
    stack.panel.tabWidget.setCurrentIndex(2)
    assert not stack.strip.stacked
    assert stack.strip.currentIndex() == stack.ids().index(stack.active())


def test_alignment_can_move_to_the_image(stack):
    thickness = next(
        k for k in _parameters(stack) if k.name == "thickness" and k.surface == 2
    )
    stack.service.cells.add_row(thickness)
    other = stack.ids()[1]
    stack.service.cells.set_values({(thickness, other): 30.0})
    stack.show_all()
    first = [x["z"] for x in stack.job.data["layouts"]]
    assert first == pytest.approx([0.0, 0.0, 0.0])
    combo = stack.viewer.findChild(QComboBox, "stack_alignment")
    combo.setFocus()
    QTest.keyClick(combo, Qt.Key.Key_Down)
    wait_for(stack.qapp, lambda: stack.job.data["layouts"][1]["z"] != 0.0)


def _parameters(stack):
    from optiland_gui.configurations.parameters import list_parameters

    optic = stack.window.connector.get_optic()
    return [entry.key for entry in list_parameters(optic)]


def test_the_alignment_choice_exists_only_with_all(stack):
    form = stack.viewer.settings_form_layout
    assert not form.isRowVisible(stack.view.align)
    stack.show_all()
    assert form.isRowVisible(stack.view.align)
    stack.click_tab(0)
    assert not form.isRowVisible(stack.view.align)


def test_a_highlighted_surface_is_highlighted_in_every_layout(stack):
    stack.show_all()
    state = stack.viewer.interaction_state
    state.set_selected_indices([2])
    drawn = [
        b
        for b in stack.viewer.highlight_controller.bindings
        if state.surface_at(2) in b.surfaces
    ]
    bodies = [b for b in drawn if b.body]
    assert len(bodies) >= 3
    for binding in bodies:
        assert binding.artist.get_linewidth() == 1.5


def test_undo_and_redo_redraw_the_stack(stack):
    stack.show_all()
    stack.service.add()
    stack.wait()
    wait_for(stack.qapp, lambda: len(stack.job.data["layouts"]) == 4)
    stack.window.connector.undo()
    wait_for(stack.qapp, lambda: len(stack.job.data["layouts"]) == 3)
    assert stack.strip.stacked and stack.strip.currentIndex() == 3
    stack.window.connector.redo()
    wait_for(stack.qapp, lambda: len(stack.job.data["layouts"]) == 4)
    assert stack.strip.currentIndex() == 4


def test_a_rename_reaches_the_drawing(stack):
    stack.show_all()
    stack.service.update(stack.ids()[1], name="Tele")
    wait_for(stack.qapp, lambda: "Tele" in stack.names())


def test_deleting_the_active_and_a_shown_configuration(stack):
    stack.show_all()
    stack.service.remove(stack.active())
    wait_for(stack.qapp, lambda: len(stack.job.data["layouts"]) == 2)
    assert stack.strip.stacked
    stack.service.remove(stack.ids()[1])
    stack.wait()
    assert not stack.strip.stacked and stack.strip.isHidden()
    assert stack.names() == []


def test_switching_while_the_stack_is_being_drawn(stack):
    stack.click_tab(3)
    stack.qapp.processEvents()
    target = stack.ids()[2]
    stack.service.activate(target)
    stack.wait()
    bold = [t.get_text() for t in stack.viewer.ax.texts if t.get_fontweight() == "bold"]
    assert stack.active() == target and bold == [stack.shown()[2]]


def test_opening_another_lens_leaves_all(stack):
    connector = stack.window.connector
    stack.show_all()
    connector.new_system()
    stack.qapp.processEvents()
    assert not stack.strip.stacked and stack.strip.isHidden()
    stack.wait()
    assert stack.names() == []


def test_opening_another_lens_with_configurations_leaves_all(stack, tmp_path):
    connector = stack.window.connector
    path = str(tmp_path / "other.json")
    connector.save_optic_to_file(path)
    stack.show_all()
    connector.load_optic_from_file(path)
    wait_for(stack.qapp, lambda: not stack.strip.stacked)
    assert not stack.service.configurations.is_single


def test_a_hidden_viewer_prepares_nothing(stack):
    stack.show_all()
    jobs = []
    stack.window.connector.calculation_jobs.state_changed.connect(
        lambda request, state: jobs.append(request.target)
    )
    stack.panel.parentWidget().hide()
    stack.service.update(stack.ids()[1], name="Hidden")
    QTest.qWait(200)
    assert stack.job.target not in jobs
    stack.panel.parentWidget().show()
    wait_for(stack.qapp, lambda: stack.job.target in jobs)


def test_a_configuration_that_cannot_be_drawn_does_not_hide_the_others(stack):
    radius = next(
        k for k in _parameters(stack) if k.name == "radius" and k.surface == 1
    )
    stack.service.cells.add_row(radius)
    bad = stack.ids()[1]
    table = stack.service.configurations
    cell = replace(table.column(bad)[radius], value=0.0)  # cannot be built
    stack.service.edit("Break", table.set_cell(radius, bad, cell))
    stack.show_all()
    assert [x["id"] for x in stack.job.data["layouts"]] == stack.ids()[::2]
    name = stack.service.configurations.configurations[1].name
    assert f"{name} cannot be drawn: " in stack.viewer.ax.get_title()
    assert stack.names() == stack.shown()


def test_one_configuration_looks_and_behaves_as_before(qapp, window):  # noqa: F811
    window.connector.load_optic_from_object(CookeTriplet())
    panel = window.panel_manager.viewer_panel
    viewer = panel.viewer2D
    window.panel_manager.activate_workspace("design")
    panel.tabWidget.setCurrentIndex(0)
    job = viewer.layout_job
    wait_for(qapp, lambda: job.label.text() == "Layout is up to date.", 60)
    strip = window.panel_manager.viewer_dock.titleBarWidget().findChild(
        ConfigurationStrip
    )
    assert strip.isHidden() and not strip.stacked
    assert job.handler.endswith("layout_tasks:prepare_2d")
    assert set(job.context["parameters"]) == {
        "num_rays",
        "distribution",
        "color_mode",
    }
    view = panel.findChild(StackView)
    assert not viewer.settings_form_layout.isRowVisible(view.align)
    assert "layouts" not in job.data and not [
        t for t in viewer.ax.texts if t.get_text()
    ]
    assert viewer.ax.get_title() == (job.data["name"] or "")
    point = QPoint(viewer.canvas.width() // 2, viewer.canvas.height() // 2)
    token = window.connector.document_state.token
    QTest.mouseClick(viewer.canvas, Qt.MouseButton.LeftButton, pos=point)
    assert window.connector.document_state.token == token


@pytest.mark.parametrize("active, first", [(0, 0), (2, 0), (4, 2), (7, 3), (8, 3)])
def test_six_neighbours_of_the_active_configuration_are_shown(active, first):
    ids = [str(i) for i in range(9)]
    assert shown_ids(ids, ids[active]) == ids[first : first + MAX_SHOWN]


def test_nine_configurations_say_how_many_are_shown(stack):
    for _ in range(6):
        stack.service.add()
    stack.show_all()
    assert len(stack.job.data["layouts"]) == MAX_SHOWN
    assert "6 of 9 shown" in stack.viewer.ax.get_title()


def test_a_stack_is_no_ghost_for_an_inspected_system(stack):
    stack.show_all()
    stack.viewer.show_inspection(CookeTriplet(), "Trial 1")
    wait_for(stack.qapp, lambda: stack.viewer.scene.preview is not None, 60)
    ghosts = stack.viewer.scene.preview.ghost
    assert ghosts and len(ghosts) < len(stack.job.data["primitives"])
    assert "layouts" not in stack.viewer._preview_ghost
    stack.viewer.end_inspection()
    stack.wait()
    assert stack.names() == stack.shown()


def _guides(stack):
    return [a for a in stack.viewer.ax.get_children() if a.get_gid() == GUIDE]


def test_guide_lines_join_only_the_surfaces_beside_a_gap_that_differs(stack):
    stack.show_all()
    assert _guides(stack) == []
    gap = next(
        k for k in _parameters(stack) if k.name == "thickness" and k.surface == 2
    )
    stack.service.cells.add_row(gap)
    stack.service.cells.set_values({(gap, stack.ids()[1]): 12.0})

    def shifts():
        return sorted(
            abs(line.get_xdata()[1] - line.get_xdata()[0]) for line in _guides(stack)
        )

    wait_for(stack.qapp, lambda: len(shifts()) == 4 and shifts()[-1] > 1.0)
    # Surface 2 stays, apart from the sag at its automatic semi-diameter.
    assert shifts()[0] < 0.5
    stack.service.cells.remove_row(gap)
    wait_for(stack.qapp, lambda: _guides(stack) == [])


def test_a_resize_refits_the_names_without_drawing_the_stack_again(stack, monkeypatch):
    stack.show_all()
    drawn = []
    monkeypatch.setattr(stack.viewer, "reset_view", lambda: drawn.append(True))
    canvas, axes = stack.viewer.canvas, stack.viewer.ax
    left = axes.get_xlim()[0]
    canvas.resize(canvas.width(), canvas.height() - 20)
    stack.qapp.processEvents()
    assert axes.get_xlim()[0] == left
    canvas.resize(canvas.width() // 2, canvas.height())
    stack.qapp.processEvents()
    assert axes.get_xlim()[0] < left  # the names need more room, in mm
    assert not drawn


def test_the_names_take_the_place_of_the_y_axis(stack):
    def y_numbers():
        stack.viewer.canvas.draw()
        axis = stack.viewer.ax.yaxis
        return [t.get_text() for t in axis.get_ticklabels() if t.get_visible()]

    assert y_numbers() and stack.viewer.ax.get_ylabel()
    stack.show_all()
    assert not y_numbers() and not stack.viewer.ax.get_ylabel()
    stack.click_tab(0)
    stack.wait()
    assert y_numbers() and stack.viewer.ax.get_ylabel()


def test_the_lens_bodies_set_the_same_limits_as_patches(stack):
    stack.show_all()
    axes = stack.viewer.ax
    bodies = [p for p in axes.patches if isinstance(p, Polygon)]
    assert len(bodies) == 9  # three lenses in each of three layouts
    reference = Figure().add_subplot()
    ours = Figure().add_subplot()
    for body in bodies:
        reference.add_patch(Polygon(body.get_xy(), closed=True))
        ours.update_datalim(body.get_xy())
    assert_allclose(ours.dataLim.get_points(), reference.dataLim.get_points())
    z0, y0 = axes.dataLim.get_points()[0]
    z1, y1 = axes.dataLim.get_points()[1]
    for body in bodies:
        z, y = body.get_xy().T
        assert z0 <= z.min() and z.max() <= z1 and y0 <= y.min() and y.max() <= y1


def _finish_jobs(stack):
    """Wait for every job, also one whose drawing must not appear."""
    wait_for(stack.qapp, lambda: not stack.viewer.connector.calculation_jobs.running, 60)
    stack.wait()


@pytest.mark.parametrize("start", ["one", "all"])
def test_a_quick_return_keeps_the_view_that_was_asked_for(stack, start):
    if start == "all":
        stack.show_all()
    here = stack.strip.currentIndex()
    there = stack.ids().index(stack.active()) if start == "all" else 3
    stack.click_tab(there)
    stack.click_tab(here)
    _finish_jobs(stack)
    assert stack.strip.stacked == (start == "all")
    assert ("layouts" in stack.job.data) == stack.strip.stacked
    assert bool(stack.names()) == stack.strip.stacked


@pytest.mark.parametrize("setting", ["align", "rays"])
def test_a_setting_changed_back_keeps_its_drawing(stack, setting):
    stack.show_all()
    rays = stack.viewer.num_rays_spinbox
    before = stack.job.context["parameters"]
    if setting == "align":
        chosen = stack.view.align.currentIndex()
        stack.view.align.setCurrentIndex(1 - chosen)
        stack.view.align.setCurrentIndex(chosen)
    else:
        value = rays.value()
        for number in (value + 2, value):
            rays.setValue(number)
            stack.job.request()
    _finish_jobs(stack)
    assert stack.job.context["parameters"] == before


def test_all_hides_the_fit_view_pill_of_a_zoomed_layout(stack):
    stack.viewer.ax.set_xlim(0, 10)
    assert not stack.viewer.fit_view_pill.isHidden()
    stack.show_all()
    assert stack.viewer.fit_view_pill.isHidden()


def _click(stack, x, y):
    """Click a matplotlib canvas point with the mouse."""
    canvas = stack.viewer.canvas
    ratio = canvas.device_pixel_ratio
    point = QPoint(round(x / ratio), round(canvas.height() - y / ratio))
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=point)
    stack.qapp.processEvents()


def test_only_a_layout_or_its_name_switches(stack):
    stack.show_all()
    active = stack.active()

    def between_two_layouts():
        low, high = (stack.job.data["layouts"][i] for i in (2, 1))
        z = sum(low["bounds"][:2]) / 2
        gap = (low["bounds"][3] + high["bounds"][2]) / 2
        return stack.viewer.ax.transData.transform((z, gap))

    # Each point is taken just before its click: the canvas height follows the
    # status text below it.
    for point in (
        lambda: (stack.viewer.ax.bbox.x0 + stack.viewer.ax.bbox.width / 2, 3),
        lambda: (stack.viewer.figure.bbox.width - 3, stack.viewer.ax.bbox.y0 + 40),
        between_two_layouts,
    ):
        stack.qapp.processEvents()
        stack.viewer.canvas.draw()
        _click(stack, *point())
        assert stack.active() == active
    other = stack.ids()[2]
    stack.viewer.canvas.draw()
    name = stack.view.name_extent(other)
    _click(stack, name.x0 + name.width / 2, name.y0 + name.height / 2)
    assert stack.active() == other


def test_a_name_with_dollar_signs_is_drawn_as_it_is(stack):
    first, second = stack.ids()[:2]
    stack.service.update(first, name="cost $5 to $6")
    stack.service.update(second, name="$\\foo$")
    stack.show_all()
    stack.viewer.canvas.draw()  # invalid math would raise here
    assert "cost $5 to $6" in stack.names() and "$\\foo$" in stack.names()
    assert not stack.viewer.ax.title.get_parse_math()
