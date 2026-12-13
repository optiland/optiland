"""Live preview frames glide between geometries instead of redrawing."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt

from optiland_gui.layout_presenter import present_2d_preview, reset_preview_state
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.viewer_panel import MatplotlibViewer
from tests.gui.test_calculation_jobs import wait_for


def _poly(offset=0.0, scale=1.0):
    xy = np.array([[0, -5], [2, -5], [2, 5], [0, 5], [0, -5]], dtype=float)
    return {
        "kind": "polygon",
        "xy": xy * [1.0, scale] + [offset, 0.0],
        "role": "lens",
        "surfaces": (0,),
        "linewidth": 1.0,
    }


def _ray(slope=0.0, points=3):
    z = np.linspace(-10, 10, points)
    return {
        "kind": "line",
        "xy": np.column_stack([z, slope * z]),
        "role": "ray",
        "surfaces": (),
        "chief": False,
        "color_index": 0,
        "linewidth": 1.0,
        "linestyle": "-",
        "label": "_nolegend_",
    }


def _scene(offset=0.0, slope=0.0, scale=1.0, points=3):
    return {
        "name": "",
        "primitives": [_ray(slope, points), _poly(offset, scale)],
        "annotations": [],
        "boundaries": {},
        "references": {},
    }


CONTEXT = {"document_id": "doc", "surface_identities": ("s0",)}


@pytest.fixture
def viewer(qapp):
    connector = OptilandConnector()
    widget = MatplotlibViewer(connector)
    widget.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    widget.resize(600, 400)
    widget.show()
    yield widget
    reset_preview_state(widget)
    widget.close()
    connector.calculation_jobs.shutdown()
    wait_for(qapp, lambda: connector.calculation_jobs._process is None)
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _settle(qapp, viewer):
    state = viewer._preview_state
    wait_for(
        qapp,
        lambda: state.anim is None or state.anim.state() == state.anim.State.Stopped,
    )


def test_artists_persist_and_glide_to_the_new_frame(qapp, viewer):
    ghost = _scene()
    present_2d_preview(viewer, ghost, CONTEXT, ghost)
    state = viewer._preview_state
    patch, line = state.polygons[0][0], state.lines[0][0]
    target = _scene(offset=3.0, slope=0.5)
    present_2d_preview(viewer, target, CONTEXT, ghost)
    assert viewer._preview_state is state
    assert state.polygons[0][0] is patch and state.lines[0][0] is line
    # Halfway: strictly between the two frames, not at either end.
    from optiland_gui.layout_presenter import _apply_tween

    state.anim.stop()
    _apply_tween(viewer, state, 0.5)
    np.testing.assert_allclose(patch.get_xy()[0], [1.5, -5.0])
    np.testing.assert_allclose(line.get_ydata()[-1], 2.5)
    _apply_tween(viewer, state, 1.0)
    np.testing.assert_allclose(patch.get_xy(), target["primitives"][1]["xy"])
    np.testing.assert_allclose(line.get_ydata(), target["primitives"][0]["xy"][:, 1])


def test_animation_runs_and_ends_on_the_target(qapp, viewer):
    ghost = _scene()
    present_2d_preview(viewer, ghost, CONTEXT, ghost)
    target = _scene(offset=2.0)
    present_2d_preview(viewer, target, CONTEXT, ghost)
    state = viewer._preview_state
    assert state.anim.state() == state.anim.State.Running
    assert 120 <= state.anim.duration() <= 250
    _settle(qapp, viewer)
    np.testing.assert_allclose(
        state.polygons[0][0].get_xy(), target["primitives"][1]["xy"]
    )


def test_new_frame_retargets_from_the_current_interpolated_state(qapp, viewer):
    from optiland_gui.layout_presenter import _apply_tween

    ghost = _scene()
    present_2d_preview(viewer, ghost, CONTEXT, ghost)
    state = viewer._preview_state
    present_2d_preview(viewer, _scene(offset=4.0), CONTEXT, ghost)
    state.anim.stop()
    _apply_tween(viewer, state, 0.5)
    mid = state.polygons[0][0].get_xy().copy()
    present_2d_preview(viewer, _scene(offset=-4.0), CONTEXT, ghost)
    np.testing.assert_allclose(state.start["polygons"][0], mid)
    state.anim.stop()
    _apply_tween(viewer, state, 0.0)
    np.testing.assert_allclose(state.polygons[0][0].get_xy(), mid)


def test_vignetted_ray_with_new_vertex_count_glides_and_lands_exactly(qapp, viewer):
    ghost = _scene()
    present_2d_preview(viewer, ghost, CONTEXT, ghost)
    state = viewer._preview_state
    target = _scene(slope=0.3, points=5)
    present_2d_preview(viewer, target, CONTEXT, ghost)
    assert state.start["lines"][0].shape == (5, 2)
    state.anim.stop()
    from optiland_gui.layout_presenter import _apply_tween

    _apply_tween(viewer, state, 1.0)
    np.testing.assert_allclose(
        state.lines[0][0].get_xydata(), target["primitives"][0]["xy"]
    )


def test_changed_topology_rebuilds_instead_of_tweening(qapp, viewer):
    ghost = _scene()
    present_2d_preview(viewer, ghost, CONTEXT, ghost)
    first = viewer._preview_state
    other = _scene()
    other["primitives"].append(_ray(1.0))
    present_2d_preview(viewer, other, CONTEXT, ghost)
    assert viewer._preview_state is not first


def test_view_is_fitted_once_then_only_grows_smoothly(qapp, viewer):
    ghost = _scene()
    present_2d_preview(viewer, ghost, CONTEXT, ghost)
    fitted = viewer.ax.get_xlim() + viewer.ax.get_ylim()
    # A small change inside the view leaves the limits alone.
    present_2d_preview(viewer, _scene(offset=0.2), CONTEXT, ghost)
    _settle(qapp, viewer)
    np.testing.assert_allclose(viewer.ax.get_xlim() + viewer.ax.get_ylim(), fitted)
    # Geometry leaving the view grows it, over a glide, and never shrinks it.
    present_2d_preview(viewer, _scene(offset=40.0), CONTEXT, ghost)
    state = viewer._preview_state
    assert state.end_view is not None
    _settle(qapp, viewer)
    grown = viewer.ax.get_xlim()
    assert grown[1] > fitted[1]
    present_2d_preview(viewer, _scene(offset=0.0), CONTEXT, ghost)
    _settle(qapp, viewer)
    assert viewer.ax.get_xlim() == pytest.approx(grown)
    assert not viewer._user_initiated_view_change


def test_user_zoom_is_never_touched(qapp, viewer):
    ghost = _scene()
    present_2d_preview(viewer, ghost, CONTEXT, ghost)
    viewer.ax.set_xlim(0, 1)  # a manual zoom, flagged by the viewer
    assert viewer._user_initiated_view_change
    viewer.ax.set_ylim(0, 1)
    present_2d_preview(viewer, _scene(offset=40.0), CONTEXT, ghost)
    _settle(qapp, viewer)
    assert viewer.ax.get_xlim() == pytest.approx((0, 1))
    assert viewer.ax.get_ylim() == pytest.approx((0, 1))


def test_ghost_is_a_subtle_dashed_outline_under_the_rays(qapp, viewer):
    ghost = _scene()
    present_2d_preview(viewer, ghost, CONTEXT, ghost)
    (outline,) = viewer._preview_state.ghost
    assert not outline.get_fill()
    assert outline.get_alpha() < 1.0
    assert outline.get_linestyle() != "-"
    assert outline.get_zorder() < viewer._preview_state.lines[0][0].get_zorder()
