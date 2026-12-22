"""The 3D viewer must never create a free-standing VTK window."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("vtk")

from optiland_gui import viewer_panel  # noqa: E402


@pytest.mark.skipif(sys.platform != "win32", reason="Windows render-window probe")
def test_render_window_is_platform_class_not_factory_probe():
    """The factory ``vtkRenderWindow()`` opens an unparented probe window."""
    window = viewer_panel._create_render_window()
    assert window is not None
    assert type(window).__name__ == "vtkWin32OpenGLRenderWindow"


def test_render_window_factory_default_off_windows(monkeypatch):
    monkeypatch.setattr(viewer_panel.sys, "platform", "linux")
    assert viewer_panel._create_render_window() is None


def test_hidden_viewer_does_not_initialize_interactor():
    calls = []
    stub = SimpleNamespace(
        isVisible=lambda: False,
        _initialized=False,
        iren=SimpleNamespace(Initialize=lambda: calls.append("init")),
    )
    viewer_panel.VTKViewer._initialize_interactor(stub)
    assert calls == []
    assert stub._initialized is False


def test_viewer_embeds_window_without_probe(qapp, monkeypatch):
    """Constructing the viewer must go through ``_create_render_window``."""
    monkeypatch.setattr(viewer_panel, "opengl_usable", lambda: True)
    calls = []
    real = viewer_panel._create_render_window
    monkeypatch.setattr(
        viewer_panel,
        "_create_render_window",
        lambda: calls.append(1) or real(),
    )
    connector = SimpleNamespace(
        calculation_jobs=SimpleNamespace(
            state_changed=SimpleNamespace(connect=lambda *_: None),
            progress=SimpleNamespace(connect=lambda *_: None),
            finished=SimpleNamespace(connect=lambda *_: None),
            set_target_visible=lambda *_: None,
        ),
        document_state=SimpleNamespace(
            changed=SimpleNamespace(connect=lambda *_: None)
        ),
    )
    viewer = viewer_panel.VTKViewer(connector)
    try:
        assert calls == [1]
        assert not viewer.isVisible()
        assert viewer._initialized is False
    finally:
        viewer.deleteLater()


def _stub_connector():
    return SimpleNamespace(
        calculation_jobs=SimpleNamespace(
            state_changed=SimpleNamespace(connect=lambda *_: None),
            progress=SimpleNamespace(connect=lambda *_: None),
            finished=SimpleNamespace(connect=lambda *_: None),
            set_target_visible=lambda *_: None,
        ),
        document_state=SimpleNamespace(
            changed=SimpleNamespace(connect=lambda *_: None)
        ),
    )


def test_viewer_without_opengl_shows_notice_and_never_touches_vtk(qapp, monkeypatch):
    """A machine without OpenGL must get a message, not a VTK pop-up and hang."""
    monkeypatch.setattr(viewer_panel, "opengl_usable", lambda: False)
    monkeypatch.setattr(
        viewer_panel,
        "_create_render_window",
        lambda: pytest.fail("render window created without OpenGL"),
    )
    viewer = viewer_panel.VTKViewer(_stub_connector())
    try:
        assert viewer._gl_ok is False
        assert not hasattr(viewer, "vtkWidget")
        # None of these may reach VTK or raise.
        viewer.render_optic()
        viewer.update_theme("dark")
        viewer.set_interaction_state(None)
        assert not hasattr(viewer, "_initialized")
    finally:
        viewer.deleteLater()


def test_opengl_probe_passes_off_windows(monkeypatch):
    from optiland_gui import opengl_probe

    opengl_probe.opengl_usable.cache_clear()
    monkeypatch.setattr(opengl_probe.sys, "platform", "linux")
    try:
        assert opengl_probe.opengl_usable() is True
    finally:
        opengl_probe.opengl_usable.cache_clear()


def test_startup_widgets_do_not_flash_as_top_level_windows(qapp):
    """Calling ``setVisible(True)`` on a parentless widget opens a window."""
    from PySide6.QtCore import QEvent, QObject

    from optiland_gui.widgets.sidebar import SidebarWidget

    shown = []

    class Spy(QObject):
        def eventFilter(self, obj, event):
            if event.type() == QEvent.Type.Show and obj.isWindow():
                shown.append(obj.objectName() or type(obj).__name__)
            return False

    spy = Spy()
    qapp.installEventFilter(spy)
    try:
        sidebar = SidebarWidget()
    finally:
        qapp.removeEventFilter(spy)
        sidebar.deleteLater()
    assert shown == []
