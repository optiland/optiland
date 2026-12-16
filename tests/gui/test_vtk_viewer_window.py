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
