"""Tests for the WebGL glass map host (bridge, queueing, assets)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

pytest.importorskip("PySide6.QtWebEngineWidgets")

from optiland_gui.services.glass_map_surface import MapSurface  # noqa: E402
from optiland_gui.widgets.glass_map_view import (  # noqa: E402
    ASSET_DIR,
    GlassMapView,
    _dumps,
)

SCENE = {
    "points": [
        {
            "key": "schott/N-BK7",
            "name": "N-BK7",
            "catalog": "schott",
            "x": 64.17,
            "y": 1.5168,
            "kind": "catalog",
            "in_palette": True,
        },
    ],
    "markers": [{"surface": 2, "x": 64.0, "y": 1.5, "kind": "glass", "focused": True}],
    "axes": {
        "x": {"key": "vd", "label": "Vd", "reversed": True},
        "y": {"key": "nd", "label": "nd"},
    },
    "normal_line": None,
}


@pytest.fixture
def view(qapp):
    v = GlassMapView(autoload=False)
    sent: list[str] = []
    v._run_js = sent.append  # type: ignore[method-assign]
    v.sent = sent  # type: ignore[attr-defined]
    yield v
    v.deleteLater()


def test_implements_protocol(view):
    assert isinstance(view, MapSurface)


def test_assets_exist():
    for name in (
        "index.html",
        "scene.js",
        "renderer.js",
        "interaction.js",
        "bridge.js",
    ):
        assert (ASSET_DIR / name).is_file(), name


def test_assets_have_no_network_urls():
    for path in ASSET_DIR.iterdir():
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"https?://|//cdn", text), path.name


def test_calls_queue_until_ready_then_replay(view):
    view.set_theme({"bg": "#000"})
    view.set_scene(SCENE)
    view.set_scene(SCENE)  # coalesced
    view.highlight(["schott/N-BK7"])
    assert view.sent == []
    from PySide6.QtWidgets import QWidget

    view._web = QWidget()
    view._stack.addWidget(view._web)
    view._on_ready()
    assert view.is_ready and view._queue == []
    methods = [re.search(r'GM\.call\("(\w+)"', s).group(1) for s in view.sent]
    assert methods == ["set_theme", "set_scene", "highlight"]


def test_calls_after_ready_sent_immediately(view):
    view._ready = True
    view.set_design_markers([{"surface": 1, "x": 1.0, "y": 2.0}])
    assert len(view.sent) == 1
    assert "set_design_markers" in view.sent[0]


def test_scene_and_theme_serialisation(view):
    view._ready = True
    view.set_scene({**SCENE, "extra": float("nan")})
    view.set_theme({"bg": "#101010", "catalogs": {"schott": "#abc"}})
    scene_js, theme_js = view.sent
    payload = json.loads(json.loads(re.search(r'", (".*")\);$', scene_js).group(1)))
    assert payload["points"][0]["key"] == "schott/N-BK7"
    assert payload["extra"] is None
    assert "#101010" in theme_js


def test_dumps_numpy_scalars():
    np = pytest.importorskip("numpy")
    assert json.loads(_dumps({"a": np.float64(1.5), "b": np.arange(2)})) == {
        "a": 1.5,
        "b": [0, 1],
    }


def test_bridge_signals(view, qtbot=None):
    got: dict[str, list] = {k: [] for k in ["hov", "clk", "act", "drg", "rel"]}
    view.hovered.connect(lambda k: got["hov"].append(k))
    view.clicked.connect(got["clk"].append)
    view.activated.connect(got["act"].append)
    view.markerDragged.connect(lambda *a: got["drg"].append(a))
    view.markerReleased.connect(lambda *a: got["rel"].append(a))
    b = view._bridge
    b.hover("a/b")
    b.hover("")
    b.click("a/b")
    b.activate("a/b")
    view.set_scene(SCENE)  # x axis is Vd -> swap to (nd, vd)
    b.drag(2, 60.0, 1.6)
    b.release(2, 61.0, 1.7)
    assert got["hov"] == ["a/b", None]
    assert got["clk"] == ["a/b"] and got["act"] == ["a/b"]
    assert got["drg"] == [(2, 1.6, 60.0)]
    assert got["rel"] == [(2, 1.7, 61.0)]


def test_drag_no_swap_when_x_is_nd(view):
    seen = []
    view.markerDragged.connect(lambda *a: seen.append(a))
    view.set_scene({**SCENE, "axes": {"x": {"key": "nd"}, "y": {"key": "pgf"}}})
    view._bridge.drag(1, 1.5, 0.5)
    assert seen == [(1, 1.5, 0.5)]


def test_context_loss_requests_fallback_once(view):
    reasons: list[str] = []
    view.fallbackRequested.connect(reasons.append)
    view._bridge.contextLost("WebGL context lost")
    view._bridge.contextLost("again")
    assert reasons == ["WebGL context lost"]


def test_load_failure_requests_fallback(view):
    reasons: list[str] = []
    view.fallbackRequested.connect(reasons.append)
    view._on_load_finished(False)
    assert len(reasons) == 1


def test_drag_enabled_payload(view):
    view._ready = True
    view.set_drag_enabled(False, "mirror surface")
    assert "mirror surface" in view.sent[0]


@pytest.mark.skipif(
    bool(os.environ.get("CI")) and not os.environ.get("OPTILAND_REAL_WEBENGINE"),
    reason="Chromium segfaults headless on CI runners (xdist: node down); "
    "set OPTILAND_REAL_WEBENGINE=1 to run locally.",
)
def test_real_page_signals_ready(qapp):
    """Page loads from disk and the channel handshake reaches Python."""
    from PySide6.QtCore import QEventLoop, QTimer

    v = GlassMapView()
    loop = QEventLoop()
    v.ready.connect(loop.quit)
    v.fallbackRequested.connect(loop.quit)
    QTimer.singleShot(15000, loop.quit)
    loop.exec()
    # WebGL may be absent headless: fallback request is an accepted outcome.
    assert v.is_ready or v._failed
    print("REAL PAGE ready=", v.is_ready, "failed=", v._failed)
    v.deleteLater()


def test_asset_dir_is_a_directory():
    assert Path(ASSET_DIR).is_dir()
