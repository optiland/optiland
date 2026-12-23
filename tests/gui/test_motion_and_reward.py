"""Tests for motion tweening, metric tile flash, toast actions, and reward toast."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMainWindow, QPushButton
from shiboken6 import isValid

from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.optimization_panel import OptimizationPanel
from optiland_gui.services.preferences import preferences
from optiland_gui.theme import ThemeEngine, register_theme, unregister_theme
from optiland_gui.theme.motion import NumberTween, animate_number
from optiland_gui.widgets.metric_tile import MetricSpec, MetricTile
from optiland_gui.widgets.toast import ToastManager


@pytest.fixture
def motion_theme():
    engine = ThemeEngine(reduce_motion=False)
    register_theme(engine)
    yield engine
    unregister_theme(engine)


# ----------------------------------------------------------------------
# NumberTween & animate_number
# ----------------------------------------------------------------------
def test_number_tween_animates_and_completes(qapp, motion_theme):
    values: list[str] = []
    finished = []
    tween = NumberTween()
    started = tween.start(
        0.0,
        100.0,
        lambda v: f"{v:.1f}",
        values.append,
        on_finished=lambda: finished.append(True),
    )
    assert started is True
    assert tween.running is True
    QTest.qWait(260)
    assert tween.running is False
    assert finished == [True]
    assert values[-1] == "100.0"
    assert len(values) >= 2


def test_number_tween_snaps_when_reduce_motion(qapp, motion_theme):
    motion_theme.set_reduce_motion(True)
    values: list[str] = []
    finished = []
    tween = animate_number(
        10.0,
        42.5,
        values.append,
        lambda v: f"{v:.1f}",
        on_finished=lambda: finished.append(True),
    )
    assert tween is None
    assert values == ["42.5"]
    assert finished == [True]


def test_number_tween_snaps_when_preference_disabled(qapp, motion_theme):
    preferences().set("feedback/number_animations", False)
    values: list[str] = []
    tween = NumberTween()
    started = tween.start(1.0, 9.0, lambda v: f"{v:.2f}", values.append)
    assert started is False
    assert not tween.running
    assert values == ["9.00"]


# ----------------------------------------------------------------------
# MetricTile tween & delta flash
# ----------------------------------------------------------------------
def test_metric_tile_flash_better_worse_neutral(qapp, motion_theme):
    rms = MetricTile(MetricSpec("rms_axis", "RMS", "µm", 2, better="lower"))
    rms.resize(180, 90)
    rms.show()
    rms.update_metric(10.0, 10.0, [10.0], animate=False)
    assert not rms.flashing

    # Lower RMS is better -> success-bg flash
    rms.update_metric(8.0, 10.0, [10.0, 8.0], animate=True)
    assert rms.flashing
    assert rms._flash_color == motion_theme.color("success-bg")
    rms.finish_animation()
    QTest.qWait(320)
    assert not rms.flashing

    # Higher RMS is worse -> warning-bg flash
    rms.update_metric(12.0, 10.0, [10.0, 8.0, 12.0], animate=True)
    assert rms.flashing
    assert rms._flash_color == motion_theme.color("warning-bg")
    rms.finish_animation()
    rms.close()

    # Neutral metric (better=None) gets no flash
    efl = MetricTile(MetricSpec("efl", "EFL", "mm", 2, better=None))
    efl.resize(180, 90)
    efl.show()
    efl.update_metric(50.0, 50.0, [50.0], animate=False)
    efl.update_metric(60.0, 50.0, [50.0, 60.0], animate=True)
    assert not efl.flashing
    efl.finish_animation()
    efl.close()


def test_metric_tile_no_flash_when_reduce_motion(qapp, motion_theme):
    motion_theme.set_reduce_motion(True)
    mtf = MetricTile(MetricSpec("mtf", "MTF", "", 3, better="higher"))
    mtf.resize(180, 90)
    mtf.show()
    mtf.update_metric(0.5, 0.5, [0.5], animate=False)
    mtf.update_metric(0.7, 0.5, [0.5, 0.7], animate=True)
    assert not mtf.animating
    assert not mtf.flashing
    assert mtf.text() == "0.700"
    mtf.close()


# ----------------------------------------------------------------------
# Toast action button & reduce-motion
# ----------------------------------------------------------------------
def test_toast_action_button_fires_once_and_dismisses(qapp, motion_theme):
    window = QMainWindow()
    window.setGeometry(50, 50, 800, 600)
    window.show()
    manager = ToastManager(window)
    motion_theme.set_reduce_motion(True)

    calls: list[str] = []
    manager.notify(
        "Merit 10 -> 2 (-80 %) in 1.2 s",
        "success",
        action_text="Undo",
        action_callback=lambda: calls.append("undo"),
    )
    assert len(manager._stack) == 1
    toast = manager._stack[0]
    assert toast.pos() == manager._target_pos(0, toast)

    btn = toast.findChild(QPushButton, "ToastActionButton")
    assert btn is not None
    assert btn.text() == "Undo"
    QTest.mouseClick(btn, Qt.LeftButton)
    qapp.sendPostedEvents(None, QEvent.DeferredDelete)
    assert calls == ["undo"]
    assert manager._stack == []
    assert not isValid(toast)

    window.close()
    window.deleteLater()
    qapp.sendPostedEvents(None, QEvent.DeferredDelete)


# ----------------------------------------------------------------------
# Optimization reward toast
# ----------------------------------------------------------------------
def _make_panel_with_toast(qapp, monkeypatch):
    connector = OptilandConnector()
    calls: list[tuple[str, str, str | None, object]] = []

    class _FakeToastManager:
        def notify(
            self,
            message: str,
            severity: str = "info",
            sub_message: str | None = None,
            action_text: str | None = None,
            action_callback: object = None,
        ) -> None:
            calls.append((message, severity, action_text, action_callback))

    connector.toast_manager = _FakeToastManager()
    undo_calls: list[bool] = []
    monkeypatch.setattr(connector, "request_undo", lambda: undo_calls.append(True))
    panel = OptimizationPanel(connector)
    return panel, connector, calls, undo_calls


def test_optimization_reward_toast_shown_and_undo_works(qapp, monkeypatch):
    panel, connector, calls, undo_calls = _make_panel_with_toast(qapp, monkeypatch)
    monkeypatch.setattr(
        type(connector._optimization_service),
        "can_undo_applied",
        property(lambda _self: True),
    )
    panel._begin_monitor()
    panel._on_outcome(
        {
            "state": "applied",
            "initial_merit": 10.0,
            "final_merit": 2.0,
            "stale": False,
        }
    )
    panel._on_optimization_finished("Optimization finished.")

    assert len(calls) == 1
    message, severity, action_text, action_cb = calls[0]
    assert severity == "success"
    assert action_text == "Undo"
    assert "Merit 10 → 2 (−80 %) in " in message
    assert message.endswith(" s")
    assert callable(action_cb)
    action_cb()
    assert undo_calls == [True]
    panel.close()


def test_optimization_reward_toast_suppressed_cases(qapp, monkeypatch):
    panel, _connector, calls, _undo_calls = _make_panel_with_toast(qapp, monkeypatch)

    # 1. Improvement <= 1%
    panel._begin_monitor()
    panel._on_outcome(
        {
            "state": "applied",
            "initial_merit": 10.0,
            "final_merit": 9.95,
            "stale": False,
        }
    )
    panel._on_optimization_finished("Optimization finished.")
    assert calls == []

    # 2. Failed run
    panel._begin_monitor()
    panel._on_outcome(
        {
            "state": "applied",
            "initial_merit": 10.0,
            "final_merit": 2.0,
            "stale": False,
        }
    )
    panel._on_optimization_finished("Optimization failed: error")
    assert calls == []

    # 3. Preference disabled
    preferences().set("feedback/reward_toast", False)
    panel._begin_monitor()
    panel._on_outcome(
        {
            "state": "applied",
            "initial_merit": 10.0,
            "final_merit": 2.0,
            "stale": False,
        }
    )
    panel._on_optimization_finished("Optimization finished.")
    assert calls == []
    panel.close()
