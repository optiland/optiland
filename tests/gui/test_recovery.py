"""Dirty state, unsaved-changes prompt and autosave recovery (W2.5)."""

from __future__ import annotations

import json
import os
import time

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QSettings
from PySide6.QtWidgets import QMessageBox

from optiland.samples.objectives import CookeTriplet
from optiland_gui.main_window import MainWindow
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.services import preferences as prefs
from optiland_gui.services import recovery as rec

from .test_calculation_jobs import wait_for


def _record(source=None, saved_at=None, payload=None, name="Untitled"):
    payload = payload if payload is not None else CookeTriplet().to_dict()
    return {
        "version": rec.FORMAT_VERSION,
        "session": "old",
        "source": source,
        "name": name,
        "saved_at": time.time() if saved_at is None else saved_at,
        "payload": {**payload, "gui": {}},
    }


def _put(directory, name, record):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(record if isinstance(record, str) else json.dumps(record))
    return path


@pytest.fixture
def isolated(tmp_path, qapp):
    """Preferences backed by a temp ini file, restored afterwards."""
    service = prefs.Preferences(
        QSettings(str(tmp_path / "p.ini"), QSettings.Format.IniFormat)
    )
    previous = prefs._instance
    prefs.set_preferences(service)
    yield service
    prefs.set_preferences(previous)


@pytest.fixture
def connector(qapp, isolated):
    connector = OptilandConnector()
    connector.load_optic_from_object(CookeTriplet())
    yield connector
    connector.calculation_jobs.shutdown()
    wait_for(qapp, lambda: connector.calculation_jobs._process is None)
    connector.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def service(connector, tmp_path):
    svc = rec.RecoveryService(connector, str(tmp_path / "rec"))
    yield svc
    svc.shutdown()


# ------------------------------------------------------------- service
def test_dirty_edit_count_and_clean_after_save(connector, tmp_path):
    assert connector.is_modified()  # a sample load is unsaved work
    connector.save_optic_to_file(str(tmp_path / "a.json"))
    assert not connector.is_modified()
    assert connector.edits_since_save() == 0
    connector._undo_redo_manager.add_state(connector._capture_optic_state())
    connector._undo_redo_manager.add_state(connector._capture_optic_state())
    connector.set_modified(True)
    assert connector.edits_since_save() == 2


def test_snapshot_written_off_thread_and_cleaned_on_save(
    service, connector, qapp, tmp_path
):
    assert service.tick()
    wait_for(qapp, lambda: os.path.exists(service.path))
    with open(service.path, encoding="utf-8") as handle:
        record = json.load(handle)
    assert record["source"] is None and record["payload"]["surface_group"]
    assert not service.tick()  # nothing changed since the snapshot
    connector.save_optic_to_file(str(tmp_path / "saved.json"))
    wait_for(qapp, lambda: not os.path.exists(service.path))


def test_disabled_pref_writes_nothing(service, isolated):
    isolated.set(rec.ENABLED_KEY, False)
    assert not service.tick()
    assert not os.path.exists(service.path)


def test_clean_exit_removes_snapshot(service, qapp):
    service.tick()
    wait_for(qapp, lambda: os.path.exists(service.path))
    service.shutdown()
    assert not os.path.exists(service.path)


def test_never_overwrites_source(service, connector, qapp, tmp_path):
    source = tmp_path / "mine.json"
    connector.save_optic_to_file(str(source))
    before = source.read_bytes()
    connector.set_modified(True)
    service.tick()
    wait_for(qapp, lambda: os.path.exists(service.path))
    assert source.read_bytes() == before
    assert service.path != str(source)


# ---------------------------------------------------------------- scan
def test_scan_orders_and_filters(tmp_path):
    d = str(tmp_path / "rec")
    source = tmp_path / "src.json"
    source.write_text("{}")
    mtime = os.path.getmtime(source)
    _put(d, "newer.json", _record(str(source), mtime + 100, name="src.json"))
    _put(d, "stale.json", _record(str(source), mtime - 100))
    _put(d, "nosrc.json", _record(None, mtime + 50))
    _put(d, "bad.json", "{ not json")
    _put(d, "wrongver.json", {"version": 99})
    _put(d, "mine.json", _record(None, mtime + 10))
    found = rec.scan_recovery_files(d, skip="mine")
    assert [os.path.basename(i.path) for i in found] == ["newer.json", "nosrc.json"]
    assert found[0].name == "src.json"
    assert not os.path.exists(tmp_path / "rec" / "stale.json")  # stale and corrupt go
    assert not os.path.exists(tmp_path / "rec" / "bad.json")
    assert rec.scan_recovery_files(str(tmp_path / "missing")) == []


def test_restore_loads_content_without_a_path(connector):
    info = rec.RecoveryInfo(
        "x", "C:/gone.json", time.time(), "gone.json", _record()["payload"]
    )
    connector.new_system()
    assert not connector.is_modified()
    rec.restore_into(connector, info)
    assert connector.is_modified()
    assert connector.get_current_filepath() is None
    assert connector.get_optic().surface_group.num_surfaces == 8


# -------------------------------------------------------------- window
@pytest.fixture
def window_env(qapp, tmp_path, isolated, monkeypatch):
    monkeypatch.setenv("OPTILAND_GUI_NO_WEBENGINE", "1")
    directory = str(tmp_path / "recovery")
    monkeypatch.setattr(rec, "recovery_dir", lambda: directory)
    settings_dir = tmp_path / "settings"
    settings_dir.mkdir()
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(
        QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(settings_dir)
    )
    windows = []

    def make():
        window = MainWindow()
        windows.append(window)
        window.show()
        qapp.processEvents()
        return window

    make.directory = directory
    yield make
    for window in windows:
        window.panel_manager.python_terminal.shutdown_kernel()
        window.connector.calculation_jobs.shutdown()
        tolerancing = getattr(window.connector, "tolerancing_lane", None)
        if tolerancing is not None:
            tolerancing.shutdown()
        window._calculation_shutdown_complete = True
        window.close()
        window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_title_dot_untitled_and_path_tooltip(window_env, tmp_path):
    window = window_env()
    label = window.custom_title_bar_widget.project_label
    window.connector.new_system()
    assert label.text() == "Untitled"
    window.connector.set_modified(True)
    assert label.text() == "Untitled \u2022"
    path = str(tmp_path / "cooke_triplet.json")
    window.connector.load_optic_from_object(CookeTriplet())
    window.connector.save_optic_to_file(path)
    window._update_project_name_in_title_bar()
    assert label.text() == "cooke_triplet.json"
    assert label.toolTip() == os.path.abspath(path)
    window.connector.set_modified(True)
    assert label.text() == "cooke_triplet.json \u2022"


def test_prompt_text_with_edit_count(window_env, monkeypatch, tmp_path):
    window = window_env()
    path = str(tmp_path / "t.json")
    window.connector.load_optic_from_object(CookeTriplet())
    window.connector.save_optic_to_file(path)
    for _ in range(3):
        window.connector._undo_redo_manager.add_state(
            window.connector._capture_optic_state()
        )
    window.connector.set_modified(True)
    seen = []

    def answer(parent, title, text, *args):
        seen.append(text)
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "question", answer)
    assert not window.files.confirm_discard_changes()
    assert seen == ["Save changes to t.json?\n\n3 edits since last save"]
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Discard
    )
    assert window.files.confirm_discard_changes()


def test_kill_leaves_file_and_next_launch_offers_it(window_env, qapp):
    _put(window_env.directory, "dead.json", _record(None, name="Untitled"))
    _put(window_env.directory, "junk.json", "garbage")
    window = window_env()
    panel = window.panel_manager.home_panel
    wait_for(qapp, lambda: panel.banner.isVisibleTo(panel))
    assert "Untitled" in panel.banner_label.text()
    # a corrupt file is ignored, not offered
    assert not os.path.exists(os.path.join(window_env.directory, "junk.json"))
    panel.recoveryRestoreRequested.emit()
    assert window.connector.is_modified()
    assert window.connector.get_current_filepath() is None
    assert window.connector.get_optic().surface_group.num_surfaces == 8
    wait_for(qapp, lambda: not os.path.exists(f"{window_env.directory}/dead.json"))
    wait_for(qapp, lambda: not panel.banner.isVisibleTo(panel))


def test_discard_deletes_file_and_hides_banner(window_env, qapp):
    path = _put(window_env.directory, "dead.json", _record(None))
    window = window_env()
    panel = window.panel_manager.home_panel
    wait_for(qapp, lambda: panel.banner.isVisibleTo(panel))
    panel.recoveryDiscardRequested.emit()
    assert not panel.banner.isVisibleTo(panel)
    wait_for(qapp, lambda: not os.path.exists(path))


def test_no_banner_for_stale_file(window_env, qapp, tmp_path):
    source = tmp_path / "s.json"
    source.write_text("{}")
    _put(
        window_env.directory,
        "old.json",
        _record(str(source), os.path.getmtime(source) - 60),
    )
    window = window_env()
    panel = window.panel_manager.home_panel
    wait_for(qapp, lambda: not os.path.exists(f"{window_env.directory}/old.json"))
    assert not panel.banner.isVisibleTo(panel)


def test_home_tips_come_from_help_registry(window_env):
    window = window_env()
    tips = window.home_controller.tips()
    assert tips and all(": " in tip for tip in tips)
    assert window.panel_manager.home_panel.tip_label.text() in tips
