"""Tests for the preferences service, its migration and the Settings dialog."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QCheckBox, QComboBox, QSpinBox

from optiland_gui.services import preferences as prefs
from optiland_gui.settings_dialog import SettingsDialog


@pytest.fixture
def service(tmp_path, qapp):
    """A service on a throw-away ini file; never touches user settings."""
    settings = QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)
    svc = prefs.Preferences(settings)
    previous = prefs._instance
    prefs.set_preferences(svc)
    yield svc
    prefs.set_preferences(previous)


def test_defaults(service):
    assert service.get("appearance/theme") == "dark"
    assert service.get("appearance/density") == "comfortable"
    assert service.get("appearance/interface_zoom") == 100
    assert service.get("layout/show_home_on_launch") is True
    assert service.get("feedback/autosave_interval_min") == 2
    assert service.get("compute/backend") == "numpy"


def test_round_trip_and_changed_signal(service):
    seen: list[str] = []
    service.changed.connect(seen.append)
    service.set("appearance/theme", "light")
    service.set("appearance/theme", "light")  # no change, no signal
    service.set("appearance/reduce_motion", True)
    assert seen == ["appearance/theme", "appearance/reduce_motion"]
    # A second service on the same file sees the stored values with the right types.
    again = prefs.Preferences(service.settings())
    assert again.get("appearance/theme") == "light"
    assert again.get("appearance/reduce_motion") is True
    assert isinstance(again.get("appearance/interface_zoom"), int)


def test_validation_and_clamping(service):
    service.set("appearance/interface_zoom", 500)
    assert service.get("appearance/interface_zoom") == 150
    service.set("appearance/interface_zoom", 10)
    assert service.get("appearance/interface_zoom") == 90
    with pytest.raises(ValueError):
        service.set("appearance/theme", "purple")
    with pytest.raises(KeyError):
        service.get("nope/missing")


def test_register_is_idempotent_and_late_rows_appear(service, qapp):
    pref = prefs.Pref("viewer/test_rays", int, 7, "Rays", "", "Testing", minimum=1)
    try:
        dialog = SettingsDialog(service)
        assert "Testing" not in dialog.section_names()
        prefs.register_pref(pref)
        prefs.register_pref(pref)
        assert dialog.section_names().count("Testing") == 1
        spin = dialog.control("viewer/test_rays")
        assert isinstance(spin, QSpinBox)
        assert service.get("viewer/test_rays") == 7
        dialog.deleteLater()
    finally:
        prefs._registry.pop(pref.key, None)


def test_legacy_theme_migration(service):
    settings = service.settings()
    settings.setValue("theme", "C:/x/styles/light_theme.qss")
    assert service.get("appearance/theme") == "light"
    assert settings.value("preferences/appearance/theme") == "light"
    assert settings.value("theme") == "C:/x/styles/light_theme.qss"  # kept


def test_legacy_value_garbage_falls_back_to_default(service):
    service.settings().setValue("theme", "???")
    assert service.get("appearance/theme") == "dark"


def test_new_key_wins_over_legacy(service):
    service.settings().setValue("theme", "light")
    service.set("appearance/theme", "system")
    assert service.get("appearance/theme") == "system"


def test_restart_pending(service):
    assert service.restart_pending() == []
    service.set("appearance/interface_zoom", 120)
    assert service.restart_pending() == ["appearance/interface_zoom"]
    service.set("appearance/interface_zoom", 100)
    assert service.restart_pending() == []


def test_read_interface_zoom_without_app(service):
    service.settings().setValue("preferences/appearance/interface_zoom", "125")
    assert prefs.read_interface_zoom(service.settings()) == 125


def test_dialog_built_from_registry(service, qapp):
    dialog = SettingsDialog(service)
    names = dialog.section_names()
    # "Viewer" appears once the viewer panel has registered its settings.
    assert [n for n in names if n != "Viewer"] == [
        "Appearance",
        "Layout",
        "Compute",
        "Feedback",
    ]
    assert isinstance(dialog.control("appearance/theme"), QComboBox)
    assert isinstance(dialog.control("appearance/reduce_motion"), QCheckBox)
    # Controls write through and reflect external changes.
    dialog.control("appearance/reduce_motion").setChecked(True)
    assert service.get("appearance/reduce_motion") is True
    service.set("appearance/density", "compact")
    assert dialog.control("appearance/density").currentData() == "compact"
    dialog.deleteLater()


def test_dialog_restart_banner_and_dependent_rows(service, qapp):
    dialog = SettingsDialog(service)
    dialog.show()
    assert not dialog.banner.isVisible()
    dialog.control("appearance/interface_zoom").setValue(125)
    assert dialog.banner.isVisible()
    interval = dialog.control("feedback/autosave_interval_min")
    assert interval.isEnabled()
    dialog.control("feedback/autosave_recovery").setChecked(False)
    assert not interval.isEnabled()
    dialog.close()
    dialog.deleteLater()


def test_torch_disabled_when_not_importable(service, qapp, monkeypatch):
    monkeypatch.setattr(
        "importlib.util.find_spec", lambda name, *a, **k: None, raising=True
    )
    dialog = SettingsDialog(service)
    combo = dialog.control("compute/backend")
    index = combo.findData("torch")
    assert not combo.model().item(index).isEnabled()
    assert combo.model().item(combo.findData("numpy")).isEnabled()
    dialog.deleteLater()


def test_theme_pref_applies_to_engine(service, qapp):
    from optiland_gui.services.preference_apply import PreferenceApplier
    from optiland_gui.theme import ThemeEngine

    class _Window:
        def __init__(self):
            self.theme_engine = ThemeEngine(mode="dark")
            self.current_theme_path = "dark"
            self.loads = 0
            self.toast_manager = None
            self.connector = None

        def switch_theme(self, path):
            self.theme_engine.set_mode("light" if "light" in path else "dark")

        def load_stylesheets(self):
            self.loads += 1

    from PySide6.QtWidgets import QMainWindow

    host = QMainWindow()
    win = _Window()
    applier = PreferenceApplier.__new__(PreferenceApplier)
    from PySide6.QtCore import QObject

    QObject.__init__(applier)
    applier._window = win
    applier._prefs = service
    service.changed.connect(applier.apply)

    service.set("appearance/theme", "light")
    assert win.theme_engine.mode == "light"
    service.set("appearance/density", "compact")
    assert win.theme_engine.density == "compact" and win.loads == 1
    service.set("appearance/reduce_motion", True)
    assert win.theme_engine.reduce_motion is True
    service.set("appearance/theme", "dark")
    assert win.theme_engine.mode == "dark"
    host.deleteLater()


def test_system_theme_falls_back_to_dark_without_scheme(monkeypatch):
    from optiland_gui.services import preference_apply as pa

    monkeypatch.setattr(pa, "system_color_scheme", lambda: None)
    assert pa.resolve_theme_mode("system") == "dark"
    monkeypatch.setattr(pa, "system_color_scheme", lambda: "light")
    assert pa.resolve_theme_mode("system") == "light"
    assert pa.resolve_theme_mode("dark") == "dark"


def test_backend_and_precision_require_restart(service, qapp):
    from PySide6.QtCore import QObject
    from PySide6.QtWidgets import QMainWindow

    import optiland.backend as be
    from optiland_gui.services.preference_apply import PreferenceApplier

    assert prefs.BACKEND.restart is True
    assert prefs.PRECISION.restart is True

    initial_backend = be.get_backend()
    host = QMainWindow()
    applier = PreferenceApplier.__new__(PreferenceApplier)
    QObject.__init__(applier)
    applier._window = host
    applier._prefs = service
    service.changed.connect(applier.apply)

    service.set("compute/precision", "float32")
    assert "compute/precision" in service.restart_pending()
    assert be.get_backend() == initial_backend
    host.deleteLater()


def test_apply_interface_zoom_and_restart_env(service, monkeypatch):
    from optiland_gui import run_gui

    monkeypatch.delenv("QT_SCALE_FACTOR", raising=False)
    monkeypatch.delenv(run_gui.OWN_SCALE_FACTOR_ENV, raising=False)
    monkeypatch.setattr(
        run_gui, "read_interface_zoom", lambda: service.get("appearance/interface_zoom")
    )

    service.set("appearance/interface_zoom", 125)
    run_gui._apply_interface_zoom()
    assert run_gui.os.environ["QT_SCALE_FACTOR"] == "1.25"
    assert run_gui.os.environ[run_gui.OWN_SCALE_FACTOR_ENV] == "1"

    # Simulated restart after resetting zoom to 100 %: own env is cleared.
    service.set("appearance/interface_zoom", 100)
    run_gui._apply_interface_zoom()
    assert "QT_SCALE_FACTOR" not in run_gui.os.environ
    assert run_gui.OWN_SCALE_FACTOR_ENV not in run_gui.os.environ

    # Externally set QT_SCALE_FACTOR (no own marker) is respected.
    monkeypatch.setenv("QT_SCALE_FACTOR", "1.5")
    service.set("appearance/interface_zoom", 110)
    run_gui._apply_interface_zoom()
    assert run_gui.os.environ["QT_SCALE_FACTOR"] == "1.5"


def test_settings_dialog_sets_help_key(service, qapp):
    dialog = SettingsDialog(service)
    control = dialog.control("appearance/theme")
    assert control is not None
    assert control.property("helpKey") == "settings.theme"
    dialog.deleteLater()


class _FakeProcess:
    """Stands in for ``QProcess`` so no real process starts."""

    result: object = True
    last: _FakeProcess | None = None

    def __init__(self):
        type(self).last = self
        self.program = self.arguments = self.env = None

    def setProgram(self, program):
        self.program = program

    def setArguments(self, arguments):
        self.arguments = list(arguments)

    def setProcessEnvironment(self, env):
        self.env = env

    def startDetached(self):
        return type(self).result


class _Toasts:
    def __init__(self):
        self.seen: list[tuple[str, str]] = []

    def notify(self, message, severity):
        self.seen.append((message, severity))


@pytest.fixture
def restart(service, qapp, monkeypatch):
    """A restart applier with a fake ``QProcess`` and a recorded quit."""
    from PySide6.QtWidgets import QMainWindow

    from optiland_gui.services import preference_apply as pa

    quits: list[bool] = []
    monkeypatch.setattr(pa, "QProcess", _FakeProcess)
    monkeypatch.setattr(_FakeProcess, "result", True)
    monkeypatch.setattr(_FakeProcess, "last", None)
    monkeypatch.setattr(pa.QApplication, "quit", lambda: quits.append(True))
    host = QMainWindow()
    host.toast_manager = _Toasts()
    applier = pa.PreferenceApplier(host, service)
    yield applier, host.toast_manager, quits
    host.deleteLater()


@pytest.mark.parametrize(
    ("result", "ok"),
    [(True, True), ((True, 4242), True), (False, False), ((False, 0), False)],
)
def test_restart_handles_both_start_detached_results(restart, result, ok):
    applier, toasts, quits = restart
    _FakeProcess.result = result
    assert applier.restart_application() is ok
    assert quits == ([True] if ok else [])
    expected = [] if ok else [("Could not restart the application.", "error")]
    assert toasts.seen == expected


def test_restart_relaunches_entry_module_without_main_spec(restart, monkeypatch):
    import sys
    import types

    applier, _toasts, quits = restart
    _FakeProcess.result = (True, 4242)  # isolate the argument check
    # The in-process IPython kernel swaps in a __main__ with no spec, and the
    # console script is a plain file; neither must decide what is relaunched.
    monkeypatch.setitem(sys.modules, "__main__", types.ModuleType("__main__"))
    monkeypatch.setattr(sys, "argv", ["C:/env/Scripts/optiland", "lens.json"])
    assert applier.restart_application() is True
    proc = _FakeProcess.last
    assert proc.program == sys.executable
    assert proc.arguments == ["-m", "optiland_gui.run_gui", "lens.json"]
    assert quits == [True]
