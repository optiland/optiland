"""Shared fixtures for optiland_gui tests."""

from __future__ import annotations

import os

import pytest

import optiland.backend as be

# Opening the Materials workspace starts Chromium, which can segfault on headless
# CI runners. Every window test uses the matplotlib map instead; the web view has
# its own tests in test_glass_map_view.py, which do not read this variable.
os.environ["OPTILAND_GUI_NO_WEBENGINE"] = "1"


@pytest.fixture(autouse=True)
def _isolate_gui_state(tmp_path):
    """Keep GUI tests from reading or writing real user settings, recovery or cache.

    Uses a private ``MonkeyPatch``, not the shared ``monkeypatch`` fixture: an
    autouse request would create the shared instance before every widget fixture,
    so its undo would run after the widgets are destroyed and segfault on tests
    that patch Qt objects.
    """
    from PySide6.QtCore import QSettings

    from optiland_gui.services import preferences as prefs
    from optiland_gui.services import recent_files as recents
    from optiland_gui.services import recovery, thumbnails

    prev_format = QSettings.defaultFormat()
    qsettings_dir = tmp_path / "qsettings"
    qsettings_dir.mkdir(exist_ok=True)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(
        QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(qsettings_dir)
    )

    isolated = QSettings(str(qsettings_dir / "gui.ini"), QSettings.Format.IniFormat)
    prev_prefs = prefs._instance
    prev_recents = recents._instance
    prefs.set_preferences(prefs.Preferences(isolated))
    recents.set_recent_files(recents.RecentFiles(isolated))

    rec_dir = str(tmp_path / "recovery")
    thumb_dir = tmp_path / "thumbnails"
    patch = pytest.MonkeyPatch()
    patch.setattr(recovery, "recovery_dir", lambda: rec_dir)
    patch.setattr(thumbnails, "default_cache_dir", lambda: thumb_dir)
    try:
        yield
    finally:
        patch.undo()
        prefs.set_preferences(prev_prefs)
        recents.set_recent_files(prev_recents)
        QSettings.setDefaultFormat(prev_format)


@pytest.fixture(autouse=True)
def _release_held_modifiers():
    """Release a modifier key that a test left held.

    After a key or mouse event with a modifier, Qt reports the modifier as held,
    process-wide, until the next event without one. A later test would then
    extend a table selection instead of replacing it, for example.
    """
    yield
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QWidget

    if QApplication.instance() is None:
        return
    if QApplication.keyboardModifiers() != Qt.KeyboardModifier.NoModifier:
        QTest.keyRelease(QWidget(), Qt.Key.Key_Control)


@pytest.fixture(scope="session")
def qapp():
    """Session-scoped QApplication required by PySide6 signal/thread machinery."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


@pytest.fixture
def highlighting_connector(qapp, minimal_optic):
    """Real document and worker service for selection/presentation integration."""
    from PySide6.QtCore import QCoreApplication, QEvent

    from optiland_gui.optiland_connector import OptilandConnector
    from tests.gui.test_calculation_jobs import wait_for

    connector = OptilandConnector()
    connector.load_optic_from_object(minimal_optic)
    yield connector
    connector.calculation_jobs.shutdown()
    wait_for(qapp, lambda: connector.calculation_jobs._process is None)
    connector.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture()
def minimal_optic():
    """A 4-surface singlet (object, lens front, lens back/stop, image).

    EPD = 10 mm, single on-axis angle field (y=0°), wavelength 0.55 µm primary.
    """
    from optiland.optic import Optic

    optic = Optic()
    optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    optic.surfaces.add(
        index=1,
        radius=50.0,
        thickness=5.0,
        material="N-BK7",
        is_stop=False,
    )
    optic.surfaces.add(
        index=2,
        radius=-50.0,
        thickness=45.0,
        is_stop=True,
    )
    optic.surfaces.add(index=3, radius=be.inf, thickness=0.0)

    optic.set_aperture(aperture_type="EPD", value=10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(value=0.55, is_primary=True)
    optic.updater.update()
    return optic
