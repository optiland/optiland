"""Apply preferences to a running main window.

:class:`PreferenceApplier` listens to the preferences service
and pushes theme, density, motion and backend changes into the window and the
theme engine live. It also follows the operating system color scheme when the
theme preference is "Follow system".
"""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from optiland_gui.config import THEME_DARK_PATH, THEME_LIGHT_PATH
from optiland_gui.services import preferences as prefs

if TYPE_CHECKING:
    from PySide6.QtWidgets import QMainWindow

logger = logging.getLogger(__name__)


def system_color_scheme() -> str | None:
    """Return ``"dark"``/``"light"`` from the OS, or ``None`` if unknown.

    Needs Qt 6.5 or newer (``QStyleHints.colorScheme``).
    """
    app = QGuiApplication.instance()
    hints = QGuiApplication.styleHints() if app is not None else None
    if hints is None or not hasattr(hints, "colorScheme"):
        return None
    from PySide6.QtCore import Qt

    scheme = hints.colorScheme()
    if scheme == Qt.ColorScheme.Dark:
        return "dark"
    if scheme == Qt.ColorScheme.Light:
        return "light"
    return None


def resolve_theme_mode(value: str) -> str:
    """Map the theme preference to a concrete mode.

    Args:
        value: ``"dark"``, ``"light"`` or ``"system"``.

    Returns:
        ``"dark"`` or ``"light"``. ``"system"`` becomes dark when the OS scheme
        is unknown.
    """
    if value == "system":
        return system_color_scheme() or "dark"
    return "light" if value == "light" else "dark"


class PreferenceApplier(QObject):
    """Keep a main window in step with the stored preferences.

    The window must provide ``theme_engine``, ``current_theme_path``,
    ``load_stylesheets()``, ``switch_theme()``, ``connector`` and
    ``toast_manager``; every attribute is read lazily.
    """

    def __init__(
        self, window: QMainWindow, service: prefs.Preferences | None = None
    ) -> None:
        """Create the applier.

        Args:
            window: The main window to configure.
            service: The preferences service; defaults to the process-wide one.
        """
        super().__init__(window)
        self._window = window
        self._prefs = service or prefs.preferences()
        self._prefs.changed.connect(self.apply)
        hints = QGuiApplication.styleHints() if QGuiApplication.instance() else None
        if hints is not None and hasattr(hints, "colorSchemeChanged"):
            hints.colorSchemeChanged.connect(self._on_system_scheme)

    def apply_startup(self) -> None:
        """Set theme state before the first stylesheet render.

        Sets the mode, density and motion without re-rendering; the caller's
        ``load_stylesheets()`` follows. Also installs the stored backend.
        """
        win = self._window
        engine = win.theme_engine
        mode = resolve_theme_mode(self._prefs.get(prefs.THEME.key))
        win.current_theme_path = THEME_DARK_PATH if mode == "dark" else THEME_LIGHT_PATH
        engine.set_density(self._prefs.get(prefs.DENSITY.key))
        engine.set_reduce_motion(self._prefs.get(prefs.REDUCE_MOTION.key))
        self._apply_backend(startup=True)

    def apply(self, key: str) -> None:
        """Apply the live effect of preference *key* (no-op for others)."""
        win = self._window
        if key == prefs.THEME.key:
            self._apply_theme()
        elif key == prefs.DENSITY.key:
            win.theme_engine.set_density(self._prefs.get(key))
            win.load_stylesheets()
        elif key == prefs.REDUCE_MOTION.key:
            win.theme_engine.set_reduce_motion(self._prefs.get(key))
            win.load_stylesheets()
        elif key == prefs.SIZE_CLASS.key:
            reapply = getattr(win, "reapply_size_class", None)
            if callable(reapply):
                reapply()

    def _apply_theme(self) -> None:
        mode = resolve_theme_mode(self._prefs.get(prefs.THEME.key))
        path = THEME_DARK_PATH if mode == "dark" else THEME_LIGHT_PATH
        self._window.switch_theme(path)

    def _on_system_scheme(self, *_: Any) -> None:
        if self._prefs.get(prefs.THEME.key) == "system":
            self._apply_theme()

    def _apply_backend(self, startup: bool = False) -> None:
        """Install the stored backend and precision in this process."""
        import optiland.backend as be

        name = self._prefs.get(prefs.BACKEND.key)
        changed = name != be.get_backend()
        try:
            if changed:
                be.set_backend(name)
            if name == "torch":
                be.set_precision(self._prefs.get(prefs.PRECISION.key))
        except Exception as exc:  # surface any backend failure
            logger.debug("Backend rejected.", exc_info=True)
            logger.warning("Could not switch backend to %s: %s", name, exc)
            self._prefs.set(prefs.BACKEND.key, be.get_backend())
            self._notify(f"Could not switch to {name}: {exc}", "error")
            return
        if changed and not startup:
            connector = getattr(self._window, "connector", None)
            if connector is not None:
                connector.opticChanged.emit()
            self._notify(f"Backend: {name}", "info")

    def _notify(self, message: str, severity: str) -> None:
        toast = getattr(self._window, "toast_manager", None)
        if toast is not None:
            toast.notify(message, severity)

    def reset_all_layouts(self) -> None:
        """Delete every named layout and restore the default arrangement."""
        win = self._window
        store = win.layout_store
        for name in store.names():
            store.delete(name)
        pm = getattr(win, "panel_manager", None)
        clear_auto = getattr(pm, "clear_saved_auto_layouts", None)
        if callable(clear_auto):
            clear_auto()
        win.reset_windows_action()
        self._notify("All layouts reset", "success")

    def restart_application(self) -> bool:
        """Start a new instance of the application and quit this one.

        Returns:
            ``True`` if a new process was started.
        """
        files = getattr(self._window, "files", None)
        if files is not None and not files.confirm_discard_changes():
            return False
        from optiland_gui import run_gui

        # Relaunch the entry-point module itself, not ``__main__``: the
        # Scripts terminal's in-process IPython kernel replaces ``__main__``
        # with a module that has no spec, and the ``optiland`` console script
        # has no module spec either.
        proc = QProcess()
        proc.setProgram(sys.executable)
        proc.setArguments(["-m", run_gui.__name__, *sys.argv[1:]])
        env = QProcessEnvironment.systemEnvironment()
        if env.value(run_gui.OWN_SCALE_FACTOR_ENV) == "1":
            env.remove("QT_SCALE_FACTOR")
            env.remove(run_gui.OWN_SCALE_FACTOR_ENV)
        proc.setProcessEnvironment(env)
        # Some PySide6 versions return ``(ok, pid)``, others only ``ok``.
        started = proc.startDetached()
        ok = started[0] if isinstance(started, tuple) else bool(started)
        if not ok:
            self._notify("Could not restart the application.", "error")
            return False
        QApplication.quit()
        return True
