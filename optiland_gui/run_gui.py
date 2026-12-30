"""Entry point for launching the Optiland GUI application.

This module initializes the :class:`~PySide6.QtWidgets.QApplication` and the
:class:`~optiland_gui.main_window.MainWindow`, starting the event loop to run
the graphical user interface for Optiland. A branded splash with real load
stages is shown only when startup is slow.

Authors:
    Manuel Fragata Mendes, 2025
"""

from __future__ import annotations

import ctypes
import os
import sys

from PySide6.QtCore import QLocale
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from .config import APPLICATION_NAME, OPTILAND_ICON_PATH, ORGANIZATION_NAME
from .resources import resources_rc  # noqa: F401
from .services.preferences import read_interface_zoom
from .theme import load_fonts, make_app_font
from .utils.plot_theme import apply_token_colors
from .widgets.splash import STAGES, StartupSplash

#: Marker env var indicating ``QT_SCALE_FACTOR`` was set by Optiland itself.
OWN_SCALE_FACTOR_ENV = "OPTILAND_GUI_SCALE_FACTOR"


def _apply_interface_zoom() -> None:
    """Export ``QT_SCALE_FACTOR`` from the stored interface zoom.

    Must run before the ``QApplication`` exists. Nothing is set at 100 %, and an
    externally set ``QT_SCALE_FACTOR`` (without :data:`OWN_SCALE_FACTOR_ENV`)
    is respected.
    """
    if "QT_SCALE_FACTOR" in os.environ and os.environ.get(OWN_SCALE_FACTOR_ENV) != "1":
        return
    os.environ.pop("QT_SCALE_FACTOR", None)
    os.environ.pop(OWN_SCALE_FACTOR_ENV, None)
    zoom = read_interface_zoom()
    if zoom != 100:
        os.environ["QT_SCALE_FACTOR"] = f"{zoom / 100:g}"
        os.environ[OWN_SCALE_FACTOR_ENV] = "1"


def create_application(argv: list[str] | None = None) -> QApplication:
    """Create the ``QApplication`` with the shared GUI defaults.

    Sets the default locale to en_US (so numbers never use decimal commas),
    applies the stored interface zoom through ``QT_SCALE_FACTOR`` (before the
    ``QApplication`` exists, only when it is not 100 %), registers the bundled
    fonts and applies the application font. Use this in every entry point that
    builds a GUI.

    Args:
        argv: Command line arguments; defaults to ``sys.argv``.

    Returns:
        The ``QApplication`` instance (an existing one is reused).
    """
    QLocale.setDefault(QLocale(QLocale.Language.English, QLocale.Country.UnitedStates))
    app = QApplication.instance()
    if app is None:
        _apply_interface_zoom()
        app = QApplication(sys.argv if argv is None else argv)
    load_fonts()
    app.setFont(make_app_font())
    # First launch is dark: figures created before the theme loads (F12).
    apply_token_colors(True)
    return app


def main() -> None:
    """Application entry point."""
    if sys.platform == "win32":
        myappid = f"{ORGANIZATION_NAME}.{APPLICATION_NAME}.1.0"
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)

    # Force XCB (X11) on Linux to avoid BadWindow / X_ConfigureWindow crashes
    # caused by incompatibility between the VTK/OpenGL render pipeline and the
    # Qt Wayland backend.  This must be set before QApplication is created.
    if sys.platform.startswith("linux"):
        os.environ["QT_QPA_PLATFORM"] = "xcb"

    app = create_application(sys.argv)
    app.setWindowIcon(QIcon(OPTILAND_ICON_PATH))

    # The splash appears only if startup outlasts SHOW_AFTER_MS. The heavy
    # imports and the window construction below report real stages to it.
    splash = StartupSplash()
    splash.report(STAGES[0], 0.02)
    import optiland.optimization  # slow; reported in two steps

    # Loads PyTorch behind the splash. Otherwise the first switch to it in the
    # preferences would block the window for seconds.
    optiland.backend.list_available_backends()

    splash.report(STAGES[0], 0.15)
    from .main_window import MainWindow

    splash.report(STAGES[0], 0.25)

    window = MainWindow(progress=splash.report)
    window.show()
    splash.finish()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
