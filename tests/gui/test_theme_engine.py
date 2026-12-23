"""Tests for the design-token theme engine, QSS template and bundled fonts."""

from __future__ import annotations

import re

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QLocale
from PySide6.QtGui import QFontDatabase

from optiland_gui.config import THEME_DARK_PATH, THEME_LIGHT_PATH
from optiland_gui.theme import (
    ThemeEngine,
    current_theme,
    load_fonts,
    register_theme,
    render_mode_qss,
    tokens,
    unregister_theme,
)
from optiland_gui.theme import engine as theme_engine_module
from optiland_gui.theme import fonts as fonts_module
from optiland_gui.theme.qss import TEMPLATE_PATH

MODES = tokens.MODES
PALETTES = tokens.PALETTE_NAMES
DENSITIES = tokens.DENSITIES


def _parse_rgb(value: str) -> tuple[float, float, float]:
    """Return an opaque #RRGGBB token as 0-1 floats."""
    assert re.fullmatch(r"#[0-9A-Fa-f]{6}", value), value
    return tuple(int(value[i : i + 2], 16) / 255 for i in (1, 3, 5))


def _luminance(value: str) -> float:
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(c) for c in _parse_rgb(value))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio between two opaque hex colours."""
    la, lb = _luminance(a), _luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("density", DENSITIES)
@pytest.mark.parametrize("palette", PALETTES)
@pytest.mark.parametrize("mode", MODES)
def test_template_renders_for_every_configuration(mode, palette, density):
    qss = render_mode_qss(mode, palette, density)
    assert "${" not in qss
    assert "/*@if" not in qss and "/*@endif" not in qss
    assert qss.count("{") == qss.count("}")
    assert "QPushButton" in qss and "#SidebarWidget" in qss


def test_template_has_no_raw_color_literals():
    text = TEMPLATE_PATH.read_text(encoding="utf-8")
    code = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    assert not re.findall(r"#[0-9A-Fa-f]{3,8}\b", code)
    assert not re.findall(r"\brgba?\(", code)


def test_template_declares_button_variants_for_both_button_classes():
    text = TEMPLATE_PATH.read_text(encoding="utf-8")
    for cls in ("QPushButton", "QToolButton"):
        for variant in ("primary", "ghost", "danger"):
            assert f'{cls}[variant="{variant}"]' in text


def test_template_keeps_parallel_work_package_anchors():
    text = TEMPLATE_PATH.read_text(encoding="utf-8")
    for anchor in ("W1.2 icons", "W1.3 chrome", "W1.4 panels"):
        assert f"/* == {anchor} == */" in text


def test_missing_token_raises():
    from optiland_gui.theme.qss import render_qss_text

    with pytest.raises(KeyError):
        render_qss_text("QWidget { color: ${no-such-token}; }", {}, "dark")


@pytest.mark.parametrize("palette", PALETTES)
@pytest.mark.parametrize("mode", MODES)
def test_text_contrast_meets_wcag_aa(mode, palette):
    t = tokens.resolve_tokens(mode, palette)
    for surface in ("surface-0", "surface-1", "surface-2"):
        for text in ("text-primary", "text-secondary"):
            assert contrast(t[text], t[surface]) >= 4.5, (text, surface)
        assert contrast(t["accent"], t[surface]) >= 3.0, surface
    assert contrast(t["on-accent"], t["accent"]) >= 3.0


@pytest.mark.parametrize("palette", PALETTES)
@pytest.mark.parametrize("mode", MODES)
def test_variable_marker_differs_from_selection(mode, palette):
    t = tokens.resolve_tokens(mode, palette)
    assert t["variable-marker"].lower() != t["selection-bg"].lower()


@pytest.mark.parametrize("name", ["dur-fast", "dur-base", "dur-slow"])
def test_reduce_motion_zeroes_durations(name):
    assert ThemeEngine().token(name) != "0"
    assert ThemeEngine(reduce_motion=True).token(name) == "0"


def test_engine_setters_emit_theme_changed_once_per_change(qapp):
    engine = ThemeEngine()
    seen: list[str] = []
    engine.themeChanged.connect(lambda: seen.append(engine.mode))
    engine.set_mode("dark")  # no change
    engine.set_mode("light")
    engine.set_palette("A")  # no change
    engine.set_density("comfortable")
    engine.set_reduce_motion(True)
    assert len(seen) == 3
    assert (engine.mode, engine.palette, engine.density) == (
        "light",
        "A",
        "comfortable",
    )
    assert engine.token("dur-base") == "0"
    with pytest.raises(ValueError):
        engine.set_mode("sepia")
    with pytest.raises(ValueError):
        engine.set_palette("B")


def test_engine_color_parses_hex_and_rgba(qapp):
    engine = ThemeEngine()
    assert engine.color("accent").name().lower() == engine.token("accent").lower()
    muted = engine.color("accent-muted")
    assert muted.isValid() and 0 < muted.alpha() < 255
    with pytest.raises(KeyError):
        engine.color("nope")


def test_current_theme_defaults_and_registration(qapp, monkeypatch):
    monkeypatch.setattr(theme_engine_module, "_registered", None)
    default = current_theme()
    assert (default.mode, default.palette, default.density) == (
        "dark",
        "A",
        "compact",
    )
    mine = ThemeEngine(mode="light")
    register_theme(mine)
    try:
        assert current_theme() is mine
    finally:
        unregister_theme(mine)
    assert current_theme() is default


def test_bundled_font_files_exist():
    for name in fonts_module.FONT_FILES:
        assert (fonts_module.FONTS_DIR / name).is_file(), name
    for licence in ("OFL-Inter.txt", "OFL-JetBrainsMono.txt"):
        assert (fonts_module.FONTS_DIR / licence).is_file(), licence


def test_fonts_register(qapp):
    families = load_fonts()
    assert fonts_module.UI_FAMILY in families
    assert fonts_module.MONO_FAMILY in families
    assert fonts_module.UI_FAMILY in QFontDatabase.families()
    font = fonts_module.make_app_font()
    assert font.family() == fonts_module.UI_FAMILY
    assert font.pixelSize() == 12


def test_create_application_sets_us_locale(qapp):
    from optiland_gui.run_gui import create_application

    previous = QLocale()
    QLocale.setDefault(QLocale(QLocale.Language.German, QLocale.Country.Germany))
    try:
        assert create_application([]) is qapp
        assert QLocale().name() == "en_US"
        assert QLocale().toString(10.5, "f", 1) == "10.5"
    finally:
        QLocale.setDefault(previous)


def test_plot_theme_reads_tokens_and_styles_figures():
    import matplotlib
    from matplotlib.figure import Figure

    from optiland_gui.utils.plot_theme import apply_plot_theme, style_figure

    saved = matplotlib.rcParams.copy()
    try:
        for is_dark in (True, False):
            apply_plot_theme(is_dark)
            t = tokens.resolve_tokens("dark" if is_dark else "light")
            assert matplotlib.colors.same_color(
                matplotlib.rcParams["axes.facecolor"], t["plot-bg"]
            )
            fig = style_figure(Figure())
            assert matplotlib.colors.same_color(fig.get_facecolor(), t["plot-fig-bg"])
        cycle = [c["color"] for c in matplotlib.rcParams["axes.prop_cycle"]]
        assert cycle == [
            tokens.resolve_tokens("light")[f"plot-cycle-{i}"] for i in range(1, 7)
        ]
    finally:
        matplotlib.rcParams.update(saved)


def test_main_window_switch_theme_round_trip(qapp, minimal_optic):
    from optiland_gui.main_window import MainWindow

    window = MainWindow()
    try:
        assert window.current_theme_path == THEME_DARK_PATH
        assert window.theme_engine.mode == "dark"
        assert current_theme() is window.theme_engine
        dark_qss = window.styleSheet()
        density = window.theme_engine.density
        assert dark_qss == render_mode_qss("dark", density=density)

        window.switch_theme(THEME_LIGHT_PATH)
        assert window.theme_engine.mode == "light"
        assert window.styleSheet() == render_mode_qss("light", density=density)

        window.switch_theme(THEME_DARK_PATH)
        assert window.theme_engine.mode == "dark"
        assert window.styleSheet() == dark_qss
        assert window.action_manager.get_action("dark_theme").isChecked()
    finally:
        window.panel_manager.python_terminal.shutdown_kernel()
        window.connector.calculation_jobs.shutdown()
        window._calculation_shutdown_complete = True
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
