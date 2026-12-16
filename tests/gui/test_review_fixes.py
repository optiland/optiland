"""Regression tests for the GUI design-system review findings."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from PySide6.QtCore import QByteArray, QSettings
from PySide6.QtWidgets import QApplication, QPushButton, QToolButton

import optiland_gui
from optiland_gui.layout_store import LayoutStore
from optiland_gui.theme import fonts
from optiland_gui.theme.engine import current_theme
from optiland_gui.theme.qss import render_qss_text
from optiland_gui.theme.tokens import PALETTES, resolve_tokens
from optiland_gui.widgets.layout_popover import LayoutPopover

GUI_DIR = Path(optiland_gui.__file__).parent
HEX = re.compile(r"#[0-9a-fA-F]{6}\b")

#: Files whose raw colour literals were moved into the token table.
TOKEN_ONLY_FILES = (
    "dash_panel.py",
    "lens_editor.py",
    "layout_highlighting.py",
    "layout_presenter.py",
    "optimization_panel.py",
    "widgets/field_map.py",
    "widgets/dispersion_strip.py",
    "widgets/command_palette.py",
    "widgets/python_terminal.py",
    "services/analysis_plots.py",
)


@pytest.mark.parametrize("name", TOKEN_ONLY_FILES)
def test_no_raw_hex_outside_tokens(name):
    assert HEX.findall((GUI_DIR / name).read_text(encoding="utf-8")) == []


def test_accent_muted_is_not_violet():
    for mode in ("dark", "light"):
        value = PALETTES["A"][mode]["accent-muted"]
        r, g, b = (int(v) for v in re.findall(r"\d+", value)[:3])
        assert b > r and b > g, value


def test_dash_plot_colors_follow_tokens():
    from optiland_gui.dash_panel import _plot_colors

    for mode in ("dark", "light"):
        t = resolve_tokens(mode)
        colors = _plot_colors(mode)
        assert colors["fg"] == t["text-primary"]
        assert colors["accent"] == t["accent"]
        assert colors["series"][0] == t["plot-cycle-1"]
    assert _plot_colors("dark")["fg"] != _plot_colors("light")["fg"]


def test_dispersion_colors_follow_tokens():
    from optiland_gui.widgets.dispersion_strip import _colors

    assert _colors("light")["grid"] == resolve_tokens("light")["plot-grid"]
    assert _colors("dark")["current"] == resolve_tokens("dark")["text-primary"]


def test_command_palette_is_styled_by_the_template_in_both_modes():
    from optiland_gui.theme.qss import _template_text

    for mode in ("dark", "light"):
        qss = render_qss_text(_template_text(), resolve_tokens(mode), mode)
        assert "CommandPaletteWidget" in qss
        assert resolve_tokens(mode)["surface-popover"] in qss


def test_base_font_family_applies_in_dark_mode_and_splitter_has_no_text_border():
    from optiland_gui.theme.qss import _template_text

    for mode in ("dark", "light"):
        qss = render_qss_text(_template_text(), resolve_tokens(mode), mode)
        widget_rule = re.search(r"\nQWidget \{(.*?)\}", qss, re.S).group(1)
        assert "font-family" in widget_rule
        handle = re.search(r"\nQSplitter::handle \{(.*?)\}", qss, re.S)
        if handle:
            assert "3px solid" not in handle.group(1)


class _Host:
    def reset_workspace_action(self):
        pass

    def reset_windows_action(self):
        pass

    def prompt_save_named_layout(self):
        pass

    def named_layout_names(self):
        return ["R&D", "B"]

    def load_named_layout(self, name):
        return True

    def prompt_rename_named_layout(self, name):
        pass

    def delete_named_layout(self, name):
        pass


def test_layout_popover_rebuild_leaves_no_duplicate_buttons(qapp):
    popover = LayoutPopover(_Host())
    popover.rebuild()
    popover.rebuild()
    assert len(popover.findChildren(QPushButton, "layout-open")) == 2
    assert len(popover.findChildren(QToolButton, "layout-rename")) == 2
    assert len(popover.findChildren(QToolButton, "layout-delete")) == 2
    assert len(popover.findChildren(QPushButton)) == 3 + 2
    assert popover.layout_rows["R&D"].text() == "R&&D"
    popover.deleteLater()


def test_splash_report_does_not_pump_the_event_loop(qapp, monkeypatch):
    from optiland_gui.widgets.splash import STAGES, StartupSplash

    def boom(*_a, **_k):
        raise AssertionError("processEvents must not be called")

    monkeypatch.setattr(QApplication, "processEvents", boom)
    now = [0.0]
    splash = StartupSplash(clock=lambda: now[0], version="1")
    now[0] = 5.0
    splash.report(STAGES[0], 0.2)
    assert splash.card is not None and splash.visible
    splash.report(STAGES[1], 0.5)
    splash._timer.stop()
    splash.card.close()
    assert not splash.visible


def test_load_fonts_is_idempotent(qapp):
    first = fonts.load_fonts()
    assert fonts.load_fonts() == first
    assert fonts._loaded is not None


def test_icon_engine_hook_is_weak(qapp):
    from optiland_gui.theme import icons
    from optiland_gui.theme.engine import ThemeEngine

    engine = ThemeEngine()
    icons._hook(engine)
    icons._hook(engine)
    assert engine in icons._hooked_engines
    assert isinstance(icons._hooked_engines, type(icons.weakref.WeakSet()))


def test_migration_writes_cleaned_name_back(tmp_path):
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    settings.setValue("Layouts/Config1Geometry", QByteArray(b"g"))
    settings.setValue("Layouts/Config1State", QByteArray(b"s"))
    settings.setValue("Layouts/Config1Name", " a/b ")
    store = LayoutStore(settings)
    assert store.migrate_legacy_slots(3) == ["a-b"]
    assert settings.value("Layouts/Config1Name", type=str) == "a-b"


def test_nav_tree_accent_follows_theme(qapp):
    from optiland_gui.system_properties_panel import _NavTree

    engine = current_theme()
    previous = engine.mode
    tree = _NavTree()
    try:
        for mode in ("light", "dark"):
            engine.set_mode(mode)
            assert (
                tree.accent_color.name().lower()
                == resolve_tokens(mode)["accent"].lower()
            )
    finally:
        engine.set_mode(previous)
        tree.deleteLater()


def test_operand_category_colors_are_tokens():
    from optiland_gui.widgets.merit_table import CATEGORY_COLORS, category_color

    tokens = resolve_tokens("dark")
    assert all(name in tokens for name in CATEGORY_COLORS.values())
    assert category_color("nope").isValid()
