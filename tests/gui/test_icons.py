"""Themed icons: name resolution, recolouring, source hygiene and the spinner."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from PySide6.QtGui import QIcon

from optiland_gui.theme import ThemeEngine, register_theme, unregister_theme
from optiland_gui.theme.icons import (
    ICON_ALIASES,
    clear_icon_cache,
    icon,
    icon_file,
    icon_names,
)
from optiland_gui.widgets.ring_spinner import RingSpinner

GUI_ROOT = Path(__file__).resolve().parents[2] / "optiland_gui"
TESTS_ROOT = Path(__file__).resolve().parents[1]
CUSTOM = [
    "home",
    "design",
    "analysis",
    "optimization",
    "materials",
    "tolerancing",
    "scripts",
    "dash",
    "stop-surface",
    "asphere",
    "mirror",
    "image-plane",
    "fit-view",
]
_CALL = re.compile(r"""\bicon(?:_file)?\(\s*["']([\w-]+)["']""")
_GUI_SOURCES = [
    p
    for p in GUI_ROOT.rglob("*.py")
    if p.name != "resources_rc.py" and p.name != "icons.py"
]


@pytest.fixture
def engine(qapp):
    eng = ThemeEngine(mode="dark")
    register_theme(eng)
    clear_icon_cache()
    yield eng
    unregister_theme(eng)
    eng.deleteLater()
    clear_icon_cache()


def _opaque_pixels(ic, size=24):
    img = ic.pixmap(size, size).toImage()
    return {
        (x, y): img.pixelColor(x, y)
        for x in range(size)
        for y in range(size)
        if img.pixelColor(x, y).alpha() > 0
    }


def _used_names() -> set[str]:
    names: set[str] = set()
    for path in _GUI_SOURCES:
        names.update(_CALL.findall(path.read_text(encoding="utf-8")))
    return names


def test_every_name_used_in_code_resolves(qapp, engine):
    used = _used_names()
    sidebar_src = (GUI_ROOT / "widgets" / "sidebar.py").read_text(encoding="utf-8")
    used.update(
        re.findall(r'\("\w+", "\w+", "([\w-]+)", (?:True|False)\)', sidebar_src)
    )
    actions_src = (GUI_ROOT / "action_manager.py").read_text(encoding="utf-8")
    used.update(re.findall(r'glyph="([\w-]+)"', actions_src))
    assert {"run", "stop", "settings", "scripts", "dash"} <= used
    for name in sorted(used):
        assert not icon(name).isNull(), name


@pytest.mark.parametrize("name", CUSTOM + sorted(set(ICON_ALIASES)))
def test_each_glyph_and_alias_renders(qapp, engine, name):
    assert not icon(name).isNull()
    assert _opaque_pixels(icon(name))


def test_icon_names_lists_bundled_glyphs(qapp):
    names = set(icon_names())
    assert set(CUSTOM) <= names
    assert set(ICON_ALIASES.values()) <= names


def test_unknown_name_gives_null_icon(qapp, engine):
    assert icon("definitely-not-an-icon").isNull()


def test_recolour_changes_pixels_between_modes(qapp, engine):
    dark = _opaque_pixels(icon("design"))
    engine.set_mode("light")
    light = _opaque_pixels(icon("design"))
    assert dark.keys() == light.keys()
    assert dark != light
    dark_px = next(iter(dark.values()))
    light_px = light[next(iter(dark))]
    assert dark_px.lightness() > light_px.lightness()


def test_mode_override_and_cache_clear_on_theme_change(qapp, engine):
    explicit = _opaque_pixels(icon("home", mode="light"))
    assert explicit != _opaque_pixels(icon("home"))
    first = icon("home")
    assert icon("home") is first
    engine.set_mode("light")
    assert icon("home") is not first


def test_states_use_accent_and_disabled_tokens(qapp, engine):
    ic = icon("play", size=24)
    normal = ic.pixmap(24, 24, QIcon.Mode.Normal).toImage()
    active = ic.pixmap(24, 24, QIcon.Mode.Active).toImage()
    disabled = ic.pixmap(24, 24, QIcon.Mode.Disabled).toImage()
    assert normal != active
    assert normal != disabled
    assert active != disabled


def test_icon_file_writes_tinted_svg(qapp, engine):
    path = icon_file("close")
    assert path.endswith(".svg") and Path(path).is_file()
    text = Path(path).read_text(encoding="utf-8")
    assert "currentColor" not in text
    assert icon_file("close") == path
    assert icon_file("nope-nope") == ""


def test_no_legacy_theme_icon_paths_remain():
    needle = re.compile(r":/icons/(dark|light)\b|:/icons/\{(self\.)?(current_)?theme")
    offenders = []
    for root in (GUI_ROOT, TESTS_ROOT):
        for path in root.rglob("*.py"):
            if path.name == "resources_rc.py" or path == Path(__file__).resolve():
                continue
            if needle.search(path.read_text(encoding="utf-8")):
                offenders.append(str(path))
    assert not offenders
    assert not (GUI_ROOT / "resources" / "icons" / "dark").exists()
    assert not (GUI_ROOT / "resources" / "icons" / "light").exists()


def test_ring_spinner_paints_and_stops_when_hidden(qapp, engine):
    spinner = RingSpinner(24)
    spinner.show()
    qapp.processEvents()
    assert spinner.animation.state() == spinner.animation.State.Running
    image = spinner.grab().toImage()
    assert any(
        image.pixelColor(x, y).alpha() > 0
        for x in range(image.width())
        for y in range(image.height())
    )
    spinner.hide()
    assert spinner.animation.state() == spinner.animation.State.Stopped
    spinner.deleteLater()


def test_ring_spinner_respects_reduce_motion(qapp, engine):
    engine.set_reduce_motion(True)
    spinner = RingSpinner(24)
    spinner.show()
    qapp.processEvents()
    assert spinner.is_static()
    assert spinner.animation.state() == spinner.animation.State.Stopped
    image = spinner.grab().toImage()
    assert any(
        image.pixelColor(x, y).alpha() > 0
        for x in range(image.width())
        for y in range(image.height())
    )
    engine.set_reduce_motion(False)
    assert spinner.animation.state() == spinner.animation.State.Running
    spinner.deleteLater()
