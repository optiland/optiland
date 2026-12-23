"""Pixel-level tests for the free-variable marker."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QImage, QPainter, QPalette
from PySide6.QtWidgets import QStyle, QStyleOptionViewItem

from optiland_gui.widgets import free_gauge as fg

DARK_SELECTION = QColor("#007ACC")
W, H = 140, 30


def _render(cell, value, *, selected=False, dark=True, background=None):
    bg = background or (DARK_SELECTION if selected else QColor("#2E2E2E"))
    image = QImage(W, H, QImage.Format.Format_ARGB32)
    image.fill(bg)
    painter = QPainter(image)
    option = QStyleOptionViewItem()
    option.state = QStyle.StateFlag.State_Enabled | QStyle.StateFlag.State_HasFocus
    if selected:
        option.state |= QStyle.StateFlag.State_Selected
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Base, QColor("#2E2E2E" if dark else "#FFFFFF"))
    option.palette = palette
    fg.paint_gauge(painter, QRectF(0, 0, W, H), cell, value, option=option)
    painter.end()
    return image, bg


def _changed(image, bg, x0, x1):
    return [
        (x, y)
        for x in range(x0, x1)
        for y in range(image.height())
        if image.pixelColor(x, y) != bg
    ]


BOUNDED = fg.GaugeCell(1, "radius", 10.0, 90.0)
UNBOUNDED = fg.GaugeCell(1, "thickness", None, None)


@pytest.mark.parametrize("cell", [BOUNDED, UNBOUNDED])
def test_marker_visible_and_not_selection_blue_on_selected_row(qapp, cell):
    image, bg = _render(cell, 40.0, selected=True)
    pixels = _changed(image, bg, 0, int(fg.LEFT_RESERVE))
    assert pixels, "pill must be painted on a selected row"
    # The pill core differs strongly from the selection color.
    core = image.pixelColor(int(fg.PILL_INSET) + 1, H // 2)
    assert abs(core.lightness() - DARK_SELECTION.lightness()) > 80
    assert core != DARK_SELECTION


def test_unselected_pill_uses_variable_hue_not_accent(qapp):
    image, bg = _render(UNBOUNDED, None)
    core = image.pixelColor(int(fg.PILL_INSET) + 1, H // 2)
    assert core.rgb() == fg.VARIABLE_DARK.rgb()
    assert core.rgb() != fg.ACCENT.rgb()


def test_unbounded_has_no_meter(qapp):
    image, bg = _render(UNBOUNDED, 5.0)
    assert not _changed(image, bg, W - fg.RIGHT_RESERVE, W)


def test_bounded_meter_sits_in_trailing_reserve_and_tracks_value(qapp):
    low, bg = _render(BOUNDED, 20.0)
    high, _ = _render(BOUNDED, 80.0)
    right = int(W - fg.RIGHT_RESERVE)
    assert _changed(low, bg, right, W)
    assert not _changed(low, bg, int(fg.LEFT_RESERVE), right)

    def filled(img):
        return sum(
            img.pixelColor(x, H // 2).rgb() == fg.VARIABLE_DARK.rgb()
            for x in range(right, W)
        )

    assert filled(high) > filled(low)


def test_pinned_meter_turns_warning_color(qapp):
    image, bg = _render(BOUNDED, 10.5)
    right = int(W - fg.RIGHT_RESERVE)
    colors = {image.pixelColor(x, H // 2).rgb() for x in range(right, W)}
    assert fg.WARNING.rgb() in colors
    normal, _ = _render(BOUNDED, 50.0)
    colors = {normal.pixelColor(x, H // 2).rgb() for x in range(right, W)}
    assert fg.WARNING.rgb() not in colors


def test_one_sided_pinned_shows_warning_dot(qapp):
    cell = fg.GaugeCell(1, "radius", 0.0, None)
    image, bg = _render(cell, 0.0)
    colors = {image.pixelColor(x, y).rgb() for x in range(W - 20, W) for y in range(H)}
    assert fg.WARNING.rgb() in colors


def test_text_padding_clears_marker_and_meter(qapp):
    rect = QRectF(0, 0, W, H)
    bounded = fg.text_rect(rect, BOUNDED)
    unbounded = fg.text_rect(rect, UNBOUNDED)
    assert bounded.left() >= fg.PILL_INSET + fg.PILL_WIDTH
    assert bounded.right() <= W - fg.METER_WIDTH - fg.METER_MARGIN
    assert unbounded.left() == bounded.left()
    assert unbounded.right() == W
    assert fg.text_padding(None) == (0, 0)


def test_painted_text_stays_inside_text_rect(qapp):
    image = QImage(W, H, QImage.Format.Format_ARGB32)
    bg = QColor("#2E2E2E")
    image.fill(bg)
    painter = QPainter(image)
    option = QStyleOptionViewItem()
    option.rect = QRectF(0, 0, W, H).toRect()
    option.font = qapp.font()
    option.state = QStyle.StateFlag.State_Enabled
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Base, bg)
    palette.setColor(QPalette.ColorRole.Text, QColor("white"))
    option.palette = palette
    fg.paint_value_text(painter, option, BOUNDED, "-1234567.8901234 very long")
    painter.end()
    area = fg.text_rect(option.rect, BOUNDED)
    ink = _changed(image, bg, 0, W)
    assert ink
    xs = [x for x, _ in ink]
    assert min(xs) >= area.left()
    assert max(xs) <= area.right()


def test_tooltip_states_bounds_and_pin(qapp):
    assert BOUNDED.describe(50.0) == "Variable · bounds [10, 90]"
    assert UNBOUNDED.tooltip == "Variable · unbounded"
    assert "pinned" in BOUNDED.describe(10.1)


def test_disabled_marker_is_dimmed(qapp):
    image = QImage(W, H, QImage.Format.Format_ARGB32)
    bg = QColor("#2E2E2E")
    image.fill(bg)
    painter = QPainter(image)
    fg.paint_gauge(
        painter, QRectF(0, 0, W, H), UNBOUNDED, None, dark=True, enabled=False
    )
    painter.end()
    core = image.pixelColor(int(fg.PILL_INSET) + 1, H // 2)
    assert core.rgb() != fg.VARIABLE_DARK.rgb()
    assert core.rgb() != bg.rgb()
