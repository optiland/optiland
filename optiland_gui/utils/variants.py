"""Helpers for the ``variant`` dynamic property of buttons.

The application stylesheet styles ``QPushButton``/``QToolButton`` by the
``variant`` property: ``primary`` (filled accent), ``ghost`` (flat), ``danger``
(destructive or running stop) and the default, secondary. Each panel shows at
most one primary button; the filled button of a workspace's context bar counts
as that workspace's primary, so panels with one keep all of their own buttons
secondary or ghost.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget

__all__ = ["VARIANTS", "set_variant"]

#: Values of the ``variant`` property the stylesheet knows.
VARIANTS: tuple[str, ...] = ("primary", "secondary", "ghost", "danger")


def set_variant(widget: QWidget, variant: str) -> None:
    """Set the ``variant`` property of *widget* and repolish it when it changed.

    Args:
        widget: The button to style.
        variant: One of :data:`VARIANTS`.

    Raises:
        ValueError: If *variant* is not a known variant.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}.")
    if widget.property("variant") == variant:
        return
    widget.setProperty("variant", variant)
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
