"""Matplotlib theme utilities for the Optiland GUI.

Provides :func:`apply_plot_theme`, which updates ``matplotlib.rcParams`` from
the design tokens whenever the user switches themes, and
:func:`style_figure`, which paints a figure's background from the same tokens
so a canvas never flashes white before its first draw.

Token values are read from :mod:`optiland_gui.theme.tokens` only (pure Python,
no ``QObject``), so worker threads can call these functions safely.

Author: Manuel Fragata Mendes, 2025
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib

from optiland_gui.theme import tokens as _tokens

if TYPE_CHECKING:
    from matplotlib.figure import Figure

_active_mode: str = _tokens.DEFAULT_MODE
_active_palette: str = _tokens.DEFAULT_PALETTE


def set_active_palette(palette: str) -> None:
    """Select the palette used by later calls to the helpers in this module.

    Args:
        palette: ``"A"`` (the only palette).
    """
    global _active_palette
    _active_palette = palette


def _params(is_dark: bool) -> dict[str, object]:
    mode = "dark" if is_dark else "light"
    return _tokens.plot_params(mode, _active_palette)


def apply_token_colors(is_dark: bool) -> None:
    """Apply only the colour rcParams (no colour cycle, colormap or grid style).

    Safe to call after another theme set its own cycle, so figures drawn by
    workers pick up the token backgrounds without changing ray colouring.

    Args:
        is_dark: ``True`` for dark theme, ``False`` for light theme.
    """
    global _active_mode
    _active_mode = "dark" if is_dark else "light"
    colors = {k: v for k, v in _params(is_dark).items() if k.endswith("color")}
    valid = {k: v for k, v in colors.items() if k in matplotlib.rcParams}
    matplotlib.rcParams.update(valid)


def apply_plot_theme(is_dark: bool) -> None:
    """Update ``matplotlib.rcParams`` to match the current app theme.

    This function applies a conservative set of overrides so that embedded
    plots remain readable in both dark and light mode.  It should be called
    whenever the user switches themes.

    Args:
        is_dark: ``True`` for dark theme, ``False`` for light theme.
    """
    global _active_mode
    _active_mode = "dark" if is_dark else "light"
    params = _params(is_dark)
    valid = {k: v for k, v in params.items() if k in matplotlib.rcParams}
    matplotlib.rcParams.update(valid)


def glass_map_theme(mode: str, palette: str | None = None) -> dict[str, str]:
    """Return the colour set of the glass map for *mode*, from the design tokens.

    Args:
        mode: ``"dark"`` or ``"light"``.
        palette: Palette name; defaults to the active palette.

    Returns:
        A dict with ``bg``, ``fg``, ``muted``, ``grid``, ``accent``, ``model``,
        ``user``, ``marker`` and ``card`` colours as ``#rrggbb`` strings.
    """
    t = _tokens.resolve_tokens(mode, palette or _active_palette)
    return {
        "bg": t["plot-fig-bg"],
        "fg": t["plot-text"],
        "muted": t["text-muted"],
        "grid": t["plot-grid"],
        "accent": t["accent"],
        "model": t["badge-teal"],
        "user": t["badge-violet"],
        "marker": t["text-primary"],
        "card": t["surface-2"],
    }


def style_figure(fig: Figure) -> Figure:
    """Set a figure's background colour from the active theme tokens.

    Call this where a GUI canvas creates its ``Figure``. Do not use it for
    figures that are exported or reported.

    Args:
        fig: The figure to style.

    Returns:
        The same figure, for chaining.
    """
    token = _tokens.resolve_tokens(_active_mode, _active_palette)["plot-fig-bg"]
    fig.set_facecolor(token)
    return fig
