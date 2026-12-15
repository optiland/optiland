"""Design tokens for the Optiland GUI.

This module is pure Python (no Qt) so it is safe to import from worker
threads, matplotlib helpers and tests. It is the *only* place in the GUI theme
code that may contain raw colour literals.

Layers:

1. **Palettes** (``PALETTES``): two candidate palettes, ``"A"`` (Event horizon:
   violet accent, cool graphite surfaces, cyan ``live``) and ``"B"`` (Aurora:
   violet chrome, teal ``live``). Gate G1 keeps only one.
2. **Semantic tokens** per mode (``dark`` / ``light``).
3. **Sizing** per density (``compact`` / ``comfortable``).
4. **Motion** (durations are zero when reduce-motion is on).

Later work packages append their tokens in a clearly labelled block below
(search for ``W1.2``, ``W1.3``, ``W1.4``).
"""

from __future__ import annotations

from typing import Final

MODES: Final[tuple[str, ...]] = ("dark", "light")
PALETTE_NAMES: Final[tuple[str, ...]] = ("A", "B")
DENSITIES: Final[tuple[str, ...]] = ("compact", "comfortable")

DEFAULT_MODE: Final[str] = "dark"
DEFAULT_PALETTE: Final[str] = "A"
DEFAULT_DENSITY: Final[str] = "compact"

#: Font stacks (no colour, kept here so the template has no literals).
FONT_FAMILY_UI: Final[str] = (
    '"Inter", "Segoe UI", "SF Pro Text", "Cantarell", "Helvetica Neue", sans-serif'
)
FONT_FAMILY_MONO: Final[str] = (
    '"JetBrains Mono", "Cascadia Mono", "Consolas", "Menlo", monospace'
)

# --------------------------------------------------------------------------
# Palette A "Event horizon"
# --------------------------------------------------------------------------
_A_DARK: dict[str, str] = {
    # Surfaces: canvas (0) to raised (3).
    "surface-0": "#17181B",
    "surface-1": "#1E2024",
    "surface-2": "#272A2F",
    "surface-3": "#31353B",
    "surface-popover": "#2A2D33",
    "fill-ghost": "#2C3037",
    "scrim": "rgba(0, 0, 0, 0.47)",
    # Text.
    "text-primary": "#E6E8EC",
    "text-secondary": "#A8AEB9",
    "text-muted": "#868D99",
    "text-disabled": "#5A606B",
    # Lines.
    "border": "#3A3E45",
    "border-strong": "#4B515A",
    # Accent (violet from the logo ring).
    "accent": "#8B80F5",
    "accent-hover": "#A39AFA",
    "accent-pressed": "#6F63DB",
    "accent-solid": "#5B4FCB",
    "accent-muted": "rgba(139, 128, 245, 0.18)",
    "on-accent": "#12102B",
    "focus-ring": "#A39AFA",
    "live": "#3CD3EA",
    # Status.
    "success": "#4CC38A",
    "success-bg": "rgba(76, 195, 138, 0.18)",
    "success-text": "#7FDDAA",
    "warning": "#F2B84B",
    "warning-bg": "rgba(242, 184, 75, 0.18)",
    "warning-text": "#F5CB78",
    "danger": "#EF6B73",
    "danger-bg": "rgba(239, 107, 115, 0.18)",
    "danger-text": "#F59AA0",
    "danger-hover": "#F58A91",
    "warning-solid": "#F2B84B",
    "on-warning": "#1E1F22",
    "on-badge": "#101010",
    "danger-pressed": "#D4515A",
    "on-danger": "#2B0A0D",
    "info": "#5AAEF0",
    "info-bg": "rgba(90, 174, 240, 0.16)",
    "info-text": "#8CC8F5",
    "selection-bg": "#3B3677",
    "variable-marker": "#E0A030",
    # Plots.
    "plot-bg": "#1E2024",
    "plot-fig-bg": "#1E2024",
    "plot-axes": "#4B515A",
    "plot-grid": "#33373D",
    "plot-text": "#C9CDD6",
    "plot-tick": "#A8AEB9",
    # Badges and provenance (same hue family in both palettes).
    "badge-amber": "#E0A030",
    "badge-amber-bg": "rgba(224, 160, 48, 0.18)",
    "badge-amber-text": "#F0C060",
    "badge-red": "#D9534F",
    "badge-red-bg": "rgba(217, 83, 79, 0.18)",
    "badge-red-text": "#F08A86",
    "badge-violet": "#9B7FD1",
    "badge-violet-bg": "rgba(155, 127, 209, 0.18)",
    "badge-violet-text": "#BCA6E4",
    "badge-teal": "#2BB3A3",
    "badge-teal-bg": "rgba(43, 179, 163, 0.18)",
    "badge-teal-text": "#6AD4C7",
    # Colours consumed through qproperty-* (QColor): #RRGGBB or #AARRGGBB.
    "q-item": "#C9CDD6",
    "q-muted": "#868D99",
    "q-selected-text": "#FFFFFF",
    "q-accent": "#A39AFA",
    "q-line": "#3F444C",
    "q-text": "#868D99",
    "q-dot": "#A39AFA",
    "q-marker": "#F2F4F6",
    "q-outline": "#11151A",
    # Matplotlib default colour cycle (unchanged behaviour).
    "plot-cycle-1": "#007ACC",
    "plot-cycle-2": "#FF6B35",
    "plot-cycle-3": "#4CAF50",
    "plot-cycle-4": "#9C27B0",
    "plot-cycle-5": "#FF9800",
    "plot-cycle-6": "#00BCD4",
}

_A_LIGHT: dict[str, str] = {
    "surface-0": "#EDEFF3",
    "surface-1": "#F6F7F9",
    "surface-2": "#FFFFFF",
    "surface-3": "#E3E6EB",
    "surface-popover": "#FFFFFF",
    "fill-ghost": "#E0E4EA",
    "scrim": "rgba(0, 0, 0, 0.15)",
    "text-primary": "#1F2328",
    "text-secondary": "#4A5361",
    "text-muted": "#6B7280",
    "text-disabled": "#A3A9B3",
    "border": "#D5D9E0",
    "border-strong": "#B4BBC6",
    "accent": "#5B47D6",
    "accent-hover": "#4A38BF",
    "accent-pressed": "#3C2DA3",
    "accent-solid": "#4F3FC4",
    "accent-muted": "rgba(91, 71, 214, 0.12)",
    "on-accent": "#FFFFFF",
    "focus-ring": "#5B47D6",
    "live": "#0B8FA6",
    "success": "#1E7B34",
    "success-bg": "rgba(30, 123, 52, 0.12)",
    "success-text": "#1E6B30",
    "warning": "#B26A00",
    "warning-bg": "rgba(178, 106, 0, 0.14)",
    "warning-text": "#7A4A00",
    "danger": "#B42318",
    "danger-bg": "rgba(180, 35, 24, 0.12)",
    "danger-text": "#A02015",
    "danger-hover": "#C62828",
    "warning-solid": "#FFD68A",
    "on-warning": "#3A2600",
    "on-badge": "#101010",
    "danger-pressed": "#8F1B12",
    "on-danger": "#FFFFFF",
    "info": "#0B6FB8",
    "info-bg": "rgba(11, 111, 184, 0.12)",
    "info-text": "#0B5C96",
    "selection-bg": "#DAD5F8",
    "variable-marker": "#B26A00",
    "plot-bg": "#FFFFFF",
    "plot-fig-bg": "#F5F6F8",
    "plot-axes": "#B4BBC6",
    "plot-grid": "#E1E5EB",
    "plot-text": "#333B45",
    "plot-tick": "#4A5361",
    "badge-amber": "#B26A00",
    "badge-amber-bg": "rgba(178, 106, 0, 0.14)",
    "badge-amber-text": "#7A4A00",
    "badge-red": "#B42318",
    "badge-red-bg": "rgba(180, 35, 24, 0.12)",
    "badge-red-text": "#A02015",
    "badge-violet": "#7A55C2",
    "badge-violet-bg": "rgba(122, 85, 194, 0.12)",
    "badge-violet-text": "#5F3FA3",
    "badge-teal": "#1B8F82",
    "badge-teal-bg": "rgba(27, 143, 130, 0.12)",
    "badge-teal-text": "#12695F",
    "q-item": "#343A40",
    "q-muted": "#6B7280",
    "q-selected-text": "#2A1F7A",
    "q-accent": "#5B47D6",
    "q-line": "#C4CAD1",
    "q-text": "#6B7280",
    "q-dot": "#5B47D6",
    "q-marker": "#212529",
    "q-outline": "#F8F9FA",
    "plot-cycle-1": "#007ACC",
    "plot-cycle-2": "#FF6B35",
    "plot-cycle-3": "#4CAF50",
    "plot-cycle-4": "#9C27B0",
    "plot-cycle-5": "#FF9800",
    "plot-cycle-6": "#00BCD4",
}

# --------------------------------------------------------------------------
# Palette B "Aurora": violet chrome, teal live data. Only overrides differ.
# --------------------------------------------------------------------------
_B_DARK_OVERRIDES: dict[str, str] = {
    "surface-0": "#16131F",
    "surface-1": "#1E1A2B",
    "surface-2": "#272238",
    "surface-3": "#322C47",
    "surface-popover": "#2A2540",
    "text-primary": "#E9E6F2",
    "text-secondary": "#AEA8C2",
    "text-muted": "#8C86A3",
    "text-disabled": "#5E5877",
    "border": "#3A3352",
    "border-strong": "#52496E",
    "accent": "#A78BFA",
    "accent-hover": "#BBA5FC",
    "accent-pressed": "#8B6CE8",
    "accent-solid": "#6446C8",
    "accent-muted": "rgba(167, 139, 250, 0.20)",
    "on-accent": "#1A1033",
    "focus-ring": "#C4B5FD",
    "live": "#2DD4BF",
    "selection-bg": "#43397A",
    "fill-ghost": "#2F2A40",
    "plot-bg": "#1E1A2B",
    "plot-fig-bg": "#1E1A2B",
    "plot-axes": "#52496E",
    "plot-grid": "#3A3352",
    "plot-text": "#CFCAE0",
    "plot-tick": "#AEA8C2",
    "q-accent": "#C4B5FD",
    "q-dot": "#C4B5FD",
    "q-line": "#443D5E",
}
_B_LIGHT_OVERRIDES: dict[str, str] = {
    "surface-0": "#EFEDF6",
    "surface-1": "#F7F6FB",
    "surface-3": "#E6E3F0",
    "text-secondary": "#4D4766",
    "border": "#D8D4E6",
    "border-strong": "#B9B3CF",
    "accent": "#6D4AE0",
    "accent-hover": "#5A38C9",
    "accent-pressed": "#472AAA",
    "accent-solid": "#5A3FCB",
    "accent-muted": "rgba(109, 74, 224, 0.12)",
    "focus-ring": "#6D4AE0",
    "live": "#0E8F80",
    "selection-bg": "#DDD3F8",
    "fill-ghost": "#E4E0F0",
    "plot-fig-bg": "#F7F6FB",
    "plot-axes": "#B9B3CF",
    "plot-grid": "#E6E3F0",
    "q-accent": "#6D4AE0",
    "q-dot": "#6D4AE0",
}

PALETTES: Final[dict[str, dict[str, dict[str, str]]]] = {
    "A": {"dark": _A_DARK, "light": _A_LIGHT},
    "B": {
        "dark": {**_A_DARK, **_B_DARK_OVERRIDES},
        "light": {**_A_LIGHT, **_B_LIGHT_OVERRIDES},
    },
}

# Provenance badges reuse the badge hues (aliases resolved in resolve_tokens).
_PROVENANCE_ALIASES: Final[dict[str, str]] = {
    "provenance-derived": "badge-amber",
    "provenance-missing": "badge-red",
    "provenance-user": "badge-violet",
    "provenance-model": "badge-teal",
}

# --------------------------------------------------------------------------
# W1.2 icons tokens (append-only block)
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# W1.3 chrome tokens (append-only block)
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# W1.4 panels tokens (append-only block)
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Sizing per density. Compact reproduces the metrics of the legacy QSS.
# --------------------------------------------------------------------------
SIZING: Final[dict[str, dict[str, str]]] = {
    "compact": {
        "font-size-xs": "10px",
        "font-size-sm": "11px",
        "font-size-md": "12px",
        "font-size-lg": "14px",
        "font-size-xl": "17px",
        "row-height": "24px",
        "pad-sm": "4px",
        "pad-md": "8px",
        "pad-lg": "12px",
        "gap-sm": "4px",
        "gap-md": "8px",
        "radius-sm": "3px",
        "radius-md": "4px",
        "radius-lg": "6px",
        "control-height": "26px",
        "icon-size-sm": "16px",
        "icon-size-md": "20px",
    },
    "comfortable": {
        "font-size-xs": "11px",
        "font-size-sm": "12px",
        "font-size-md": "13px",
        "font-size-lg": "15px",
        "font-size-xl": "19px",
        "row-height": "30px",
        "pad-sm": "6px",
        "pad-md": "10px",
        "pad-lg": "16px",
        "gap-sm": "6px",
        "gap-md": "10px",
        "radius-sm": "4px",
        "radius-md": "6px",
        "radius-lg": "8px",
        "control-height": "32px",
        "icon-size-sm": "16px",
        "icon-size-md": "24px",
    },
}

MOTION_MS: Final[dict[str, int]] = {"dur-fast": 120, "dur-base": 180, "dur-slow": 260}
MOTION_EASE: Final[str] = "OutCubic"

#: Matplotlib rcParam line styles / alphas per mode (not colours).
PLOT_GRID_ALPHA: Final[dict[str, float]] = {"dark": 0.6, "light": 0.8}
PLOT_CMAP: Final[dict[str, str]] = {"dark": "inferno", "light": "viridis"}


def resolve_tokens(
    mode: str = DEFAULT_MODE,
    palette: str = DEFAULT_PALETTE,
    density: str = DEFAULT_DENSITY,
    reduce_motion: bool = False,
) -> dict[str, str]:
    """Return every token for a theme configuration as a flat dict of strings.

    Args:
        mode: ``"dark"`` or ``"light"``.
        palette: ``"A"`` or ``"B"``.
        density: ``"compact"`` or ``"comfortable"``.
        reduce_motion: If ``True`` all motion durations are ``"0"``.

    Returns:
        A new dict mapping token names to their string values.

    Raises:
        KeyError: If *mode*, *palette* or *density* is unknown.
    """
    tokens: dict[str, str] = dict(PALETTES[palette][mode])
    for alias, source in _PROVENANCE_ALIASES.items():
        tokens[alias] = tokens[source]
    tokens.update(SIZING[density])
    for name, ms in MOTION_MS.items():
        tokens[name] = "0" if reduce_motion else str(ms)
    tokens["ease-out"] = MOTION_EASE
    tokens["font-family-ui"] = FONT_FAMILY_UI
    tokens["font-family-mono"] = FONT_FAMILY_MONO
    return tokens


def plot_params(mode: str, palette: str = DEFAULT_PALETTE) -> dict[str, object]:
    """Return matplotlib ``rcParams`` overrides derived from the tokens.

    Args:
        mode: ``"dark"`` or ``"light"``.
        palette: ``"A"`` or ``"B"``.

    Returns:
        A dict of rcParam names to values, with colours taken from the tokens.
    """
    import matplotlib

    t = resolve_tokens(mode, palette)
    cycle = [t[f"plot-cycle-{i}"] for i in range(1, 7)]
    return {
        "axes.facecolor": t["plot-bg"],
        "figure.facecolor": t["plot-fig-bg"],
        "axes.edgecolor": t["plot-axes"],
        "axes.labelcolor": t["plot-text"],
        "xtick.color": t["plot-tick"],
        "ytick.color": t["plot-tick"],
        "text.color": t["plot-text"],
        "grid.color": t["plot-grid"],
        "grid.linestyle": "--",
        "grid.alpha": PLOT_GRID_ALPHA[mode],
        "axes.prop_cycle": matplotlib.cycler(color=cycle),
        "image.cmap": PLOT_CMAP[mode],
    }
