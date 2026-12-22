"""Ray Colorizers Module

This module contains the ray coloring strategies for the field, the wavelength
and the transmitted intensity of each ray.

Kramer Harrison, 2026
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.colors import to_rgba

from optiland.colorimetry.core import wavelength_to_srgb
from optiland.visualization.coloring.rays import RayColorizer
from optiland.visualization.coloring.scale import ColorScale
from optiland.visualization.themes import get_active_theme

if TYPE_CHECKING:
    from matplotlib.typing import ColorType

    from optiland.optic import Optic
    from optiland.visualization.coloring.rays import RayBundleRef, TracedRays

_NEUTRAL_GREY = "0.5"


def _cycle_color(index: int) -> ColorType:
    """Return a color of the active theme's ray cycle, which repeats."""
    cycle = get_active_theme().parameters["ray_cycle"]
    return cycle[index % len(cycle)]


def _same_color(color: ColorType, rays: TracedRays) -> np.ndarray:
    """Return RGBA rows that give every ray of a bundle the same color."""
    return np.tile(to_rgba(color), (rays.num_rays, 1))


class FieldRayColorizer(RayColorizer):
    """Colors each ray by its field, with the ray cycle of the active theme.

    Unlike the default coloring, which switches to one color per wavelength when
    a single field is drawn, the color always stands for the field.

    Example:
        >>> from optiland.visualization.coloring import FieldRayColorizer
        >>> optic.draw(wavelengths="all", ray_colorizer=FieldRayColorizer())
    """

    def ray_colors(self, bundle: RayBundleRef, rays: TracedRays) -> np.ndarray | None:
        return _same_color(_cycle_color(bundle.field_index), rays)


class WavelengthRayColorizer(RayColorizer):
    """Colors each ray by its wavelength.

    In true color, wavelengths outside the visible range are drawn in a neutral
    grey, with one warning per drawing.

    Example:
        >>> from optiland.visualization.coloring import WavelengthRayColorizer
        >>> optic.draw(wavelengths="all", ray_colorizer=WavelengthRayColorizer())

    Args:
        true_color (bool): If True (default), use the sRGB color of the
            wavelength. If False, use one color of the active theme's ray cycle
            per wavelength.
    """

    def __init__(self, true_color: bool = True) -> None:
        self._true_color = true_color
        self._warned = False

    def prepare(self, optic: Optic) -> None:
        self._warned = False

    def ray_colors(self, bundle: RayBundleRef, rays: TracedRays) -> np.ndarray | None:
        if self._true_color:
            return _same_color(self._spectral_color(bundle.wavelength), rays)
        return _same_color(_cycle_color(bundle.wavelength_index), rays)

    def _spectral_color(self, wavelength: float) -> ColorType:
        """Return the color of a wavelength, or grey if it is not visible."""
        try:
            return wavelength_to_srgb(wavelength)
        except ValueError as error:
            if not self._warned:
                warnings.warn(
                    f"{error} Rays outside it are drawn in grey.",
                    UserWarning,
                    stacklevel=2,
                )
                self._warned = True
            return _NEUTRAL_GREY


class IntensityRayColorizer(RayColorizer):
    """Colors each ray by its intensity at the image surface.

    Rays that do not reach the image surface keep the default color.

    Example:
        >>> from optiland.visualization.coloring import IntensityRayColorizer
        >>> optic.draw(ray_colorizer=IntensityRayColorizer())

    Args:
        scale (ColorScale | None): Scale to map the intensity with. Limits that
            are left unset become 0 and 1, so colors compare between drawings.
            A logarithmic scale needs an explicit, positive ``vmin``.

    Raises:
        ValueError: If the scale is logarithmic and a limit is not positive.
    """

    def __init__(self, scale: ColorScale | None = None) -> None:
        scale = ColorScale() if scale is None else scale
        vmax = 1.0 if scale.vmax is None else scale.vmax
        # Rays are drawn one bundle at a time, so the range of the whole drawing
        # is not known when the first color is needed. The limits must be fixed.
        self._scale = replace(
            scale,
            vmin=0.0 if scale.vmin is None else scale.vmin,
            vmax=vmax,
            label=scale.label or "Relative intensity",
        ).resolved([vmax])

    def ray_colors(self, bundle: RayBundleRef, rays: TracedRays) -> np.ndarray | None:
        intensity = rays.intensity[-1]
        # NaN keeps the default color; a blocked ray has an intensity of zero.
        return self._scale.to_rgba(np.where(intensity > 0, intensity, np.nan))

    @property
    def scale(self) -> ColorScale | None:
        """ColorScale | None: Scale to show as a colorbar."""
        return self._scale
