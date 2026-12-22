"""Config dataclasses for NSQ sources.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from optiland.nonsequential.materials.nsq_material import NSQMaterial
    from optiland.nonsequential.sources.base import Spectrum
    from optiland.nonsequential.sources.ies import EmitterShape


@dataclass
class PointSourceConfig:
    """Configuration for a PointSource.

    Attributes:
        spectrum: Wavelength distribution.
        total_flux: Total emitted flux [W]. Ignored (with a warning) when
            ``total_flux_lumens`` is also set.
        total_flux_lumens: Total emitted flux [lm], converted to watts using
            ``spectrum`` via
            :func:`optiland.nonsequential.units.lumens_to_watts`. Takes
            precedence over ``total_flux`` when set. Raises if ``spectrum``
            has negligible overlap with the visible band.
        half_angle_deg: Half-angle of the emission cone [deg].
            90 = hemisphere, 180 = full sphere (isotropic).
        medium: Medium the source is embedded in (default: vacuum).
    """

    spectrum: Spectrum
    total_flux: float = 1.0
    total_flux_lumens: float | None = None
    half_angle_deg: float = 90.0
    medium: NSQMaterial | None = field(default=None)


@dataclass
class CollimatedSourceConfig:
    """Configuration for a CollimatedSource.

    Attributes:
        spectrum: Wavelength distribution.
        total_flux: Total emitted flux [W]. Ignored (with a warning) when
            ``total_flux_lumens`` is also set.
        total_flux_lumens: Total emitted flux [lm], converted to watts via
            ``spectrum`` -- see
            :attr:`PointSourceConfig.total_flux_lumens`.
        aperture_radius: Beam semi-diameter [mm].
        profile: Spatial profile -- ``'tophat'`` or ``'gaussian'``.
        gaussian_sigma: Gaussian sigma [mm]. Defaults to aperture_radius / 2.
        medium: Medium the source is embedded in (default: vacuum).
    """

    spectrum: Spectrum
    total_flux: float = 1.0
    total_flux_lumens: float | None = None
    aperture_radius: float = 1.0
    profile: str = "tophat"
    gaussian_sigma: float | None = None
    medium: NSQMaterial | None = field(default=None)


@dataclass
class ExtendedSourceConfig:
    """Configuration for an ExtendedSource.

    Attributes:
        spectrum: Wavelength distribution.
        total_flux: Total emitted flux [W]. Ignored (with a warning) when
            ``total_flux_lumens`` is also set.
        total_flux_lumens: Total emitted flux [lm], converted to watts via
            ``spectrum`` -- see
            :attr:`PointSourceConfig.total_flux_lumens`.
        width: Source width [mm].
        height: Source height [mm].
        aperture_radius: Circular aperture radius [mm]. If set, overrides
            width/height for a circular source.
        half_angle_deg: Half-angle of the emission cone [deg]. Below 90 the
            rays are distributed uniformly within the cone; at 90 or above
            they are cosine-weighted over the full hemisphere (Lambertian),
            and values above 90 behave the same as 90.
        medium: Medium the source is embedded in (default: vacuum).
    """

    spectrum: Spectrum
    total_flux: float = 1.0
    total_flux_lumens: float | None = None
    width: float = 1.0
    height: float = 1.0
    aperture_radius: float | None = None
    half_angle_deg: float = 90.0
    medium: NSQMaterial | None = field(default=None)


@dataclass
class IESSourceConfig:
    """Configuration for an IESSource.

    Attributes:
        path: LM-63 file (1986 to 2019) with Type C photometry and TILT=NONE.
        emitter: Emitting area: ``"point"``, ``"disk"`` or ``"rect"``. The
            dimensions in the file are not used.
        size: Diameter of the disk, or ``(x, y)`` extents of the rectangle [mm].
        spectrum: Wavelength distribution. Required, because it converts the
            candela of the file to watts.
        total_flux: Total emitted flux [W]. Defaults to the flux of the file; a
            value rescales the distribution.
        medium: Medium the source is embedded in (default: vacuum).
    """

    path: str | Path
    emitter: EmitterShape = "point"
    size: float | tuple[float, float] | None = None
    spectrum: Spectrum | None = None
    total_flux: Any = None
    medium: NSQMaterial | None = field(default=None)
