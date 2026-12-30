"""
This module defines the WavefrontData class.

Kramer Harrison, 2024
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic

from optiland._types import BEArrayT


@dataclass
class WavefrontData(Generic[BEArrayT]):
    """
    Data container for wavefront results at a given field and wavelength.

    For an exit pupil behind the image, the samples on the chief-ray reference sphere
    lie behind the image too, and a Huygens sum of your own over them, with the pupil
    phase ``exp(-2j * pi * opd)``, needs the kernel ``exp(-1j * k * R)`` instead of
    ``exp(+1j * k * R)``.

    Attributes:
        pupil_x (be.ndarray): x-coordinates of ray intersections at exit pupil.
        pupil_y (be.ndarray): y-coordinates of ray intersections at exit pupil.
        pupil_z (be.ndarray): z-coordinates of ray intersections at exit pupil.
        opd (be.ndarray): Optical path difference data, normalized to waves.
        intensity (be.ndarray): Ray intensities at the exit pupil.
        radius (float): Radius of curvature of the exit pupil reference sphere.
        reference_center (tuple[float, float, float] | None): Global coordinates of
            the exit-pupil reference sphere center. ``None`` for planar references.
        E_exits (list[be.ndarray] | None): A list of 3D electric field vectors at
            the exit pupil, representing incoherent polarization states.
            Includes launch power and scalar loss in the amplitudes. Vectorial
            PSFs consume these fields without applying intensity scaling again.
        prt_matrix (be.ndarray | None): Raw 3D polarization transport matrices.
            Includes Jones effects but excludes launch power, scalar loss and
            clipping masks. Use E_exits for power-scaled field calculations.
    """

    pupil_x: BEArrayT
    pupil_y: BEArrayT
    pupil_z: BEArrayT
    opd: BEArrayT
    intensity: BEArrayT
    radius: float
    prt_matrix: BEArrayT | None = None
    E_exits: list[BEArrayT] | None = None
    reference_center: tuple[float, float, float] | None = None


class _BeyondImageWavefrontData(WavefrontData[BEArrayT]):
    """Wavefront data whose pupil samples lie beyond the image.

    The light passes the image before it reaches the samples.
    """


@dataclass
class _TelecentricWavefrontData(WavefrontData[BEArrayT]):
    """Wavefront data for an exit pupil at infinity.

    The reference sphere has infinite radius, so the Huygens integral reduces
    to a plane-wave sum over the unit ray directions ``(pupil_L, pupil_M,
    pupil_N)`` at the image.
    """

    pupil_L: BEArrayT | None = None
    pupil_M: BEArrayT | None = None
    pupil_N: BEArrayT | None = None
