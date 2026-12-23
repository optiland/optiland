"""Material Tolerance Types Module

This module contains the tolerance types that act on the material after a
surface: deviations of the d-line refractive index and of the Abbe number.
Both wrap the nominal material in an
:class:`~optiland.materials.offset.OffsetMaterial`, which keeps the shape of
the dispersion curve.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.materials.offset import (
    WAVELENGTH_C,
    WAVELENGTH_D,
    WAVELENGTH_F,
    OffsetMaterial,
)
from optiland.tolerancing.base import Phase
from optiland.tolerancing.registry import ToleranceType

if TYPE_CHECKING:
    from optiland._types import BEArray
    from optiland.optic import Optic
    from optiland.tolerancing.ray_path import RayPath


class MaterialTolerance(ToleranceType):
    """Tolerance that offsets the material after a surface.

    The nominal material object is never modified: ``apply`` replaces the
    surface's ``material_post`` with an ``OffsetMaterial`` around it, and
    ``reset`` restores the original object.

    Args:
        optic: The optic the tolerance applies to.
        surface_number: The surface whose following material is toleranced.

    Attributes:
        offset: The ``OffsetMaterial`` argument that receives the deviation.
        name: The name used in ``label``.
    """

    phase = Phase.MATERIAL
    offset: str = ""
    name: str = ""

    def __init__(self, optic: Optic, surface_number: int) -> None:
        super().__init__(optic)
        self.surface_number = surface_number
        self.surface = optic.surfaces[surface_number]
        self.nominal = self.surface.material_post

    @property
    def label(self) -> str:
        """Return a short, human-readable name."""
        return f"{self.name} S{self.surface_number}"

    def pickup_targets(self) -> list[tuple[int, str]]:
        """Return the material after the surface."""
        return [(self.surface_number, "material_post")]

    def apply(self, delta: float) -> None:
        """Replace the material with the nominal one offset by ``delta``."""
        if delta == 0:
            self.reset()
            return
        self.optic.updater.set_material(
            OffsetMaterial(self.nominal, **{self.offset: delta}), self.surface_number
        )

    def reset(self) -> None:
        """Restore the nominal material object."""
        self.optic.updater.set_material(self.nominal, self.surface_number)

    def _index(self, wavelength: float) -> BEArray:
        """Return the present index of the material at a wavelength in µm."""
        material = self.optic.surfaces[self.surface_number].material_post
        return material.n(wavelength)


class IndexTolerance(MaterialTolerance):
    """Deviation of the d-line refractive index of the material after a
    surface. The Abbe number and the relative partial dispersions are kept."""

    offset = "delta_nd"
    units = "Δn_d"
    name = "Index"

    def path_change(self, path: RayPath) -> BEArray:
        """Return the path change of the index offset."""
        n_d = self._index(WAVELENGTH_D)
        # the slope of the index of an OffsetMaterial at zero offset, which is
        # the same at every wavelength if there is no dispersion
        n_f, n_c = self._index(WAVELENGTH_F), self._index(WAVELENGTH_C)
        if be.isclose(n_f, n_c, rtol=0.0, atol=1e-12):
            return path.change_index(self.surface_number, be.ones_like)
        return path.change_index(
            self.surface_number, lambda n: 1 + (n - n_d) / (n_d - 1)
        )


class AbbeTolerance(MaterialTolerance):
    """Deviation of the Abbe number of the material after a surface. The
    d-line index and the relative partial dispersions are kept.

    Raises:
        ValueError: If the material is not dispersive.
    """

    offset = "delta_vd"
    units = "Δν_d"
    name = "Abbe"

    def __init__(self, optic: Optic, surface_number: int) -> None:
        super().__init__(optic, surface_number)
        # fails early for a non-dispersive material
        OffsetMaterial(self.nominal, delta_vd=1.0)

    def path_change(self, path: RayPath) -> BEArray:
        """Return the path change of the Abbe number offset."""
        n_d = self._index(WAVELENGTH_D)
        dispersion = self._index(WAVELENGTH_F) - self._index(WAVELENGTH_C)
        # the slope of the index of an OffsetMaterial at zero offset
        return path.change_index(
            self.surface_number, lambda n: -(n - n_d) * dispersion / (n_d - 1)
        )
