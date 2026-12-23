"""OSLO surface encoding

Encodes each surface of an Optic into the surface record of an OsloDataModel,
rejecting anything the OSLO format cannot represent faithfully.

Kramer Harrison, 2026
"""

from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.fileio.oslo.constants import (
    DEFAULT_WAVELENGTHS_UM,
    OBJECT_INFINITY_THRESHOLD,
    THICKNESS_INFINITY_THRESHOLD,
)
from optiland.fileio.oslo.surfaces import get_handler_for_optiland_type
from optiland.fileio.oslo.writer._materials import encode_material
from optiland.interactions import RefractiveReflectiveModel, ThinLensInteractionModel
from optiland.materials import AbbeMaterial, DataMaterial
from optiland.materials.definition import IndexTable
from optiland.physical_apertures import RadialAperture, UnclippedAperture

if TYPE_CHECKING:
    from optiland.fileio.oslo.model import OsloDataModel
    from optiland.optic import Optic


def _check_untransformed(surface: Any) -> None:
    """Reject a surface with a lateral decenter or a tilt.

    Args:
        surface: The surface to check.

    Raises:
        NotImplementedError: If the surface coordinate system is transformed.
    """
    position, rotation = surface.geometry.cs.get_effective_transform()
    if (
        abs(float(position[0])) > 1e-12
        or abs(float(position[1])) > 1e-12
        or not be.allclose(rotation, be.eye(3))
    ):
        raise NotImplementedError(
            "OSLO writer cannot export transformed surfaces; use native JSON"
        )


def _check_interaction(interaction: Any) -> None:
    """Reject interaction models OSLO cannot represent.

    Args:
        interaction: The surface interaction model.

    Raises:
        NotImplementedError: If the model has a phase profile, a coating or
            scattering, is a thin lens, or is not the plain refractive or
            reflective model.
    """
    if getattr(interaction, "phase_profile", None) is not None:
        raise NotImplementedError(
            "OSLO writer cannot export phase profiles; use native JSON"
        )
    if interaction.coating is not None or interaction.bsdf is not None:
        raise NotImplementedError(
            "OSLO writer cannot export coatings or scattering; use native JSON"
        )
    if isinstance(interaction, ThinLensInteractionModel):
        # PFL transforms rays exactly between principal planes, unlike
        # the native thin-lens phase (OSLO Program Reference p. 68).
        # https://lambdares.com/hubfs/Support/support/oslo/oslo_releases/OSLOProgramReference.pdf#page=82
        raise NotImplementedError(
            "OSLO writer cannot export native thin-lens interactions as "
            "perfect-imaging PFL surfaces; use native JSON"
        )
    # Subclasses can change the ray physics while inheriting a supported
    # interaction_type name. Only the explicitly mapped model is safe.
    if type(interaction) is not RefractiveReflectiveModel:
        raise NotImplementedError(
            "OSLO writer cannot export this interaction model; use native JSON"
        )


def _axial_thickness(idx: int, positions: Any, num_surfaces: int) -> float:
    """Compute the OSLO thickness that follows a surface.

    Coordinates define the traced geometry. The construction-time thickness
    attribute can be zero for absolute-coordinate systems or stale after
    direct coordinate edits. Native final-surface thickness does not move the
    detector. OSLO image TH would add defocus to the preceding physical gap
    instead.

    Args:
        idx: The surface index.
        positions: Global axial positions of all surfaces.
        num_surfaces: Number of surfaces excluding the object.

    Returns:
        The thickness, with infinity replaced by a large finite sentinel.

    Raises:
        ValueError: If the spacing is undefined.
        NotImplementedError: If a finite spacing is too large for OSLO.
    """
    th = (
        0.0
        if idx == num_surfaces
        else float((positions[idx + 1] - positions[idx]).item())
    )
    if math.isnan(th):
        raise ValueError("OSLO export requires defined axial surface spacings")
    if idx == 0 and math.isfinite(th) and abs(th) >= OBJECT_INFINITY_THRESHOLD:
        raise NotImplementedError(
            "OSLO cannot represent this finite object distance; use native JSON"
        )
    if idx > 0 and math.isfinite(th) and abs(th) >= THICKNESS_INFINITY_THRESHOLD:
        raise NotImplementedError(
            "OSLO cannot represent this finite surface spacing; use native JSON"
        )
    if math.isinf(th):
        th = math.copysign(1e10, th)
    return th


def _checked_aperture(surface: Any) -> tuple[Any, bool]:
    """Unwrap and validate the physical aperture of a surface.

    Args:
        surface: The surface to read the aperture from.

    Returns:
        The clipping aperture (or None) and whether it clips rays.

    Raises:
        NotImplementedError: If the aperture is not a plain circular clip.
        ValueError: If the clip radius is not finite and positive.
    """
    aperture = surface.aperture
    checked = not isinstance(aperture, UnclippedAperture)
    if not checked:
        aperture = aperture.aperture
    if aperture is None:
        return aperture, checked
    if type(aperture) is not RadialAperture or aperture.r_min != 0:
        raise NotImplementedError(
            "OSLO writer cannot export this aperture shape; use native JSON"
        )
    if not math.isfinite(aperture.r_max) or aperture.r_max <= 0:
        # AP=0 does not retain a native zero-radius clipping boundary;
        # infinite radii would be formatted as finite OSLO sentinels.
        raise ValueError(
            "OSLO export requires a finite positive surface aperture radius"
        )
    return aperture, checked


class SurfaceEncoder:
    """Encodes the surfaces of an Optic into OSLO surface records.

    Args:
        optic: The Optic whose surfaces are encoded.
        data_model: The data model being populated; its wavelengths and
            surface count must already be set.
    """

    def __init__(self, optic: Optic, data_model: OsloDataModel):
        self.optic = optic
        self.data_model = data_model
        self.positions = optic.surfaces.global_z_positions

    def encode_all(self) -> None:
        """Encode every surface into ``data_model.surfaces``."""
        for idx, surface in enumerate(self.optic.surfaces):
            self.data_model.surfaces[idx] = self._encode_surface(idx, surface)

    def _encode_surface(self, idx: int, surface: Any) -> dict[str, Any]:
        """Encode one surface.

        Args:
            idx: The surface index.
            surface: The surface to encode.

        Returns:
            The OSLO surface record.
        """
        interaction = surface.interaction_model
        _check_untransformed(surface)
        _check_interaction(interaction)
        s_type = getattr(surface, "surface_type", "standard") or "standard"
        surf_data = get_handler_for_optiland_type(s_type).format(surface)
        surf_data["TH"] = _axial_thickness(
            idx, self.positions, self.data_model.num_surfaces
        )

        # OSLO assumes surface 1 is the stop if no stop is explicitly marked.
        # We omit the AST command for surface 1 to follow this convention.
        if surface.is_stop and idx != 1:
            surf_data["AST"] = True

        self._add_material(surf_data, surface, interaction)
        self._add_aperture(surf_data, idx, surface)
        return surf_data

    def _add_material(
        self, surf_data: dict[str, Any], surface: Any, interaction: Any
    ) -> None:
        """Add the glass command, and its sample wavelengths if needed.

        Args:
            surf_data: The surface record to update.
            surface: The surface being encoded.
            interaction: The surface interaction model.
        """
        # Material - detect mirror via interaction_model.is_reflective
        material = "mirror" if interaction.is_reflective else surface.material_post
        design_wavelengths = self.data_model.wavelengths.get("values")
        if isinstance(material, DataMaterial) and isinstance(
            material.definition.dispersion, IndexTable
        ):
            surf_data["glass_wavelengths"] = (
                material.definition.dispersion.wavelengths_um
            )
        elif isinstance(material, AbbeMaterial):
            surf_data["glass_wavelengths"] = design_wavelengths or list(
                DEFAULT_WAVELENGTHS_UM
            )
        surf_data["material"] = encode_material(material, design_wavelengths or [])

    def _add_aperture(self, surf_data: dict[str, Any], idx: int, surface: Any) -> None:
        """Add the AP command and whether the aperture clips rays.

        Args:
            surf_data: The surface record to update.
            idx: The surface index.
            surface: The surface being encoded.
        """
        aperture, checked = _checked_aperture(surface)
        if idx == 0 and surface.is_infinite:
            # Object surface with infinite conjugate: emit a large AP sentinel
            # matching OSLO EDU convention: AP = tan(max_field_angle) * 1e10
            max_y = max((abs(f.y) for f in self.optic.fields), default=0.0)
            surf_data["AP"] = (
                math.tan(math.radians(max_y)) * 1e10 if max_y > 0 else 1e10
            )
        elif isinstance(aperture, RadialAperture):
            surf_data["AP"] = float(aperture.r_max)
            surf_data["aperture_checked"] = checked
        elif surface.is_stop:
            # No explicit physical aperture on stop: derive from paraxial EPD.
            # OSLO requires AP on the stop to draw full ray bundles for off-axis
            # fields; without it only the chief ray is plotted.
            with contextlib.suppress(Exception):
                surf_data["AP"] = float(self.optic.paraxial.EPD()) / 2.0
