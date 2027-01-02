"""Shared helpers for Optic-to-format writer converters.

Consolidates logic that was independently duplicated across the Zemax,
CODE V, and OSLO writer converters: air-material detection, field-type
classification, and Abbe-number computation for materials without a
native catalog entry in the target format.

Kramer Harrison, 2026
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.apodization.uniform import UniformApodization
from optiland.materials.base import BaseMaterial
from optiland.materials.ideal import IdealMaterial
from optiland.propagation.homogeneous import HomogeneousPropagation

if TYPE_CHECKING:
    from optiland.optic import Optic

# CIE standard wavelengths for Abbe number calculation (um)
WL_D = 0.5876  # helium d-line
WL_F = 0.4861  # hydrogen F-line
WL_C = 0.6563  # hydrogen C-line

# Map from Optiland field definition class name to field type string,
# shared by every writer's field-block conversion.
FIELD_CLASS_TO_TYPE: dict[str, str] = {
    "AngleField": "angle",
    "ObjectHeightField": "object_height",
    "ParaxialImageHeightField": "paraxial_image_height",
    "RealImageHeightField": "real_image_height",
}


def is_air(material: Any) -> bool:
    """Return True for exact unit index without extinction."""
    if material is None:
        return True
    if isinstance(material, str) and material.lower() in ("air", ""):
        return True
    if isinstance(material, IdealMaterial):
        n_val = float(be.atleast_1d(material.index)[0])
        k_val = float(be.atleast_1d(material.absorp)[0])
        return n_val == 1.0 and k_val == 0.0
    return False


def reject_unsupported_ideal_absorption(material: Any) -> None:
    """Fail before encoding an ideal material into a format that would lose k."""
    if isinstance(material, IdealMaterial) and be.any(material.absorp != 0):
        raise NotImplementedError(
            "This writer cannot preserve ideal-material absorption; use native JSON"
        )


def reject_unsupported_propagation(material: Any) -> None:
    """Reject propagation these homogeneous-only writers cannot represent.

    A subclass can change the physics, so inheriting HomogeneousPropagation
    is insufficient. Legacy string specifications have no propagation object.
    This does not establish support for an unknown material's optical law.
    """
    if (
        isinstance(material, BaseMaterial)
        and type(material.propagation_model) is not HomogeneousPropagation
    ):
        raise NotImplementedError(
            "This writer cannot preserve custom propagation; use native JSON"
        )


def validate_material_propagation(optic: Optic) -> None:
    """Check both sides before any air, catalog, model-glass or mirror shortcut."""
    for surface in optic.surfaces:
        reject_unsupported_propagation(surface.material_pre)
        reject_unsupported_propagation(surface.material_post)


def field_type_string(optic: Optic) -> str:
    """Derive the Optiland field type string from the optic's field definition."""
    fd = optic.fields.field_definition
    if fd is None:
        return "angle"
    return FIELD_CLASS_TO_TYPE.get(type(fd).__name__, "angle")


def compute_abbe_number(
    material: Any,
    n_eval_wavelength: float,
    fallback_nd: float = 1.5,
    fallback_vd: float = 64.17,
) -> tuple[float, float]:
    """Compute (Nd, Vd) for a material lacking a native catalog entry.

    Args:
        material: The material to evaluate.
        n_eval_wavelength: Wavelength (um) at which to report the
            refractive index ``Nd`` (typically the optic's primary
            wavelength). The Abbe number ``Vd`` is always computed from
            the CIE d/F/C wavelengths regardless of this value.
        fallback_nd: Value returned for Nd if evaluation raises.
        fallback_vd: Value returned for Vd if evaluation raises or the
            F-C dispersion is degenerate.

    Returns:
        A tuple of (Nd, Vd).
    """
    try:
        n_d = float(be.atleast_1d(be.array(material.n(n_eval_wavelength))).ravel()[0])
    except Exception:
        n_d = fallback_nd

    try:
        n_f = float(be.atleast_1d(be.array(material.n(WL_F))).ravel()[0])
        n_c = float(be.atleast_1d(be.array(material.n(WL_C))).ravel()[0])
        n_d_cie = float(be.atleast_1d(be.array(material.n(WL_D))).ravel()[0])
        denom = n_f - n_c
        v_d = 99.99 if abs(denom) < 1e-12 else (n_d_cie - 1.0) / denom
    except Exception:
        v_d = fallback_vd

    return n_d, v_d


def warn_pickups_solves(optic: Optic, file_kind: str, stacklevel: int = 3) -> None:
    """Warn that pickups and solves are exported as their resolved values.

    Args:
        optic: The optic being exported.
        file_kind: File extension of the target format (e.g. ``".zmx"``).
        stacklevel: Stack level passed to ``warnings.warn``; counted from
            the function that calls this helper plus one.

    Returns:
        None.
    """
    for kind, items in (
        ("pickup", optic.pickups.pickups),
        ("solve", optic.solves.solves),
    ):
        count = len(list(items))
        if count:
            warnings.warn(
                f"Optic has {count} {kind}(s) that cannot be represented "
                f"in a {file_kind} file; resolved values will be exported instead.",
                UserWarning,
                stacklevel=stacklevel + 1,
            )


def _warn_unsupported_apodization(
    optic: Optic, file_kind: str, stacklevel: int = 3
) -> None:
    """Warn that pupil apodization is not exported to the target format.

    Uniform apodization (or ``None``) needs no warning.

    Args:
        optic: The optic being exported.
        file_kind: File extension of the target format (e.g. ``".seq"``).
        stacklevel: Stack level passed to ``warnings.warn``; counted from
            the function that calls this helper plus one.
    """
    apod = optic.apodization
    if apod is None or type(apod) is UniformApodization:
        return
    warnings.warn(
        f"Pupil apodization ({type(apod).__name__}) cannot be represented "
        f"in a {file_kind} file; it will not be exported.",
        UserWarning,
        stacklevel=stacklevel + 1,
    )


def _warn_unsupported_surface_effects(
    optic: Optic, file_kind: str, stacklevel: int = 3
) -> None:
    """Warn that surface coatings and BSDFs are not exported to the target format.

    Each kind of effect gives one warning that lists the surfaces that have it.

    Args:
        optic: The optic being exported.
        file_kind: File extension of the target format (e.g. ``".zmx"``).
        stacklevel: Stack level passed to ``warnings.warn``; counted from
            the function that calls this helper plus one.
    """
    for attribute, label in (("coating", "coatings"), ("bsdf", "BSDF scattering")):
        indices = [
            i
            for i, surface in enumerate(optic.surfaces)
            if getattr(getattr(surface, "interaction_model", None), attribute, None)
            is not None
        ]
        if indices:
            warnings.warn(
                f"Surface(s) {', '.join(map(str, indices))}: {label} cannot be "
                f"represented in a {file_kind} file and will not be exported.",
                UserWarning,
                stacklevel=stacklevel + 1,
            )
