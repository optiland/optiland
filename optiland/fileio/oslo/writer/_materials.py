"""OSLO material encoding

Turns an Optiland material into the OSLO glass command text used on a surface.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from optiland.fileio.common import reject_unsupported_propagation
from optiland.fileio.oslo.constants import DEFAULT_WAVELENGTHS_UM
from optiland.materials import AbbeMaterial, DataMaterial, IdealMaterial, Material
from optiland.materials.definition import IndexTable

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


def _encode_catalog_glass(material: Material, wavelengths: Sequence[float]) -> str:
    """Encode a catalog glass by name.

    Args:
        material: The catalog material.
        wavelengths: Design wavelengths in um (unused for catalog glasses).

    Returns:
        The OSLO glass command text.
    """
    return f"  GLA {material.name}"


def _encode_sampled_glass(material: DataMaterial, wavelengths: Sequence[float]) -> str:
    """Encode a sampled-index glass as its tabulated indices.

    Args:
        material: The data material; only n tables without extinction qualify.
        wavelengths: Design wavelengths in um (unused for sampled glasses).

    Returns:
        The OSLO glass command text.

    Raises:
        NotImplementedError: If the data is not a plain sampled n table.
        ValueError: If any index is not positive.
    """
    definition = material.definition
    if (
        not isinstance(definition.dispersion, IndexTable)
        or definition.extinction is not None
        or definition.thermal is not None
        or material.bounds != "raise"
    ):
        raise NotImplementedError(
            "OSLO writer supports only sampled n data without extinction "
            "or thermal data and with bounds='raise'; "
            "use native JSON"
        )
    if any(n <= 0 for n in definition.dispersion.indices):
        raise ValueError("OSLO glass indices must be positive")
    return "  GLA " + " ".join(str(n) for n in definition.dispersion.indices)


def _encode_ideal_glass(material: IdealMaterial, wavelengths: Sequence[float]) -> str:
    """Encode an ideal (undispersed) glass as one index repeated.

    Args:
        material: The ideal material.
        wavelengths: Design wavelengths in um (unused for ideal glasses).

    Returns:
        The OSLO glass command text.

    Raises:
        NotImplementedError: If the material absorbs.
    """
    if float(material.absorp.item()) != 0:
        raise NotImplementedError(
            "OSLO writer cannot export ideal-material absorption; use native JSON"
        )
    n = float(material.index.item())
    # Small index differences still carry optical path and power.
    if n == 1.0:
        return "  AIR"
    ns = str(n)
    return f"  GLA {ns} {ns} {ns}"


def _encode_abbe_glass(material: AbbeMaterial, wavelengths: Sequence[float]) -> str:
    """Encode an Abbe glass sampled at the design wavelengths.

    Sampling avoids inventing a catalog-glass identity.

    Args:
        material: The Abbe material.
        wavelengths: Design wavelengths in um; empty falls back to defaults.

    Returns:
        The OSLO glass command text.
    """
    return "  GLA " + " ".join(
        str(float(material.n(w).item())) for w in wavelengths or DEFAULT_WAVELENGTHS_UM
    )


_GLASS_ENCODERS: dict[type, Callable[[Any, Sequence[float]], str]] = {
    Material: _encode_catalog_glass,
    DataMaterial: _encode_sampled_glass,
    IdealMaterial: _encode_ideal_glass,
    AbbeMaterial: _encode_abbe_glass,
}


def encode_material(material: Any, wavelengths: Sequence[float]) -> str:
    """Encode a surface material as OSLO glass command text.

    Args:
        material: An Optiland material, ``"air"``, ``"mirror"`` or None.
        wavelengths: The design wavelengths in um, used to sample Abbe glasses.

    Returns:
        The OSLO glass command text.

    Raises:
        NotImplementedError: If the material model cannot be exported.
    """
    if material == "air" or material is None:
        return "  AIR"
    if material == "mirror":
        return "  RFL"
    glass_encoder = _GLASS_ENCODERS.get(type(material))
    if glass_encoder is None:
        raise NotImplementedError(
            "OSLO writer cannot export this material model; use native JSON"
        )
    reject_unsupported_propagation(material)
    return glass_encoder(material, wavelengths)
