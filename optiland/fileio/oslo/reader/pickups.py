"""Resolve static OSLO prescription pickups in surface order."""

from __future__ import annotations

import math
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from optiland.fileio.oslo.reader.coordinates import reference_index

if TYPE_CHECKING:
    from collections.abc import Callable

_NEGATIVE_KINDS = {"CVM", "THM", "LNM", "TDM"}
_CV_COPIED = {"CC", "ASP"}
_CV_SIGNED = {"CVX", "AD", "AE", "AF", "AG"}
_CV_CLEARED = {"CC", "CVX", "ASP", "AD", "AE", "AF", "AG"}


@dataclass
class _Pickup:
    """One pickup being applied to a surface.

    Attributes:
        kind: Upper-case pickup keyword.
        args: Raw pickup arguments (keyword first).
        index: Index of the receiving surface.
        source: Resolved index of the preceding source surface.
        data: Receiving surface data, modified in place.
        original: Source surface data.
        resolved: All surface data resolved so far.
        sign: -1 for negated ("M") pickups, else 1.
        offset: Additive offset argument for the pickup.
    """

    kind: str
    args: list[Any]
    index: int
    source: int
    data: dict[str, Any]
    original: dict[str, Any]
    resolved: dict[int, dict[str, Any]]
    sign: int
    offset: float


def _is_aspheric_key(key: str) -> bool:
    """Return whether a key is an AS<n> aspheric coefficient."""
    return re.fullmatch(r"AS\d+", key) is not None


def _pick_cv(pk: _Pickup) -> None:
    """Copy the full surface profile with an additive curvature offset."""
    data = pk.data
    for key in list(data):
        if key in _CV_CLEARED or _is_aspheric_key(key):
            del data[key]
    for key, value in pk.original.items():
        if key in _CV_COPIED:
            data[key] = value
        elif key in _CV_SIGNED or _is_aspheric_key(key):
            data[key] = pk.sign * value
    radius = pk.original.get("RD", math.inf)
    curvature = (pk.sign / radius if radius else 0.0) + pk.offset
    data["RD"] = 1 / curvature if curvature else math.inf


def _pick_th(pk: _Pickup) -> None:
    """Copy a thickness with an additive offset."""
    pk.data["TH"] = pk.sign * pk.original.get("TH", 0.0) + pk.offset


def _pick_ln(pk: _Pickup) -> None:
    """Sum thicknesses over a surface range with an additive offset."""
    end = reference_index(int(pk.args[2]), pk.index) if int(pk.args[2]) else pk.index
    if not pk.source < end <= pk.index:
        raise ValueError(f"OSLO PK {pk.kind} has an invalid length range")
    offset = float(pk.args[3]) if len(pk.args) > 3 else 0.0
    total = sum(pk.resolved[i].get("TH", 0.0) for i in range(pk.source, end))
    pk.data["TH"] = pk.sign * total + offset


def _pick_ap(pk: _Pickup) -> None:
    """Copy the aperture radius."""
    pk.data["AP"] = pk.original.get("AP", 0.0)


def _pick_gla(pk: _Pickup) -> None:
    """Copy the glass, refusing reflectors."""
    data = pk.data
    data["material"] = pk.original.get("material", "AIR")
    if data["material"] == "RFL":
        raise ValueError("OSLO PK GLA cannot pick up a reflector")
    if "glass_wavelengths" in pk.original:
        data["glass_wavelengths"] = list(pk.original["glass_wavelengths"])


def _pick_td(pk: _Pickup) -> None:
    """Copy decenter/tilt data, refusing unmapped global/return/bend data."""
    data, original = pk.data, pk.original
    if any(key in original or key in data for key in ("GC", "RCO", "BEN")):
        raise ValueError("OSLO PK TD/TDM with global/return/bend data is not mapped")
    for key in ("DCX", "DCY", "DCZ", "TLA", "TLB", "TLC"):
        data[key] = pk.sign * original.get(key, 0.0)
    for key in ("TOX", "TOY", "TOZ"):
        data[key] = original.get(key, 0.0)
    data["DT"] = pk.sign * original.get("DT", 1)


_HANDLERS: dict[str, Callable[[_Pickup], None]] = {
    "CV": _pick_cv,
    "CVM": _pick_cv,
    "TH": _pick_th,
    "THM": _pick_th,
    "LN": _pick_ln,
    "LNM": _pick_ln,
    "AP": _pick_ap,
    "GLA": _pick_gla,
    "TD": _pick_td,
    "TDM": _pick_td,
}


def _apply_pickup(
    resolved: dict[int, dict[str, Any]],
    index: int,
    data: dict[str, Any],
    args: list[Any],
) -> None:
    """Apply one PK pickup to a surface.

    Args:
        resolved: All surface data resolved so far.
        index: Index of the receiving surface.
        data: Receiving surface data, modified in place.
        args: Raw pickup arguments (keyword first).

    Raises:
        ValueError: If the source is not preceding or the kind is unsupported.
    """
    kind = args[0].upper()
    source = reference_index(int(args[1]), index)
    if source not in resolved or not 0 <= source < index:
        raise ValueError(f"OSLO PK at surface {index} requires a preceding source")
    offset = float(args[2]) if len(args) > 2 and kind not in {"LN", "LNM"} else 0.0
    sign = -1 if kind in _NEGATIVE_KINDS else 1
    handler = _HANDLERS.get(kind)
    if handler is None:
        raise ValueError(f"OSLO PK {kind} is unsupported")
    handler(
        _Pickup(
            kind, args, index, source, data, resolved[source], resolved, sign, offset
        )
    )


def _apply_aperture_pickups(
    resolved: dict[int, dict[str, Any]], index: int, data: dict[str, Any]
) -> None:
    """Apply APK special-aperture pickups to a surface.

    Args:
        resolved: All surface data resolved so far.
        index: Index of the receiving surface.
        data: Receiving surface data, modified in place.

    Raises:
        ValueError: If a source is not preceding or its aperture is undefined.
    """
    for target, source_value, source_id in data.get("aperture_pickups", []):
        source = reference_index(int(source_value), index)
        if source not in resolved or source >= index or source < 0:
            raise ValueError(f"OSLO APK at surface {index} requires a preceding source")
        apertures = resolved[source].get("special_apertures", {})
        if source_id not in apertures:
            raise ValueError(f"OSLO APK source aperture {source_id} is undefined")
        data.setdefault("special_apertures", {})[target] = deepcopy(
            apertures[source_id]
        )


def resolve_pickups(surfaces: dict[int, dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Resolve documented preceding-surface pickups without mutating the input.

    PK CV/CVM copy the full profile with an additive curvature offset. TH/THM
    and LN/LNM have additive length offsets (never multiplicative factors).
    Forward and cyclic references are invalid OSLO static pickups.
    """
    resolved = deepcopy(surfaces)
    for index, data in sorted(resolved.items()):
        for pickup in data.get("pickups", []):
            _apply_pickup(resolved, index, data, pickup)
        _apply_aperture_pickups(resolved, index, data)
    return resolved
