"""Read-only summaries and presets for the System Properties pages.

Everything here only reads from an :class:`~optiland.optic.Optic` (or returns
plain data), so it is safe to call from the GUI thread at any time and easy to
test without Qt.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.fields import AngleField

if TYPE_CHECKING:
    from optiland.optic import Optic

logger = logging.getLogger(__name__)

#: Named spectral lines in micrometres, used to label wavelength sets.
SPECTRAL_LINES: dict[str, float] = {
    "i": 0.3650,
    "h": 0.4047,
    "g": 0.4358,
    "F'": 0.4800,
    "F": 0.4861,
    "e": 0.5461,
    "d": 0.5876,
    "D": 0.5893,
    "C'": 0.6438,
    "C": 0.6563,
    "r": 0.7065,
    "s": 0.8521,
    "t": 1.0140,
}
_LINE_TOLERANCE_UM = 0.0006

#: Normalised field presets: the fractions of the maximum field.
FIELD_PRESETS: dict[str, tuple[float, ...]] = {
    "On axis only": (0.0,),
    "0, 0.7, 1.0": (0.0, 0.7, 1.0),
    "0, 0.5, 1.0": (0.0, 0.5, 1.0),
    "0, 0.3, 0.5, 0.7, 1.0": (0.0, 0.3, 0.5, 0.7, 1.0),
    "0 to 1.0 in 6 steps": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
}


@dataclass(frozen=True)
class WavelengthPreset:
    """A named set of wavelengths.

    Attributes:
        name: Label shown in the preset menu.
        values: Wavelengths in micrometres.
        primary: Index of the primary wavelength within ``values``.
    """

    name: str
    values: tuple[float, ...]
    primary: int


WAVELENGTH_PRESETS: tuple[WavelengthPreset, ...] = (
    WavelengthPreset("d (single)", (0.5876,), 0),
    WavelengthPreset("F, d, C", (0.4861, 0.5876, 0.6563), 1),
    WavelengthPreset("Visible 5λ", (0.45, 0.50, 0.55, 0.60, 0.65), 2),
    WavelengthPreset("NIR 0.8 - 1.0", (0.80, 0.90, 1.00), 1),
    WavelengthPreset("SWIR", (1.00, 1.30, 1.55), 1),
    WavelengthPreset("LWIR 8 - 12", (8.0, 10.0, 12.0), 1),
)


def format_number(value: float, digits: int = 4) -> str:
    """Format a number compactly with at most ``digits`` significant figures.

    Args:
        value: The number to format.
        digits: Significant figures.

    Returns:
        The text, never in exponent form for ordinary magnitudes and without
        trailing zeros.
    """
    if not math.isfinite(value):
        return "∞" if value > 0 else ("-∞" if value < 0 else "—")
    text = f"{value:.{digits}g}"
    if "e" in text:
        text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def field_unit(optic: Optic | None) -> str:
    """Return the unit label of the optic's field coordinates."""
    definition = getattr(getattr(optic, "fields", None), "field_definition", None)
    return "°" if isinstance(definition, AngleField) else "mm"


def line_name(wavelength_um: float) -> str | None:
    """Return the spectral line letter for a wavelength, if it is one."""
    for name, value in SPECTRAL_LINES.items():
        if abs(value - wavelength_um) <= _LINE_TOLERANCE_UM:
            return name
    return None


def aperture_summary(optic: Optic | None) -> str:
    """Return a short description such as ``"EPD 10 mm"``."""
    aperture = getattr(optic, "aperture", None)
    if aperture is None:
        return "Not set"
    value = format_number(float(aperture.value))
    ap_type = aperture.ap_type
    if ap_type == "EPD":
        return f"EPD {value} mm"
    if ap_type == "imageFNO":
        return f"f/{value}"
    if ap_type == "objectNA":
        return f"NA {value}"
    return f"Stop {value} mm"


def fields_summary(optic: Optic | None) -> str:
    """Return a short description such as ``"3 fields · 14°"``."""
    fields = getattr(optic, "fields", None)
    if fields is None or fields.num_fields == 0:
        return "No fields"
    count = fields.num_fields
    noun = "field" if count == 1 else "fields"
    try:
        extent = max(math.hypot(float(f.x), float(f.y)) for f in fields.fields)
    except (TypeError, ValueError):
        return f"{count} {noun}"
    if extent == 0:
        return f"{count} {noun} · axis"
    return f"{count} {noun} · {format_number(extent, 3)}{field_unit(optic)}"


def wavelengths_summary(optic: Optic | None) -> str:
    """Return a short description such as ``"3 λ · F,d,C"``."""
    group = getattr(optic, "wavelengths", None)
    if group is None or group.num_wavelengths == 0:
        return "No wavelengths"
    values = [float(w.value) for w in group.wavelengths]
    names = [line_name(v) for v in values]
    if all(names):
        label = ",".join(names)  # type: ignore[arg-type]
    else:
        primary = values[group.primary_index] if group.primary_index >= 0 else values[0]
        label = f"{format_number(primary, 4)} µm"
    return f"{len(values)} λ · {label}"


def polarization_summary(optic: Optic | None) -> str:
    """Return ``"Ignored"``, ``"Unpolarized"`` or ``"Polarized"``."""
    pol = getattr(optic, "polarization", None)
    if pol is None or pol == "ignore":
        return "Ignored"
    return "Polarized" if getattr(pol, "is_polarized", False) else "Unpolarized"


def _scalar(value: Any) -> float:
    """Convert a backend scalar or one-element array to a float."""
    array = be.to_numpy(value)
    return float(array.reshape(-1)[0])


def aperture_derived(optic: Optic | None) -> dict[str, str]:
    """Compute the paraxial quantities that follow from the aperture.

    Args:
        optic: The optical system, or ``None``.

    Returns:
        Display text for ``epd``, ``fno``, ``na_image``, ``na_object``,
        ``efl`` and ``xpd``. Any quantity that cannot be evaluated, or does
        not apply to the current system (the object NA of an object at
        infinity, the F/# of an afocal system), is ``"—"``.
    """
    result = dict.fromkeys(("epd", "fno", "na_image", "na_object", "efl", "xpd"), "—")
    if optic is None or getattr(optic, "aperture", None) is None:
        return result
    paraxial = optic.paraxial

    def attempt(key: str, getter) -> float | None:
        try:
            value = getter()
        except Exception:  # an unsolvable system shows a dash
            logger.debug("Property has no value.", exc_info=True)
            return None
        return value

    epd = attempt("epd", lambda: _scalar(paraxial.EPD()))
    if epd is not None and math.isfinite(epd):
        result["epd"] = format_number(epd, 5)
    fno = attempt("fno", lambda: _scalar(paraxial.FNO()))
    if fno is not None and math.isfinite(fno):
        result["fno"] = f"f/{format_number(fno, 4)}"
    efl = attempt("efl", lambda: _scalar(paraxial.f2()))
    if efl is not None and math.isfinite(efl):
        result["efl"] = format_number(efl, 5)
    xpd = attempt("xpd", lambda: abs(_scalar(paraxial.XPD())))
    if xpd is not None and math.isfinite(xpd):
        result["xpd"] = format_number(xpd, 5)

    def marginal_na() -> tuple[float, float]:
        _, slopes = paraxial.marginal_ray()
        slopes = be.to_numpy(slopes).reshape(len(slopes), -1)[:, 0]
        indices = be.to_numpy(optic.surfaces.n(optic.primary_wavelength)).reshape(-1)
        obj = float(indices[0] * math.sin(math.atan(abs(float(slopes[0])))))
        img = float(indices[-1] * math.sin(math.atan(abs(float(slopes[-1])))))
        return obj, img

    na = attempt("na", marginal_na)
    if na is not None:
        obj, img = na
        if math.isfinite(img):
            result["na_image"] = format_number(img, 3)
        if math.isfinite(obj) and not _object_at_infinity(optic):
            result["na_object"] = format_number(obj, 3)
    return result


def _object_at_infinity(optic: Optic) -> bool:
    """Whether the object surface is infinitely far away."""
    try:
        return bool(optic.object_surface.is_infinite)
    except Exception:  # unknown means "show the value"
        logger.debug("Object distance unknown.", exc_info=True)
        return False


def is_rotationally_symmetric(optic: Optic | None) -> bool:
    """Whether every surface is centred and rotationally symmetric.

    Paraxial (first-order) quantities describe such systems exactly; for
    tilted, decentred or freeform systems they are on-axis estimates only.

    Args:
        optic: The optical system, or ``None``.

    Returns:
        ``True`` if no surface reports itself as non-symmetric.
    """
    if optic is None:
        return True
    for surface in optic.surfaces:
        check = getattr(surface, "is_rotationally_symmetric", None)
        try:
            if check is not None and not check():
                return False
        except Exception:  # an unknown surface counts as symmetric
            logger.debug("Symmetry of a surface unknown.", exc_info=True)
            continue
    return True
