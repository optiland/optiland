"""Checking, applying and reading the system settings of the MCP server."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from optiland.fields.field_types import (
    AngleField,
    ObjectHeightField,
    ParaxialImageHeightField,
    RealImageHeightField,
)
from optiland.mcp._edit import _scalar
from optiland.paraxial_path import require_nonsingular_tangent_angles

if TYPE_CHECKING:
    from optiland.optic import Optic

_APERTURES = ("EPD", "imageFNO", "objectNA", "float_by_stop_size")
_FIELD_TYPES = {
    AngleField: "angle",
    ObjectHeightField: "object_height",
    ParaxialImageHeightField: "paraxial_image_height",
    RealImageHeightField: "real_image_height",
}
_AIMING = ("paraxial", "iterative", "robust")
_MAX_ENTRIES = 64
# A larger value is most likely in nm, and would give a wrong index without error.
_MAX_UM = 200


def checked_settings(
    aperture: Any, fields: Any, wavelengths: Any, ray_aiming: Any
) -> dict[str, Any]:
    """The settings that were given, checked, by name.

    Raises:
        ValueError: If none is given or one makes no sense.
    """
    checks = {
        "aperture": (_aperture, aperture),
        "fields": (_fields, fields),
        "wavelengths": (_wavelengths, wavelengths),
        "ray_aiming": (_aiming, ray_aiming),
    }
    settings = {n: check(v) for n, (check, v) in checks.items() if v is not None}
    if not settings:
        raise ValueError(f"Give one or more of {', '.join(checks)}.")
    return settings


def _number(name: str, value: Any) -> float:
    if isinstance(value, int | float) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            raise ValueError(f"The {name} is too large.") from None
        if math.isfinite(number):
            return number
    raise ValueError(f"The {name} must be a finite number, got {value!r}.")


def _pair(name: str, value: Any, first: str, second: str) -> tuple[Any, Any]:
    if not isinstance(value, dict) or set(value) != {first, second}:
        raise ValueError(f"'{name}' takes an object with keys {first}, {second}.")
    return value[first], value[second]


def _entries(name: str, value: Any) -> list[Any]:
    if not isinstance(value, list) or not 1 <= len(value) <= _MAX_ENTRIES:
        raise ValueError(f"The {name} must be a list of 1 to {_MAX_ENTRIES}.")
    return value


def _aperture(spec: Any) -> tuple[str, float]:
    kind, value = _pair("aperture", spec, "type", "value")
    if kind not in _APERTURES:
        raise ValueError(f"The aperture type must be one of {', '.join(_APERTURES)}.")
    value = _number("aperture value", value)
    if value <= 0:
        raise ValueError(f"The aperture value must be above 0, got {value}.")
    return kind, value


def _fields(spec: Any) -> tuple[str, list[tuple[float, float]]]:
    kind, points = _pair("fields", spec, "type", "points")
    if kind not in (names := _FIELD_TYPES.values()):
        raise ValueError(f"The field type must be one of {', '.join(names)}.")
    return kind, [_point(kind, point) for point in _entries("field points", points)]


def _point(kind: str, point: Any) -> tuple[float, float]:
    pair = point if isinstance(point, list) else [0, point]
    if isinstance(point, dict) or len(pair) != 2:
        raise ValueError(f"A field point is a y value or [x, y], got {point!r}.")
    x, y = (_number("field point", value) for value in pair)
    if kind == "angle":
        # Optiland's rule at the trace, here for one angle alone as well.
        if abs(x) + abs(y) >= 180:
            raise ValueError(
                f"A field angle must have |x| + |y| below 180 degrees, got {point!r}."
            )
        require_nonsingular_tangent_angles(x, y, operation="edit_system")
    return x, y


def _wavelengths(spec: Any) -> tuple[list[float], int]:
    values, primary = _pair("wavelengths", spec, "values", "primary")
    values = [_number("wavelength", v) for v in _entries("wavelengths", values)]
    if not all(0 < value < _MAX_UM for value in values):
        raise ValueError(
            f"Wavelengths are in um, such as 0.588, above 0 and below {_MAX_UM}."
        )
    if type(primary) is not int or not 0 <= primary < len(values):
        raise ValueError(f"'primary' must be an index of 'values', got {primary!r}.")
    return values, primary


def _aiming(mode: Any) -> str:
    if mode not in _AIMING:
        raise ValueError(f"'ray_aiming' must be one of {', '.join(_AIMING)}.")
    return mode


def apply_settings(lens: Optic, settings: dict[str, Any]) -> list[str]:
    """Replace the given settings of a lens.

    Returns:
        What the old fields or wavelengths had that the new ones do not keep.
    """
    dropped = []
    if "aperture" in settings:
        lens.set_aperture(*settings["aperture"])
    if "fields" in settings:
        dropped += _replace_fields(lens, *settings["fields"])
    if "wavelengths" in settings:
        dropped += _replace_wavelengths(lens, *settings["wavelengths"])
    if "ray_aiming" in settings:
        config = lens.ray_tracer.ray_aiming_config
        lens.ray_tracer.set_aiming(**config | {"mode": settings["ray_aiming"]})
    if "fields" in settings or "wavelengths" in settings:
        # As set_aperture does, so that they are found again.
        for surface in lens.surfaces:
            if surface.semi_aperture_is_derived:
                surface.semi_aperture = None
    return dropped


def _replace_fields(
    lens: Optic, kind: str, points: list[tuple[float, float]]
) -> list[str]:
    dropped = []
    if any(field.vx or field.vy for field in lens.fields):
        dropped.append("vignetting factors of the old fields")
    if any(field.weight != 1 for field in lens.fields):
        dropped.append("weights of the old fields")
    lens.fields.set_type(kind)
    lens.fields.fields.clear()
    for x, y in points:
        lens.fields.add(y=y, x=x)
    return dropped


def _replace_wavelengths(lens: Optic, values: list[float], primary: int) -> list[str]:
    weighted = any(wave.weight != 1 for wave in lens.wavelengths)
    lens.wavelengths.wavelengths.clear()
    for index, value in enumerate(values):
        lens.wavelengths.add(value, is_primary=index == primary)
    return ["weights of the old wavelengths"] if weighted else []


def check_settings(lens: Optic, settings: dict[str, Any]) -> None:
    """Refuse a given setting that the changed lens cannot have.

    Only what was given is judged, so that an incomplete or inconsistent lens
    can be put right step by step.

    Raises:
        ValueError: If a setting does not fit the lens.
    """
    surface = lens.object_surface
    at_infinity = surface is not None and surface.is_infinite
    kind = settings.get("fields", (None,))[0]
    if kind == "object_height" and at_infinity:
        raise ValueError(
            "'object_height' fields cannot be used with the object at infinity; use "
            "another field type or give surface 0 a finite thickness."
        )
    if lens.fields.telecentric and (
        kind == "angle"
        or ("aperture" in settings and not lens.aperture.supports_telecentric)
    ):
        raise ValueError(
            "A telecentric lens takes no 'angle' fields, 'EPD' or 'imageFNO', and "
            "this tool does not change telecentricity."
        )
    # Beyond 90 degrees a finite object point lands on the wrong side.
    if (
        kind == "angle"
        and surface is not None
        and not at_infinity
        and any(abs(angle) >= 90 for point in settings["fields"][1] for angle in point)
    ):
        raise ValueError(
            "With the object at a finite distance a field angle must be below 90 "
            "degrees in x and in y; use object heights for a wider object."
        )
    if (
        ("aperture" in settings or "wavelengths" in settings)
        and lens.aperture is not None
        and lens.aperture.ap_type == "objectNA"
    ):
        if at_infinity:
            raise ValueError(
                "'objectNA' cannot be used with the object at infinity; use another "
                "aperture type or give surface 0 a finite thickness."
            )
        if any(wave.is_primary for wave in lens.wavelengths):
            lens.aperture.object_space_sine(lens)


def system_row(lens: Optic) -> dict[str, Any]:
    """The four settings as edit_system takes them; None if missing."""
    aperture = lens.aperture
    kind = _FIELD_TYPES.get(type(lens.fields.field_definition))
    primary = next((i for i, w in enumerate(lens.wavelengths) if w.is_primary), None)
    mode = lens.ray_tracer.ray_aiming_config.get("mode")
    row = dict.fromkeys(("aperture", "fields", "wavelengths", "ray_aiming"))
    if aperture is not None and aperture.ap_type in _APERTURES:
        row["aperture"] = {"type": aperture.ap_type, "value": _scalar(aperture.value)}
    if kind and lens.fields:
        points = ((_scalar(field.x), _scalar(field.y)) for field in lens.fields)
        values = [y if x == 0 else [x, y] for x, y in points]
        row["fields"] = {"type": kind, "points": values}
    if primary is not None:
        values = [float(wave.value) for wave in lens.wavelengths]
        row["wavelengths"] = {"values": values, "primary": primary}
    row["ray_aiming"] = mode if mode in _AIMING else None
    return row
