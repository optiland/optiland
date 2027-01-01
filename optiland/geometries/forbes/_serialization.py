"""Dictionary form of the Forbes geometries."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem

if TYPE_CHECKING:
    from collections.abc import Callable

    from .geometry import ForbesGeometryBase


def q2d_name(key: tuple[str, int, int]) -> str:
    """Return the string ``"a,m,n"`` of a term key ``("a", m, n)``.

    Args:
        key: The term key.

    Returns:
        The key as a string, because JSON has no tuple keys.
    """
    return ",".join(map(str, key))


def q2d_key(name: str | tuple[str, int, int]) -> tuple[str, int, int]:
    """Return the term key of a string from ``q2d_name``.

    Args:
        name: The string, or a key that is a tuple already.

    Returns:
        The term key.
    """
    if not isinstance(name, str):
        return name
    term_type, m, n = name.split(",")
    return term_type, int(m), int(n)


def geometry_to_dict(
    geometry: ForbesGeometryBase, terms: dict[Any, Any]
) -> dict[str, Any]:
    """Serialize a Forbes geometry with its current values as plain floats.

    ``surface_config`` can be stale: a variable, an optimizer step or a setter
    changes the live attributes only, and under torch the live coefficient dict
    is not the one of the config.

    Args:
        geometry: The geometry, which is not changed.
        terms: Its live coefficients under JSON-safe keys.

    Returns:
        A dictionary representation of the geometry.
    """

    def plain(value):
        return float(be.to_numpy(value))

    config = replace(
        geometry.surface_config,
        radius=plain(geometry.radius),
        conic=plain(geometry.k),
        norm_radius=plain(geometry.norm_radius),
        terms={key: plain(value) for key, value in terms.items()},
    )
    data = {
        "type": type(geometry).__name__,
        "cs": geometry.cs.to_dict(),
        "surface_config": asdict(config),
        "solver_config": asdict(geometry.solver_config),
    }
    # The saved norm_radius is the current one, so that a loaded surface traces
    # the same. It no longer shows the automatic mode by itself.
    if geometry.normalization_mode == "auto":
        data["normalization_mode"] = "auto"
    return data


def geometry_from_dict(
    geometry_class: type[ForbesGeometryBase],
    config_classes: tuple[type, type],
    data: dict[str, Any],
    parse_key: Callable[[Any], Any],
) -> ForbesGeometryBase:
    """Create a Forbes geometry from a dictionary, without changing it.

    Args:
        geometry_class: The class to create.
        config_classes: The classes of the surface and the solver config.
        data: A dictionary representation of the geometry.
        parse_key: Converts a serialized term key to the key of the class.

    Returns:
        An instance of ``geometry_class``.
    """
    surface_class, solver_class = config_classes
    config = dict(data["surface_config"])
    if config.get("terms") is not None:
        config["terms"] = {parse_key(k): v for k, v in config["terms"].items()}
    geometry = geometry_class(
        CoordinateSystem.from_dict(data["cs"]),
        surface_class(**config),
        solver_class(**data.get("solver_config", {})),
    )
    if data.get("normalization_mode") == "auto":
        geometry.normalization_mode = "auto"
    return geometry
