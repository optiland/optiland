"""Reports keyword arguments of `surfaces.add` that have no effect.

One set of keywords serves the position, the shape and the interaction of a surface,
and each part takes only what it knows. Without this check a misspelled keyword gives
a different lens and no message.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any

from optiland._suggest import did_you_mean, warn_caller
from optiland.surfaces.factories.geometry_configs import config_registry
from optiland.surfaces.factories.interaction_model_factory import _builder_options

# Keywords that fit every surface type.
_COMMON = {"thickness", "mirror_thickness", "z", "dx", "dy", "rx", "ry", "rz"}
_COMMON |= {"aperture", "bsdf", "coating", "interaction_type"}
# Named arguments of `surfaces.add`. A misspelled one arrives as an extra keyword.
_ARGUMENTS = {"comment", "index", "is_stop", "material", "new_surface", "surface_type"}
# A longer list of surface types does not help the reader.
_MAX_LISTED_TYPES = 6


def _shape_keywords(surface_type: str) -> set[str]:
    """Return the keywords that define the shape of a surface type."""
    return {f.name for f in fields(config_registry[surface_type])}


def _hint(name: str, surface_type: str) -> str:
    """Return a sentence that helps to correct an unused keyword, or ''."""
    if name in ("x", "y"):
        return f" Use d{name} instead of {name}, or give z as well."
    if name in ("f", "phase_profile"):
        return ""
    shape = _shape_keywords(surface_type)
    types = sorted(t for t in config_registry if name in _shape_keywords(t))
    if not types:
        known = {*shape, *_COMMON, *_ARGUMENTS, "f", "phase_profile"}
        return did_you_mean(name, sorted(known), n=1)
    if len(types) > _MAX_LISTED_TYPES:
        return did_you_mean(name, sorted(shape), n=1)
    return f" Surface types that use {name}: {', '.join(types)}."


def warn_unused_keywords(
    surface_type: str, kwargs: dict[str, Any], interaction_type: str
) -> None:
    """Warn about keywords that have no effect on a new surface.

    A keyword with the value None counts as not given.

    Args:
        surface_type: The type of the surface.
        kwargs: The extra keyword arguments of the caller.
        interaction_type: The interaction that the surface gets.
    """
    used = _COMMON | _shape_keywords(surface_type)
    if "z" in kwargs:
        used |= {"x", "y"}
    if "f" in kwargs or "phase_profile" in kwargs:
        options = _builder_options(interaction_type)
        used |= {"f"} if "focal_length" in options else set()
        used |= {"phase_profile"} & options
    unused = [k for k, value in kwargs.items() if value is not None and k not in used]
    if unused:
        hints = "".join(_hint(name, surface_type) for name in unused)
        warn_caller(
            f"Keyword arguments ignored by surface type '{surface_type}': "
            f"{', '.join(unused)}.{hints}"
        )
