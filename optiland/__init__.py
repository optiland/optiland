"""Open-source Optical Design in Python"""

from __future__ import annotations

import importlib
import importlib.util
import pkgutil
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from optiland.optimization.operand.operand import (
        operand_registry as operand_registry,
    )
    from optiland.paraxial_path import (
        ParaxialDomainWarning as ParaxialDomainWarning,
    )
    from optiland.paraxial_path import (
        UnsupportedParaxialGeometryError as UnsupportedParaxialGeometryError,
    )
    from optiland.surfaces.factories.geometry_factory import (
        GeometryFactory as GeometryFactory,
    )
    from optiland.surfaces.factories.interaction_model_factory import (
        InteractionModelFactory as InteractionModelFactory,
    )
    from optiland.surfaces.factories.surface_factory import (
        SurfaceFactory as SurfaceFactory,
    )
    from optiland.visualization.component_renderer import (
        ComponentRenderer as ComponentRenderer,
    )

__all__ = [
    "ComponentRenderer",
    "GeometryFactory",
    "InteractionModelFactory",
    "ParaxialDomainWarning",
    "SurfaceFactory",
    "UnsupportedParaxialGeometryError",
    "operand_registry",
]

# Every ``import optiland.<x>`` runs this file first. The names below load on
# first access, so a small import does not pay for the whole package.
_LAZY_NAMES = {
    "ComponentRenderer": "optiland.visualization.component_renderer",
    "GeometryFactory": "optiland.surfaces.factories.geometry_factory",
    "InteractionModelFactory": "optiland.surfaces.factories.interaction_model_factory",
    "ParaxialDomainWarning": "optiland.paraxial_path",
    "SurfaceFactory": "optiland.surfaces.factories.surface_factory",
    "UnsupportedParaxialGeometryError": "optiland.paraxial_path",
    "operand_registry": "optiland.optimization.operand.operand",
}


def __getattr__(name: str) -> object:
    """Load a re-exported name or a submodule on first access.

    Args:
        name: The attribute that is not in the module yet.

    Returns:
        object: The re-exported object, or the module ``optiland.<name>``.

    Raises:
        AttributeError: If ``name`` is neither.
    """
    if name in _LAZY_NAMES:
        value = getattr(importlib.import_module(_LAZY_NAMES[name]), name)
        globals()[name] = value
        return value
    # Python and its tools probe for dunder names, and ``__main__`` is a real
    # submodule that must not run because of a probe.
    if name.isidentifier() and not name.startswith("__"):
        path = f"{__name__}.{name}"
        if importlib.util.find_spec(path) is not None:
            return importlib.import_module(path)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List the loaded names, the re-exported names and the public submodules.

    Returns:
        list[str]: The sorted names.
    """
    submodules = {module.name for module in pkgutil.iter_modules(__path__)}
    public = {name for name in submodules if not name.startswith("_")}
    return sorted(globals().keys() | _LAZY_NAMES.keys() | public)
