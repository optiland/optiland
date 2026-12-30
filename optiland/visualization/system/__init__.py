"""System visualization package for Optiland.

Kramer Harrison, 2025
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from .optic_viewer import OpticViewer

if TYPE_CHECKING:
    from .optic_viewer_3d import OpticViewer3D

__all__ = ["OpticViewer", "OpticViewer3D"]


def __getattr__(name: str) -> object:
    """Load the 3D viewer, which needs VTK, on first access.

    Args:
        name: The attribute that is not in the module yet.

    Returns:
        object: ``OpticViewer3D`` or its module.

    Raises:
        AttributeError: If ``name`` is something else.
    """
    if name not in ("OpticViewer3D", "optic_viewer_3d"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f"{__name__}.optic_viewer_3d")
    globals()["OpticViewer3D"] = module.OpticViewer3D
    return globals()[name]


def __dir__() -> list[str]:
    """List the loaded names and the 3D viewer.

    Returns:
        list[str]: The sorted names.
    """
    return sorted(globals().keys() | set(__all__))
