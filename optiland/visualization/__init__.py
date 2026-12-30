"""Visualization package for Optiland.

Kramer Harrison, 2025
"""
# flake8: noqa

from __future__ import annotations

from typing import TYPE_CHECKING

from . import component_renderer, system
from .analysis import SurfaceSagViewer
from .info import LensInfoViewer
from .system import OpticViewer

if TYPE_CHECKING:
    from .system import OpticViewer3D


def __getattr__(name: str) -> object:
    """Load the 3D viewer, which needs VTK, on first access.

    Args:
        name: The attribute that is not in the module yet.

    Returns:
        object: ``OpticViewer3D``.

    Raises:
        AttributeError: If ``name`` is something else.
    """
    if name != "OpticViewer3D":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = system.OpticViewer3D
    return globals()[name]


def __dir__() -> list[str]:
    """List the loaded names and the 3D viewer.

    Returns:
        list[str]: The sorted names.
    """
    return sorted(globals().keys() | {"OpticViewer3D"})
