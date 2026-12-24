"""Stand-in for the ``vtk`` package that loads it on first use.

The modules of this package hold the 2D and the 3D components side by side.
They import this module as ``vtk``, so a 2D drawing never waits for VTK.

Kramer Harrison, 2026
"""

from __future__ import annotations

import importlib
from typing import Any


def __getattr__(name: str) -> Any:
    """Return ``vtk.<name>``.

    Args:
        name: The attribute of the ``vtk`` package.

    Returns:
        Any: The attribute.

    Raises:
        AttributeError: If ``vtk`` has no such attribute.
    """
    # A probe of this module by an import hook or a debugger is not a use of VTK.
    if name.startswith("__"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module("vtk"), name)
