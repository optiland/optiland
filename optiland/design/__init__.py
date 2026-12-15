"""Starting-point design: ranked lens starting points from a first-order spec.

The generator itself lives in the optional ``protolens`` package
(``pip install "optiland[design]"``). This subpackage validates the request,
calls protolens lazily and wraps the answer in Optiland objects. Importing it
never imports protolens or torch.
"""

from __future__ import annotations

from optiland.design._results import StartingPoint, StartingPointError, StartingPoints
from optiland.design._starting_points import starting_points

__all__ = [
    "StartingPoint",
    "StartingPointError",
    "StartingPoints",
    "starting_points",
]
