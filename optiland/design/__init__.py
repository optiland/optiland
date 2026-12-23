"""Lens design: ranked starting points, and requirements a lens can be judged by.

:func:`starting_points` generates lenses with the optional ``protolens``
package (``pip install "optiland[design]"``). It validates the request, calls
protolens lazily and wraps the answer in Optiland objects. :class:`LensSpec`
states what a lens must achieve and judges any lens against it; it does not
need protolens. Importing this subpackage never imports protolens.
"""

from __future__ import annotations

from optiland.design._metrics import (
    REQUIRED,
    Metric,
    MetricRegistry,
    Sample,
    metric_registry,
)
from optiland.design._report import RequirementResult, SpecReport, Status
from optiland.design._results import StartingPoint, StartingPointError, StartingPoints
from optiland.design._spec import LensSpec, Requirement
from optiland.design._starting_points import starting_points

__all__ = [
    "REQUIRED",
    "LensSpec",
    "Metric",
    "MetricRegistry",
    "Requirement",
    "RequirementResult",
    "Sample",
    "SpecReport",
    "StartingPoint",
    "StartingPointError",
    "StartingPoints",
    "Status",
    "metric_registry",
    "starting_points",
]
