"""Lens design: ranked starting points, and requirements a lens can be judged by.

:func:`starting_points` generates lenses with the optional ``protolens``
package (``pip install "optiland[design]"``). It validates the request, calls
protolens lazily and wraps the answer in Optiland objects. :class:`LensSpec`
states what a lens must achieve and judges any lens against it; it does not
need protolens. Importing this subpackage never imports protolens.
"""

from __future__ import annotations

from optiland.design._as_built import AsBuiltReport, as_built
from optiland.design._explore import (
    Candidate,
    Exploration,
    ExploreOptions,
    ExploreProgress,
    explore,
)
from optiland.design._metrics import (
    REQUIRED,
    Metric,
    MetricRegistry,
    Sample,
    metric_registry,
)
from optiland.design._operands import OperandSpec
from optiland.design._report import RequirementResult, SpecReport, Status
from optiland.design._results import StartingPoint, StartingPointError, StartingPoints
from optiland.design._spec import LensSpec, Requirement
from optiland.design._starting_points import starting_points

__all__ = [
    "REQUIRED",
    "AsBuiltReport",
    "Candidate",
    "Exploration",
    "ExploreOptions",
    "ExploreProgress",
    "LensSpec",
    "Metric",
    "MetricRegistry",
    "OperandSpec",
    "Requirement",
    "RequirementResult",
    "Sample",
    "SpecReport",
    "StartingPoint",
    "StartingPointError",
    "StartingPoints",
    "Status",
    "as_built",
    "explore",
    "metric_registry",
    "starting_points",
]
