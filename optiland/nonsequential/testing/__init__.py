"""Conformance kit for NSQ tracer backends.

A backend (for example the ``optiland-drjit`` plugin) proves it agrees with
the reference engines by calling :func:`run_conformance` from its own CI. The
scenes, seeds and statistical thresholds are fixed here.

Kramer Harrison, 2026
"""

from __future__ import annotations

from optiland.nonsequential.testing.compare import (
    ComparisonReport,
    DetectorComparison,
    GradientComparison,
    compare_results,
)
from optiland.nonsequential.testing.conformance import (
    ConformanceScene,
    GradientParam,
    conformance_scenes,
)
from optiland.nonsequential.testing.gradients import compare_gradients
from optiland.nonsequential.testing.runner import ConformanceReport, run_conformance

__all__ = [
    "ComparisonReport",
    "ConformanceReport",
    "ConformanceScene",
    "DetectorComparison",
    "GradientComparison",
    "GradientParam",
    "compare_gradients",
    "compare_results",
    "conformance_scenes",
    "run_conformance",
]
