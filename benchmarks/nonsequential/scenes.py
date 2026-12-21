"""Parametrized NSQ scenes for the performance benchmark harness.

The builders live in :mod:`optiland.nonsequential.testing.scenes` so the
conformance kit and the benchmark harness share one copy; this module
re-exports them for the harness.

Kramer Harrison, 2026
"""

from __future__ import annotations

from optiland.nonsequential.testing.scenes import (
    cavity_scene,
    lens_scene,
    surface_count_scene,
)

__all__ = ["cavity_scene", "lens_scene", "surface_count_scene"]
