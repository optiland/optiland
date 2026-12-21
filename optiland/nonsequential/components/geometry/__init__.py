"""Geometry subpackage for NSQ components."""

from __future__ import annotations

from .adapter import SequentialGeometryAdapter
from .analytic import (
    ConicGeometry,
    FinitePlaneGeometry,
    ParaboloidGeometry,
    PlaneGeometry,
    SphereGeometry,
)
from .base import AABB, AnalyticGeometry, ComponentGeometry
from .mesh import MeshGeometry

__all__ = [
    "AABB",
    "AnalyticGeometry",
    "ComponentGeometry",
    "ConicGeometry",
    "FinitePlaneGeometry",
    "MeshGeometry",
    "ParaboloidGeometry",
    "PlaneGeometry",
    "SequentialGeometryAdapter",
    "SphereGeometry",
]
