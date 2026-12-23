"""DetectorRegistry for Non-Sequential Raytracing.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland.nonsequential._registry import _NamedRegistry

if TYPE_CHECKING:
    from optiland.nonsequential.detectors.base import BaseDetector


class DetectorRegistry(_NamedRegistry["BaseDetector"]):
    """Named registry of NSQ detectors.

    Attributes:
        _registry: Ordered dict mapping name -> BaseDetector.
    """

    _label = "Detector"

    def add(self, name: str, detector: BaseDetector) -> None:
        """Add a detector.

        Args:
            name: Unique identifier.
            detector: Detector to register.

        Raises:
            KeyError: If a detector with ``name`` already exists.
        """
        self._add(name, detector)

    @property
    def detectors(self) -> list[BaseDetector]:
        """Ordered list of all registered detectors."""
        return self._values()
