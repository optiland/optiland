"""SourceRegistry for Non-Sequential Raytracing.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland.nonsequential._registry import _NamedRegistry

if TYPE_CHECKING:
    from optiland.nonsequential.sources.base import BaseNSQSource


class SourceRegistry(_NamedRegistry["BaseNSQSource"]):
    """Named registry of NSQ sources.

    Attributes:
        _registry: Ordered dict mapping name -> BaseNSQSource.
    """

    _label = "Source"

    def add(self, name: str, source: BaseNSQSource) -> None:
        """Add a source.

        Args:
            name: Unique identifier.
            source: Source to register.

        Raises:
            KeyError: If a source with ``name`` already exists.
        """
        self._add(name, source)

    @property
    def sources(self) -> list[BaseNSQSource]:
        """Ordered list of all registered sources."""
        return self._values()
