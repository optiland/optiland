"""Shared named-registry base for Non-Sequential Raytracing.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import Generic, TypeVar

T = TypeVar("T")


class _NamedRegistry(Generic[T]):
    """Generic ordered, name-keyed registry.

    Subclasses set ``_label`` (e.g. ``"Source"``), which is used in error messages.

    Attributes:
        _registry: Ordered dict mapping name -> item.
    """

    _label: str = "Item"

    def __init__(self) -> None:
        """Initialize an empty registry."""
        self._registry: dict[str, T] = {}

    def _add(self, name: str, item: T) -> None:
        """Register an item.

        Args:
            name: Unique identifier.
            item: Item to register.

        Raises:
            KeyError: If an item with ``name`` already exists.
        """
        if name in self._registry:
            raise KeyError(f"{self._label} '{name}' is already registered.")
        self._registry[name] = item

    def remove(self, name: str) -> None:
        """Remove an item by name.

        Args:
            name: Name of the item to remove.

        Raises:
            KeyError: If no item with ``name`` exists.
        """
        if name not in self._registry:
            raise KeyError(f"{self._label} '{name}' not found.")
        del self._registry[name]

    def get(self, name: str) -> T:
        """Retrieve an item by name.

        Args:
            name: Name of the item.

        Returns:
            The registered item.

        Raises:
            KeyError: If no item with ``name`` exists.
        """
        if name not in self._registry:
            raise KeyError(f"{self._label} '{name}' not found.")
        return self._registry[name]

    def __contains__(self, name: str) -> bool:
        """Check whether a name is registered."""
        return name in self._registry

    def _values(self) -> list[T]:
        """Ordered list of all registered items."""
        return list(self._registry.values())
