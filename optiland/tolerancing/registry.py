"""Tolerance Registry Module

This module contains the base class for tolerance types and the registry that
maps tolerance type names, as used by ``Tolerancing.add_tolerance``, to their
classes. Register a ``ToleranceType`` subclass to add a new kind of tolerance
without changing core code.

Kramer Harrison, 2026
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from optiland.tolerancing.base import Phase

if TYPE_CHECKING:
    from optiland._types import BEArray
    from optiland.optic import Optic
    from optiland.tolerancing.ray_path import RayPath


class ToleranceType(ABC):
    """Applies a signed deviation from nominal to one property of an optic.

    Subclasses read the nominal state in ``__init__`` and must restore it
    exactly in ``reset``.

    Args:
        optic: The optic the tolerance applies to.
        **kwargs: Type-specific arguments, such as ``surface_number``.

    Attributes:
        phase: The phase in which the deviation is applied.
        units: Units of the deviation, shown in docs and result tables.
    """

    phase: Phase = Phase.STRUCTURE
    units: str = ""

    def __new__(cls, *args, **kwargs):
        """Keep the arguments, so that ``rebind`` can read the nominal again."""
        self = super().__new__(cls)
        self._arguments = args, kwargs
        return self

    def __init__(self, optic: Optic, **kwargs) -> None:
        self.optic = optic

    def rebind(self) -> None:
        """Take the present state of the optic as the new nominal state.

        Runs ``__init__`` again with the original arguments. Call it at
        nominal only: a deviation that is applied would become nominal.
        Attributes that were changed after creation get their original values,
        or the defaults for the new design.
        """
        args, kwargs = self._arguments
        self.__init__(*args, **kwargs)

    def path_change(self, path: RayPath) -> BEArray | None:
        """Return the change of optical path per unit deviation, to first order.

        Used by ``AsBuiltMeritBlock``, which cannot use a type without it.
        Implementations read the design from ``path`` and from the optic, not
        from the nominal state stored in ``__init__``: the design changes
        during an optimization.

        Args:
            path: The nominal rays, with methods for the common deviations.

        Returns:
            The path change of each ray in lens units, or None (the default)
            if the type has no analytic form.
        """
        return None

    @property
    @abstractmethod
    def label(self) -> str:
        """Return a short, human-readable name, e.g. ``"Radius S1"``."""

    @abstractmethod
    def apply(self, delta: float) -> None:
        """Apply a deviation from nominal.

        Args:
            delta: The signed deviation, in ``units``.
        """

    @abstractmethod
    def reset(self) -> None:
        """Restore the nominal state."""

    def pickup_targets(self) -> list[tuple[int, str]]:
        """Return the optic attributes this tolerance writes that a pickup can
        drive.

        ``MultiConfigTolerancing`` uses this to find configurations whose
        attribute follows another configuration through a pickup. The
        default, an empty list, means no attribute is pickup-linked, so the
        deviation is always applied directly.

        Returns:
            ``(surface_number, attribute)`` pairs, where ``attribute`` is a
            pickup ``attr_type`` (``"radius"``, ``"conic"``, ``"thickness"``)
            or a surface attribute path such as ``"material_post"``.
        """
        return []


class ToleranceRegistry:
    """Registry of tolerance types, keyed by name."""

    def __init__(self) -> None:
        self._types: dict[str, type[ToleranceType]] = {}

    def register(
        self, name: str, tolerance_cls: type[ToleranceType], overwrite: bool = False
    ) -> None:
        """Register a tolerance type.

        Args:
            name: The name used in ``Tolerancing.add_tolerance``.
            tolerance_cls: A ``ToleranceType`` subclass.
            overwrite: Replace an existing registration with the same name.

        Raises:
            TypeError: If ``tolerance_cls`` is not a ``ToleranceType`` subclass.
            ValueError: If ``name`` is already registered and ``overwrite`` is
                False.
        """
        if not (
            isinstance(tolerance_cls, type) and issubclass(tolerance_cls, ToleranceType)
        ):
            raise TypeError("tolerance_cls must be a ToleranceType subclass.")
        if name in self._types and not overwrite:
            raise ValueError(f"Tolerance type {name!r} is already registered.")
        self._types[name] = tolerance_cls

    def get(self, name: str) -> type[ToleranceType]:
        """Return the class registered under ``name``.

        Raises:
            ValueError: If ``name`` is not registered.
        """
        try:
            return self._types[name]
        except KeyError:
            valid = ", ".join(sorted(self._types))
            raise ValueError(
                f"Unknown tolerance type {name!r}. Valid options: {valid}."
            ) from None

    def names(self) -> list[str]:
        """Return the registered names, sorted."""
        return sorted(self._types)

    def __contains__(self, name: str) -> bool:
        return name in self._types


tolerance_registry = ToleranceRegistry()
