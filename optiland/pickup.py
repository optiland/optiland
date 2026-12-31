"""Pickup Module

The pickup module contains classes for managing and performing pickup
operations on an optic surface. A pickup operation involves copying an
attribute value from one surface to another surface, optionally scaling and
offsetting the value.

It also supports generic pickups between arbitrary attributes of any
Optic instance.

Kramer Harrison, 2024
"""

from __future__ import annotations

import heapq
import warnings
from typing import Any

import optiland.backend as be
from optiland.geometries.sag_error import _design_geometry
from optiland.utils import get_attr_by_path, set_attr_by_path


def _copy_coefficients(coefficients: Any) -> Any:
    """Copy a coefficient list or array, keeping the autograd graph.

    Coefficients are edited in place, so two surfaces must not share them.

    Args:
        coefficients: A list, a NumPy array or a Torch tensor.

    Returns:
        A copy of the same type.
    """
    if be.is_torch_tensor(coefficients):
        return coefficients.clone()
    return coefficients.copy()


class PickupManager:
    """A class for managing multiple pickup operations on an optic surface

    Args:
        optic (Optic): The optic object on which the pickup operations are
            performed.

    Attributes:
        pickups (list): A list of Pickup objects representing the pickup
            operations to be performed.

    Methods:
        add(): Adds a new pickup operation to the manager.
        apply(): Applies all pickup operations in the manager.
        clear(): Clears all pickup operations in the manager.

    """

    # Signature of the pickups and the order found for it. A class attribute,
    # so that an instance restored from an older pickle has it too.
    _order_cache: tuple[list[tuple], list[int]] | None = None

    def __init__(self, optic):
        self.optic = optic
        self.pickups = []

    def __len__(self):
        return len(self.pickups)

    def add(
        self,
        source_surface_idx,
        attr_type,
        target_surface_idx,
        scale=1,
        offset=0,
        source_optic=None,
    ):
        """Adds a new pickup operation to the manager.

        Args:
            source_surface_idx (int): The index of the source surface in the
                optic's surface group.
            attr_type (str): The type of attribute to be picked up ('radius',
                'conic', 'thickness' or 'coefficients'). Can also be a
                generic path, where `[i]` should be used to indicate the surface
                index (e.g.
                `surfaces.surfaces[i].geometry.coefficients`).
            target_surface_idx (int): The index of the target surface in the
                optic's surface group.
            scale (float, optional): The scaling factor applied to the picked
                up value. Defaults to 1.
            offset (float, optional): The offset added to the picked up value.
                Defaults to 0.
            source_optic (Optic, optional): The generic source optic. Defaults
                to None (same optic).

        """
        pickup = Pickup(
            self.optic,
            source_surface_idx,
            attr_type,
            target_surface_idx,
            scale,
            offset,
            source_optic,
        )
        pickup.apply()
        self.pickups.append(pickup)

    def apply(self):
        """Applies all pickups, each one after the pickups that feed it.

        Otherwise the stored order is kept, also among pickups with the same
        target and for pickups that form a loop. A generic path is matched by
        its text only, not with "radius", "conic", "thickness" or a sub-path.
        """
        pickups = self.pickups
        if len(pickups) < 2:
            for pickup in pickups:
                pickup.apply()
            return

        # The list and its pickups are edited from outside, so compare what
        # the order depends on instead of relying on a notification.
        signature = [
            (
                p.attr_type,
                p.source_surface_idx,
                p.target_surface_idx,
                p.source_optic is self.optic,
            )
            for p in pickups
        ]
        if self._order_cache is None or self._order_cache[0] != signature:
            order = _topological_order(_followers(signature))
            self._order_cache = signature, order
        for position in self._order_cache[1]:
            pickups[position].apply()

    def clear(self):
        """Clears all pickup operations in the manager."""
        self.pickups.clear()

    def remap_surface_indices(self, remap_func):
        """Remaps the source and target surface indices of all pickups.

        A pickup from another optic keeps both indices, because it is not known
        here whether that optic gets the same edit.

        Args:
            remap_func (callable): A function that takes an old surface index
                                   and returns a new surface index, or None if
                                   the surface was removed. A pickup from or to
                                   a removed surface is dropped with a warning.
        """
        kept, messages = [], []
        for pickup in self.pickups:
            if pickup.source_optic is not self.optic:
                kept.append(pickup)
                continue
            old = pickup.source_surface_idx, pickup.target_surface_idx
            source, target = (remap_func(idx) for idx in old)
            if source is None or target is None:
                messages.append(
                    f"Dropped the {pickup.attr_type!r} pickup from surface "
                    f"{old[0]} to surface {old[1]}, because surface "
                    f"{old[0] if source is None else old[1]} was removed."
                )
                continue
            pickup.source_surface_idx, pickup.target_surface_idx = source, target
            kept.append(pickup)
        self.pickups[:] = kept
        for message in messages:
            warnings.warn(message, stacklevel=4)

    def to_dict(self):
        """Returns a dictionary representation of the pickup manager.

        Returns:
            dict: A dictionary representation of the pickup manager.

        """
        return [pickup.to_dict() for pickup in self.pickups]

    @classmethod
    def from_dict(cls, optic, data):
        """Creates a PickupManager object from a dictionary representation.

        Args:
            optic (Optic): The optic object on which the pickup operations are
                performed.
            data (dict): A dictionary representation of the pickup manager.

        Returns:
            PickupManager: A PickupManager object created from the dictionary
                representation.

        """
        manager = cls(optic)
        for pickup_data in data:
            manager.add(**pickup_data)
        return manager


def _followers(signature: list[tuple]) -> list[list[int]]:
    """Finds which pickups have to run after each pickup.

    Args:
        signature: One ``(attr_type, source_surface_idx, target_surface_idx,
            is_local_source)`` tuple per pickup.

    Returns:
        For each stored index, the stored indices of the pickups that follow.
    """

    def attribute(attr_type, surface_idx):
        if attr_type in ("radius", "conic", "thickness"):
            return attr_type, surface_idx
        return attr_type.replace("[i]", f"[{surface_idx}]")

    writers = {}
    for position, (attr_type, _, target, _) in enumerate(signature):
        writers.setdefault(attribute(attr_type, target), []).append(position)

    followers = [[] for _ in signature]
    # Pickups with the same target keep their order: the last one wins.
    for positions in writers.values():
        for first, second in zip(positions, positions[1:], strict=False):
            followers[first].append(second)
    for position, (attr_type, source, _, is_local) in enumerate(signature):
        if is_local:
            for feeder in writers.get(attribute(attr_type, source), []):
                if feeder != position:
                    followers[feeder].append(position)
    return followers


def _topological_order(followers: list[list[int]]) -> list[int]:
    """Sorts topologically, always taking the lowest ready index first.

    Args:
        followers: For each index, the indices that have to come after it.

    Returns:
        All indices. Those in a loop, or fed by one, come last in index order.
    """
    waiting = [0] * len(followers)
    for successors in followers:
        for successor in successors:
            waiting[successor] += 1

    ready = [position for position, count in enumerate(waiting) if not count]
    order = []
    while ready:
        position = heapq.heappop(ready)
        order.append(position)
        for successor in followers[position]:
            waiting[successor] -= 1
            if not waiting[successor]:
                heapq.heappush(ready, successor)

    order.extend(position for position, count in enumerate(waiting) if count)
    return order


class Pickup:
    """A class representing a pickup on an optic surface

    Args:
        optic (Optic): The optic object on which the pickup operation is
            performed.
        source_surface_idx (int): The index of the source surface in the
            optic's surface group.
        attr_type (str): The type of attribute to be picked up ('radius',
            'conic', 'thickness' or 'coefficients'). Can also be a
            generic path, where `[i]` should be used to indicate the surface
            index (e.g.
            `surfaces.surfaces[i].geometry.coefficients`).
        target_surface_idx (int): The index of the target surface in the
            optic's surface group.
        scale (float, optional): The scaling factor applied to the picked up
            value. Defaults to 1.
        offset (float, optional): The offset added to the picked up value.
            Defaults to 0.
        source_optic (Optic, optional): The source optic to pick up from.
            Defaults to None (uses self.optic).

    Methods:
        apply(): Applies the pickup operation by scaling and offsetting the
            picked up value and setting it on the target surface.

    Raises:
        ValueError: If an invalid source attribute is specified.

    """

    def __init__(
        self,
        optic,
        source_surface_idx,
        attr_type,
        target_surface_idx,
        scale=1,
        offset=0,
        source_optic=None,
    ):
        self.optic = optic
        self.source_surface_idx = source_surface_idx
        self.attr_type = attr_type
        self.target_surface_idx = target_surface_idx
        self.scale = scale
        self.offset = offset
        self.source_optic = source_optic if source_optic else optic

    def apply(self):
        """Updates the target surface based on the source surface attribute.

        This method calculates the new value by multiplying the current value
        by the scale factor and adding the offset. The new value is then set
        on the target surface.
        """
        old_value = self._get_value()

        # Optimization: if scale is 1 and offset is 0, just copy the value.
        # This allows pickups to work with non-numeric types (e.g., strings).
        if self.scale == 1 and self.offset == 0:
            self._set_value(old_value)
            return

        new_value = self.scale * old_value + self.offset
        self._set_value(new_value)

    def _get_value(self):
        """Returns the value of the source surface attribute.

        Returns:
            The value of the attribute.

        """
        # Legacy support
        surface = self.source_optic.surfaces[self.source_surface_idx]
        if self.attr_type == "radius":
            return surface.geometry.radius
        if self.attr_type == "conic":
            return surface.geometry.k
        if self.attr_type == "thickness":
            # get_thickness returns shape (1,); unwrap to a scalar (keeps the
            # autograd graph) so the target thickness and downstream cs.z stay 0-d.
            return be.ravel(
                self.source_optic.surfaces.get_thickness(self.source_surface_idx)
            )[0]
        if self.attr_type == "coefficients":
            geometry = _design_geometry(surface.geometry)
            if not hasattr(geometry, "coefficients"):
                raise ValueError("Invalid source attribute")
            return _copy_coefficients(geometry.coefficients)

        # Generic path support
        try:
            path = self.attr_type.replace("[i]", f"[{self.source_surface_idx}]")
            val = get_attr_by_path(self.source_optic, path)
            return val
        except AttributeError:
            raise ValueError("Invalid source attribute") from None

    def _set_value(self, value):
        """Sets the value of the target surface attribute.

        Args:
            value (float): The value to set for the attribute.

        """
        # Legacy support
        if self.attr_type == "radius":
            self.optic.updater.set_radius(value, self.target_surface_idx)
            return
        elif self.attr_type == "conic":
            self.optic.updater.set_conic(value, self.target_surface_idx)
            return
        elif self.attr_type == "thickness":
            self.optic.updater.set_thickness(value, self.target_surface_idx)
            return
        elif self.attr_type == "coefficients":
            surface = self.optic.surfaces[self.target_surface_idx]
            geometry = _design_geometry(surface.geometry)
            if not hasattr(geometry, "coefficients"):
                raise ValueError("Invalid target attribute")
            geometry.coefficients = value
            return

        # Generic path support
        try:
            path = self.attr_type.replace("[i]", f"[{self.target_surface_idx}]")
            # Check existence first to ensure no arbitrary attribute creation
            get_attr_by_path(self.optic, path)
            set_attr_by_path(self.optic, path, value)
        except Exception:
            raise ValueError("Invalid target attribute") from None

    def to_dict(self):
        """Returns a dictionary representation of the pickup operation.

        Returns:
            dict: A dictionary representation of the pickup operation.

        """
        return {
            "source_surface_idx": self.source_surface_idx,
            "attr_type": self.attr_type,
            "target_surface_idx": self.target_surface_idx,
            "scale": self.scale,
            "offset": self.offset,
        }

    @classmethod
    def from_dict(cls, optic, data):
        """Creates a Pickup object from a dictionary representation.

        Args:
            optic (Optic): The optic object on which the pickup operation is
                performed.
            data (dict): A dictionary representation of the pickup operation.

        Returns:
            Pickup: A Pickup object created from the dictionary representation.

        """
        return cls(
            optic,
            data.get("source_surface_idx"),
            data.get("attr_type"),
            data.get("target_surface_idx"),
            data.get("scale", 1),
            data.get("offset", 0),
        )
