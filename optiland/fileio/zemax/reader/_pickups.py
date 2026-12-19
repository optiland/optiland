"""Zemax Pickups

Reads the pickups of a Zemax file into the optic's pickups, so that a picked-up
value follows its source when the source changes in Optiland.

The file holds a pickup next to the value it sets:

- radius: ``CURV <c> 4 <source> <scale> <column>``; the curvature is scaled,
  with no offset.
- thickness: ``PZUP <source> <scale> <offset> <column>``.
- conic: ``PKUP <source> <scale> <column>``, with no offset.
- glass: ``GLAS <name> 2 <source> ...``; solve type 2 is a pickup.
- parameter: ``PPAR <n> <source> <scale> <offset> <column>``.

A pickup Optiland cannot reproduce warns, and the value in the file is kept as
a fixed value.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

_PATH = "surfaces.surfaces[i]"
_ASPHERES = ("even_asphere", "odd_asphere")
_COORDINATE_BREAK = "coordinate_break"


@dataclass
class ZemaxPickup:
    """A pickup read from a Zemax file.

    Attributes:
        key: The value picked up: ``radius``, ``thickness``, ``conic``,
            ``glass``, or ``param_<n>`` for parameter ``n + 1``.
        target: The number in the file of the surface whose value is set.
        source: The number in the file of the surface picked up from.
        scale: The factor applied to the source value.
        offset: The value added after scaling.
        column: The source column; 0 picks up the same value.
        source_index: The source's index once ignored surfaces are left out.
    """

    key: str
    target: int
    source: int
    scale: float
    offset: float
    column: int
    source_index: int | None = None

    @property
    def label(self) -> str:
        """The name of the picked-up value, as OpticStudio shows it."""
        if self.key.startswith("param_"):
            return f"parameter {int(self.key.removeprefix('param_')) + 1}"
        return self.key

    def warn(self, reason: str) -> None:
        """Warn that the pickup is not kept, and why.

        Args:
            reason: Why Optiland cannot reproduce the pickup.
        """
        warnings.warn(
            f"Surface {self.target}: the pickup of its {self.label} from surface "
            f"{self.source} is not kept, because {reason}; the value in the file "
            "is used as a fixed value.",
            stacklevel=4,
        )


def renumber_pickup_sources(surfaces: dict[int, dict[str, Any]]) -> None:
    """Give each pickup the index its source has once surfaces are renumbered.

    Surfaces are keyed by their number in the file, and ignored surfaces are
    already left out. A pickup from an ignored surface warns and is dropped.

    Args:
        surfaces: The surfaces, keyed by their number in the file.
    """
    index = {number: k for k, number in enumerate(surfaces)}
    for surf in surfaces.values():
        kept = []
        for pickup in surf.get("pickups", []):
            if pickup.source in index:
                pickup.source_index = index[pickup.source]
                kept.append(pickup)
            else:
                pickup.warn("the source surface is ignored or missing")
        if "pickups" in surf:
            surf["pickups"] = kept


def add_pickups(
    optic,
    surfaces: dict[int, dict[str, Any]],
    optic_index: dict[int, int],
    tilted: bool,
) -> None:
    """Add the pickups of the file's surfaces to the optic.

    Args:
        optic: The Optic built from the surfaces.
        surfaces: The surfaces read from the file, keyed by their index.
        optic_index: The optic surface index of each surface index. Coordinate
            breaks that become surface positions have none.
        tilted: Whether the system has tilts and decenters. Its thicknesses
            are then fixed surface positions.
    """
    for target_index, surf in surfaces.items():
        for pickup in surf.get("pickups", []):
            source = surfaces[pickup.source_index]
            resolved = _resolve(pickup, source, surf, optic_index, tilted)
            if isinstance(resolved, str):
                pickup.warn(resolved)
            elif resolved is not None:
                attr_type, scale, offset = resolved
                optic.pickups.add(
                    optic_index[pickup.source_index],
                    attr_type,
                    optic_index[target_index],
                    scale=scale,
                    offset=offset,
                )


def _resolve(
    pickup: ZemaxPickup,
    source: dict[str, Any],
    target: dict[str, Any],
    optic_index: dict[int, int],
    tilted: bool,
) -> tuple[str, float, float] | str | None:
    """Find the Optiland pickup that reproduces a Zemax pickup.

    Returns:
        The attribute, scale and offset of the Optiland pickup; or why there
        is none; or None when the value in the file is exact as a fixed value.
    """
    if pickup.column != 0:
        return "it picks up a value from another column"
    breaks = [s["type"] == _COORDINATE_BREAK for s in (source, target)]
    if all(breaks):
        return (
            "both surfaces are coordinate breaks, which become fixed surface positions"
        )
    if any(breaks):
        return "a coordinate break becomes fixed surface positions"
    if pickup.key == "thickness":
        if tilted:
            return (
                "the system has tilts and decenters, so thicknesses become "
                "fixed surface positions"
            )
        return "thickness", pickup.scale, pickup.offset
    if pickup.key == "glass":
        # A scale of 1 and an offset of 0 copy the source's material object.
        return f"{_PATH}.material_post", 1.0, 0.0
    if pickup.key == "radius":
        # Zemax scales the curvature; the radius takes the inverse scale. A
        # scale of 0 makes the surface flat whatever the source.
        if pickup.scale == 0.0:
            return None
        return "radius", 1.0 / pickup.scale, 0.0
    if pickup.key == "conic":
        return _resolve_conic(pickup, source["type"], target["type"])
    return _resolve_parameter(pickup, source["type"], target["type"])


def _resolve_conic(
    pickup: ZemaxPickup, source_type: str, target_type: str
) -> tuple[str, float, float] | str:
    """Find the Optiland pickup of a conic."""
    toroidal = [t == "toroidal" for t in (source_type, target_type)]
    if all(toroidal):
        return f"{_PATH}.geometry.k_yz", pickup.scale, 0.0
    if any(toroidal):
        return "Optiland stores the conic of a toroidal surface separately"
    return "conic", pickup.scale, 0.0


def _resolve_parameter(
    pickup: ZemaxPickup, source_type: str, target_type: str
) -> tuple[str, float, float] | str | None:
    """Find the Optiland pickup of a surface parameter."""
    if source_type != target_type:
        return "the surfaces are of different types"
    n = int(pickup.key.removeprefix("param_"))
    path = None
    if source_type in _ASPHERES and n < 8:
        path = f"{_PATH}.geometry.coefficients[{n}]"
    elif source_type == "toroidal" and 1 <= n <= 8:
        path = f"{_PATH}.geometry.coeffs_poly_y[{n - 1}]"
    elif source_type == "toroidal" and n == 0:
        return _resolve_radius_of_rotation(pickup)
    elif source_type == "paraxial" and n == 0:
        path = f"{_PATH}.interaction_model.f"
    if path is None:
        return "Optiland has no matching value"
    return path, pickup.scale, pickup.offset


def _resolve_radius_of_rotation(
    pickup: ZemaxPickup,
) -> tuple[str, float, float] | str | None:
    """Find the Optiland pickup of a toroidal radius of rotation.

    Zemax writes an infinite radius of rotation as 0; Optiland stores it as
    infinite, which a scale carries over but an offset does not.
    """
    if pickup.offset != 0.0:
        return (
            "Optiland stores a radius of rotation of 0 as infinite, so an "
            "offset cannot be reproduced"
        )
    if pickup.scale == 0.0:
        return None
    return f"{_PATH}.geometry.R_rot", pickup.scale, 0.0
