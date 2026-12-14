"""OSLO intrinsic rotations and local/global coordinate references."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from optiland.fileio.oslo.constants import (
    OBJECT_INFINITY_THRESHOLD,
    THICKNESS_INFINITY_THRESHOLD,
)


def reference_index(value: int, current: int) -> int:
    """Resolve an OSLO negative relative or nonnegative absolute surface index."""
    return current + value if value < 0 else value


_Pose = tuple[np.ndarray, np.ndarray]


def _object_z(distance: float, scale: float) -> float:
    """Return the global z of the object surface for an object distance."""
    if abs(distance) < OBJECT_INFINITY_THRESHOLD:
        return -distance * scale
    return -math.copysign(math.inf, distance)


def _base_pose(
    index: int,
    data: dict[str, Any],
    scale: float,
    frames: dict[int, _Pose],
    carried: _Pose,
) -> _Pose:
    """Return the pose a surface's decenter/tilt is applied to.

    Args:
        index: Surface index.
        data: Surface record.
        scale: Millimeters per lens unit.
        frames: Absolute poses of the preceding surfaces.
        carried: _Pose handed over from the preceding surface.

    Returns:
        Base position and rotation, honoring the object, stop and GC rules.
    """
    position, rotation = carried[0].copy(), carried[1].copy()
    if index == 0:
        position[2] = _object_z(data.get("TH", 0.0), scale)
    elif index == 1:
        position, rotation = np.zeros(3), np.eye(3)
    if "GC" in data:
        ref = reference_index(int(data["GC"]), index)
        if ref not in frames:
            raise ValueError(f"OSLO GC at surface {index} requires a preceding surface")
        position, rotation = (v.copy() for v in frames[ref])
    if index > 0 and not np.all(np.isfinite(position)):
        raise ValueError("OSLO coordinate reference must have a finite position")
    return position, rotation


def _local_transform(
    data: dict[str, Any], scale: float, order: int, angles: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the local rotation matrix and net shift of a decenter/tilt.

    Args:
        data: Surface record.
        scale: Millimeters per lens unit.
        order: 1 for decenter then tilt, -1 for tilt then decenter.
        angles: OSLO tilt angles in the intrinsic -x, -y, +z convention.

    Returns:
        Local rotation matrix and the shift of the surface origin.
    """
    forward = order == 1
    rotation = Rotation.from_euler(
        "XYZ" if forward else "ZYX",
        angles if forward else angles[::-1],
        degrees=True,
    ).as_matrix()
    shift = np.array([data.get(k, 0.0) for k in ("DCX", "DCY", "DCZ")]) * scale
    pivot = np.array([data.get(k, 0.0) for k in ("TOX", "TOY", "TOZ")]) * scale
    shift = (shift if forward else rotation @ shift) + pivot - rotation @ pivot
    return rotation, shift


def _pose_record(position: np.ndarray, rotation: np.ndarray) -> dict[str, float]:
    """Convert a pose to Optiland x, y, z and rx, ry, rz coordinates."""
    record = dict(zip(("x", "y", "z"), position.tolist(), strict=True))
    record.update(
        zip(
            ("rx", "ry", "rz"),
            Rotation.from_matrix(rotation).as_euler("xyz").tolist(),
            strict=True,
        )
    )
    return record


def _return_pose(
    index: int,
    data: dict[str, Any],
    pose: _Pose,
    frames: dict[int, _Pose],
    bases: dict[int, _Pose],
) -> _Pose:
    """Apply an RCO return to a previous coordinate system, if requested."""
    if "RCO" not in data:
        return pose
    ref = reference_index(int(data["RCO"]), index)
    if ref not in frames:
        raise ValueError(
            f"OSLO RCO at surface {index} references an unavailable surface"
        )
    return bases[index] if ref == index else frames[ref]


def _bend_pose(
    data: dict[str, Any], pose: _Pose, rotation: np.ndarray, angles: list[float]
) -> _Pose:
    """Apply a BEN mirror bend to the carried pose, if requested."""
    if not data.get("BEN"):
        return pose
    single_axis = not (angles[0] and angles[1]) and not angles[2]
    if "GC" in data or "RCO" in data or not single_axis:
        raise ValueError("OSLO BEN currently supports single-axis local mirror tilts")
    if data.get("material") != "RFL":
        raise ValueError("OSLO BEN requires a mapped reflecting surface (RFL/RFH)")
    extra = Rotation.from_euler("XYZ", angles, degrees=True).as_matrix()
    return pose[0], rotation @ extra


def _advance_pose(
    index: int, data: dict[str, Any], pose: _Pose, last_index: int, scale: float
) -> _Pose:
    """Advance the carried pose along its z axis by the surface thickness."""
    distance = data.get("TH", 0.0)
    infinite = abs(distance) >= THICKNESS_INFINITY_THRESHOLD
    if 0 < index < last_index and infinite:
        raise ValueError(
            "OSLO infinite thickness with coordinate transforms is not mapped"
        )
    if index == 0 or infinite:
        return pose
    return pose[0] + pose[1][:, 2] * distance * scale, pose[1]


def surface_coordinates(
    surfaces: dict[int, dict[str, Any]], scale: float
) -> dict[int, dict[str, float]]:
    """Build absolute poses without passing incompatible thickness/z arguments.

    OSLO rotations are intrinsic, about -x, -y and +z. DT=1 translates then
    rotates XYZ; DT=-1 rotates ZYX then translates. See Optics Reference pp.
    142–145 and Program Reference pp. 65–68.
    """
    frames: dict[int, _Pose] = {}
    bases: dict[int, _Pose] = {}
    result = {}
    last_index = max(surfaces, default=0)
    carried: _Pose = (np.zeros(3), np.eye(3))
    for index, data in sorted(surfaces.items()):
        base_position, base_rotation = _base_pose(index, data, scale, frames, carried)
        bases[index] = (base_position, base_rotation)
        order = data.get("DT", 1)
        if order not in {1, -1}:
            raise ValueError("OSLO DT must be 1 (decenter/tilt) or -1 (tilt/decenter)")
        angles = [-data.get("TLA", 0.0), -data.get("TLB", 0.0), data.get("TLC", 0.0)]
        rotation, shift = _local_transform(data, scale, order, angles)
        position = base_position + base_rotation @ shift
        rotation = base_rotation @ rotation
        frames[index] = (position, rotation)
        result[index] = _pose_record(position, rotation)
        carried = _return_pose(index, data, (position, rotation), frames, bases)
        carried = _bend_pose(data, carried, rotation, angles)
        carried = _advance_pose(index, data, carried, last_index, scale)
    return result
