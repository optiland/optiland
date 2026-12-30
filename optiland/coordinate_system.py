"""Coordinate System Module

This module provides standard coordinate system transformation calculations.
The CoordinateSystem class represents a coordinate system in 3D space and
provides methods for localizing and globalizing rays. This class is used
to define the position and orientation of all optical surfaces in an optical
system.

Kramer Harrison, 2024
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation as R

import optiland.backend as be
from optiland._host_values import host

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from optiland._types import BEArray, ScalarOrArray


def _needs_rotation(angle: BEArray) -> bool:
    """Return whether a rotation by ``angle`` must be applied to rays.

    Skipping zero rotations saves a full pass over the rays per axis, but it
    is only exact when every element of ``angle`` is zero and ``angle`` is not
    tracked by autograd: a tracked angle must enter the graph even at zero so
    that its gradient is defined. Scalars avoid the ``any()`` call, which
    costs an order of magnitude more than ``bool()`` on a 0-d array.

    In a CUDA trace, a one-element angle is read from the host copy of the
    host-value scope (:mod:`optiland._host_values`), so the check does not
    wait for the device. The requires_grad check runs first, so a tracked
    angle is applied without a host read.
    """
    if getattr(angle, "requires_grad", False):
        return True
    value = host(angle)
    if value is not None:
        return bool(value)
    return bool(angle.any()) if angle.ndim else bool(angle)


class CoordinateSystem:
    """Represents a coordinate system in 3D space.

    Attributes:
        x: The x-coordinate of the origin.
        y: The y-coordinate of the origin.
        z: The z-coordinate of the origin.
        rx: The rotation around the x-axis.
        ry: The rotation around the y-axis.
        rz: The rotation around the z-axis.
        reference_cs: The reference coordinate system.
    """

    def __init__(
        self,
        x: ScalarOrArray = 0,
        y: ScalarOrArray = 0,
        z: ScalarOrArray = 0,
        rx: ScalarOrArray = 0,
        ry: ScalarOrArray = 0,
        rz: ScalarOrArray = 0,
        reference_cs: CoordinateSystem | None = None,
    ):
        """Initialize a orthogonal coordinate system.

        Args:
            x: The x-coordinate of the origin.
            y: The y-coordinate of the origin.
            z: The z-coordinate of the origin.
            rx: The rotation around the x-axis.
            ry: The rotation around the y-axis.
            rz: The rotation around the z-axis.
            reference_cs: The reference coordinate system.
        """

        self.x = x
        self.y = y
        self.z = z

        self.rx = rx
        self.ry = ry
        self.rz = rz

        self.reference_cs = reference_cs

    @property
    def x(self) -> BEArray:
        """The x-coordinate of the origin, as a backend array."""
        return self._x

    @x.setter
    def x(self, value: ScalarOrArray) -> None:
        self._x = be.array(value)

    @property
    def y(self) -> BEArray:
        """The y-coordinate of the origin, as a backend array."""
        return self._y

    @y.setter
    def y(self, value: ScalarOrArray) -> None:
        self._y = be.array(value)

    @property
    def z(self) -> BEArray:
        """The z-coordinate of the origin, as a backend array."""
        return self._z

    @z.setter
    def z(self, value: ScalarOrArray) -> None:
        self._z = be.array(value)

    @property
    def rx(self) -> BEArray:
        """The rotation around the x-axis, as a backend array."""
        return self._rx

    @rx.setter
    def rx(self, value: ScalarOrArray) -> None:
        self._rx = be.array(value)

    @property
    def ry(self) -> BEArray:
        """The rotation around the y-axis, as a backend array."""
        return self._ry

    @ry.setter
    def ry(self, value: ScalarOrArray) -> None:
        self._ry = be.array(value)

    @property
    def rz(self) -> BEArray:
        """The rotation around the z-axis, as a backend array."""
        return self._rz

    @rz.setter
    def rz(self, value: ScalarOrArray) -> None:
        self._rz = be.array(value)

    def localize(self, rays: RealRays):
        """Localizes the rays in the coordinate system.

        Args:
            rays: The rays to be localized.

        """
        if self.reference_cs:
            self.reference_cs.localize(rays)

        rays.translate(-self.x, -self.y, -self.z)
        if _needs_rotation(self.rz):
            rays.rotate_z(-self.rz)
        if _needs_rotation(self.ry):
            rays.rotate_y(-self.ry)
        if _needs_rotation(self.rx):
            rays.rotate_x(-self.rx)

    def globalize(self, rays: RealRays):
        """Globalizes the rays from the coordinate system.

        Args:
            rays: The rays to be globalized.

        """
        if _needs_rotation(self.rx):
            rays.rotate_x(self.rx)
        if _needs_rotation(self.ry):
            rays.rotate_y(self.ry)
        if _needs_rotation(self.rz):
            rays.rotate_z(self.rz)
        rays.translate(self.x, self.y, self.z)

        if self.reference_cs:
            self.reference_cs.globalize(rays)

    @property
    def frame_in_gcs(
        self,
    ) -> tuple[tuple[BEArray, BEArray, BEArray], tuple[BEArray, BEArray, BEArray]]:
        """Returns the origin and the local +z axis of the coordinate system,
            both expressed in the global coordinate system.

        A single globalized probe carries both: its position becomes the
        origin and its direction cosines become the local +z axis, which is
        the surface normal at the vertex.

        Returns:
            A tuple ``(origin, axis)``, each a tuple of x, y and z components.
        """
        # Fast path: with no rotation anywhere in the reference chain,
        # ``globalize`` reduces to pure translation, so the origin is the
        # accumulated (x, y, z) and the axis is global +z. The checks are the
        # ``_needs_rotation`` tests that ``globalize`` applies.
        # This matters because ``build_paraxial_path`` reads one frame per
        # surface per first-order operation; the probe below costs an order
        # of magnitude more per call.
        cs: CoordinateSystem | None = self
        rotation_free = True
        while cs is not None:
            if (
                _needs_rotation(cs._rx)
                or _needs_rotation(cs._ry)
                or _needs_rotation(cs._rz)
            ):
                rotation_free = False
                break
            cs = cs.reference_cs
        if rotation_free:
            # The 0.0 seeds reproduce the probe's float promotion and keep
            # any gradient flow through the translations intact.
            x = 0.0 + self._x
            y = 0.0 + self._y
            z = 0.0 + self._z
            ref = self.reference_cs
            while ref is not None:
                x = x + ref._x
                y = y + ref._y
                z = z + ref._z
                ref = ref.reference_cs
            if be.get_backend() == "numpy":
                # Same arrays as the backend calls below: the NumPy
                # atleast_1d casts to float64, so the axis is float64 for
                # all precisions. Direct calls skip the backend dispatch.
                return (
                    (
                        np.atleast_1d(x).astype(float),
                        np.atleast_1d(y).astype(float),
                        np.atleast_1d(z).astype(float),
                    ),
                    (np.zeros(1), np.zeros(1), np.ones(1)),
                )
            zero = be.atleast_1d(be.array(0.0))
            one = be.atleast_1d(be.array(1.0))
            return (
                (be.atleast_1d(x), be.atleast_1d(y), be.atleast_1d(z)),
                (zero, zero, one),
            )

        vector = RealRays(0, 0, 0, 0, 0, 1, 1, 1)
        self.globalize(vector)
        return (vector.x, vector.y, vector.z), (vector.L, vector.M, vector.N)

    @property
    def position_in_gcs(self) -> tuple[BEArray, BEArray, BEArray]:
        """Returns the position of the coordinate system in the global coordinate
            system.

        Returns:
            A tuple containing the x, y, and z coordinates of the position.
        """
        return self.frame_in_gcs[0]

    def get_rotation_matrix(self) -> BEArray:
        """Get the rotation matrix of the coordinate system

        Returns:
            The rotation matrix of the coordinate system.
        """
        # The angles can come from another backend or precision than the current
        # one, so they are converted first.
        angles = be.cast(be.array((self.rx, self.ry, self.rz))).reshape(3)
        (cx, cy, cz), (sx, sy, sz) = be.cos(angles), be.sin(angles)

        # The entries of Rz @ Ry @ Rx. A flat sequence keeps the angles in the
        # autograd graph; a nested list would be converted with float().
        cz_sy, sz_sy = cz * sy, sz * sy
        entries = (
            cz * cy,
            cz_sy * sx - sz * cx,
            cz_sy * cx + sz * sx,
            sz * cy,
            sz_sy * sx + cz * cx,
            sz_sy * cx - cz * sx,
            -sy,
            cy * sx,
            cy * cx,
        )
        return be.array(entries).reshape(3, 3)

    def get_effective_transform(self) -> tuple[BEArray, BEArray]:
        """Get the effective translation and rotation matrix of the CS

        Returns:
            A tuple containing the effective translation and rotation matrix
        """
        translation = be.stack(
            [be.reshape(be.array(c), ()) for c in (self.x, self.y, self.z)]
        )
        if self.reference_cs is None:
            # No reference coordinate system, return the local transform
            return translation, self.get_rotation_matrix()

        # Get the effective transform of the reference coordinate system
        ref_translation, ref_rot_mat = self.reference_cs.get_effective_transform()

        # Combine translations
        eff_translation = ref_translation + ref_rot_mat @ translation

        # Combine rotations by multiplying the rotation matrices
        eff_rot_mat = ref_rot_mat @ self.get_rotation_matrix()

        return eff_translation, eff_rot_mat

    def get_effective_rotation_euler(self) -> NDArray[np.floating]:
        """Get the effective rotation in Euler angles.

        The Euler angles are returned in 'xyz' order.

        Returns:
            A NumPy array containing the effective rotation as Euler
                angles (rx, ry, rz). Note: This returns a NumPy array due to
                the use of SciPy for the conversion.
        """
        _, eff_rot_mat = self.get_effective_transform()
        # Convert the effective rotation matrix back to Euler angles
        # detach & convert to plain numpy so SciPy won’t try to call .numpy()
        # on a grad model
        matrix = be.to_numpy(eff_rot_mat)
        return R.from_matrix(matrix).as_euler("xyz")

    def to_dict(self) -> dict:
        """Convert the coordinate system to a dictionary.

        Returns:
            The dictionary representation of the coordinate system.
        """
        return {
            "x": float(self.x.item()),
            "y": float(self.y.item()),
            "z": float(self.z.item()),
            "rx": float(self.rx.item()),
            "ry": float(self.ry.item()),
            "rz": float(self.rz.item()),
            "reference_cs": self.reference_cs.to_dict() if self.reference_cs else None,
        }

    @classmethod
    def from_dict(cls, data: dict) -> CoordinateSystem:
        """Create a coordinate system from a dictionary.

        Args:
            data: The dictionary representation of the coordinate
                system.

        Returns:
            The coordinate system instance defined by the provided dictionary.
        """
        reference_cs = (
            cls.from_dict(data["reference_cs"]) if data["reference_cs"] else None
        )

        return cls(
            data.get("x", 0),
            data.get("y", 0),
            data.get("z", 0),
            data.get("rx", 0),
            data.get("ry", 0),
            data.get("rz", 0),
            reference_cs,
        )


def transform(x, y, z, surface, is_global=True):
    """Transforms the coordinates (x, y, z) based on the surface geometry.

    Args:
        x (numpy.ndarray): The x-coordinates of the points.
        y (numpy.ndarray): The y-coordinates of the points.
        z (numpy.ndarray): The z-coordinates of the points.
        surface (Surface): The surface object that contains the geometry for
            transformation.
        is_global (bool, optional): If True, localize the points to the
            surface geometry. If False, globalize the points. Defaults to True.

    Returns:
        tuple: Transformed x, y, and z coordinates as numpy arrays.

    """
    if be.isscalar(x):
        x = be.array([x])
    if be.isscalar(y):
        y = be.array([y])
    if be.isscalar(z):
        z = be.array([z])

    t = be.zeros(x.shape[0])
    points = RealRays(x, y, z, t, t, t, t, t)
    if is_global:
        surface.geometry.localize(points)
    else:
        surface.geometry.globalize(points)

    return points.x, points.y, points.z


# Last, because the import of the rays reaches the geometries, which import
# CoordinateSystem from this module.
from optiland.rays import RealRays  # noqa: E402
