"""Angle Field Module

Kramer Harrison, 2025
"""

from __future__ import annotations

import optiland.backend as be
from optiland._epoch import epoch_memo
from optiland.paraxial_path import (
    AMBIGUOUS_WIDE_ANGLE_FIELD,
    UnsupportedParaxialGeometryError,
    require_nonsingular_tangent_angles,
    resolve_optic_seed,
)
from optiland.utils import globalize_coordinates

from ._runs import expander, field_runs
from .base import BaseFieldDefinition

# Below this angle (degrees) a field component is treated as zero for the
# wide-angle ambiguity check.
_MATERIAL_ANGLE_DEG = 1e-9


def _validate_unambiguous_field(field_x, field_y) -> None:
    """Reject two-dimensional angle fields whose direction is ambiguous.

    A field with components ``(fx, fy)`` points along the normalized vector
    ``(sign(fx)|tan fx|, sign(fy)|tan fy|, s)``, where ``s`` is -1 if either
    component exceeds 90 degrees and +1 otherwise. Below ``|fx| + |fy| =
    180`` degrees every field has its own direction. At or above that sum
    different fields share a direction, so they are rejected rather than
    silently mapped. One-dimensional fields are not restricted.

    Raises:
        UnsupportedParaxialGeometryError: With code
            ``AMBIGUOUS_WIDE_ANGLE_FIELD`` when both components are
            materially nonzero and ``|fx| + |fy|`` reaches 180 degrees.
    """
    fx = be.to_numpy(be.atleast_1d(be.array(field_x))).reshape(-1)
    fy = be.to_numpy(be.atleast_1d(be.array(field_y))).reshape(-1)
    if fx.size == 1 and fy.size > 1:
        fx = fx.repeat(fy.size)
    if fy.size == 1 and fx.size > 1:
        fy = fy.repeat(fx.size)
    both = (abs(fx) > _MATERIAL_ANGLE_DEG) & (abs(fy) > _MATERIAL_ANGLE_DEG)
    bad = both & (abs(fx) + abs(fy) >= 180.0)
    if bad.any():
        i = int(bad.nonzero()[0][0])
        raise UnsupportedParaxialGeometryError(
            f"[{AMBIGUOUS_WIDE_ANGLE_FIELD}] the two-dimensional angle "
            f"field (fx={fx[i]:.6g} deg, fy={fy[i]:.6g} deg) has "
            "|fx| + |fy| >= 180 degrees. Different fields share one "
            "direction there; use a two-dimensional field with a smaller "
            "sum, or a one-dimensional field."
        )


def _is_beyond_90(angle):
    """Whether an angle in degrees (scalar or array) points backward."""
    return be.cos(be.radians(angle)) < 0


def _travels_backward(field_x, field_y):
    """Whether the light of an angle field travels against the entry axis.

    Args:
        field_x: The x field angle in degrees (scalar or array).
        field_y: The y field angle in degrees (scalar or array).

    Returns:
        Boolean, or boolean array, true where a component is beyond 90
        degrees.
    """
    return _is_beyond_90(field_x) | _is_beyond_90(field_y)


@BaseFieldDefinition.register("angle")
class AngleField(BaseFieldDefinition):
    """Defines fields by angle (in degrees) relative to the optical axis.

    For an object at infinity the field direction is composed from the two
    component angles against the entry axis; ``(u, v)`` pupil/field offsets
    use the entry frame's transverse basis for folded or off-axis-entered
    systems. The components are not polar angles. Two-dimensional fields
    with ``|fx| + |fy|`` at or above 180 degrees are ambiguous under this
    representation and are rejected (see
    :func:`_validate_unambiguous_field`).
    """

    def get_ray_origins(self, optic, Hx, Hy, Px, Py, vx, vy):
        """Calculate the initial positions for rays originating at the object.

        Args:
            Hx (float): Normalized x field coordinate.
            Hy (float): Normalized y field coordinate.
            Px (float or be.ndarray): x-coordinate of the pupil point.
            Py (float or be.ndarray): y-coordinate of the pupil point.
            vx (float): Vignetting factor in the x-direction.
            vy (float): Vignetting factor in the y-direction.

        Returns:
            tuple: A tuple containing the x, y, and z coordinates of the
                object position.

        """
        obj = optic.object_surface
        EPL = optic.paraxial.EPL()
        max_field = be.array(optic.fields.max_field)
        # With runs of equal field points, the arithmetic on the field angles
        # runs once for each run, and expand repeats its results to one value
        # per ray. Without runs, it runs on one value per ray.
        runs = field_runs(Hx, Hy, Px, Py)
        expand = expander(runs)
        if runs is None:
            field_x = max_field * be.array(Hx)
            field_y = max_field * be.array(Hy)
        else:
            field_x = max_field * be.array(runs.hx)
            field_y = max_field * be.array(runs.hy)

        if obj.is_infinite:
            _validate_unambiguous_field(field_x, field_y)
            require_nonsingular_tangent_angles(
                field_x, field_y, operation="infinite-conjugate ray origins"
            )
            EPD = optic.paraxial.EPD()
            offset = self._get_starting_z_offset(optic)
            d = offset + EPL

            # Past 90 deg, N = cos(theta) is negative, so the launch point
            # must sit downstream of the pupil (ray runs backward into it)
            # rather than upstream -- otherwise (L, M, N), which for
            # infinite conjugates is never refined past this seed, folds
            # back into (-90, 90) instead of reaching the true angle.
            backward_x = _is_beyond_90(field_x)
            backward_y = _is_beyond_90(field_y)
            s = be.where(backward_x | backward_y, -1.0, 1.0)

            # The offsets below are s * tan, which must have the sign of the
            # direction's transverse component times s. That needs the tangent
            # negated for a component below 90 deg whose partner is beyond it.
            tan_x = be.tan(be.radians(field_x))
            tan_y = be.tan(be.radians(field_y))
            tan_x = be.where(backward_y & (field_x != 0), -tan_x, tan_x)
            tan_y = be.where(backward_x & (field_y != 0), -tan_y, tan_y)

            # field_runs accepts only 1-D float64 arrays, so Px and Py need
            # no copy.
            if runs is None:
                pupil_x, pupil_y = be.array(Px), be.array(Py)
            else:
                pupil_x, pupil_y = Px, Py

            frame = optic.surfaces._entry_frame()
            if frame is None:
                z_pupil = optic.paraxial.entrance_pupil_axial_position()
                x = expand(-s * tan_x * d)
                y = expand(-s * tan_y * d)
                z = expand(z_pupil - s * d)
                # The first vertex is on the z axis here (within the path
                # tolerance). The beam follows its decenter, as in the entry
                # frame below; adding it keeps that decenter in the graph.
                vertex_x, vertex_y, _ = optic.surfaces[1].geometry.cs.position_in_gcs
                x0 = pupil_x * EPD / 2 * be.array(vx) + x + vertex_x
                y0 = pupil_y * EPD / 2 * be.array(vy) + y + vertex_y
                z0 = be.zeros_like(Px) + z
            else:
                # The beam path is folded off the z axis: launch on the
                # entry line, a distance d behind the entrance pupil's
                # apparent (unfolded) position, with the pupil and field
                # offsets laid out on the entry frame's transverse basis.
                # Field angles measure against the entry axis, which is the
                # same thing the z-based branch means wherever both are
                # defined. See SurfaceGroup._entry_frame.
                anchor, axial, d0, u0, v0 = frame
                ep = optic.paraxial.entrance_pupil_axial_position()
                back = expand(ep - axial - s * d)
                tu = pupil_x * EPD / 2 * be.array(vx) - expand(s * tan_x * d)
                tv = pupil_y * EPD / 2 * be.array(vy) - expand(s * tan_y * d)
                x0 = anchor[0] + back * d0[0] + tu * u0[0] + tv * v0[0]
                y0 = anchor[1] + back * d0[1] + tu * u0[1] + tv * v0[1]
                z0 = anchor[2] + back * d0[2] + tu * u0[2] + tv * v0[2]
        else:
            require_nonsingular_tangent_angles(
                field_x, field_y, operation="finite-conjugate ray origins"
            )
            dist_to_ep = (
                optic.paraxial.entrance_pupil_axial_position()
                - optic.surfaces.positions[0]
            )
            x_local = -be.tan(be.radians(field_x)) * dist_to_ep
            y_local = -be.tan(be.radians(field_y)) * dist_to_ep
            # Repeat to one value per ray before the sag and
            # globalize_coordinates. They take any geometry, so we do not
            # assume that one value per run gives the same bits.
            if runs is not None:
                x_local, y_local = runs.per_ray(x_local), runs.per_ray(y_local)
            x_local = be.atleast_1d(be.array(x_local))
            y_local = be.atleast_1d(be.array(y_local))
            z_local = obj.geometry.sag(x_local, y_local)

            # Globalize the local coordinates
            x0, y0, z0 = globalize_coordinates(obj, x_local, y_local, z_local)

            if be.size(x0) == 1:
                x0 = be.full_like(be.atleast_1d(Px), x0)
            if be.size(y0) == 1:
                y0 = be.full_like(be.atleast_1d(Px), y0)
            if be.size(z0) == 1:
                z0 = be.full_like(be.atleast_1d(Px), z0)
        return x0, y0, z0

    def get_paraxial_object_position(self, optic, Hy, y1, EPL):
        """Calculate the position of the object in the paraxial optical system.

        Args:
            Hy (float): The normalized field height.
            y1 (ndarray): The initial y-coordinate of the ray.
            EPL (float): The entrance pupil location.

        Returns:
            tuple: A tuple containing the y and z coordinates of the object
                position.

        """
        max_field = be.array(optic.fields.max_field)
        field_y = max_field * be.array(Hy)
        require_nonsingular_tangent_angles(
            field_y, operation="paraxial object-position construction"
        )
        u = be.tan(be.radians(field_y))
        if optic.object_surface.is_infinite:
            return self._paraxial_start_at_infinity(optic, u, y1, EPL)

        # All rays of a field leave one object point: the one on the chief ray,
        # which has slope u and crosses the axis at the entrance pupil.
        positions = optic.surfaces.positions
        z_obj = positions[0]
        y_obj = -u * (positions[1] + EPL - z_obj)
        return be.ones_like(y1) * y_obj, be.ones_like(y1) * z_obj

    def scale_chief_ray_for_field(self, optic, y_obj_unit, u_obj_unit, y_img_unit):
        """Calculates the scaling factor for a unit chief ray based on the field
        definition.

        This is used in the paraxial chief_ray calculation. It uses the results
        of a forward and backward "unit" trace from the stop to determine the
        final scaling factor.

        Args:
            optic (Optic): The optical system.
            y_obj_unit (float): The object-space height of the unit ray.
            u_obj_unit (float): The object-space angle of the unit ray.
            y_img_unit (float): The image-space height of the unit ray.

        Returns:
            float: The scaling factor.
        """
        max_field_angle = optic.fields.max_field
        require_nonsingular_tangent_angles(
            max_field_angle, operation="chief-ray field scaling"
        )
        target_slope = be.tan(be.deg2rad(max_field_angle))
        return target_slope / u_obj_unit

    @epoch_memo(resolve=resolve_optic_seed)
    def _get_starting_z_offset(self, optic):
        """Calculate the starting ray z-coordinate offset for systems with an
        object at infinity. This is relative to the first surface of the optic.

        This method chooses a starting point that is equivalent to the entrance
        pupil diameter of the optic.

        Args:
            optic (Optic): The optical system being traced.

        Returns:
            float: The z-coordinate offset relative to the first surface.

        """
        z = optic.surfaces.positions[1:-1] - optic.surfaces.positions[1]
        offset = optic.paraxial.EPD()
        return offset - be.min(z)
