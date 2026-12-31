"""
Paraxial Ray Aimer Module

This module implements the paraxial ray aiming algorithm, which aims rays
at the paraxial entrance pupil.

Kramer Harrison, 2025
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.aperture import ObjectNAAperture
from optiland.fields.field_types import AngleField
from optiland.fields.field_types.angle import _travels_backward
from optiland.paraxial_path import paraxial_seed_scope
from optiland.rays.ray_aiming.base import BaseRayAimer
from optiland.rays.ray_aiming.registry import register_aimer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from optiland._types import BEArray, ScalarOrArray, ScalarOrArrayT

# A ray whose aim point is closer to its origin than this distance gets the
# direction (0, 0, 1). The compiled directions take the same value.
_MIN_AIM_DISTANCE = 1e-9


def _unit_directions(
    x0: BEArray,
    y0: BEArray,
    z0: BEArray,
    x1: BEArray,
    y1: BEArray,
    z1: BEArray,
    flip: bool,
    axis: Sequence[ScalarOrArray] | None,
) -> tuple[BEArray, BEArray, BEArray]:
    """Return the unit vectors from the ray origins to their aim points.

    These NumPy expressions are the reference of the compiled directions
    (``optiland.backend.numpy_backend._aim``), which must give their bits.

    Args:
        x0: The x coordinates of the ray origins.
        y0: The y coordinates of the ray origins.
        z0: The z coordinates of the ray origins.
        x1: The x coordinates of the aim points.
        y1: The y coordinates of the aim points.
        z1: The z coordinates of the aim points.
        flip: Whether a ray whose aim point is behind its origin gets the
            opposite direction.
        axis: The axis of that test (three components), or None for the
            z axis.

    Returns:
        The direction cosines L, M and N. A ray whose aim point is less than
        ``_MIN_AIM_DISTANCE`` from its origin gets (0, 0, 1) before the
        reversal test.
    """
    mag = be.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)

    # Handle case where ray origin and pupil point are the same
    is_zero = mag < _MIN_AIM_DISTANCE
    mag = be.where(is_zero, 1.0, mag)

    L = be.where(is_zero, 0.0, (x1 - x0) / mag)
    M = be.where(is_zero, 0.0, (y1 - y0) / mag)
    N = be.where(is_zero, 1.0, (z1 - z0) / mag)

    if flip:
        if axis is None:
            along = z1 - z0
        else:
            along = (x1 - x0) * axis[0] + (y1 - y0) * axis[1] + (z1 - z0) * axis[2]
        behind = along < 0
        L = be.where(behind, -L, L)
        M = be.where(behind, -M, M)
        N = be.where(behind, -N, N)
    return L, M, N


def _entry_to_global(
    a: BEArray,
    b: BEArray,
    c: BEArray,
    axes: tuple[Sequence[ScalarOrArray], ...],
) -> tuple[BEArray, ...]:
    """Return the global components of ``a * u + b * v + c * d0``.

    Args:
        a: The components along u.
        b: The components along v.
        c: The components along d0.
        axes: The axes (u, v, d0) of the entry frame, three components each.

    Returns:
        The global x, y and z components.
    """
    u0, v0, d0 = axes
    return tuple(a * u0[i] + b * v0[i] + c * d0[i] for i in range(3))


@register_aimer("paraxial")
class ParaxialRayAimer(BaseRayAimer):
    """
    Paraxial ray aiming algorithm.

    This aimer targets the paraxial entrance pupil of the optical system.
    It handles both finite and infinite object distances, as well as
    telecentric object spaces.
    """

    def aim_rays(
        self,
        fields: tuple[ScalarOrArrayT, ScalarOrArrayT],
        wavelengths: ScalarOrArrayT,  # noqa: ARG002
        pupil_coords: tuple[ScalarOrArrayT, ScalarOrArrayT],
    ) -> tuple[
        ScalarOrArrayT,
        ScalarOrArrayT,
        ScalarOrArrayT,
        ScalarOrArrayT,
        ScalarOrArrayT,
        ScalarOrArrayT,
    ]:
        """
        Calculate ray starting coordinates and direction cosines targeting the
        paraxial entrance pupil.

        Args:
            fields: Normalized field coordinates (Hx, Hy).
            wavelengths: Wavelengths for the rays (unused in paraxial aimer).
            pupil_coords: Normalized pupil coordinates (Px, Py).

        Returns:
            Tuple containing:
                - x: Starting x-coordinate.
                - y: Starting y-coordinate.
                - z: Starting z-coordinate.
                - L: Direction cosine L.
                - M: Direction cosine M.
                - N: Direction cosine N.
        """
        Hx, Hy = fields
        Px, Py = pupil_coords

        # Ensure backend arrays
        Hx = be.as_array_1d(Hx)
        Hy = be.as_array_1d(Hy)
        Px = be.as_array_1d(Px)
        Py = be.as_array_1d(Py)

        # Ray aiming uses scalar paraxial values as launch seeds for real
        # rays; out-of-domain geometries (e.g. a slightly tilted stop
        # mirror) warn instead of raising here. Direct first-order analysis
        # stays strict.
        with paraxial_seed_scope():
            return self._aim_rays_impl(Hx, Hy, Px, Py)

    def _aim_rays_impl(self, Hx, Hy, Px, Py):
        """Body of :meth:`aim_rays`, run inside the paraxial seed scope."""

        # (Px, Py) arrive scaled by (1 - vx, 1 - vy) in
        # RayGenerator.generate_rays. So the pupil scale factors of
        # get_ray_origins are 1.0, and the formulas below do not scale Px and
        # Py again.
        x0, y0, z0 = self.optic.fields.require_definition().get_ray_origins(
            self.optic, Hx, Hy, Px, Py, 1.0, 1.0
        )

        # The entry frame of a folded system (see SurfaceGroup._entry_frame).
        # It stays None for a telecentric object space.
        frame = None
        if self.optic.obj_space_telecentric:
            self._check_telecentric_compatibility()
            axes = self._telecentric_axes()
            directions = self._telecentric_cone_directions(Px, Py, axes)
            if directions is not None:
                return x0, y0, z0, *directions
            x1, y1, z1 = self._telecentric_aim_points((x0, y0, z0), Px, Py, axes)
        else:
            EPD = self.optic.paraxial.EPD()
            frame = self.optic.surfaces._entry_frame()
            if not self.optic.object_surface.is_infinite and not bool(be.isfinite(EPD)):
                axes = None if frame is None else (frame[3], frame[4], frame[2])
                directions = self._telecentric_cone_directions(Px, Py, axes)
                if directions is not None:
                    return x0, y0, z0, *directions

            if frame is None:
                epl_global = self.optic.paraxial.entrance_pupil_axial_position()

                x1 = Px * EPD / 2
                y1 = Py * EPD / 2
                z1 = be.full_like(Px, epl_global)
                if not self.optic.object_surface.is_infinite:
                    # The first vertex is on the z axis here (within the path
                    # tolerance); adding it keeps its decenter in the graph.
                    vx, vy, _ = self.optic.surfaces[1].geometry.cs.position_in_gcs
                    x1 = x1 + vx
                    y1 = y1 + vy
            else:
                # The beam path is folded off the z axis, so the pupil disc
                # cannot live in a z-perpendicular plane. Rays aim at the
                # entrance pupil's apparent position in object space: on the
                # entry line at the pupil's axial coordinate, with the pupil
                # offsets laid out on the entry frame's transverse basis.
                # See SurfaceGroup._entry_frame for why the position is
                # never refolded onto a downstream leg.
                anchor, axial, d0, u0, v0 = frame
                ep = self.optic.paraxial.entrance_pupil_axial_position()
                a = Px * EPD / 2
                b = Py * EPD / 2
                x1 = anchor[0] + (ep - axial) * d0[0] + a * u0[0] + b * v0[0]
                y1 = anchor[1] + (ep - axial) * d0[1] + a * u0[1] + b * v0[1]
                z1 = anchor[2] + (ep - axial) * d0[2] + a * u0[2] + b * v0[2]

        # A finite object closer to the lens than its virtual entrance pupil has the
        # pupil behind it: the aim point is then behind the launch point, and a ray
        # sent toward it would leave the lens, its optical path counted backwards.
        # Send it toward the lens along the same line through the pupil point.
        finite = not self.optic.object_surface.is_infinite
        flip = finite and not self.optic.obj_space_telecentric
        # The entry axis d0 of a folded system, or None for the z axis.
        axis = None if frame is None else d0

        directions = None
        if be.get_backend() == "numpy":
            # Imported here, not at the top of the module: this looks up the
            # module attribute at each call, so the tests can replace it.
            from optiland.backend.numpy_backend._aim import compiled_directions

            directions = compiled_directions(
                x0, y0, z0, x1, y1, z1, flip, axis, _MIN_AIM_DISTANCE
            )
        if directions is None:
            directions = _unit_directions(x0, y0, z0, x1, y1, z1, flip, axis)
        # A virtual entrance pupil can also lie in front of the plane from which
        # the rays of an object at infinity start. The aim points are then behind
        # all the launch points.
        if self.optic.object_surface.is_infinite and self._starts_past_pupil(
            Hx, Hy, (x1 - x0, y1 - y0, z1 - z0), axis
        ):
            directions = tuple(-component for component in directions)
        return x0, y0, z0, *directions

    def _telecentric_axes(self) -> tuple[Sequence[ScalarOrArray], ...] | None:
        """Return the axes (u, v, d0) of the telecentric launch cones.

        The cone axis is the entry direction d0, and the pupil offsets lie on the
        transverse basis (u, v).

        Returns:
            The axes, or None for entry along +z. They are then the global axes,
            and the launches skip the change of basis.
        """
        path = self.optic.surfaces.build_paraxial_path()
        if path.entry_is_positive_z:
            return None
        return path.entry_u, path.entry_v, path.entry_direction

    def _telecentric_cone_directions(
        self,
        Px: BEArray,
        Py: BEArray,
        axes: tuple[Sequence[ScalarOrArray], ...] | None,
    ) -> tuple[BEArray, ...] | None:
        """Return launch directions from an object-space cone, if fixed."""
        if isinstance(self.optic.aperture, ObjectNAAperture):
            return self._na_cone_directions(Px, Py, axes)
        slope = self.optic.aperture.object_space_marginal_slope(self.optic.paraxial)
        if slope is None:
            return None
        return self._slope_cone_directions(Px, Py, slope, axes)

    def _na_cone_directions(
        self,
        Px: BEArray,
        Py: BEArray,
        axes: tuple[Sequence[ScalarOrArray], ...] | None,
    ) -> tuple[BEArray, ...]:
        """Return the telecentric launch directions for an object-space NA.

        Args:
            Px: Normalized x pupil coordinates.
            Py: Normalized y pupil coordinates.
            axes: The axes from :meth:`_telecentric_axes`.

        Returns:
            The direction cosines L, M and N.
        """
        # Share the aperture's NA = n*sin(theta) conversion, reference
        # wavelength and validation with its EPD calculation.
        sine = self.optic.aperture.object_space_sine(self.optic)
        # Work directly with directions to avoid a target at 1/sine.
        # Normalization retains the existing slope-based pupil sampling.
        L = Px * sine
        M = Py * sine
        N = be.ones_like(Px) * be.sqrt(1 - sine**2)
        norm = be.sqrt(L**2 + M**2 + N**2)
        L, M, N = L / norm, M / norm, N / norm
        return (L, M, N) if axes is None else _entry_to_global(L, M, N, axes)

    def _slope_cone_directions(
        self,
        Px: BEArray,
        Py: BEArray,
        slope: ScalarOrArray,
        axes: tuple[Sequence[ScalarOrArray], ...] | None,
    ) -> tuple[BEArray, ...]:
        """Return telecentric launch directions for an object-space marginal slope.

        Args:
            Px: Normalized x pupil coordinates.
            Py: Normalized y pupil coordinates.
            slope: Paraxial marginal-ray slope in object space.
            axes: The axes from :meth:`_telecentric_axes`.

        Returns:
            The direction cosines L, M and N.
        """
        L = Px * slope
        M = Py * slope
        N = be.ones_like(Px)
        norm = be.sqrt(L**2 + M**2 + N**2)
        L, M, N = L / norm, M / norm, N / norm
        return (L, M, N) if axes is None else _entry_to_global(L, M, N, axes)

    def _telecentric_aim_points(
        self,
        origins: tuple[BEArray, BEArray, BEArray],
        Px: BEArray,
        Py: BEArray,
        axes: tuple[Sequence[ScalarOrArray], ...] | None,
    ) -> tuple[BEArray, ...]:
        """Return telecentric aim points when the aperture value is a launch sine.

        Args:
            origins: The x, y and z coordinates of the ray origins.
            Px: Normalized x pupil coordinates.
            Py: Normalized y pupil coordinates.
            axes: The axes from :meth:`_telecentric_axes`.

        Returns:
            The x, y and z coordinates of the aim points.
        """
        x0, y0, z0 = origins
        sin = self.optic.aperture.value
        distance = be.sqrt(1 - sin**2) / sin
        if axes is None:
            return Px + x0, Py + y0, be.full_like(Px, distance + z0)
        dx, dy, dz = _entry_to_global(Px, Py, distance, axes)
        return x0 + dx, y0 + dy, z0 + dz

    def _starts_past_pupil(
        self,
        Hx: BEArray,
        Hy: BEArray,
        to_pupil: tuple[BEArray, BEArray, BEArray],
        axis: Sequence[ScalarOrArray] | None,
    ) -> bool:
        """Whether the rays of an object at infinity start past the entrance pupil.

        All rays start at the same distance from the pupil along the axis, so the
        first ray decides for all of them.

        Args:
            Hx: Normalized x field coordinates.
            Hy: Normalized y field coordinates.
            to_pupil: Vectors from the launch points to the aim points.
            axis: The entry axis (three components), or None for the z axis.

        Returns:
            True if the vectors to the aim points are opposite to the light.
        """
        if be.size(to_pupil[2]) == 0:
            return False
        first = [component[0] for component in to_pupil]
        if axis is None:
            along = first[2]
        else:
            along = sum(
                c * be.reshape(be.array(a), (-1,))[0]
                for c, a in zip(first, axis, strict=True)
            )
        # A field beyond 90 degrees travels against the axis by design.
        fields = self.optic.fields
        if isinstance(fields.field_definition, AngleField) and _travels_backward(
            fields.max_field * Hx[0], fields.max_field * Hy[0]
        ):
            along = -along
        return bool(along < -_MIN_AIM_DISTANCE)

    def _check_telecentric_compatibility(self) -> None:
        """Video compatibility checks for telecentric object space."""
        if isinstance(self.optic.fields.field_definition, AngleField):
            raise ValueError(
                'Field type cannot be "angle" for telecentric object space.'
            )
        if not self.optic.aperture.supports_telecentric:
            raise ValueError(
                f'Aperture type "{self.optic.aperture.ap_type}" is not compatible '
                f"with telecentric object space."
            )
