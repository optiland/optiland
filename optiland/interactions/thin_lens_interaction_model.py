"""Interaction model for a thin lens

This module implements the ThinLensInteractionModel class, which handles
ray interactions with a thin lens surface.

Kramer Harrison, 2025
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland._epoch import epoch_memo
from optiland.interactions.base import BaseInteractionModel
from optiland.materials.base import _uniform_scalar
from optiland.paraxial_path import (
    _power_follows_travel_direction,
    build_paraxial_path,
)
from optiland.rays.paraxial_rays import ParaxialRays

if TYPE_CHECKING:
    # pragma: no cover
    from optiland._types import BEArray
    from optiland.coatings import BaseCoating
    from optiland.rays import RealRays
    from optiland.scatter import BaseBSDF
    from optiland.surfaces import Surface


def _wave_path(
    ax: BEArray, ay: BEArray, vergence: BEArray, x: BEArray, y: BEArray
) -> BEArray:
    """Path of a perfect wave across the lens plane, from its value at the vertex.

    The rays of the wave have the slopes ``(ax + vergence * x, ay + vergence * y)``.
    The form is finite and exact for a plane wave (``vergence = 0``).

    Args:
        ax: Slope in x of the wave at the lens vertex.
        ay: Slope in y of the wave at the lens vertex.
        vergence: Change of the slope per unit of height.
        x: The x coordinates on the lens.
        y: The y coordinates on the lens.

    Returns:
        The geometric path, to be multiplied by the refractive index.
    """
    at_point = be.sqrt((ax + vergence * x) ** 2 + (ay + vergence * y) ** 2 + 1)
    at_vertex = be.sqrt(ax**2 + ay**2 + 1)
    return (vergence * (x**2 + y**2) + 2 * (ax * x + ay * y)) / (at_point + at_vertex)


def _light_path_to(surface: Surface) -> list[Surface]:
    """The surfaces the light meets, from the object to ``surface`` inclusive.

    The steps of a sequence are views that link to the step before them. A
    sequence can omit the object, but its rays still start there.

    Args:
        surface: The last surface of the path.

    Returns:
        The surfaces, in the order of travel.
    """
    path = [surface]
    while (step := getattr(path[0], "previous_view", None)) is not None:
        path.insert(0, step)

    first = getattr(path[0], "base_surface", path[0])
    chain = [first]
    while chain[0].previous_surface is not None:
        chain.insert(0, chain[0].previous_surface)
    if first is path[0]:
        return chain[:-1] + path
    return [chain[0]] + (path[1:] if chain[0] is first else path)


class ThinLensInteractionModel(BaseInteractionModel):
    """Interaction model for a thin lens."""

    interaction_type = "thin_lens"

    def __init__(
        self,
        parent_surface: Surface | None,
        focal_length: float,
        is_reflective: bool,
        coating: BaseCoating | None = None,
        bsdf: BaseBSDF | None = None,
    ):
        super().__init__(
            parent_surface=parent_surface,
            is_reflective=is_reflective,
            coating=coating,
            bsdf=bsdf,
        )
        self.f = be.array(focal_length)

    def to_dict(self):
        """Returns a dictionary representation of the thin lens model."""
        data = super().to_dict()
        data["focal_length"] = self.f.item()
        return data

    def scale(self, scale_factor: float) -> None:
        """Scale the focal length.

        Args:
            scale_factor: The factor by which the focal length is scaled.
        """
        self.f = self.f * scale_factor

    def flip(self):
        """Flip the interaction model."""
        pass

    def interact_real_rays(self, rays):
        """Interacts the rays with the surface by either reflecting or refracting

        The path that a refracting lens adds turns the arriving spherical or
        plane wave into the perfect wave that leaves the lens, for every field,
        object distance and medium. A reflecting lens adds the path that is
        exact for collimated light on axis in air.

        Args:
            rays: The rays.

        Returns:
            RealRays: The refracted rays.

        """
        n1, n2 = self._real_indices(rays)
        if self.is_reflective:
            n2 = n1
            # A zero-power lens adds no phase; inf - inf would destroy the OPD.
            if not be.isinf(self.f):
                h2 = rays.x**2 + rays.y**2
                path = self.f - be.copysign(be.sqrt(h2 + self.f**2), self.f)
                rays.opd = rays.opd + path
        else:
            rays.opd = rays.opd + self._refracted_path(rays, n1, n2)
        # Capture this surface's incident direction, not a previous bend's.
        rays.normalize()
        rays.L0, rays.M0, rays.N0 = (
            be.copy(component) for component in (rays.L, rays.M, rays.N)
        )
        L, M, N = [component / be.abs(rays.N) for component in (rays.L, rays.M, rays.N)]
        if not be.isinf(self.f):
            if self.is_reflective:
                # A mirror hit from behind (rays.N < 0) needs the mirrored
                # sign convention introduced in #514.
                f1 = f2 = -self.f * be.copysign(be.ones_like(rays.N), rays.N)
            else:
                # The power of a refracting thin lens does not depend on
                # which local side the beam enters: the transmission-side
                # sign of the outgoing N is handled by the where() below.
                f1 = self.f * n1
                f2 = self.f * n2
            L = L * f1 - rays.x
            M = M * f1 - rays.y
            N = be.where(rays.N > 0, f2, -f2)
            if self.f < 0:
                L = -L
                M = -M
                N = -N

        else:
            N *= n2 / n1

        if self.is_reflective:
            N = -N
        rays.L = L
        rays.M = M
        rays.N = N

        rays.normalize()
        # Transport the field once, from the incident to the outgoing direction.
        # Scatter must also act on the outgoing ray rather than be overwritten.
        return self._apply_coating_and_bsdf(rays, nx=0, ny=0, nz=1)

    def _refracted_path(self, rays: RealRays, n1: BEArray, n2: BEArray) -> BEArray:
        """Optical path that the refracting lens adds to each ray.

        A ray does not carry the vergence of its wave, so the vergence comes
        from a paraxial trace. The slope of the wave at the vertex then follows
        from the slope of the ray itself, so each ray is independent of the
        others. For a perfect wave, all rays give the same slope.

        Args:
            rays: The incident rays, in the local frame of the lens.
            n1: Refractive index before the lens.
            n2: Refractive index after the lens.

        Returns:
            The optical path, zero at the lens vertex.
        """
        x, y = rays.x, rays.y
        # One element is enough for one wavelength, and gives the same bits.
        wavelength = _uniform_scalar(rays.w)
        vergence = self._incident_vergence(rays.w if wavelength is None else wavelength)
        # Slopes per unit of travel, so a beam along local -z needs no other case.
        ax = rays.L / be.abs(rays.N) - vergence * x
        ay = rays.M / be.abs(rays.N) - vergence * y

        # The lens bends optical slopes: n2 * s2 = n1 * s1 - (x, y) / f.
        ratio = n1 / n2
        vergence_out = (n1 * vergence - 1 / self.f) / n2
        return n2 * _wave_path(
            ratio * ax, ratio * ay, vergence_out, x, y
        ) - n1 * _wave_path(ax, ay, vergence, x, y)

    @epoch_memo()
    def _incident_vergence(self, wavelength: float | BEArray) -> BEArray:
        """Vergence at the lens of the wave from the axial object point.

        This is the slope per unit of height of a paraxial ray, traced through
        the surfaces before the lens. It is positive for a diverging wave and
        zero for collimated light. Without an object at a finite distance, the
        light is collimated before the first surface.

        Args:
            wavelength: One wavelength, or one for each ray, in micrometers.

        Returns:
            The vergence, for one wavelength or for each ray.
        """
        surfaces = _light_path_to(self.parent_surface)
        path = build_paraxial_path(surfaces)
        positions = be.ravel(path.axial_positions)

        # Two rays per wavelength: a grating deflects both, and their difference
        # leaves only the vergence.
        w = be.as_array_1d(wavelength)
        one, zero = be.ones_like(w), be.zeros_like(w)
        ray, reference = be.concatenate([one, zero]), be.concatenate([zero, zero])
        # None if the first surface is not an object: it then acts on the light.
        infinite_object = getattr(surfaces[0], "is_infinite", None)
        finite_object = infinite_object is False
        height, slope = (reference, ray) if finite_object else (ray, reference)
        rays = ParaxialRays(height, slope, reference, be.concatenate([w, w]))

        start = 1 if infinite_object else 0
        for k, surface in enumerate(surfaces):
            if k > start:
                model = surface.material_pre.propagation_model
                distance = positions[k] - positions[k - 1]
                rays.y, rays.u = model.paraxial_transfer(rays.y, rays.u, distance)
            if start <= k < len(surfaces) - 1:
                # Each surface refracts in its own frame, whose z axis can point
                # against the unfolded axis.
                sign = (
                    path.parity_before[k]
                    if _power_follows_travel_direction(surface)
                    else path.orientation_sign[k]
                )
                rays.u = sign * rays.u
                rays.travel_sign = sign * path.parity_before[k]
                rays = surface.interaction_model.interact_paraxial_rays(rays)
                rays.u = sign * rays.u

        count = len(w)
        height = rays.y[:count] - rays.y[count:]
        slope = rays.u[:count] - rays.u[count:]
        # At an image of the object the vergence is infinite. The path tends to
        # zero there, which a very large vergence gives too.
        height = be.where(height == 0, 1e-12, height)
        return path.parity_before[-1] * slope / height

    def interact_paraxial_rays(self, rays):
        """Traces paraxial rays through the surface.

        Args:
            ParaxialRays: The paraxial rays to be traced.

        """
        n1 = self.material_pre.n(rays.w)
        if self.is_reflective:
            # reflect (derived from paraxial equations when n'=-n)
            rays.u = rays.y / (self.f * n1) - rays.u

        else:
            # surface power
            n2 = self.material_post.n(rays.w)

            # refract
            rays.u = 1 / n2 * (n1 * rays.u - rays.y / self.f)

        return rays
