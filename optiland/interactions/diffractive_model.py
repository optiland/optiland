"""Interaction model for diffraction.

This module implements the DiffractiveInteractionModel class, which handles
ray interactions with surfaces through diffraction.

Kramer Harrison, 2025
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.interactions.refractive_reflective_model import (
    RefractiveReflectiveModel,
)

if TYPE_CHECKING:
    # pragma: no cover
    from optiland.rays import ParaxialRays, RealRays


class DiffractiveInteractionModel(RefractiveReflectiveModel):
    """Interaction model for diffraction."""

    interaction_type = "diffractive"

    def scale(self, scale_factor: float) -> None:
        """Restores the grating period after the geometry was scaled.

        Wavelengths are not scaled, so by the grating equation the period must
        stay the same to keep every ray angle. ``geometry.scale`` stretches the
        period, as thermal expansion needs, and this undoes that stretch. Call
        it once, after ``geometry.scale`` with the same factor.

        Args:
            scale_factor: The factor by which the geometry was scaled.
        """
        self.geometry.grating_period = self.geometry.grating_period / scale_factor

    def interact_real_rays(self, rays: RealRays) -> RealRays:
        """Interact with real rays, causing diffraction.

        Args:
            rays (RealRays): The incoming real rays.

        Returns:
            RealRays: The outgoing real rays.
        """
        # find surface normals
        nx, ny, nz = self.geometry.surface_normal(rays)

        # Interact with surface (refract or reflect)
        n1, n2 = self._real_indices(rays)

        # find grating vector
        fx, fy, fz = self.geometry.grating_vector(rays)

        # grating period (uncorrected)
        d = self.geometry.grating_period

        # The groove period is constant in the x-y plane of the surface's local
        # frame, so the phase gradient there is m * lambda / d * u, with u the
        # in-plane groove normal (-sin(a), cos(a)) and a the groove orientation
        # angle. Phase matching keeps only the part of it tangent to the surface.
        # That part lies along the unit grating vector f and has the length
        # m * lambda / d * |u . f|, so the period along the surface is
        # d / |u . f|. The component of f along the grooves, which appears off
        # axis on a curved surface, must not enter.
        a = self.geometry.groove_orientation_angle
        ux = -be.sin(a)
        uy = be.cos(a)
        projection = fx * ux + fy * uy
        pp = d / be.abs(projection)

        # grating order
        m = self.geometry.grating_order

        rays.gratingdiffract(nx, ny, nz, fx, fy, fz, m, pp, n1, n2, self.is_reflective)

        # Optical path contribution of the diffraction order: the phase
        # m * lambda / d * (u . r) whose gradient sets the direction above.
        # Without it the optical path of a diffracted ray ignores the order, so
        # wavefront/OPD analyses of grating systems are wrong. The grating
        # vector can point against u, so the sign follows it.
        sgn = be.sign(projection)
        rays.opd = rays.opd + m * (rays.w / d) * sgn * (rays.x * ux + rays.y * uy)

        # Apply coating and BSDF
        rays = self._apply_coating_and_bsdf(rays, nx, ny, nz)

        return rays

    def interact_paraxial_rays(self, rays: ParaxialRays) -> ParaxialRays:
        """Interact with paraxial rays, causing diffraction.

        The order adds m * lambda / d * f_y to the y component of the ray
        direction times the index, with f the grating vector at the vertex. The
        slope is that component divided by the z component, so the term changes
        sign with the direction of travel after the surface.

        Args:
            rays (ParaxialRays): The incoming paraxial rays.

        Returns:
            ParaxialRays: The outgoing paraxial rays.
        """
        # grating period
        d = self.geometry.grating_period

        # grating order
        m = self.geometry.grating_order

        fy = self.geometry.vertex_grating_component_y()
        order_term = rays.travel_sign * m * rays.w * fy / d

        if self.is_reflective:
            # reflect (derived from paraxial equations when n'=-n)
            n = self.material_pre.n(rays.w)
            rays.u = -rays.u - 2 * rays.y / self.geometry.radius
            rays.u = rays.u - order_term / n
        else:
            # surface power
            n1 = self.material_pre.n(rays.w)
            n2 = self.material_post.n(rays.w)
            power = (n2 - n1) / self.geometry.radius

            # refract
            rays.u = (n1 / n2) * rays.u - rays.y * power / n2 + order_term / n2

        return rays
