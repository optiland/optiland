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

        # grating period
        pp = self.geometry.grating_period

        # correct grating period considering projection effect on the surface
        pp = pp / be.sqrt(fx**2 + fy**2)

        # grating order
        m = self.geometry.grating_order

        rays.gratingdiffract(nx, ny, nz, fx, fy, fz, m, pp, n1, n2, self.is_reflective)

        # Optical path contribution of the diffraction order: the grating
        # phase m * lambda * (r . f) / pp, where r is the ray position in the
        # local frame of the surface and f is the in-plane grating vector
        # (the direction of the phase gradient, perpendicular to the
        # grooves). Without it the optical path of a diffracted ray ignores
        # the order, so wavefront/OPD analyses of grating systems are wrong.
        # For a plane grating with groove_orientation_angle=0 this reduces
        # to m * lambda * y_local / d.
        rays.opd = rays.opd + m * (rays.w / pp) * (
            rays.x * fx + rays.y * fy + rays.z * fz
        )

        # Apply coating and BSDF
        rays = self._apply_coating_and_bsdf(rays, nx, ny, nz)

        return rays

    def interact_paraxial_rays(self, rays: ParaxialRays) -> ParaxialRays:
        """Interact with paraxial rays, causing diffraction.

        Args:
            rays (ParaxialRays): The incoming paraxial rays.

        Returns:
            ParaxialRays: The outgoing paraxial rays.
        """
        # grating period
        d = self.geometry.grating_period

        # grating order
        m = self.geometry.grating_order

        if self.is_reflective:
            # reflect (derived from paraxial equations when n'=-n)
            n = self.material_pre.n(rays.w)
            rays.u = -rays.u - 2 * rays.y / self.geometry.radius
            rays.u = rays.u + m * rays.w / (d * n)
        else:
            # surface power
            n1 = self.material_pre.n(rays.w)
            n2 = self.material_post.n(rays.w)
            power = (n2 - n1) / self.geometry.radius

            # refract
            rays.u = (n1 / n2) * rays.u - rays.y * power / n2 - m * rays.w / (d * n2)

        return rays
