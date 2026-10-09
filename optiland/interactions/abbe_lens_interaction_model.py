"""
Interaction model for an Abbe lens.

This follows the Abbe sine condition for each
point at both focal planes: height_out ∝ sin(angle_in) and sin(angle_out) ∝ height_in.
Pathlength is fully corrected.

Notes:
- The parent surface should have planar geometry. The lens axis is te local z-axis of the
    surface, and the lens plane is the local z=0 plane.
- Rays travelling in -z (e.g. after a fold mirror) are handled by mirroring
    the local z-axis, so "front" is always the side the ray comes from.
- Rays whose outgoing direction would be evanescent (``|sin(theta_out)| > 1``)
    are left untouched and have their intensity set to zero.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.interactions.base import BaseInteractionModel

if TYPE_CHECKING:
    # pragma: no cover
    from optiland.coatings import BaseCoating
    from optiland.rays import ParaxialRays, RealRays
    from optiland.scatter import BaseBSDF
    from optiland.surfaces import Surface


class AbbeLensInteractionModel(BaseInteractionModel):
    """Interaction model for an Abbe-sine-condition lens.

    Args:
        parent_surface: The surface that owns this model (hooked up by
            ``Surface.__init__`` when created through the factory).
        focal_length: Focal length ``f`` (> 0). The front and back focal planes
            are both a distance ``f`` from the lens plane.
        is_reflective: Must be False. Present for API/serialization compatibility.
        coating: Optional coating applied after the ray has been redirected.
        bsdf: Optional scatter model applied after the ray has been redirected.
    """

    interaction_type = "abbe_lens"
    clip_after_interaction = True  # Since rays obtain a discontinuity with the Abbe lens, rays are clipped after tracing

    def __init__(
        self,
        parent_surface: Surface | None,
        focal_length: float,
        is_reflective: bool = False,
        coating: BaseCoating | None = None,
        bsdf: BaseBSDF | None = None,
    ):
        if is_reflective:
            raise ValueError("AbbeLensInteractionModel is transmissive only.")
        if float(focal_length) <= 0:
            raise ValueError("Abbe lens focal length must be positive.")
        super().__init__(
            parent_surface=parent_surface,
            is_reflective=is_reflective,
            coating=coating,
            bsdf=bsdf,
        )
        self.f = be.array(focal_length)

    def to_dict(self):
        """Returns a dictionary representation of the Abbe lens model."""
        data = super().to_dict()
        data["focal_length"] = self.f.item()
        return data

    def flip(self):
        """Flip the interaction model.

        The model is symmetric: "front" is always the side the ray arrives from,
        and ``n_in`` / ``n_out`` are read from the surface's pre/post materials,
        which are swapped by the surface group. Nothing to do here.
        """
        pass

    def interact_real_rays(self, rays: RealRays) -> RealRays:
        """Redirect real rays according to the Abbe sine condition.

        On entry the rays have already been propagated to the lens plane, and the
        optical path of that leg is already included in ``rays.opd``. This method
        replaces the ray by the equivalent ray leaving the lens plane, i.e.:

        1. Back-trace the incoming ray to the front focal plane (point ``S``).
        2. Outgoing direction (lateral part): ``-(S - F1) / (n_out * f)``.
        3. The outgoing ray passes through ``Q`` on the back focal plane at
           lateral position ``f * n_in * (L, M)``.
        4. Re-express that ray on the lens plane (new ``x``, ``y``) and correct
           ``opd`` so the total optical path from ``S`` to ``Q`` is
           ``f * (n_in + n_out) - n_in * d . (S - F1)``.

        Args:
            rays: The incoming rays, in surface-local coordinates.

        Returns:
            The outgoing rays.
        """
        f = self.f
        n1 = self.material_pre.n(rays.w)
        n2 = self.material_post.n(rays.w)

        # Propagation direction (+1 forward, -1 backward) and mirrored |N|, so the
        # lens behaves identically for rays travelling along -z.
        sgn = be.copysign(be.ones_like(rays.N), rays.N)
        n_fwd = be.abs(rays.N)
        L, M = rays.L, rays.M

        # 1. Intersection with the front focal plane, relative to the lens axis
        hx = rays.x - f * L / n_fwd
        hy = rays.y - f * M / n_fwd

        # 2. Outgoing direction cosines (Abbe sine condition at the focal plane)
        ox = -hx / (n2 * f)
        oy = -hy / (n2 * f)
        r2 = ox**2 + oy**2
        valid = r2 < 1.0
        oz = be.sqrt(be.where(valid, 1.0 - r2, be.ones_like(r2)))

        # 3./4. Position of the outgoing ray on the lens plane: it passes through
        # Q = f * n1 * (L, M) on the back focal plane, a distance f/oz upstream.
        x_new = f * n1 * L - f * ox / oz
        y_new = f * n1 * M - f * oy / oz

        # Optical path correction (see docstring). Zero for the on-axis ray.
        d_opd = f * (n1 + n2) - n1 * f / n_fwd - n1 * (L * hx + M * hy) - n2 * f / oz

        # Evanescent rays are left untouched and extinguished
        rays.x = be.where(valid, x_new, rays.x)
        rays.y = be.where(valid, y_new, rays.y)
        rays.opd = rays.opd + be.where(valid, d_opd, be.zeros_like(d_opd))
        rays.L = be.where(valid, ox, rays.L)
        rays.M = be.where(valid, oy, rays.M)
        rays.N = be.where(valid, sgn * oz, rays.N)
        rays.i = be.where(valid, rays.i, be.zeros_like(rays.i))

        rays.normalize()

        # Coating / BSDF act on the redirected ray, as in RefractiveReflectiveModel
        rays = self._apply_coating_and_bsdf(rays, 0.0, 0.0, 1.0)
        return rays

    def interact_paraxial_rays(self, rays: ParaxialRays) -> ParaxialRays:
        """Paraxial limit of :meth:`interact_real_rays`.

        With ``h = y - f * u`` (height at the front focal plane)::

            y' = f * n_in * u + h / n_out
            u' = -h / (n_out * f)

        The determinant of this transfer matrix is ``n_in / n_out`` (Lagrange
        invariant preserved). For ``n_in = n_out = 1`` it reduces to a thin lens:
        ``y' = y`` and ``u' = u - y / f``.

        Args:
            rays: The incoming paraxial rays at the lens plane.

        Returns:
            The outgoing paraxial rays.
        """
        f = self.f
        n1 = self.material_pre.n(rays.w)
        n2 = self.material_post.n(rays.w)

        h = rays.y - f * rays.u
        rays.y = f * n1 * rays.u + h / n2
        rays.u = -h / (n2 * f)
        return rays
