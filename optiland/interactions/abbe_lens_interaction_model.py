"""
Interaction model for a perfect thin lens satisfying the Abbe sine condition.

Notes:
- The parent surface should have planar geometry. The lens axis is te local z-axis of the
    surface, and the lens plane is the local z=0 plane.
- Rays travelling in -z (e.g. after a fold mirror) are handled by mirroring
    the local z-axis, so "front" is always the side the ray comes from.
- Rays whose outgoing direction would be evanescent (``k_z < 0``)
    are left untouched and have their intensity set to zero.

Made with reference to the Python-based ray tracing library Raylearn (https://github.com/IvoVellekoop/raylearn),
developed by Ivo Vellekoop and Daniël Cox.

Mirthe Bronkhorst 2026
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
    """Interaction model for a perfect lens that complies with the Abbe sine condition.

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
        """Redirect real rays according to the perfect thin lens and Abbe sine condition

        With a perfect lens, the field at the back focal plane (FP2) is exactly the
        Fourier transform of the field at the front focal plane (FP1). That is:

            r_back = k_front * f
            k_back = r_front / f

        With r=(x,y) and k=(kx,ky) the lateral position and lateral wave vector.
        _back and _front indicate the back and front focal planes, respectively.
        And s is the sine of propagation angle, i.e.:

            L_front = s_front = k_x_front / n_front

        The ray interaction is implemented in three steps:
        1. Back-trace the incoming ray to the front focal plane.
        2. Fourier transform rays from front to back focal plane (due to perfect lens).
        3. Trace rays back from back focal plane to lens plane, and add optical path
            correction to ensure that all rays have the same total optical path.

        Note:
        1.  when a plane wave focuses at a point, all path lengths should be equal.
            In FP1, a plane wave with propagation vector k_x, k_y has relative path
            length n_front * (s_x * x + s_y * y). In FP2, all rays focus on a point
            where the path lengths should be equal.
        2.  when the plane wave is rotated, with the on-axis focal point in FP1 as the
            center, the path length to the focal point in FP2 should remain constant.

        Args:
            rays: The incoming rays, in surface-local coordinates.
        Returns:
            The outgoing rays.
        """
        f = self.f
        n1 = self.material_pre.n(rays.w)
        n2 = self.material_post.n(rays.w)

        assert n1.all() > 0 and n2.all() > 0, "Refractive indices must be positive."

        # Propagation direction (+1 forward, -1 backward) and mirrored |N|, so the
        # lens behaves identically for rays travelling along -z.
        L, M, N = rays.L, rays.M, rays.N
        n_fwd = be.abs(N)

        # Backtrace rays from lens plane to front focal plane
        x = rays.x - f * L / be.abs(N)
        y = rays.y - f * M / be.abs(N)

        # Determine lateral position r (x, y) and lateral wave vector k (kx,ky)
        # at front focal plane
        k_front = n1 * be.array([L, M])
        r_front = be.array([x, y])

        # Perform Fourier transform to go from front to back focal plane
        k_back = (-1.0 / f) * r_front  # Lateral
        r_back = f * k_front  # Lateral

        valid = (k_back[0, :] ** 2 + k_back[1, :] ** 2) < n2**2

        # Compute z-component of k-vetor
        k_back_z = be.sqrt(  # TODO: sqrt might not make it differentiable
            be.where(
                valid,
                n2**2 - (k_back[0] ** 2 + k_back[1] ** 2),
                be.zeros_like(k_back[0]),
            )
        )

        # Preserve the sign of the z-component of the outgoing ray
        k_back_z = be.copysign(k_back_z, N)
        L_new, M_new, N_new = k_back[0, :] / n2, k_back[1, :] / n2, k_back_z / n2

        # Backtrace rays from back focal plane to lens plane
        # x_new = r_back[0, :] - f * L_new / be.abs(N_new)
        # y_new = r_back[1, :] - f * M_new / be.abs(N_new)

        # Avoid zero-division for evanescent rays
        N_safe = be.where(valid, N_new, be.ones_like(N_new))
        k_back_z_safe = be.where(valid, k_back_z, be.ones_like(k_back_z))

        # Backtrace rays from back focal plane to lens plane
        x_new = r_back[0, :] - f * L_new / be.abs(N_safe)
        y_new = r_back[1, :] - f * M_new / be.abs(N_safe)

        valid = valid  # & (be.abs(N_new) > 0)  # treat any zero-N ray as extinguished

        # Optical path correction to ensure every ray has the same total optical path
        d_opd = (
            f * (n1 + n2)
            - n1 * f / n_fwd
            - n1 * (k_back[0, :] * r_back[0, :] + k_back[1, :] * r_back[1, :])
            - n2**2 * f / k_back_z_safe
        )

        # d_opd = -(k_back[0, :] * r_back[0, :] + k_back[1, :] * r_back[1, :])

        # Evanescent rays are left untouched and extinguished
        rays.x = be.where(valid, x_new, rays.x)
        rays.y = be.where(valid, y_new, rays.y)
        rays.opd = rays.opd + be.where(valid, d_opd, be.zeros_like(d_opd))
        rays.L = be.where(valid, L_new, rays.L)
        rays.M = be.where(valid, M_new, rays.M)
        rays.N = be.where(valid, N_new, rays.N)
        rays.i = be.where(valid, rays.i, be.zeros_like(rays.i))

        rays.normalize()

        return rays

    def interact_paraxial_rays(self, rays: ParaxialRays) -> ParaxialRays:
        """Paraxial limit of method interact_real_rays.

        With ``h = y - f * u`` (height at the front focal plane):

            y' = f * n_in * u + h / n_out
            u' = -h / (n_out * f)

        For ``n_in = n_out = 1`` it reduces to a thin lens:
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
