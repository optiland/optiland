"""
Interaction model for a perfect lens satisfying the Abbe sine condition.

Notes:
- The parent surface should have planar geometry. The lens axis is the local z-axis
    of the surface, and the lens plane is the local z=0 plane.
- Rays travelling in -z (e.g. after a fold mirror) are handled by mirroring
    the local z-axis, so "front" is always the side the ray comes from.
- Rays whose outgoing direction would be evanescent (``k_z < 0``)
    are left untouched and have their intensity set to zero.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.interactions.base import BaseInteractionModel

if TYPE_CHECKING:
    # pragma: no cover
    from optiland._types import BEArray
    from optiland.coatings import BaseCoating
    from optiland.rays import ParaxialRays, RealRays
    from optiland.scatter import BaseBSDF
    from optiland.surfaces import Surface


def _abbe_ray_matrix(
    f: BEArray, n_in: BEArray, n_out: BEArray
) -> tuple[BEArray, BEArray, BEArray, BEArray]:
    """First-order ray matrix of an Abbe lens at the lens plane.

    Both focal planes lie at the distance ``f`` from the lens, whatever the
    media are. The ray height therefore changes at the lens plane when the
    media differ from air, unlike at a thin lens.

    Args:
        f: Focal length. Negative for a beam that travels along -z.
        n_in: Refractive index before the lens.
        n_out: Refractive index after the lens.

    Returns:
        The elements (A, B, C, D) of ``y' = A y + B u`` and ``u' = C y + D u``.
    """
    return 1 / n_out, f * n_in - f / n_out, -1 / (n_out * f), 1 / n_out


class AbbeLensInteractionModel(BaseInteractionModel):
    """
    Interaction model for a perfect lens that complies with the Abbe sine condition.
    """

    interaction_type = "abbe_lens"
    # Rays obtain a discontinuity with the Abbe lens, so clip them after tracing.
    clip_after_interaction = True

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

    def scale(self, scale_factor: float) -> None:
        """Scale the focal length.

        Args:
            scale_factor: The factor by which the focal length is scaled.
        """
        self.f = self.f * scale_factor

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

        With r=(x,y) and k=(kx,ky) (where |k|=k_0) the lateral position and lateral
        wave vector. _back and _front indicate the back and front focal planes,
        respectively.
        And s is the sine of propagation angle, i.e.:

            L_front = k_x_front / k_0_front
            M_front = k_y_front / k_0_front
            N_front = sqrt(1 - L_front^2 - M_front^2)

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
        3. The parent surface should have planar geometry. The lens axis is the local
            z-axis of the surface, and the lens plane is the local z=0 plane.
        4. Rays travelling in -z (e.g. after a fold mirror) are handled by mirroring
            the local z-axis, so "front" is always the side the ray comes from.
        5. Rays whose outgoing direction would be evanescent (``k_z < 0``)
            are left untouched and have their intensity set to zero.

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
        L, M, N = rays.L, rays.M, rays.N
        N_fwd = be.abs(N)

        # Backtrace rays from lens plane to front focal plane (FP1)
        x_FP1 = rays.x - f * L / N_fwd
        y_FP1 = rays.y - f * M / N_fwd

        # Apply Fourier transform to go from front to back focal plane (FP2)
        L_FP2 = -x_FP1 / (f * n2)
        M_FP2 = -y_FP1 / (f * n2)
        x_FP2 = n1 * f * L
        y_FP2 = n1 * f * M

        LM_hypot = L_FP2 * L_FP2 + M_FP2 * M_FP2
        valid = LM_hypot < 1.0 - 1e-8  # evanescent rays are extinguished

        N_new_fwd = be.sqrt(be.where(valid, 1.0 - LM_hypot, 1e-8))
        N_new = be.copysign(N_new_fwd, N)  # preserve the sign of the z-component

        # Back propagate rays from back focal plane (FP2) to lens plane
        x_new = x_FP2 - f * L_FP2 / N_new_fwd
        y_new = y_FP2 - f * M_FP2 / N_new_fwd

        # Optical path correction to ensure every ray has the same total optical path
        # if rays are focused to a single point
        d_opd = (
            f * (n1 + n2)  # OPL on-axis through center of lens
            - n1 * (x_FP1 * L + y_FP1 * M)  # Correction for off-axis + angled rays
            - f * n1 / N_fwd  # Correction for angled rays
            - f * n2 / N_new_fwd  # Correction for off-axis rays
        )

        # Evanescent rays are left untouched and extinguished
        rays.x = x_new
        rays.y = y_new
        rays.opd = rays.opd + d_opd
        rays.L = L_FP2
        rays.M = M_FP2
        rays.N = N_new
        rays.i = be.where(valid, rays.i, 0)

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

        # Backtrace to the front focal plane (FP1)
        h = rays.y - f * rays.u

        # Apply Fourier transform and backpropagate to the lens plane
        rays.y = f * n1 * rays.u + h / n2
        rays.u = -h / (n2 * f)

        return rays
