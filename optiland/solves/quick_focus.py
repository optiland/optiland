"""Quick Focus Solve Module

Defines the quick focus solve.

Seçkin Berkay Öztürk, 2025
"""

from __future__ import annotations

import optiland.backend as be
from optiland.solves.base import BaseSolve
from optiland.utils import _ray_validity, machine_eps

# A spread of the ray slopes below this many machine epsilons is rounding noise.
_COLLIMATED_EPS = 100.0


class QuickFocusSolve(BaseSolve):
    """Quick Focus
    Args:
        optic (Optic): The optic object.

    Raises:
            ValueError: If the optical system is not defined.

    """

    def __init__(self, optic, *args):
        self.optic = optic
        self.num_surfaces = self.optic.surfaces.num_surfaces
        if self.num_surfaces <= 2:
            raise ValueError("Can not optimize for an empty optical system")

    @classmethod
    def from_dict(cls, optic, data):
        """Creates a QuickFocusSolve from a dictionary representation.

        Args:
            optic (Optic): The optic object.
            data (dict): The dictionary representation of the solve.

        Returns:
            QuickFocusSolve: The solve.

        """
        return cls(optic)

    def optimal_focus_distance(
        self,
        Hx=0,
        Hy=0,
        wavelength=0.55,
        num_rays=5,
        distribution="hexapolar",
    ):
        """Compute the optimal location of the image plane where the RMS spot
        size is minimized. The mean square distance of the rays from their
        centroid is a parabola in z, and the result is the z of its vertex.

        Rays that an aperture blocks, or that miss the image, do not count.
        The spot size of a collimated output does not depend on z. The image
        plane then stays where it is.

        Args:
            Hx (float): The normalized x field.
            Hy (float): The normalized y field.
            wavelength (float): The wavelength of the light.
            num_rays (int): The pupil sampling parameter. For 'hexapolar' this
                is the number of rings N (``1 + 3 * N * (N + 1)`` rays).
            distribution (str): The distribution of rays to trace.

        Returns:
            float: The optimal axial position (z-coordinate) of the image plane
                that minimizes the RMS spot size.

        Raises:
            UnsupportedParaxialGeometryError: If the beam path is folded off
                global +z (or entered along another direction), before any
                ray is traced. The returned value is a Cartesian global-z
                focus coordinate, which is not frame-correct for a folded
                output arm -- a caller writing it into ``cs.z`` would move
                the image plane off its physical leg.
        """
        from optiland.paraxial_path import require_global_z_geometry

        require_global_z_geometry(
            self.optic.surfaces, "QuickFocusSolve.optimal_focus_distance"
        )

        rays = self.optic.trace(
            Hx=Hx,
            Hy=Hy,
            wavelength=wavelength,
            num_rays=num_rays,
            distribution=distribution,
        )

        # An aperture sets the intensity of a ray to zero but keeps its position.
        # If it blocks every ray, the blocked rays still give a focus.
        finite, usable = _ray_validity(rays)
        valid = usable if usable.any() else finite
        x, y, z, L, M, N = (getattr(rays, name)[valid] for name in "xyzLMN")

        # Slopes, and heights on the plane through the image vertex, relative to
        # the centroid of the rays.
        z_image = self.optic.surfaces[-1].geometry.cs.z
        u, v = L / N, M / N
        x, y = x + (z_image - z) * u, y + (z_image - z) * v
        x, y, u, v = (value - be.mean(value) for value in (x, y, u, v))

        spread = be.mean(u**2 + v**2)
        if spread <= (_COLLIMATED_EPS * machine_eps(spread)) ** 2:
            return z_image

        return z_image - be.mean(x * u + y * v) / spread

    def apply(self):
        """Applies the QuickFocusSolve to the optic.

        This method calculates the optimal focus distance and sets the
        z-position of the last surface (image plane) accordingly.

        Raises:
            UnsupportedParaxialGeometryError: If the beam path is folded off
                global +z, before any mutation -- moving the image plane
                along z only would take it off its physical leg.
        """
        from optiland.paraxial_path import require_global_z_geometry

        require_global_z_geometry(self.optic.surfaces, "QuickFocusSolve")

        z_focus = self.optimal_focus_distance(
            wavelength=self.optic.wavelengths.primary_wavelength.value,
        )

        surfaces = self.optic.surfaces
        surfaces[-1].geometry.cs.z = z_focus
        # Keep the stored gap in step with the new image position, as
        # image_solve does, so that a later set_thickness, which rebuilds the
        # positions from the stored gaps, does not move the image back.
        gap = z_focus - surfaces[-2].geometry.cs.z
        surfaces[-2].thickness = float(be.to_numpy(gap).reshape(-1)[0])
