"""Curvature Solve Module

This module defines `CurvatureSolve`, an abstract base class for solves
that adjust surface curvature (radius) to satisfy a condition.

Kramer Harrison, 2026
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from optiland.solves.base import BaseSolve


class CurvatureSolve(BaseSolve, ABC):
    """Abstract base class for curvature solves.

    This class provides the common structure for solves that aim to satisfy
    a condition by adjusting the curvature of a specific surface.

    Attributes:
        optic (Optic): The optic object.
        surface_idx (int): The index of the surface where the curvature
            is to be controlled.
    """

    def __init__(self, optic, surface_idx: int):
        """Initializes a CurvatureSolve object.

        Args:
            optic (Optic): The optic object.
            surface_idx (int): The index of the surface.
        """
        if surface_idx is None:
            raise ValueError("'surface_idx' argument must be provided.")
        super().__init__()
        self.optic = optic
        self.surface_idx = surface_idx

    @abstractmethod
    def apply(self):
        """Applies the curvature solve to the optic."""
        pass  # pragma: no cover

    def _target_curvature(self, y_surf, u_in, u_out_target: float) -> float | None:
        """Curvature that turns a paraxial ray to the target exit slope.

        Args:
            y_surf: Ray height at the solved surface.
            u_in: Ray slope incident on the solved surface.
            u_out_target: Target ray slope after the solved surface.

        Returns:
            The curvature, or None if no curvature can change the exit slope.
        """
        surface = self.optic.surfaces[self.surface_idx]

        if surface.interaction_model.is_reflective:
            # The power of a paraxial surface does not come from its radius.
            # The tolerance catches heights that are zero but for round-off,
            # as the chief ray at a stop mirror can be.
            if surface.surface_type == "paraxial" or abs(y_surf) < 1e-10:
                return None
            # u' = -u - 2 y c, independent of the medium
            c = (-(u_out_target + u_in) / (2 * y_surf)).item()
            # A mirror authored with its local axis reversed has the opposite
            # radius sign to the one the paraxial tracer uses.
            path = self.optic.surfaces.build_paraxial_path()
            signs = path.effective_orientation_signs()
            return c * signs[self.surface_idx] if signs else c

        # Indices of refraction
        n_pre = self.optic.surfaces[self.surface_idx - 1].material_post.n(
            self.optic.primary_wavelength
        )
        n_post = surface.material_post.n(self.optic.primary_wavelength)

        # Delta n
        delta_n = n_post - n_pre

        if delta_n == 0:
            return None

        if y_surf == 0:
            return None

        # Solve for c
        # n'u' - nu = -y * delta_n * c
        # c = (nu - n'u') / (y * delta_n)
        num = (n_pre * u_in) - (n_post * u_out_target)
        den = y_surf * delta_n
        return (num / den).item()

    def _set_curvature(self, c):
        """Set surface curvature through the optic updater.

        The paraxial rays also see the curvature of the second-order terms of
        an aspheric or freeform surface, so the base conic gets the rest.
        """
        geometry = self.optic.surfaces[self.surface_idx].geometry
        paraxial_radius = getattr(geometry, "paraxial_radius", None)
        if paraxial_radius is not None and paraxial_radius is not geometry.radius:
            c = c - (1.0 / paraxial_radius - 1.0 / geometry.radius)
        radius = 1.0 / c if c != 0 else float("inf")
        self.optic.updater.set_radius(radius, self.surface_idx)

    def to_dict(self):
        """Returns a dictionary representation of the solve."""
        solve_dict = super().to_dict()
        solve_dict.update(
            {
                "surface_idx": self.surface_idx,
            }
        )
        return solve_dict

    @classmethod
    def from_dict(cls, optic, data):
        """Creates a solve instance from a dictionary representation."""
        if cls is CurvatureSolve:
            raise TypeError(
                "CurvatureSolve is an abstract class and cannot be "
                "instantiated directly."
            )

        if cls is MarginalRayAngleCurvatureSolve or cls is ChiefRayAngleCurvatureSolve:
            return cls(optic, data["surface_idx"], data["angle"])

        raise NotImplementedError(f"from_dict not implemented for {cls.__name__}")


class MarginalRayAngleCurvatureSolve(CurvatureSolve):
    """Adjusts surface curvature to achieve a target marginal ray exit angle.

    This solve uses the paraxial refraction equation:
        n'u' - nu = -y(n' - n)c

    to solve for curvature c:
        c = (nu - n'u') / (y(n' - n))

    A mirror uses the paraxial reflection equation instead:
        u' = -u - 2yc,  so  c = -(u' + u) / (2y)

    Attributes:
        optic (Optic): The optic object.
        surface_idx (int): The index of the surface.
        angle (float): The target exit angle (u') of the marginal ray.
    """

    def __init__(self, optic, surface_idx: int, angle: float):
        """Initializes a MarginalRayAngleSolve object.

        Args:
            optic (Optic): The optic object.
            surface_idx (int): The index of the surface.
            angle (float): The target exit angle.
        """
        super().__init__(optic, surface_idx)
        self.angle = angle

    def apply(self):
        """Applies the marginal ray angle solve."""
        y, u = self.optic.paraxial.marginal_ray()

        u_in = u[0] if self.surface_idx == 0 else u[self.surface_idx - 1]

        c = self._target_curvature(y[self.surface_idx], u_in, self.angle)
        if c is None:
            return

        self._set_curvature(c)

    def to_dict(self):
        """Returns a dictionary representation of the solve."""
        solve_dict = super().to_dict()
        solve_dict.update(
            {
                "angle": self.angle,
            }
        )
        return solve_dict


class ChiefRayAngleCurvatureSolve(CurvatureSolve):
    """Adjusts surface curvature to achieve a target chief ray exit angle.

    This solve uses the paraxial refraction equation:
        n'u' - nu = -y(n' - n)c

    to solve for curvature c:
        c = (nu - n'u') / (y(n' - n))

    A mirror uses the paraxial reflection equation instead:
        u' = -u - 2yc,  so  c = -(u' + u) / (2y)

    Attributes:
        optic (Optic): The optic object.
        surface_idx (int): The index of the surface.
        angle (float): The target exit angle (u') of the chief ray.
    """

    def __init__(self, optic, surface_idx: int, angle: float):
        """Initializes a ChiefRayAngleSolve object.

        Args:
            optic (Optic): The optic object.
            surface_idx (int): The index of the surface.
            angle (float): The target exit angle.
        """
        super().__init__(optic, surface_idx)
        self.angle = angle

    def apply(self):
        """Applies the chief ray angle solve.

        Since changing the system affects the chief ray path (it must pass
        through the stop), this solve is iterative.
        """
        previous = None  # curvature and target of the last mirror step
        for _ in range(50):
            y, u = self.optic.paraxial.chief_ray()

            # u[i] is the slope AFTER surface i.
            # Therefore, the slope incident on surface i is u[i-1].
            u_in = u[0] if self.surface_idx == 0 else u[self.surface_idx - 1]

            u_out_target = self.angle

            # Check if we are already close enough
            if (
                self.surface_idx < len(u)
                and abs(u[self.surface_idx] - u_out_target) < 1e-5
            ):
                return

            c_target = self._target_curvature(y[self.surface_idx], u_in, u_out_target)
            if c_target is None:
                return

            # Get current curvature
            geometry = self.optic.surfaces[self.surface_idx].geometry
            if hasattr(geometry, "radius"):
                r = getattr(geometry, "paraxial_radius", geometry.radius)
                c_current = 1.0 / r if r != 0 else 0.0
            else:
                return

            # Damping
            damping = 0.5
            if self.optic.surfaces[self.surface_idx].interaction_model.is_reflective:
                # Ahead of the stop, the ray height follows the curvature and a
                # fixed damping can diverge. The target is linear in the current
                # curvature, so a secant step lands on the solution.
                if previous is not None:
                    step = c_current - previous[0]
                    gap = step - (c_target - previous[1])
                    if gap != 0:
                        damping = step / gap
                previous = (c_current, c_target)
            c = (1 - damping) * c_current + damping * c_target

            self._set_curvature(c)

    def to_dict(self):
        """Returns a dictionary representation of the solve."""
        solve_dict = super().to_dict()
        solve_dict.update(
            {
                "angle": self.angle,
            }
        )
        return solve_dict
