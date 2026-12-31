"""Paraxial Ray Tracer Module

This module contains the ParaxialRayTracer class, which is responsible for tracing
paraxial rays through an optical system.

Kramer Harrison, 2025
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.interactions.abbe_lens_interaction_model import (
    AbbeLensInteractionModel,
    _abbe_ray_matrix,
)
from optiland.interactions.diffractive_model import DiffractiveInteractionModel
from optiland.interactions.refractive_reflective_model import (
    RefractiveReflectiveModel,
)
from optiland.interactions.thin_lens_interaction_model import (
    ThinLensInteractionModel,
)
from optiland.paraxial_path import _is_abbe_lens, _power_follows_travel_direction
from optiland.rays.paraxial_rays import ParaxialRays
from optiland.raytrace.base import BaseRayTracer
from optiland.surfaces import ObjectSurface

if TYPE_CHECKING:
    from optiland._types import BEArray, ScalarOrArray
    from optiland.optic import Optic
    from optiland.paraxial_path import ParaxialPath

# The paraxial steps that the scalar equations below already describe, from the
# radius, the indices or the focal length. The order term of a grating deflects
# all rays by the same amount, so it is not part of a ray-transfer matrix.
_STEPS_WITH_SCALAR_EQUATIONS = frozenset(
    model.interact_paraxial_rays
    for model in (
        RefractiveReflectiveModel,
        DiffractiveInteractionModel,
        ThinLensInteractionModel,
        AbbeLensInteractionModel,
    )
)

# Height (mm) and slope of the rays that sample a paraxial step. It is small
# because the gradient of a phase profile can have terms of higher order in y.
_SAMPLE_STEP = 1e-4


def _needs_model_matrix(surface) -> bool:
    """Whether only the interaction model knows the paraxial step of a surface.

    The check uses the method and not the class, so a subclass that keeps the
    step of a built-in model keeps its equations too.
    """
    model = getattr(surface, "interaction_model", None)
    step = getattr(type(model), "interact_paraxial_rays", None)
    return step is not None and step not in _STEPS_WITH_SCALAR_EQUATIONS


def _model_ray_matrix(
    surface, wavelength: float, sign: float, parity: float, reverse: bool
) -> tuple[BEArray, BEArray, BEArray, BEArray]:
    """Ray-transfer matrix of a surface from its model's own paraxial step.

    The matrix comes from differences between rays, so a constant deflection,
    such as that of a linear grating, cancels.

    Args:
        surface: The surface.
        wavelength: Wavelength in micrometers.
        sign: Orientation sign of the surface. The model works in the frame of
            the surface, whose z axis can point against the unfolded axis.
        parity: Reflection parity before the surface, in the forward direction.
        reverse: Whether the matrix is for rays from image to object.

    Returns:
        The elements ``(A, B, C, D)``.
    """
    h = _SAMPLE_STEP
    height = be.array([h, -h, 0.0, 0.0])
    slope = be.array([0.0, 0.0, h, -h])
    rays = ParaxialRays(
        height, sign * slope, be.zeros_like(height), wavelength * be.ones_like(height)
    )
    rays.travel_sign = sign * parity
    rays = surface.interaction_model.interact_paraxial_rays(rays)
    y, u = rays.y, sign * rays.u

    A, B = (y[0] - y[1]) / (2 * h), (y[2] - y[3]) / (2 * h)
    C, D = (u[0] - u[1]) / (2 * h), (u[2] - u[3]) / (2 * h)
    if reverse:
        # The inverse matrix, for slopes of the opposite sign.
        determinant = A * D - B * C
        A, B, C, D = (element / determinant for element in (D, B, C, A))
    return A, B, C, D


@dataclass(frozen=True)
class _ScalarParaxialSequence:
    """Validated, orientation-corrected inputs of one scalar first-order op.

    This is the single source of truth shared by the explicit paraxial
    tracer (:meth:`ParaxialRayTracer.trace_generic`) and the ray-transfer
    matrix assembly (:meth:`optiland.paraxial.Paraxial.ray_transfer_matrix`),
    so the two public first-order APIs can never disagree on the same
    prescription because they selected different power conventions.

    Attributes:
        path: The :class:`~optiland.paraxial_path.ParaxialPath` snapshot the
            sequence was built from.
        positions: Signed unfolded axial surface positions (1-D).
        radii: Paraxial-effective radii of curvature: authored radii with
            the collinear orientation sign applied (infinities preserved
            exactly). Authored geometry is never mutated.
        focal_signs: Per-surface orientation sign to apply to an explicit
            paraxial surface's focal length.
        refractive_indices: Refractive index following each surface.
        surfaces: The surface objects, in trace order.
        model_matrices: Per-surface elements ``(A, B, C, D)`` for a surface
            whose paraxial step only its interaction model knows, else None.
    """

    path: ParaxialPath
    positions: BEArray
    radii: BEArray
    focal_signs: tuple
    refractive_indices: BEArray
    surfaces: tuple
    model_matrices: tuple


class ParaxialRayTracer(BaseRayTracer):
    """Class to trace paraxial rays through an optical system"""

    def __init__(self, optic: Optic):
        """Initializes a ParaxialRayTracer instance.

        Args:
            optic: The optical system to be traced.
        """
        super().__init__(optic)

    def trace(self, Hy: ScalarOrArray, Py: ScalarOrArray, wavelength: ScalarOrArray):
        """Trace paraxial ray through the optical system based on specified field
        and pupil coordinates.

        Args:
            Hy: Normalized field coordinate.
            Py: Normalized pupil coordinate.
            wavelength: Wavelength of the light.

        """
        path = self.optic.surfaces.build_paraxial_path()
        EPL = self.optic.paraxial.EPL(path=path)
        # z0 is a global z (object frame); use the global entrance-pupil z so
        # both terms share a frame. EPL above stays relative — that is what
        # get_paraxial_object_position expects.
        epl_global = self.optic.paraxial.entrance_pupil_axial_position(path=path)

        obj = self.optic.object_surface
        if (
            obj is not None
            and not obj.is_infinite
            and not bool(be.isfinite(epl_global))
        ):
            slope = self.optic.aperture.object_space_marginal_slope(
                self.optic.paraxial, wavelength
            )
            if slope is not None:
                y1 = be.zeros_like(be.array(Py))
                y0, z0 = (
                    self.optic.fields.require_definition().get_paraxial_object_position(
                        self.optic, Hy, y1, EPL
                    )
                )
                u0 = Py * slope
                rays = ParaxialRays(y0, u0, z0, wavelength)
                self.optic.surfaces.trace(rays)
                return

        EPD = self.optic.paraxial.EPD()

        y1 = Py * EPD / 2

        y0, z0 = self.optic.fields.require_definition().get_paraxial_object_position(
            self.optic, Hy, y1, EPL
        )
        u0 = (y1 - y0) / (epl_global - z0)
        rays = ParaxialRays(y0, u0, z0, wavelength)

        self.optic.surfaces.trace(rays)

    def trace_generic(
        self,
        y: BEArray | float,
        u: BEArray | float,
        z: BEArray | float,
        wavelength: float,
        reverse: bool = False,
        skip: int = 0,
        path: ParaxialPath | None = None,
    ) -> tuple[BEArray, BEArray]:
        """
        Trace generically-defined paraxial rays through the optical system.

        Args:
            y: The initial height(s) of the rays.
            u: The initial slope(s) of the rays.
            z: The initial axial position(s) of the rays.
            wavelength: The wavelength of the rays.
            reverse: If True, trace the rays in reverse
                direction. Defaults to False.
            skip: The number of surfaces to skip during
                tracing. Defaults to 0.
            path: Optional prebuilt :class:`ParaxialPath` for the current
                geometry, so a high-level operation making several traces
                pays the path construction once. Must be a fresh snapshot
                of the surfaces being traced -- never one built before a
                geometry mutation.

        Returns:
            tuple: A tuple containing the final height(s) and slope(s) of the
                rays after tracing.
        """
        y_ = self._process_input(y)
        u_ = self._process_input(u)
        z_ = self._process_input(z)

        sequence = self.prepare_scalar_sequence(
            wavelength,
            path=path,
            reverse=reverse,
            operation="paraxial ray tracing",
        )
        R = sequence.radii
        n = sequence.refractive_indices
        pos = sequence.positions
        surfs = sequence.surfaces
        f_signs = sequence.focal_signs

        power = be.diff(n, prepend=be.array([n[0]])) / R

        heights = []
        slopes = []

        for k in range(skip, len(R)):
            if isinstance(surfs[k], ObjectSurface):
                heights.append(be.copy(y_))
                slopes.append(be.copy(u_))
                continue

            # propagate to surface through the medium before it
            t = pos[k] - z_
            z_ = pos[k]
            medium = surfs[k].material_post if reverse else surfs[k].material_pre
            y_, u_ = medium.propagation_model.paraxial_transfer(y_, u_, t)

            # reflect or refract
            if sequence.model_matrices[k] is not None:
                A, B, C, D = sequence.model_matrices[k]
                y_, u_ = A * y_ + B * u_, C * y_ + D * u_
            elif _is_abbe_lens(surfs[k]):
                f = f_signs[k] * surfs[k].interaction_model.f
                A, B, C, D = _abbe_ray_matrix(f, n[k - 1], n[k])
                y_, u_ = A * y_ + B * u_, C * y_ + D * u_
            elif surfs[k].interaction_model.is_reflective:
                if surfs[k].surface_type == "paraxial":
                    f = f_signs[k] * surfs[k].interaction_model.f
                    f = -f if reverse else f
                    u_ = -u_ - y_ / f
                else:
                    u_ = -u_ - 2 * y_ / R[k]
            else:
                if surfs[k].surface_type == "paraxial":
                    f = f_signs[k] * surfs[k].interaction_model.f
                    u_ = (n[k - 1] * u_ - y_ / f) / n[k]
                else:
                    u_ = (n[k - 1] * u_ - y_ * power[k]) / n[k]

            heights.append(be.copy(y_))
            slopes.append(be.copy(u_))

        heights = be.array(heights).reshape(-1, 1)
        slopes = be.array(slopes).reshape(-1, 1)

        return heights, slopes

    def prepare_scalar_sequence(
        self,
        wavelength: float,
        *,
        path: ParaxialPath | None = None,
        reverse: bool = False,
        operation: str = "scalar paraxial analysis",
    ) -> _ScalarParaxialSequence:
        """Build the validated scalar sequence shared by all first-order APIs.

        Exactly one of these preparation steps runs per scalar first-order
        operation (explicit trace or matrix assembly):

        1. a fresh :class:`~optiland.paraxial_path.ParaxialPath` is built
           when none is supplied;
        2. folded/off-axis paths are validated against the supported scalar
           domain (``path.require_scalar_paraxial``);
        3. straight paths surface their scalar-approximation advisories
           (``path.warn_scalar_approximations``);
        4. authored radii and explicit focal lengths of centered/collinear
           powered surfaces are mapped to paraxial-effective values via the
           collinear orientation policy
           (``path.effective_orientation_signs``), preserving radius
           infinities exactly -- genuinely oblique surfaces are never
           re-signed by a heuristic. Refracting thin lenses and Abbe lenses
           have the same power from both sides, so their focal lengths take
           the sign of the travel direction (``path.parity_before``) instead;
        5. a surface whose paraxial step only its interaction model knows,
           such as a phase surface, gets its matrix from that model;
        6. the reverse transformation is applied exactly once when
           requested.

        Args:
            wavelength: Wavelength in micrometers for the refractive indices.
            path: Optional prebuilt path snapshot to reuse. Must be fresh
                for the surfaces being traced.
            reverse: Whether to produce the reversed (image-to-object)
                sequence.
            operation: Operation name used in diagnostics and warnings.

        Returns:
            The assembled :class:`_ScalarParaxialSequence`.

        Raises:
            UnsupportedParaxialGeometryError: If the geometry lies outside
                the supported scalar folded domain (and no seed scope is
                active).
        """
        surface_group = self.optic.surfaces
        if path is None:
            path = surface_group.build_paraxial_path()

        R = surface_group.paraxial_radii
        n = surface_group.n(wavelength)
        pos = be.ravel(path.axial_positions)
        surfaces = tuple(surface_group.surfaces)

        if path.is_folded_or_off_axis:
            # The scalar folded model is only defined on its supported
            # domain; reject anything outside it rather than returning
            # plausible numbers.
            path.require_scalar_paraxial(operation)
        else:
            # Tilted or decentered surfaces on a straight chain are still
            # ignored by the scalar model (historical behavior); surface
            # that as a warning rather than staying silent.
            path.warn_scalar_approximations(operation)

        # A powered surface on an odd-parity leg, or one authored with its
        # local +z against the beam, needs its paraxial power sign
        # corrected: R_eff = parity * sgn(z_axis . d_in) * R_authored --
        # applied to every centered/collinear surface, on straight and
        # folded paths alike (see effective_orientation_signs for the
        # oblique-surface policy). Authored radii are never mutated;
        # infinities are preserved to keep +inf/-inf output unchanged.
        # Real-ray geometry is untouched. The canonical default authoring
        # has every sign equal to +1, so the sign application is skipped
        # entirely and the authored values pass through bit-for-bit.
        f_signs = tuple(float(s) for s in path.effective_orientation_signs())
        if not f_signs:
            f_signs = (1.0,) * len(surfaces)
        if any(s != 1.0 for s in f_signs):
            sign = be.array(list(f_signs))
            R = be.where(be.isfinite(R), sign * R, R)

        # Abbe lenses and refracting thin lenses are symmetric: they focus along
        # the direction of travel, whichever way their local axis points.
        if f_signs != path.parity_before:
            f_signs = tuple(
                parity if _power_follows_travel_direction(surface) else sign
                for surface, sign, parity in zip(
                    surfaces, f_signs, path.parity_before, strict=True
                )
            )

        model_matrices = tuple(
            _model_ray_matrix(surface, wavelength, sign, parity, reverse)
            if _needs_model_matrix(surface)
            else None
            for surface, sign, parity in zip(
                surfaces, f_signs, path.parity_before, strict=True
            )
        )

        if reverse:
            # The reverse transform (flip order, negate radii, mirror
            # positions, roll indices) is a pure 1-D map of the forward
            # paraxial system, so it applies to the orientation-corrected
            # effective values exactly as it did to the authored ones --
            # the orientation sign must not be applied a second time.
            R = -be.flip(R)
            n = be.roll(n, shift=1)
            n = be.flip(n)
            pos = pos[-1] - be.flip(pos)
            surfaces = surfaces[::-1]
            f_signs = f_signs[::-1]
            model_matrices = model_matrices[::-1]

        return _ScalarParaxialSequence(
            path=path,
            positions=pos,
            radii=R,
            focal_signs=f_signs,
            refractive_indices=n,
            surfaces=surfaces,
            model_matrices=model_matrices,
        )

    def _process_input(self, x: BEArray | float) -> BEArray:
        """
        Process input to ensure it is a numpy array.

        Args:
            x (float or array-like): The input to process.

        Returns:
            np.ndarray: The processed input.
        """
        if isinstance(x, int | float):
            return be.array([x])
        else:
            return be.array(x)
