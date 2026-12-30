"""Defines the strategies for wavefront analysis.

This module provides different strategies for calculating the wavefront OPD,
each encapsulating a different algorithm for determining the reference sphere.
This approach uses the Strategy design pattern to allow for easy switching
between methods like 'chief_ray' and 'centroid_sphere'.

Kramer Harrison, 2024
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Literal

import optiland.backend as be

from ..fields.field_types import (
    AngleField,
    ParaxialImageHeightField,
    RealImageHeightField,
)
from ._beam_reference import on_pupil_side, reference_for_beam, unit_ray_directions
from ._strategy_options import warn_unknown_options
from .reference_geometry import (
    PlanarReference,
    ReferenceGeometry,
    SphericalReference,
    TelecentricSphericalReference,
    _BeyondImageSphericalReference,
)
from .wavefront_data import (
    WavefrontData,
    _BeyondImageWavefrontData,
    _TelecentricWavefrontData,
)

if TYPE_CHECKING:
    from optiland._types import BEArrayT, ScalarOrArray
    from optiland.distribution import BaseDistribution
    from optiland.optic.optic import Optic
    from optiland.rays.real_rays import RealRays

# Field types that, for an object at infinity, launch a collimated beam from a common
# plane: the image-height fields at the angle that reaches their image height.
_COLLIMATED_FIELDS = (AngleField, ParaxialImageHeightField, RealImageHeightField)

WavefrontStrategyType = Literal["chief_ray", "centroid", "best_fit"]
ReferenceType = Literal["sphere", "plane"]


def _to_float(value: ScalarOrArray) -> float:
    """Return a detached Python float for reporting a reference parameter.

    The reference geometry keeps backend scalars so that the OPD stays
    differentiable; only the values reported in :class:`WavefrontData`
    are converted.

    Args:
        value: A scalar or single-element backend array.

    Returns:
        The value as a Python float.
    """
    return float(be.to_numpy(value))


def chief_reference_sphere(
    center: tuple[ScalarOrArray, ScalarOrArray, ScalarOrArray],
    exit_pupil_point: tuple[ScalarOrArray, ScalarOrArray, ScalarOrArray],
    chief_opd: ScalarOrArray | None,
    n_image: ScalarOrArray,
) -> SphericalReference:
    """Chief-ray reference sphere centred on the chief-ray image point.

    The radius is the distance from the chief-ray image point to the 3-D exit
    pupil point. When the exit pupil is at infinity (image-space telecentric
    system) that distance is not finite, and the reference is a
    :class:`TelecentricSphericalReference`: its OPD is the limit of an
    infinite radius, so it is continuous with a nearly telecentric system,
    also out of focus. Its pupil samples are placed one chief-ray optical
    path back along each ray (``|opd| / n_image``), the back-propagation the
    centroid strategy uses for its wavefront points.

    Args:
        center: Chief-ray image point ``(x, y, z)``.
        exit_pupil_point: Exit pupil point ``(x, y, z)`` in global coordinates.
        chief_opd: Optical path of the chief ray at the image, or ``None``.
        n_image: Refractive index of image space.

    Returns:
        The reference sphere.

    Raises:
        ValueError: If the exit pupil is at infinity and no finite chief-ray
            optical path is available to place the pupil samples.
    """
    x, y, z = center
    xp_x, xp_y, xp_z = exit_pupil_point
    # Radius = |chief image point - 3-D exit pupil point|; never formed
    # by adding an axial scalar to global z alone.
    R = be.sqrt((x - xp_x) ** 2 + (y - xp_y) ** 2 + (z - xp_z) ** 2)
    if bool(be.all(be.isfinite(R))):
        return SphericalReference(center, R)
    if chief_opd is None or not bool(be.all(be.isfinite(chief_opd))):
        raise ValueError(
            "The exit pupil is at infinity and the chief ray has no finite "
            "optical path; use strategy='centroid' or 'best_fit'."
        )
    return TelecentricSphericalReference(center, be.abs(chief_opd) / n_image)


class ReferenceStrategy(ABC):
    """Abstract base class for a wavefront calculation strategy.

    This class defines the common interface for all wavefront calculation
    strategies. It also provides shared utility methods that concrete
    strategies can use, such as calculating the OPD from the image to the
    exit pupil reference sphere.

    Args:
        optic (Optic): The optical system to analyze.
        distribution (Distribution): The pupil sampling distribution.
        reference_type (str): The type of reference geometry ("sphere" or "plane").
    """

    def __init__(
        self,
        optic: Optic,
        distribution: BaseDistribution,
        reference_type: ReferenceType = "sphere",
        **kwargs,
    ) -> None:
        self.optic = optic
        self.distribution = distribution
        self.reference_type = reference_type
        self.n_image = optic.surfaces.n(optic.primary_wavelength)[-1]

    @abstractmethod
    def compute_wavefront_data(
        self, field: tuple[float, float], wavelength: float
    ) -> WavefrontData:
        """Orchestrates the full wavefront data calculation.

        This method should perform all necessary steps, including ray tracing,
        reference sphere calculation, and OPD computation, to generate the
        final wavefront data for a given field and wavelength.

        Args:
            field (tuple[float, float]): The field coordinates to analyze.
            wavelength (float): The wavelength to use for the analysis.

        Returns:
            WavefrontData: A data object containing the results.
        """
        pass

    @abstractmethod
    def _create_reference_geometry(self, rays: RealRays) -> ReferenceGeometry:
        """Creates the reference geometry based on the traced rays.

        Args:
            rays (RealRays): The traced rays at the image surface.

        Returns:
            ReferenceGeometry: The computed reference geometry (sphere or plane).
        """

    def _restore_launch_phase(
        self,
        rays: RealRays,
        opd: BEArrayT,
        wavelength: float,
        reference_rays: RealRays,
    ) -> BEArrayT:
        """Restore the incident phase across the ray launch plane.

        For an object at infinity, an angle field and the paraxial and real image-height
        fields (which solve for the angle that reaches their image height) launch their
        rays on a common object-space plane with a common starting optical path, which
        holds their phase equal across that plane. For an oblique beam the
        constant-phase surfaces are tilted with respect to the launch plane, so the
        incident relative eikonal ``n * (u . r)`` is restored here. A finite object
        launches from its point, and needs no correction.

        The generated positions and directions are retained before propagation or
        surface interaction, so the phase follows the active ray aimer without
        reconstructing its launch geometry. The result is weighted by the object-space
        refractive index so that it is an optical path length, matching ``rays.opd``.

        Args:
            rays: Traced rays whose launch phase is restored.
            opd: Optical path array to correct.
            wavelength (float): Wavelength used to evaluate the object-space
                refractive index, matching the wavelength being analyzed.
            reference_rays: Rays whose launch state defines zero relative phase.

        Returns:
            ndarray: The OPD array with tilt correction applied.
        """
        if not isinstance(self.optic.fields.field_definition, _COLLIMATED_FIELDS):
            return opd

        if not self.optic.object_surface.is_infinite:
            return opd

        launch = rays._launch_state
        reference = reference_rays._launch_state
        if launch is None or reference is None:
            raise ValueError("Wavefront analysis requires retained ray launch state.")

        x_ref = reference.x[0]
        y_ref = reference.y[0]
        z_ref = reference.z[0]
        n_object = self._launch_refractive_index(wavelength)
        incident_phase = n_object * (
            launch.L * (launch.x - x_ref)
            + launch.M * (launch.y - y_ref)
            + launch.N * (launch.z - z_ref)
        )
        return opd + incident_phase

    def _launch_refractive_index(self, wavelength: float) -> BEArrayT:
        """Return the index of the medium from launch to the first traced step."""
        definition_optic = getattr(self.optic, "base_optic", self.optic)
        if definition_optic is self.optic:
            material = self.optic.object_surface.material_post
        else:
            first_step = self.optic.surfaces[0]
            if first_step.base_surface is definition_optic.object_surface:
                material = first_step.material_post
            else:
                material = first_step.material_pre
        return material.n(wavelength)

    def _generate_chief_launch(
        self, field: tuple[float, float], wavelength: float
    ) -> RealRays:
        """Generate the chief ray and retain its untraced launch state."""
        definition_optic = getattr(self.optic, "base_optic", self.optic)
        return definition_optic.ray_tracer.ray_generator.generate_rays(
            *field,
            Px=0.0,
            Py=0.0,
            wavelength=wavelength,
            retain_launch=True,
        )

    def _opd_image_to_xp(
        self,
        rays: RealRays,
        xc: float,
        yc: float,
        zc: float,
        R: float,
        wavelength: float,
    ) -> BEArrayT:
        """Calculate OPD from image to exit pupil sphere (Legacy helper)."""
        ref = SphericalReference((xc, yc, zc), R)
        return ref.path_length(rays, 1.0)


class ChiefRayStrategy(ReferenceStrategy):
    """Calculates wavefront using the chief ray as the reference."""

    def __init__(self, optic: Optic, distribution: BaseDistribution, **kwargs) -> None:
        super().__init__(optic, distribution, **kwargs)
        # The reference-sphere radius is measured to the exit pupil's
        # real-space 3-D point (image vertex + parity * XPL along the
        # incoming image-space leg). For a straight system this reduces to
        # (0, 0, image_z + XPL), the historical scalar anchor.
        self.exit_pupil_point = optic.paraxial.exit_pupil_point_gcs()
        self._chief_ray = None  # Cache for single field calculation usage

    @property
    def pupil_z(self):
        """Legacy scalar accessor: global z of the 3-D exit-pupil point."""
        return self.exit_pupil_point[2]

    def compute_wavefront_data(
        self, field: tuple[float, float], wavelength: float
    ) -> WavefrontData:
        """Computes wavefront data using the chief ray reference method.

        Args:
            field (tuple[float, float]): The field coordinates to analyze.
            wavelength (float): The wavelength to use for the analysis.

        Returns:
            WavefrontData: A data object containing the results.
        """
        self.n_image = self.optic.surfaces.n(wavelength)[-1]

        # 1. Trace chief ray and determine reference sphere
        self._chief_ray = self.optic.trace_generic(
            *field, Px=0.0, Py=0.0, wavelength=wavelength, retain_launch=True
        )
        geometry = self._create_reference_geometry(self._chief_ray)

        # 2. Trace the full grid of rays for the field
        rays = self.optic.trace(
            *field,
            wavelength,
            None,
            self.distribution,
            retain_launch=True,
        )
        intensity = self.optic.surfaces.intensity[-1, :]
        geometry = reference_for_beam(geometry, self._chief_ray, rays, intensity, field)

        # 3. Compute the OPDs with relative paths, so a large common geometric term
        # cancels before the chief and sample OPDs are subtracted.
        opd_img_ref = geometry._relative_path_length(self._chief_ray, self.n_image)
        opd_ref = self._chief_ray.opd - opd_img_ref
        opd_img = geometry.path_length(rays, self.n_image)
        opd = rays.opd - geometry._relative_path_length(rays, self.n_image)

        opd = self._restore_launch_phase(rays, opd, wavelength, self._chief_ray)
        rays._launch_state = None
        self._chief_ray._launch_state = None

        # 4. Normalize OPD and calculate pupil coordinates
        opd_wv = (opd_ref - opd) / (wavelength * 1e-3)
        t = opd_img / self.n_image
        pupil_x = rays.x - t * rays.L
        pupil_y = rays.y - t * rays.M
        pupil_z = rays.z - t * rays.N

        valid_mask = (
            be.isfinite(opd_wv)
            & be.isfinite(pupil_x)
            & be.isfinite(pupil_y)
            & be.isfinite(pupil_z)
            & be.isfinite(intensity)
        )
        if not be.any(valid_mask):
            raise ValueError("No valid ray samples found for chief-ray wavefront.")
        opd_wv = be.where(valid_mask, opd_wv, be.zeros_like(opd_wv))
        pupil_x = be.where(valid_mask, pupil_x, be.zeros_like(pupil_x))
        pupil_y = be.where(valid_mask, pupil_y, be.zeros_like(pupil_y))
        pupil_z = be.where(valid_mask, pupil_z, be.zeros_like(pupil_z))
        intensity = be.where(valid_mask, intensity, be.zeros_like(intensity))

        # 5. Handle polarization data if available
        kwargs = {}
        prt_matrix = getattr(rays, "p", None)
        exit_fields = getattr(rays, "get_exit_fields", None)

        if prt_matrix is not None and exit_fields:
            kwargs["prt_matrix"] = prt_matrix
            kwargs["E_exits"] = exit_fields(self.optic.polarization_state)

        if isinstance(geometry, _BeyondImageSphericalReference):
            data_type = _BeyondImageWavefrontData
        elif isinstance(geometry, TelecentricSphericalReference):
            kwargs.update(unit_ray_directions(rays, valid_mask))
            data_type = _TelecentricWavefrontData
        else:
            data_type = WavefrontData
        return data_type(
            pupil_x=pupil_x,
            pupil_y=pupil_y,
            pupil_z=pupil_z,
            opd=opd_wv,
            intensity=intensity,
            radius=_to_float(geometry.radius),
            reference_center=(
                tuple(_to_float(c) for c in geometry.center)
                if isinstance(geometry, SphericalReference)
                else None
            ),
            **kwargs,
        )

    def _create_reference_geometry(self, rays: RealRays) -> ReferenceGeometry:
        """Creates reference geometry from cached chief ray."""
        x, y, z = rays.x, rays.y, rays.z
        if be.size(x) != 1:
            raise ValueError("Chief ray cannot be determined. It must be traced alone.")

        if self.reference_type == "sphere":
            sphere = self._create_spherical_ref(x, y, z, rays.opd)
            if self._chief_ray is None:
                # Not reached from compute_wavefront_data, which sets the chief ray
                # first. On a new strategy, the legacy wrapper below comes here for
                # the center and radius only, so the side is not chosen.
                return sphere
            direction = rays.L, rays.M, rays.N
            return on_pupil_side(sphere, self.exit_pupil_point, direction)
        elif self.reference_type == "plane":
            return self._create_planar_ref(x, y, z, rays.L, rays.M, rays.N)
        else:
            raise ValueError(f"Unknown reference type: {self.reference_type}")

    def _create_spherical_ref(
        self,
        x: BEArrayT,
        y: BEArrayT,
        z: BEArrayT,
        chief_opd: BEArrayT | None = None,
    ) -> SphericalReference:
        """Create a spherical reference geometry.

        Args:
            x (BEArrayT): The x-coordinate of the reference point.
            y (BEArrayT): The y-coordinate of the reference point.
            z (BEArrayT): The z-coordinate of the reference point.
            chief_opd (BEArrayT, optional): Optical path of the chief ray,
                used only when the exit pupil is at infinity, to place the
                pupil samples.

        Returns:
            SphericalReference: The spherical reference geometry.
        """
        ref = chief_reference_sphere(
            (x, y, z), self.exit_pupil_point, chief_opd, self.n_image
        )
        # Reshape rather than .item() so the center and radius keep their
        # dependence on the system parameters for automatic differentiation.
        center = (x.reshape(()), y.reshape(()), z.reshape(()))
        return type(ref)(center, ref.radius.reshape(()))

    def _calculate_sphere_from_chief_ray(
        self, chief_ray: RealRays
    ) -> tuple[float, float, float, float]:
        """Legacy wrapper for _create_reference_geometry."""
        ref = self._create_reference_geometry(chief_ray)
        if isinstance(ref, SphericalReference):
            return (*(_to_float(c) for c in ref.center), _to_float(ref.radius))
        raise ValueError("Reference geometry is not a sphere.")

    def _create_planar_ref(
        self,
        x: BEArrayT,
        y: BEArrayT,
        z: BEArrayT,
        L: BEArrayT,
        M: BEArrayT,
        N: BEArrayT,
    ) -> PlanarReference:
        """Create a planar reference geometry.

        Args:
            x (BEArrayT): The x-coordinate of the reference point.
            y (BEArrayT): The y-coordinate of the reference point.
            z (BEArrayT): The z-coordinate of the reference point.
            L (BEArrayT): The x-direction cosine of the plane normal.
            M (BEArrayT): The y-direction cosine of the plane normal.
            N (BEArrayT): The z-direction cosine of the plane normal.

        Returns:
            PlanarReference: The planar reference geometry.
        """
        return PlanarReference(
            (x.reshape(()), y.reshape(()), z.reshape(())),
            (L.reshape(()), M.reshape(()), N.reshape(())),
        )


class CentroidStrategy(ReferenceStrategy):
    """Wavefront analysis strategy using a centroid-anchored reference.

    Args:
        optic: The optical system under analysis.
        distribution: The pupil sampling distribution.
        robust_trim_std: Number of standard deviations for optional
            outlier trimming in centroid computation. Set <= 0 to disable.
    """

    def __init__(
        self,
        optic: Optic,
        distribution: BaseDistribution,
        robust_trim_std: float = 3.0,
        **kwargs,
    ) -> None:
        super().__init__(optic, distribution, **kwargs)
        self.robust_trim_std = robust_trim_std

    def compute_wavefront_data(
        self, field: tuple[float, float], wavelength: float
    ) -> WavefrontData:
        """Computes wavefront data using a centroid-anchored reference.

        Args:
            field: Tuple (Hx, Hy) of field coordinates.
            wavelength: Wavelength for the analysis in the system's units.

        Returns:
            WavefrontData: Structured data for the computed wavefront.
        """
        self.n_image = self.optic.surfaces.n(wavelength)[-1]

        # 1. Trace ray bundle to image surface
        reference_ray = self._generate_chief_launch(field, wavelength)
        rays = self.optic.trace(
            *field,
            wavelength,
            None,
            self.distribution,
            retain_launch=True,
        )

        # 2. Restore the relative incident phase in object space
        rays.opd = self._restore_launch_phase(rays, rays.opd, wavelength, reference_ray)
        rays._launch_state = None
        reference_ray._launch_state = None

        # 3. Determine reference geometry
        geometry = self._create_reference_geometry(rays)

        # 4. Compute OPD from image surface to reference geometry
        opd_img = geometry.path_length(rays, self.n_image)
        opd = rays.opd - geometry._relative_path_length(rays, self.n_image)

        # 5. Remove piston by subtracting mean OPD. A ray that does not meet
        # the reference (NaN path, e.g. parallel to a reference plane) is not
        # a sample of the wavefront.
        meets_reference = be.isfinite(opd) & be.isfinite(opd_img)
        valid_mask = (rays.i > 0) & meets_reference
        if be.any(valid_mask):
            mean_opd = be.mean(opd[valid_mask])
        else:
            raise ValueError(
                "No valid rays with non-zero intensity for OPD calculation."
            )
        opd_waves = (mean_opd - opd) / (wavelength * 1e-3)  # wavelength: µm to mm

        # 6. Compute pupil coordinates (intersection with reference sphere/plane)
        t = opd_img / self.n_image
        pupil_x = rays.x - t * rays.L
        pupil_y = rays.y - t * rays.M
        pupil_z = rays.z - t * rays.N

        # Keep one entry per ray, but give the rays that miss the reference
        # zero data and zero intensity, as the chief-ray strategy does, so no
        # NaN reaches the intensity-weighted fits downstream.
        zero = be.zeros_like(opd_waves)
        opd_waves = be.where(meets_reference, opd_waves, zero)
        pupil_x = be.where(meets_reference, pupil_x, zero)
        pupil_y = be.where(meets_reference, pupil_y, zero)
        pupil_z = be.where(meets_reference, pupil_z, zero)
        intensity = be.where(meets_reference, rays.i, be.zeros_like(rays.i))

        # 7. Handle polarization data if available
        kwargs = {}
        prt_matrix = getattr(rays, "p", None)
        exit_fields = getattr(rays, "get_exit_fields", None)

        if prt_matrix is not None and exit_fields:
            kwargs["prt_matrix"] = prt_matrix
            kwargs["E_exits"] = exit_fields(self.optic.polarization_state)

        return WavefrontData(
            pupil_x=pupil_x,
            pupil_y=pupil_y,
            pupil_z=pupil_z,
            opd=opd_waves,
            intensity=intensity,
            radius=_to_float(geometry.radius),
            reference_center=(
                tuple(_to_float(c) for c in geometry.center)
                if isinstance(geometry, SphericalReference)
                else None
            ),
            **kwargs,
        )

    def _points_from_rays(self, rays: RealRays) -> tuple[be.ndarray, be.ndarray]:
        """Convert ray data to 3D wavefront points.

        Args:
            rays: Traced rays at the image surface.

        Returns:
            Tuple[np.ndarray, np.ndarray]: (points, valid_mask)
        """
        valid = (
            be.isfinite(rays.x)
            & be.isfinite(rays.y)
            & be.isfinite(rays.z)
            & be.isfinite(rays.L)
            & be.isfinite(rays.M)
            & be.isfinite(rays.N)
            & be.isfinite(rays.opd)
            & (rays.i != 0)
        )
        if not be.any(valid):
            raise ValueError("No valid ray samples found for best-fit geometry.")

        p = be.stack((rays.x, rays.y, rays.z), axis=1)[valid]
        d = be.stack((rays.L, rays.M, rays.N), axis=1)[valid]
        s = rays.opd[valid] / self.n_image
        pts = p - s[:, None] * d
        return pts, valid

    def _calculate_weights(
        self, rays: RealRays, image_points: be.ndarray, valid_mask: be.ndarray
    ) -> be.ndarray:
        """Calculates weights for centroid or fitting based on ray intensity.

        Args:
            rays (RealRays): The traced rays.
            image_points (be.ndarray): The points on the image surface.
            valid_mask (be.ndarray): Mask of valid rays.

        Returns:
            be.ndarray: The array of weights.
        """
        # Initialize weights
        intensity = rays.i
        weights = intensity[valid_mask]
        weights = be.where(weights < 0.0, 0.0, weights)  # Clamp negatives
        total_weight = be.sum(weights)
        if total_weight == 0:
            weights = be.ones_like(weights)
            total_weight = be.sum(weights)

        # Robust trimming logic
        if self.robust_trim_std and self.robust_trim_std > 0:
            # Centroid for internal trimming calc
            temp_centroid = (
                be.sum(image_points * weights[:, None], axis=0) / total_weight
            )
            distances_img = be.linalg.norm(image_points - temp_centroid, axis=1)
            mean_d = be.mean(distances_img)
            std_d = be.std(distances_img)
            if std_d > 0:
                keep_mask = distances_img <= (mean_d + self.robust_trim_std * std_d)
                if be.sum(keep_mask) >= 4:
                    weights = weights * be.array(keep_mask)

        return weights

    def _create_reference_geometry(self, rays: RealRays) -> ReferenceGeometry:
        """Determine reference geometry using centroid method.

        Args:
            rays (RealRays): The traced rays at the image surface.

        Returns:
            ReferenceGeometry: The determined reference geometry.
        """
        wavefront_points, valid_mask = self._points_from_rays(rays)
        image_points = be.stack((rays.x, rays.y, rays.z), axis=1)[valid_mask]

        weights = self._calculate_weights(rays, image_points, valid_mask)
        total_weight = be.sum(weights)

        centroid = be.sum(image_points * weights[:, None], axis=0) / total_weight

        if self.reference_type == "sphere":
            return self._create_spherical_ref(wavefront_points, centroid, weights)
        elif self.reference_type == "plane":
            return self._create_planar_ref(centroid, rays, valid_mask, weights)
        else:
            raise ValueError(f"Unknown reference type: {self.reference_type}")

    def _create_spherical_ref(
        self, wavefront_points: be.ndarray, centroid: be.ndarray, weights: be.ndarray
    ) -> SphericalReference:
        """Create a spherical reference geometry using centroid and weights.

        Args:
            wavefront_points (be.ndarray): The points on the wavefront.
            centroid (be.ndarray): The centroid of image points.
            weights (be.ndarray): The weights for each point.

        Returns:
            SphericalReference: The spherical reference geometry.
        """
        distances_wf = be.linalg.norm(wavefront_points - centroid, axis=1)
        radius = be.sum(weights * distances_wf) / be.sum(weights)
        return SphericalReference((centroid[0], centroid[1], centroid[2]), radius)

    def _calculate_reference_sphere(
        self, rays: RealRays
    ) -> tuple[float, float, float, float]:
        """Legacy wrapper for _create_reference_geometry."""
        ref = self._create_reference_geometry(rays)
        if isinstance(ref, SphericalReference):
            return (*(_to_float(c) for c in ref.center), _to_float(ref.radius))
        raise ValueError("Reference geometry is not a sphere.")

    def _create_planar_ref(
        self,
        centroid: be.ndarray,
        rays: RealRays,
        valid_mask: be.ndarray,
        weights: be.ndarray,
    ) -> PlanarReference:
        """Create a planar reference geometry using mean direction.

        Args:
            centroid (be.ndarray): The centroid of image points.
            rays (RealRays): The traced rays.
            valid_mask (be.ndarray): Mask of valid rays.
            weights (be.ndarray): The weights for each point.

        Returns:
            PlanarReference: The planar reference geometry.
        """
        L, M, N = rays.L[valid_mask], rays.M[valid_mask], rays.N[valid_mask]
        directions = be.stack((L, M, N), axis=1)
        mean_direction = be.sum(directions * weights[:, None], axis=0) / be.sum(weights)
        norm = be.linalg.norm(mean_direction)
        if norm > 0:
            mean_direction = mean_direction / norm

        return PlanarReference(
            (centroid[0], centroid[1], centroid[2]),
            (mean_direction[0], mean_direction[1], mean_direction[2]),
        )


class BestFitStrategy(CentroidStrategy):
    """Wavefront analysis strategy using a best-fit reference geometry.

    This strategy computes the wavefront error relative to a reference
    that is determined by a least-squares fit to the wavefront points.
    """

    def __init__(self, optic: Optic, distribution: BaseDistribution, **kwargs) -> None:
        super().__init__(optic, distribution, **kwargs)
        self.center = None

    def _create_reference_geometry(self, rays: RealRays) -> ReferenceGeometry:
        """Determine reference geometry using best-fit method.

        Args:
            rays (RealRays): The traced rays at the image surface.

        Returns:
            ReferenceGeometry: The determined reference geometry.
        """
        wavefront_points, _ = self._points_from_rays(rays)

        if wavefront_points.shape[0] < 4:
            raise ValueError("Need at least 4 valid ray samples for best-fit.")

        x = wavefront_points[:, 0]
        y = wavefront_points[:, 1]
        z = wavefront_points[:, 2]

        if self.reference_type == "sphere":
            return self._create_spherical_ref(x, y, z)
        elif self.reference_type == "plane":
            return self._create_planar_ref(wavefront_points)
        else:
            raise ValueError(f"Unknown reference type: {self.reference_type}")

    def _create_spherical_ref(
        self, x: be.ndarray, y: be.ndarray, z: be.ndarray
    ) -> SphericalReference:
        """Create a spherical reference geometry using least-squares fit.

        Args:
            x (be.ndarray): The x-coordinates of wavefront points.
            y (be.ndarray): The y-coordinates of wavefront points.
            z (be.ndarray): The z-coordinates of wavefront points.

        Returns:
            SphericalReference: The best-fit spherical reference geometry.
        """
        # Sphere fit
        A = be.stack([x, y, z, be.ones_like(x)], axis=1)
        b = x**2 + y**2 + z**2
        try:
            c, _, _, _ = be.linalg.lstsq(A, b, rcond=None)
        except be.linalg.LinAlgError as e:
            raise RuntimeError(f"Least-squares sphere fit failed: {e}") from e

        xc = c[0] / 2
        yc = c[1] / 2
        zc = c[2] / 2
        radius = be.sqrt(c[3] + xc**2 + yc**2 + zc**2)
        self.center = (_to_float(xc), _to_float(yc), _to_float(zc))
        return SphericalReference((xc, yc, zc), radius)

    def _create_planar_ref(self, wavefront_points: be.ndarray) -> PlanarReference:
        """Create a planar reference geometry using least-squares fit.

        Args:
            wavefront_points (be.ndarray): The points on the wavefront.

        Returns:
            PlanarReference: The best-fit planar reference geometry.
        """
        # Plane fit: Ax + By + Cz + D = 0
        # Center data
        centroid = be.mean(wavefront_points, axis=0)
        centered_points = wavefront_points - centroid

        # SVD
        u, s, vh = be.linalg.svd(centered_points, full_matrices=False)
        # Normal is the last row of vh (corresponding to smallest singular value)
        normal = vh[-1, :]

        return PlanarReference(
            (centroid[0], centroid[1], centroid[2]),
            (normal[0], normal[1], normal[2]),
        )


STRATEGIES: dict[WavefrontStrategyType, type[ReferenceStrategy]] = {
    "chief_ray": ChiefRayStrategy,
    "centroid_sphere": CentroidStrategy,  # Kept for backward compat
    "centroid": CentroidStrategy,
    "best_fit_sphere": BestFitStrategy,  # Kept for backward compat
    "best_fit": BestFitStrategy,
}


# Backward compatibility aliases
CentroidReferenceSphereStrategy = CentroidStrategy
BestFitSphereStrategy = BestFitStrategy


def create_strategy(
    strategy_name: WavefrontStrategyType,
    optic: Optic,
    distribution: BaseDistribution,
    reference_type: ReferenceType = "sphere",
    **kwargs,
) -> ReferenceStrategy:
    """Factory function to create a wavefront calculation strategy.

    Args:
        strategy_name (str): The name of the strategy ("chief_ray", "centroid",
            "best_fit").
        optic (Optic): The optical system.
        distribution (Distribution): The pupil sampling distribution.
        reference_type (str): "sphere" or "plane".
        **kwargs: Options of the strategy: `robust_trim_std` for "centroid" and
            "best_fit". Any other name is ignored with a `UserWarning`.

    Returns:
        ReferenceStrategy: An instance of the requested strategy.

    Raises:
        ValueError: If the strategy_name is unknown.
    """
    strategy_class = STRATEGIES.get(strategy_name)

    if strategy_class:
        if kwargs:
            warn_unknown_options(strategy_name, strategy_class, kwargs)
        return strategy_class(
            optic, distribution, reference_type=reference_type, **kwargs
        )
    else:
        raise ValueError(f"Unknown wavefront strategy: {strategy_name}")
