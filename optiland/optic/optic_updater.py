"""Optic Updater Module

This module contains the OpticModifier class, which is responsible for updating the
optical system properties, such as the surface radii of curvature, thicknesses,
materials, conic constants, polarization, etc.

Kramer Harrison, 2024
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland._suggest import options_hint
from optiland.apodization import BaseApodization
from optiland.geometries import PlaneGrating, StandardGeometry, StandardGratingGeometry
from optiland.materials import IdealMaterial
from optiland.materials.model_material import ModelMaterial
from optiland.optic._link_scaling import scale_link_lengths
from optiland.surfaces.factories.geometry_configs import descriptor_for_type

if TYPE_CHECKING:
    from optiland._types import BEArray, ScalarOrArray
    from optiland.materials.base import BaseMaterial
    from optiland.rays import PolarizationState


def _scalar_keeping_grad(value: ScalarOrArray) -> float | BEArray:
    """Convert ``value`` to a float, except for a torch tensor on the torch backend.

    On the torch backend, a torch tensor is returned as a 0-d tensor that stays in
    the autograd graph, so that the gradient of an optimization variable reaches
    the material that is built from it. On the NumPy backend, and for every other
    input, the value is converted with ``float()``, as before.

    Args:
        value: A number, a 0-d array or a size-1 torch tensor.

    Returns:
        The value as a float, or as a 0-d tensor when the input is a tensor on the
        torch backend.

    Raises:
        RuntimeError: On the torch backend, if a tensor with more than one element
            is given (the reshape to 0-d fails).
        TypeError: For any other input that ``float()`` rejects, exactly as before
            (for example an array with more than one element).
    """
    if be.get_backend() == "torch" and be.is_torch_tensor(value):
        return be.reshape(value, ())
    return float(value)


class OpticUpdater:
    """Class to update or modify an optical system

    This class is responsible for updating the optical system properties, such as
    the surface radii of curvature, thicknesses, materials, conic constants,
    polarization, etc.

    Args:
        optic (Optic): The optical system to be modified.
    """

    def __init__(self, optic):
        self.optic = optic

    def set_radius(self, value, surface_number):
        """Set the radius of curvature of a surface.

        Args:
            value (float): The new radius of curvature.
            surface_number (int): The index of the surface to modify.

        """
        surface = self.optic.surfaces[surface_number]
        try:
            surface.geometry.set_radius(value)
        except AttributeError:
            cs = surface.geometry.cs
            if isinstance(surface.geometry, PlaneGrating):
                # A flat grating keeps its grating parameters when it becomes
                # curved.
                geometry = surface.geometry
                surface.geometry = StandardGratingGeometry(
                    cs,
                    value,
                    geometry.grating_order,
                    geometry.grating_period,
                    geometry.groove_orientation_angle,
                )
            else:
                # Plane geometry does not support set_radius; replace with
                # StandardGeometry
                surface.geometry = StandardGeometry(cs, radius=value, conic=0)

    def set_conic(self, value, surface_number):
        """Set the conic constant of a surface.

        Args:
            value (float): The new conic constant.
            surface_number (int): The index of the surface to modify.

        """
        surface = self.optic.surfaces[surface_number]
        surface.geometry.set_conic(value)

    def set_thickness(self, value, surface_number):
        """Set the thickness of a surface.

        Args:
            value (float): The new thickness value to set for the space
                following the specified surface.
            surface_number (int): The index of the surface *before* the
                thickness to be modified.

        """
        from optiland.paraxial_path import require_global_z_geometry

        if surface_number == 0:
            # First surface thickness sets the object distance.
            # We treat this specially to avoid issues with infinite values.
            self.optic.surfaces[0].thickness = value
            self.optic.surfaces[0].geometry.cs.z = be.array(-value)
            # No need to shift other surfaces as they are relative to S1 at z=0
            return

        # Rebuilding downstream cs.z from cumulative thicknesses only holds while
        # the beam runs along global +z. Surface 0 returned above, moving nothing.
        require_global_z_geometry(self.optic.surfaces, "set_thickness")

        # Source of truth for downstream positions is each surface's `.thickness`
        # attribute. Update the requested one first, then rebuild every cs.z
        # downstream from those thickness values (rather than incrementally
        # mutating cs.z). This keeps every current-iteration thickness tensor
        # in the autograd graph — the prior incremental form needed `detach()`
        # to drop stale graphs from earlier iterations, but that also severed
        # in-iteration grad paths when multiple thickness variables were
        # updated sequentially (only the last one kept its gradient). See #569.
        surfaces = self.optic.surfaces
        n = len(surfaces)
        if surface_number < n:
            surfaces[surface_number].thickness = value

        # Surface 1 anchored at z=0; cs.z[k] = sum of upstream thicknesses.
        if n >= 2:
            z = be.array(0.0)
            surfaces[1].geometry.cs.z = be.array(z)
            for k in range(2, n):
                t_prev = surfaces[k - 1].thickness
                z = z + (t_prev if hasattr(t_prev, "detach") else be.array(t_prev))
                surfaces[k].geometry.cs.z = be.array(z)

    def _read_dpgf(self, material, surface_number: int) -> float:
        """
        Read dPgF value from a material instance.
        """
        if hasattr(material, "dPgf"):
            return float(material.dPgf)  # type: ignore[attr-defined]
        if hasattr(material, "dPgF"):
            dpgf_attr = material.dPgF  # type: ignore[attr-defined]
            if callable(dpgf_attr):
                dpgf_value = dpgf_attr()
                if hasattr(dpgf_value, "item"):
                    return float(dpgf_value.item())  # type: ignore[attr-defined]
                return float(dpgf_value)  # type: ignore[arg-type]
            return float(dpgf_attr)
        return float(self.optic.surfaces.dPgF()[surface_number])

    def _get_material_params(self, surface_number: int) -> dict[str, float | None]:
        """
        Get current material parameters for a surface.

        This intentionally reads from the current optic state every call so optimization
        iterations always update from the latest material state.

        Returns:
            dict[str, float | None]: A dictionary containing the material parameters:
                - "nd": Refractive index at d-line (0.5875618 micrometers).
                - "vd": Abbe number.
                - "dPgF": deviation of the g–F partial dispersion from the
                normal-glass line.
                - "P_ref": Optional reference partial dispersion at lambda_ref.
                - "lambda_ref": The optional wavelength corresponding to P_ref in um.
        """
        material = self.optic.surfaces[surface_number].material_post

        lambda_ref: float | None

        try:
            primary_wavelength = float(self.optic.primary_wavelength)
        except ValueError:
            # lambda_ref only matters for the infrared anchor. Without a primary
            # wavelength (for example while assembling a prescription) the model
            # glass uses the visible route, so leave both anchors unset.
            lambda_ref = None
        else:
            # If the primary wavelength is above the maximum visible wavelength, we use
            # the Infrared Routing. lambda_ref is set to 1.55 micrometers which is
            # wavelength used to train the infrared regression matrix. Otherwise, we use
            # the Visible Routing and lambda_ref is set to None.
            lambda_ref = (
                ModelMaterial.IR_REF_WTH
                if primary_wavelength > ModelMaterial.MAX_VISIBLE_WTH
                else None
            )

        # Branch for ModelMaterial which has explicit nd, vd, dPgF attributes
        if isinstance(material, ModelMaterial):
            nd = _scalar_keeping_grad(material.nd)
            vd = _scalar_keeping_grad(material.vd)
            dpgf = self._read_dpgf(material, surface_number)

            if material.p_ref is not None:
                P_ref = material.p_ref
                lambda_ref = (
                    material.lambda_ref
                    if material.lambda_ref is not None
                    else ModelMaterial.IR_REF_WTH
                )
            elif lambda_ref is None:
                P_ref = None
            else:
                P_ref = float(material.P_ref(wavelength=lambda_ref))

        elif isinstance(material, IdealMaterial):
            nd = float(be.to_numpy(material.index).item())
            vd = None
            dpgf = None
            P_ref = None
            lambda_ref = None

        else:  # Fallback to reading from optic if material is not ModelMaterial
            nd = float(self.optic.surfaces.n(wavelength=0.5875618)[surface_number])
            vd = float(self.optic.surfaces.abbe()[surface_number])
            dpgf = float(self.optic.surfaces.dPgF()[surface_number])
            P_ref = (
                None
                if lambda_ref is None
                else float(be.to_numpy(material.P_ref(wavelength=lambda_ref)).item())
            )

        return {
            "nd": nd,
            "vd": vd,
            "dPgF": dpgf,
            "P_ref": P_ref,
            "lambda_ref": lambda_ref,
        }

    def set_index(
        self, value: float, surface_number: int, wavelength: float | None = None
    ) -> None:
        """Set the refractive index of a surface.

        With ``wavelength=None`` (the default) the surface's post-material is
        replaced by a ``ModelMaterial`` anchored at the d-line (0.5875618 um),
        so the index varies with wavelength according to the material's fitted
        dispersion, within the model's fit error. The conversion needs an Abbe
        number: an ``IdealMaterial`` cannot become a ``ModelMaterial``, so such
        a surface keeps a constant index even on this path.

        Passing ``wavelength`` restores the previous behavior and replaces the
        post-material with an ``IdealMaterial`` holding a constant index at all
        wavelengths. The value is only used to select that branch; it is not
        evaluated as a wavelength, so ``value`` is the index everywhere.

        Args:
            value (float): The new refractive index (dimensionless).
            surface_number (int): The index of the surface whose *post-material*
                (material after the surface) will be updated. This also updates
                the *pre-material* of the subsequent surface.
            wavelength (float | None): Selects the constant-index
                (``IdealMaterial``) path when not None; ignored otherwise.
                Defaults to None.

        See Also:
            ``ModelMaterial`` and these example notebooks:
            ``docs/examples/Tutorial_3g_Model_Glass_Nd_Vd_Optimization.ipynb``,
            ``docs/references/IR_Routing.ipynb``,
            ``docs/references/Visible_Routing.ipynb``.
        """
        params = self._get_material_params(surface_number)
        # IdealMaterial can not be converted to ModelMaterial
        if wavelength is None and params["vd"] is not None:
            new_material = ModelMaterial(
                nd=_scalar_keeping_grad(value),
                vd=params["vd"],
                dPgF=params["dPgF"],
                P_ref=params.get("P_ref", None),
                lambda_ref=params.get("lambda_ref", None),
            )
            self.set_material(new_material, surface_number)
            return
        else:
            new_material = IdealMaterial(n=_scalar_keeping_grad(value))
            self.set_material(new_material, surface_number)

    def set_abbe(self, value: float, surface_number: int) -> None:
        """Set the Abbe number (Vd) of a surface by updating its material.

        Args:
            value (float): The new Abbe number value.
            surface_number (int): The index of the surface whose *post-material*
                (material after the surface) will be updated. This also updates
                the *pre-material* of the subsequent surface.

        """
        params = self._get_material_params(surface_number)

        if params["vd"] is None:
            raise ValueError(
                f"Surface {surface_number} does not have a defined vd to update. "
                "Ensure the material is not an IdealMaterial first."
            )

        new_material = ModelMaterial(
            nd=params["nd"],
            vd=_scalar_keeping_grad(value),
            dPgF=params["dPgF"],
            P_ref=params.get("P_ref", None),
            lambda_ref=params.get("lambda_ref", None),
        )
        self.set_material(new_material, surface_number)

    def set_material(self, material: BaseMaterial, surface_number: int) -> None:
        """Set the material of a surface.

        Args:
            value (BaseMaterial): The new material.
            surface_number (int): The material of the surface whose *post-material*
                (material after the surface) will be updated. This also updates
                the *pre-material* of the subsequent surface.

        """
        surface = self.optic.surfaces[surface_number]
        surface.material_post = material

    def set_norm_radius(self, value, surface_number, is_fixed=True):
        """Set the normalization radius on a surface.

        Args:
            value (float): The new value for the normalization radius.
            surface_number (int): The index of the surface to modify.
            is_fixed (bool, optional): Whether to lock the normalization radius
                from automatic paraxial updates. Defaults to True.
        """
        surface = self.optic.surfaces[surface_number]
        if hasattr(surface.geometry, "norm_radius"):
            surface.geometry.norm_radius = value
            surface.geometry.normalization_mode = "manual" if is_fixed else "auto"
        else:
            # This error is useful for debugging if used on an incorrect surface type
            raise AttributeError(
                f"Surface {surface_number} with geometry type "
                f"'{surface.geometry.__class__.__name__}' has no "
                "'norm_radius' attribute."
            )

    def set_asphere_coeff(self, value, surface_number, aspher_coeff_idx):
        """Set the asphere coefficient on a surface

        Args:
            value (float): The new value for the aspheric coefficient.
            surface_number (int): The index of the surface to modify.
            aspher_coeff_idx (int): The index of the aspheric coefficient
                within the surface's coefficient list to set.

        """
        surface = self.optic.surfaces[surface_number]
        surface.geometry.coefficients[aspher_coeff_idx] = value

    def set_polarization(self, polarization: PolarizationState | str):
        """Set the polarization state of the optic.

        Args:
            polarization (PolarizationState or str): The polarization
                state to set. Can be a `PolarizationState` object or the string
                'ignore'.

        """
        if isinstance(polarization, str) and polarization != "ignore":
            raise ValueError(
                f"Invalid polarization state, got {polarization!r}. Pass a "
                "PolarizationState instance, or the string 'ignore' to "
                "disable polarization ray tracing.",
            )
        self.optic.polarization = polarization

    def scale_system(self, scale_factor):
        """Scales the optical system by a given scale factor.

        Decenters, semi-apertures and focal lengths are scaled too. Field values
        and phase profiles are not.

        Lengths held by links to this lens (radius and thickness pickup
        offsets, ray height solve targets) are scaled too, chief ray height
        targets only with angle fields because field values are not scaled. A
        nonzero offset of a pickup by attribute path has an unknown unit: it is
        kept, with a warning.

        Args:
            scale_factor (float): The factor by which to scale all relevant
                system dimensions (radii, thicknesses, EPD, physical apertures).

        Raises:
            UnsupportedParaxialGeometryError: If the beam path is folded off
                global +z (or entered along another direction), before any
                value is read or any geometry is touched. Scaling rebuilds
                positions from cumulative thicknesses along global z, which
                would move folded surfaces off their physical legs; guarding
                only inside ``set_thickness`` would leave the system
                partially scaled.
        """
        from optiland.paraxial_path import require_global_z_geometry

        # Preflight-atomic: reject before reading thicknesses (which walk
        # the unfolded path) and before the first geometry.scale() call, so
        # a rejected system is left exactly as it was.
        require_global_z_geometry(self.optic.surfaces, "scale_system")

        scale_link_lengths(self.optic, scale_factor)

        num_surfaces = self.optic.surfaces.num_surfaces
        thicknesses = [
            self.optic.surfaces.get_thickness(surf_idx)[0]
            for surf_idx in range(num_surfaces - 1)
        ]

        # Scale radii, geometries, and thicknesses
        for surf_idx in range(num_surfaces):
            surface = self.optic.surfaces[surf_idx]
            surface.geometry.scale(scale_factor)
            surface.interaction_model.scale(scale_factor)
            # z follows from the thicknesses, so only the decenters are scaled.
            cs = surface.geometry.cs
            cs.x = cs.x * scale_factor
            cs.y = cs.y * scale_factor
            # A derived semi-aperture stays derived, for the next paraxial update.
            r_max = surface.semi_aperture
            if surface.semi_aperture_is_derived:
                surface.set_derived_semi_aperture(r_max * scale_factor)
            elif r_max is not None:
                surface.set_semi_aperture(r_max * scale_factor)
            if surface.mirror_thickness is not None:
                surface.mirror_thickness *= scale_factor

            if surf_idx != num_surfaces - 1 and not be.isinf(thicknesses[surf_idx]):
                self.set_thickness(thicknesses[surf_idx] * scale_factor, surf_idx)

        # Scale aperture if the aperture type supports scaling
        if self.optic.aperture and self.optic.aperture.is_scalable:
            self.optic.aperture = self.optic.aperture.scale(scale_factor)

        # Scale physical apertures
        for surface in self.optic.surfaces:
            if surface.aperture is not None:
                surface.aperture.scale(scale_factor)

    def update_paraxial(self):
        """Update the semi-aperture of all surfaces based on paraxial marginal
        and chief ray heights. Also updates normalization radii for relevant
        surface types.
        """
        ya, _ = self.optic.paraxial.marginal_ray()
        yb, _ = self.optic.paraxial.chief_ray()
        ya = be.abs(be.ravel(ya))
        yb = be.abs(be.ravel(yb))

        # Semi-apertures (and the normalization radii derived from them) live in the
        # surface's own plane, where a tilted surface sees the beam spread over
        # 1 / cos(tilt) of the paraxial height.
        obliquity = self.optic.surfaces.obliquity
        for k, surface in enumerate(self.optic.surfaces):
            if surface.semi_aperture is None or surface.semi_aperture_is_derived:
                r_max = (ya[k] + yb[k]) / obliquity[k]
                if surface.aperture is not None:
                    extent_max = be.max(be.abs(be.array(surface.aperture.extent)))
                    if be.isfinite(be.array(extent_max)):
                        r_max = be.max(be.array([r_max, extent_max]))

                surface.set_derived_semi_aperture(r_max)
            self.update_normalization(surface)

    def update_normalization(self, surface) -> None:
        """Update the normalization radius/factors of a given non-spherical surface.

        Args:
            surface (Surface): The surface whose normalization factors are to be
                updated.
        """
        # Skip updating normalization when the normalization radius is a variable
        if getattr(surface, "is_norm_radius_variable", False):
            return

        # Delegate updating normalization directly to the geometry
        surface.geometry.update_normalization(surface.semi_aperture)

    def update(self) -> None:
        """Update the optical system by applying all defined pickups and solves.
        If certain surface types requiring paraxial updates are present,
        `update_paraxial()` is also called.
        """
        self.optic.pickups.apply()
        self.optic.solves.apply()

        if any(
            surface.surface_type
            and descriptor_for_type(surface.surface_type).normalized
            for surface in self.optic.surfaces
        ):
            self.update_paraxial()

    def image_solve(self):
        """Adjusts the position of the image surface (last surface) such that
        the paraxial marginal ray crosses the optical axis at this new location.
        This effectively sets the paraxial focus.

        Raises:
            UnsupportedParaxialGeometryError: If the system's unfolded axial
                coordinate is not global z (folded or off-axis-entered
                systems), before any surface is mutated -- the focus offset
                is an unfolded axial distance and writing it into ``cs.z``
                would move the image plane off its physical leg.
        """
        from optiland.paraxial_path import require_global_z_geometry

        # Guard before any computation touches geometry: no partial mutation.
        require_global_z_geometry(self.optic.surfaces, "image_solve")

        ya, ua = self.optic.paraxial.marginal_ray()
        # Moving the image surface slides it along the last gap, so the height
        # changes at the gap's slope ua[-2]. ua[-1] is the slope after
        # refraction into the image surface's own material, which differs
        # whenever that material is not the medium of the last gap.
        offset = float(ya[-1, 0] / ua[-2, 0])
        surfaces = self.optic.surfaces
        old_z = float(surfaces[-1].geometry.cs.z)
        surfaces[-1].geometry.cs.z = be.array(old_z - offset)
        surfaces[-2].thickness = float(surfaces[-1].geometry.cs.z) - float(
            surfaces[-2].geometry.cs.z
        )

    def flip(self):
        """Flips the optical system, reversing the order of surfaces (excluding
        object and image planes), their geometries, and materials. Pickups and
        solves referencing surface indices are updated accordingly; thickness
        pickups follow gap order.
        The new first optical surface (originally the last) is placed at z=0.0.
        """
        if self.optic.surfaces.num_surfaces < 3:
            raise ValueError(
                f"Cannot flip a system with "
                f"{self.optic.surfaces.num_surfaces} surface(s): at least 3 "
                "are required (object, one optical surface, image). Add the "
                "missing surfaces with lens.add_surface(...) first."
            )

        # 1. Call SurfaceGroup.flip()
        self.optic.surfaces.flip()

        # 2. Define remapping function for indices
        num_surfaces = self.optic.surfaces.num_surfaces

        def remap_index_func(old_idx):  # pragma: no cover
            if old_idx == 0 or old_idx == num_surfaces - 1:  # Object or Image surface
                return old_idx
            if 1 <= old_idx <= num_surfaces - 2:
                return num_surfaces - 1 - old_idx
            return old_idx  # Should not happen if indices are valid

        def remap_gap_func(old_idx):
            # The gap after surface k moves to n-2-k (SurfaceGroup.flip); object
            # distance (0) and the gaps from n-2 on stay.
            if 1 <= old_idx <= num_surfaces - 3:
                return num_surfaces - 2 - old_idx
            return old_idx

        # 3. Handle Pickups
        if self.optic.pickups and len(self.optic.pickups.pickups) > 0:
            self._remap_pickup_indices(remap_index_func, remap_gap_func)

        # 4. Handle Solves
        if (
            hasattr(self.optic, "solves")
            and self.optic.solves
            and hasattr(self.optic.solves, "solves")
            and len(self.optic.solves.solves) > 0
        ):
            self.optic.solves.remap_surface_indices(remap_index_func)

        # 5. Update Optic instance
        self.update()

    def _remap_pickup_indices(self, remap_index_func, remap_gap_func):
        """Remaps the source and target indices of all pickups after a flip.

        A thickness pickup refers to the gap after its surface, so it is
        remapped with ``remap_gap_func``; every other pickup is remapped with
        ``remap_index_func``.

        Args:
            remap_index_func (callable): Maps an old surface index to the new one.
            remap_gap_func (callable): Maps an old gap index to the new one.
        """
        for pickup in self.optic.pickups.pickups:
            if pickup.attr_type == "thickness":
                func = remap_gap_func
            else:
                func = remap_index_func
            pickup.source_surface_idx = func(pickup.source_surface_idx)
            pickup.target_surface_idx = func(pickup.target_surface_idx)

    def set_apodization(
        self, apodization: BaseApodization | str | dict = None, **kwargs
    ):
        """Sets the apodization for the optical system.

        This method supports setting the apodization in multiple ways:

        1. By providing an instance of a `BaseApodization` subclass.
        2. By providing a string identifier (e.g., "GaussianApodization")
           and keyword arguments for its parameters.
        3. By providing a dictionary that can be passed to `from_dict`.
        4. By passing `None` to remove any existing apodization.

        Args:
            apodization (BaseApodization | str | dict, optional): The
                apodization to apply. Defaults to None.
            **kwargs: Additional keyword arguments used to initialize the
                apodization class when `apodization` is a string.

        Raises:
            TypeError: If the provided `apodization` is not a supported type.
            ValueError: If the string identifier is not found in the registry.
        """
        if apodization is None:
            self.optic.apodization = None
        elif isinstance(apodization, BaseApodization):
            self.optic.apodization = apodization
        elif isinstance(apodization, str):
            if apodization in BaseApodization._registry:
                apodization_class = BaseApodization._registry[apodization]
                self.optic.apodization = apodization_class(**kwargs)
            else:
                raise ValueError(
                    f"Unknown apodization type, got {apodization!r}."
                    f"{options_hint(apodization, BaseApodization._registry)}"
                )
        elif isinstance(apodization, dict):
            self.optic.apodization = BaseApodization.from_dict(apodization)
        else:
            raise TypeError(
                "apodization must be a string, a dict, a BaseApodization "
                "instance, or None."
            )
