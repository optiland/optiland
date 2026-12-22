"""Surface CRUD and geometry service for the Optiland GUI.

Handles all surface-related operations: reading/writing surface data for the
Lens Data Editor, adding/removing surfaces, changing surface types, and
extracting/applying extra geometry parameters from the surface properties box.
"""

from __future__ import annotations

import ast
import logging

import optiland.backend as be
from optiland.geometries.biconic import BiconicGeometry
from optiland.materials import IdealMaterial
from optiland.materials import Material as OptilandMaterial
from optiland.physical_apertures import RadialAperture
from optiland.physical_apertures.radial import configure_aperture
from optiland.surfaces.factories.geometry_descriptors import (
    _set_biconic_radius_x as set_biconic_radius_x,
)
from optiland.surfaces.factories.geometry_factory import (
    GeometryFactory,
    config_registry,
)
from optiland_gui.services.materials_model import GlassKind, GlassRef

logger = logging.getLogger(__name__)


class SurfaceService:
    """Manages surface CRUD, type conversions, and geometry parameter I/O.

    This service encapsulates every operation that reads or modifies individual
    surfaces in the active :class:`~optiland.optic.Optic` instance.

    Args:
        connector: The :class:`~optiland_gui.optiland_connector.OptilandConnector`
            instance that owns this service.
    """

    AVAILABLE_SURFACE_TYPES: list[str] = [
        "standard",
        "paraxial",
        "biconic",
        "chebyshev",
        "even_asphere",
        "odd_asphere",
        "polynomial",
        "toroidal",
        "zernike",
    ]

    # Map for EXTRA parameters that appear ONLY in the properties box.
    EXTRA_PARAM_MAP: dict[str, dict[str, str]] = {
        "BiconicGeometry": {
            "Radius X": "Rx",
            "Conic X": "kx",
        },
        "ChebyshevPolynomialGeometry": {
            "Coefficients": "c",
            "Norm X": "norm_x",
            "Norm Y": "norm_y",
        },
        "EvenAsphere": {"Coefficients": "c"},
        "OddAsphere": {"Coefficients": "c"},
        "PolynomialGeometry": {"Coefficients": "c"},
        "ToroidalGeometry": {
            "Radius of Rotation (XZ)": "R_rot",
            "Coefficients YZ": "coeffs_poly_y",
        },
        "ZernikePolynomialGeometry": {
            "Coefficients": "c",
            "Normalization Radius": "norm_radius",
        },
    }

    def __init__(self, connector: object) -> None:
        self._connector = connector

    # ------------------------------------------------------------------
    # Column header helpers
    # ------------------------------------------------------------------

    def get_column_headers(self, row: int = -1) -> list[str]:
        """Return column headers, dynamically adjusted for the selected row.

        Args:
            row: LDE row index. Pass ``-1`` (default) for the generic headers.

        Returns:
            A list of seven header strings corresponding to the LDE columns.
        """
        # Column index constants are accessed through the connector for
        # backward compatibility.
        c = self._connector
        headers = [
            "Type",
            "Comment",
            "Radius",
            "Thickness",
            "Material",
            "Conic",
            "Semi-Diameter",
        ]
        if not (0 <= row < self.get_surface_count()):
            return headers

        surface = self._connector._optic.surfaces.surfaces[row]
        if surface.surface_type == "paraxial":
            headers[c.COL_RADIUS] = "Focal Length"
            headers[c.COL_CONIC] = "N/A"
        elif surface.surface_type == "toroidal":
            headers[c.COL_RADIUS] = "Radius YZ"
            headers[c.COL_CONIC] = "Conic YZ"
        elif surface.surface_type == "biconic":
            headers[c.COL_RADIUS] = "Radius Y"
            headers[c.COL_CONIC] = "Conic Y"
        return headers

    # ------------------------------------------------------------------
    # Surface count / type queries
    # ------------------------------------------------------------------

    def get_surface_count(self) -> int:
        """Return the number of surfaces in the active optic.

        Returns:
            The surface count, or ``0`` if no optic is available.
        """
        optic = self._connector._optic
        return optic.surfaces.num_surfaces if optic and optic.surfaces else 0

    def get_geometry_types(self) -> list[str]:
        """Return all geometry type keys registered with :class:`GeometryFactory`.

        Queries ``config_registry`` from the geometry factory module so that
        newly-added geometry types are discovered automatically without
        updating any hard-coded list.

        Returns:
            A sorted list of geometry type identifier strings.
        """
        return sorted(config_registry.keys())

    def get_available_surface_types(self) -> list[str]:
        """Return the list of surface type strings the GUI supports.

        Delegates to :meth:`get_geometry_types` so the dropdown is always
        in sync with what :class:`GeometryFactory` can create.

        Returns:
            A list of surface type identifier strings.
        """
        return self.get_geometry_types()

    def get_surface_type_info(self, row: int) -> dict:
        """Return display metadata for a surface row.

        Args:
            row: LDE row index (0-based).

        Returns:
            A dict with keys ``display_text`` (str), ``is_changeable`` (bool),
            and optionally ``has_extra_params`` (bool).
        """
        if not (0 <= row < self.get_surface_count()):
            return {"display_text": "Error", "is_changeable": False}
        self._ensure_types()
        surface = self._connector._optic.surfaces.surfaces[row]
        if row == 0:
            return {"display_text": "Object", "is_changeable": False}
        if row == self.get_surface_count() - 1:
            return {"display_text": "Image", "is_changeable": False}
        base_type = surface.surface_type or "Standard"
        display_text = (
            f"Stop ({base_type.title()})" if surface.is_stop else base_type.title()
        )
        has_extra_params = bool(self.get_surface_geometry_params(row))
        return {
            "display_text": display_text,
            "is_changeable": True,
            "has_extra_params": has_extra_params,
        }

    # ------------------------------------------------------------------
    # Read helpers (private)
    # ------------------------------------------------------------------

    def _get_safe_primary_wavelength_value(self) -> float:
        """Return the primary wavelength in micrometres, adding one if absent.

        Returns:
            The primary wavelength value in micrometres.
        """
        optic = self._connector._optic
        default = self._connector.DEFAULT_WAVELENGTH_UM
        if optic.wavelengths.num_wavelengths > 0:
            primary_idx = optic.wavelengths.primary_index
            if primary_idx is not None:
                try:
                    return optic.wavelengths.wavelengths[primary_idx].value
                except IndexError:
                    pass
            optic.wavelengths.wavelengths[0].is_primary = True
            return optic.wavelengths.wavelengths[0].value
        optic.wavelengths.add(default, is_primary=True, unit="um")
        optic.updater.update()
        return default

    def _get_material_data(self, surface: object) -> str:
        """Return the material label for *surface*.

        Args:
            surface: A surface object from the surface group.

        Returns:
            A human-readable material string.
        """
        if surface.interaction_model.is_reflective:
            return "Mirror"
        mat = surface.material_post
        if isinstance(mat, IdealMaterial):
            n = mat.n(self._get_safe_primary_wavelength_value())
            return "Air" if be.isclose(n, 1.0) else f"Ideal n={n:.4f}"
        return mat.name if isinstance(mat, OptilandMaterial) else "Unknown"

    def _get_semi_diameter_data(self, surface: object) -> str:
        """Return the semi-diameter label for *surface*.

        Args:
            surface: A surface object from the surface group.

        Returns:
            A formatted semi-diameter string, or ``"Auto"``.
        """
        if isinstance(surface.aperture, RadialAperture):
            return f"{float(surface.aperture.r_max):.4f}"
        if surface.semi_aperture is not None:
            return f"{float(surface.semi_aperture):.4f}"
        return "Auto"

    def _get_dynamic_radius_data(self, surface: object) -> str:
        """Return the radius-column value for *surface*, respecting surface type.

        Args:
            surface: A surface object from the surface group.

        Returns:
            A formatted radius string, or ``"inf"``.
        """
        geo = surface.geometry
        val = float("inf")
        if surface.surface_type == "paraxial":
            val = float(be.to_numpy(self._focal_length(surface)))
        elif surface.surface_type == "toroidal":
            val = getattr(geo, "R_yz", val)
        elif surface.surface_type == "biconic":
            val = getattr(geo, "Ry", val)
        else:
            val = getattr(geo, "radius", val)
        return "inf" if val == float("inf") else f"{val:.4f}"

    def _get_dynamic_conic_data(self, surface: object) -> str:
        """Return the conic-column value for *surface*, respecting surface type.

        Args:
            surface: A surface object from the surface group.

        Returns:
            A formatted conic string, or ``"N/A"`` for paraxial surfaces.
        """
        if surface.surface_type == "paraxial":
            return "N/A"
        geo = surface.geometry
        val = 0.0
        if surface.surface_type == "toroidal":
            val = getattr(geo, "k_yz", val)
        elif surface.surface_type == "biconic":
            val = getattr(geo, "ky", val)
        elif hasattr(geo, "k"):
            val = geo.k
        return f"{val:.4f}"

    def _get_thickness_data(self, surface: object) -> str:
        """Return the thickness for *surface*.

        Args:
            surface: A surface object from the surface group.

        Returns:
            A formatted thickness string, or ``"N/A"``.
        """
        optic = self._connector._optic
        row = optic.surfaces.surfaces.index(surface)
        if row < self.get_surface_count() - 1:
            t = optic.surfaces.get_thickness(row)
            return f"{float(t[0]):.4f}" if t is not None and len(t) > 0 else "N/A"
        return "N/A"

    # ------------------------------------------------------------------
    # Public read API
    # ------------------------------------------------------------------

    def get_surface_data(self, row: int, col_idx: int) -> object:
        """Return the display value for a given LDE cell.

        Args:
            row: LDE row index (0-based).
            col_idx: Column index constant (e.g. ``COL_RADIUS``).

        Returns:
            A string or ``None`` if the cell is out of range.
        """
        if not (0 <= row < self.get_surface_count()):
            return None
        self._ensure_types()
        c = self._connector
        surface = c._optic.surfaces.surfaces[row]
        column_handlers = {
            c.COL_TYPE: lambda s: self.get_surface_type_info(row)["display_text"],
            c.COL_COMMENT: lambda s: s.comment,
            c.COL_RADIUS: self._get_dynamic_radius_data,
            c.COL_THICKNESS: self._get_thickness_data,
            c.COL_MATERIAL: self._get_material_data,
            c.COL_CONIC: self._get_dynamic_conic_data,
            c.COL_SEMI_DIAMETER: self._get_semi_diameter_data,
        }
        handler = column_handlers.get(col_idx)
        return handler(surface) if handler else None

    def get_display_rows(self, rows=None, columns=None):
        """Capture one refresh's display values without repeated path rebuilding.

        Positions are an operation-local snapshot. Keeping them beyond this call
        would risk stale spacing after an edit, especially in folded systems.
        """
        count = self.get_surface_count()
        rows = tuple(range(count) if rows is None else rows)
        columns = tuple(range(7) if columns is None else columns)
        positions = (
            self._connector._optic.surfaces.positions
            if self._connector.COL_THICKNESS in columns and count > 1
            else None
        )
        return {
            row: self._display_values(row, columns, positions, count)
            for row in rows
            if 0 <= row < count
        }

    def _display_values(self, row, columns, positions, count) -> dict:
        """Return the display value of each requested column of one row."""
        values = {}
        for column in columns:
            if column == self._connector.COL_THICKNESS:
                values[column] = self._spacing_text(positions, row, count)
            else:
                values[column] = self.get_surface_data(row, column)
        return values

    @staticmethod
    def _spacing_text(positions, row: int, count: int) -> str:
        """Format the vertex spacing after *row*, or ``N/A`` for the last row."""
        if row >= count - 1:
            return "N/A"
        return f"{float(positions[row + 1][0] - positions[row][0]):.4f}"

    # ------------------------------------------------------------------
    # Write helpers (private)
    # ------------------------------------------------------------------

    def _set_comment_data(self, surface: object, value: str) -> None:
        """Set the comment on *surface*.

        Args:
            surface: Target surface object.
            value: New comment string.
        """
        surface.comment = str(value)

    def _set_material_data(self, surface: object, value: str) -> None:
        """Set the material on *surface* from a user-entered string.

        Handles ``"mirror"``, ``"air"``, numeric ideal indices, and catalog
        glass names.

        Args:
            surface: Target surface object.
            value: Material name or value string.
        """
        new_material_name = str(value).strip().lower()
        if new_material_name == "mirror":
            surface.is_reflective = True
            surface.material_post = surface.material_pre or IdealMaterial(n=1.0)
        else:
            surface.is_reflective = False
            if new_material_name == "air":
                surface.material_post = IdealMaterial(n=1.0)
            else:
                try:
                    n_val = float(new_material_name)
                    surface.material_post = IdealMaterial(n=n_val)
                except ValueError:
                    surface.material_post = OptilandMaterial(name=str(value).strip())

        self._connector._optic.updater.update()

    def get_surface_glass(self, row: int) -> tuple[GlassRef, bool]:
        """Describe the material of a surface for the glass picker.

        Args:
            row: Surface index.

        Returns:
            ``(ref, bare_name)``: the glass and whether it is a catalog
            material created without a catalog (a legacy bare name).
        """
        surface = self._connector._optic.surfaces.surfaces[row]
        material = surface.material_post
        ref = GlassRef.from_material(
            material, reflective=bool(surface.interaction_model.is_reflective)
        )
        bare = isinstance(material, OptilandMaterial) and not getattr(
            material, "_catalog", None
        )
        return ref, bare

    def set_surface_glass(self, row: int, ref: GlassRef) -> bool:
        """Apply a picked glass to a surface as one undo step.

        Catalog and user glasses are stored as name plus catalog, so the
        choice survives a second catalog with the same name. Typed strings
        still go through :meth:`set_surface_data` unchanged.

        Args:
            row: Surface index.
            ref: The glass to apply.

        Returns:
            True when the material was applied.
        """
        if not (0 <= row < self.get_surface_count()):
            return False
        self._ensure_types()
        c = self._connector
        old_state = c._capture_optic_state()
        try:
            surface = c._optic.surfaces.surfaces[row]
            if ref.kind is GlassKind.MIRROR:
                surface.interaction_model.is_reflective = True
                surface.material_post = surface.material_pre or IdealMaterial(n=1.0)
            else:
                material = ref.to_material()
                surface.interaction_model.is_reflective = False
                surface.material_post = material
            c._optic.updater.update()
            c._undo_redo_manager.add_state(old_state)
            c.set_modified(True)
            c.notify_change(
                "optical", surface_indices=(row,), columns=(c.COL_MATERIAL,)
            )
        except Exception as exc:
            logger.warning(
                "SurfaceService: Error applying glass %s to surface %d: %s",
                ref.label(),
                row,
                exc,
            )
            c._restore_optic_state(old_state)
            return False
        return True

    def _set_thickness_data(self, surface: object, value: str) -> None:
        """Set the thickness behind *surface*.

        Args:
            surface: Target surface object.
            value: New thickness as a string-encoded float.
        """
        optic = self._connector._optic
        row = optic.surfaces.surfaces.index(surface)
        if row < self.get_surface_count() - 1:
            optic.updater.set_thickness(float(value), row)

    def _set_semi_diameter_data(self, surface: object, value: str) -> None:
        """Set the semi-diameter aperture on *surface*.

        Args:
            surface: Target surface object.
            value: Semi-diameter as a string-encoded float.
        """
        try:
            surface.aperture = configure_aperture(float(value) * 2.0)
        except (ValueError, TypeError):
            surface.aperture = None

    def _set_dynamic_radius_data(self, surface: object, value: str) -> None:
        """Set the radius-column value on *surface*, respecting surface type.

        Args:
            surface: Target surface object.
            value: New radius value as a string-encoded float.
        """
        val = float(value)
        if surface.surface_type == "paraxial":
            self._set_focal_length(surface, val)
        elif surface.surface_type == "toroidal":
            surface.geometry.set_radius_y(val)
        elif surface.surface_type == "biconic":
            surface.geometry.Ry = be.array(val)
            surface.geometry.cy = 1.0 / val if val != 0 else 0.0
        else:
            optic = self._connector._optic
            row = optic.surfaces.surfaces.index(surface)
            optic.updater.set_radius(val, row)

    def _set_dynamic_conic_data(self, surface: object, value: str) -> None:
        """Set the conic-column value on *surface*, respecting surface type.

        Args:
            surface: Target surface object.
            value: New conic value as a string-encoded float.
        """
        val = float(value)
        if surface.surface_type == "paraxial":
            return
        if surface.surface_type == "toroidal":
            surface.geometry.k_yz = be.array(val)
        elif surface.surface_type == "biconic":
            surface.geometry.ky = be.array(val)
        elif hasattr(surface.geometry, "k"):
            optic = self._connector._optic
            row = optic.surfaces.surfaces.index(surface)
            optic.updater.set_conic(val, row)

    # ------------------------------------------------------------------
    # Public write API
    # ------------------------------------------------------------------

    def set_surface_data(self, row: int, col_idx: int, value_str: str) -> None:
        """Write a value to a specific LDE cell.

        Captures the current state for undo, dispatches to the appropriate
        write helper, updates the optic, and emits ``opticChanged``.

        Args:
            row: LDE row index (0-based).
            col_idx: Column index constant.
            value_str: The new value as entered by the user.
        """
        if not (0 <= row < self.get_surface_count()):
            return
        self._ensure_types()
        if col_idx == self._connector.COL_COMMENT and not (
            self._connector._optic.pickups or self._connector._optic.solves
        ):
            surface = self._connector._optic.surfaces[row]
            if surface.comment == value_str:
                return
            old_state = self._connector._optic.to_dict()
            self._set_comment_data(surface, value_str)
            self._connector._undo_redo_manager.add_state(old_state)
            self._connector.set_modified(True)
            self._connector.notify_change(
                "metadata", surface_indices=(row,), columns=(col_idx,)
            )
            return
        old_state = self._connector._capture_optic_state()
        try:
            c = self._connector
            surface = c._optic.surfaces.surfaces[row]
            handler_map = {
                c.COL_COMMENT: self._set_comment_data,
                c.COL_MATERIAL: self._set_material_data,
                c.COL_THICKNESS: self._set_thickness_data,
                c.COL_SEMI_DIAMETER: self._set_semi_diameter_data,
                c.COL_RADIUS: self._set_dynamic_radius_data,
                c.COL_CONIC: self._set_dynamic_conic_data,
            }
            handler = handler_map.get(col_idx)
            if handler:
                handler(surface, value_str)
            c._optic.updater.update()
            c._undo_redo_manager.add_state(old_state)
            c.set_modified(True)
            c.notify_change("optical", surface_indices=(row,), columns=(col_idx,))
        except Exception as exc:
            logger.warning(
                "SurfaceService: Error setting data at (%d, %d) to '%s': %s",
                row,
                col_idx,
                value_str,
                exc,
            )
            self._connector._restore_optic_state(old_state)

    def _ensure_types(self) -> None:
        """Restore ``surface_type`` on surfaces that lost it through undo/load."""
        from .surface_types import ensure_surface_type

        optic = self._connector._optic
        if optic is not None and optic.surfaces is not None:
            for surface in optic.surfaces.surfaces:
                ensure_surface_type(surface)

    @staticmethod
    def _focal_length(surface: object) -> object:
        """Return the focal length of a paraxial surface (``inf`` if unset)."""
        model = getattr(surface, "interaction_model", None)
        if hasattr(model, "f"):
            return model.f
        return getattr(surface, "f", float("inf"))

    @staticmethod
    def _set_focal_length(surface: object, value: float) -> None:
        """Write the focal length of a paraxial surface."""
        model = getattr(surface, "interaction_model", None)
        if hasattr(model, "f"):
            model.f = be.array(float(value))
        else:
            surface.f = float(value)

    def _report_error(self, message: str) -> None:
        """Tell the user about a refused operation through the toast system."""
        logger.info("SurfaceService: %s", message)
        manager = getattr(self._connector, "toast_manager", None)
        if manager is not None:
            manager.notify(message, "error")

    def _swap_interaction_model(
        self, surface: object, target: str, kwargs: dict
    ) -> None:
        """Replace the interaction model, keeping reflectivity, coating, BSDF.

        Args:
            surface: The surface to change.
            target: Key of the new interaction model.
            kwargs: The start values of the new surface type.
        """
        from optiland.surfaces.factories.interaction_model_factory import (
            InteractionModelFactory,
        )

        old = surface.interaction_model
        surface.interaction_model = InteractionModelFactory().create(
            parent_surface=surface,
            interaction_type=target,
            is_reflective=bool(old.is_reflective),
            coating=getattr(old, "coating", None),
            bsdf=getattr(old, "bsdf", None),
            focal_length=kwargs.get("f"),
            phase_profile=kwargs.get("phase_profile"),
        )

    def set_surface_type(self, row: int, new_type: str) -> bool:
        """Change the geometry type for a surface.

        Preserves the vertex radius and conic and any coefficients that mean
        the same in the new type; polynomial-like types are seeded with zero
        terms so there is something to edit and free. Surfaces that need a
        different interaction model (paraxial, grating) get one. Captures an
        undo state before the change. A change that cannot be made leaves the
        surface untouched and reports the reason as an error toast.

        Args:
            row: LDE row index of the surface to modify (Object and Image
                surfaces are rejected).
            new_type: Surface type string, e.g. ``"biconic"``.

        Returns:
            ``True`` if the surface now has the requested type.
        """
        from .surface_parameters import _semi_diameter
        from .surface_types import geometry_kwargs, interaction_for

        if not (0 < row < self.get_surface_count() - 1):
            return False
        self._ensure_types()
        new_type = new_type.lower().strip()
        if new_type not in self.get_geometry_types():
            self._report_error(f"'{new_type}' is not a known surface type.")
            return False

        optic = self._connector._optic
        surface = optic.surfaces.surfaces[row]
        if surface.surface_type == new_type:
            return True

        old_state = self._connector._capture_optic_state()
        try:
            old_geo = surface.geometry
            kwargs = geometry_kwargs(new_type, old_geo, _semi_diameter(optic, row))
            new_geo = GeometryFactory.create(
                surface_type=new_type, cs=old_geo.cs, **kwargs
            )
            surface.geometry = new_geo
            surface.surface_type = new_type
            current = getattr(surface.interaction_model, "interaction_type", "")
            target = interaction_for(new_type, current)
            if target is not None:
                self._swap_interaction_model(surface, target, kwargs)
            if hasattr(new_geo, "fit_surface") and getattr(new_geo, "P", 1) is None:
                new_geo.fit_surface()

            optic.updater.update()
            self._connector._undo_redo_manager.add_state(old_state)
            self._connector.set_modified(True)
            self._connector.notify_change("structure", surface_indices=(row,))
            return True
        except Exception as exc:
            logger.warning("SurfaceService: Error setting surface type: %s", exc)
            self._connector._restore_optic_state(old_state)
            label = new_type.replace("_", " ")
            self._report_error(f"Could not change surface {row} to {label}: {exc}")
            return False

    def add_surface(self, index: int = -1) -> None:
        """Insert a new standard surface before the image surface.

        Args:
            index: Insertion index in the surface list. ``-1`` (default) inserts
                before the image surface.
        """
        old_state = self._connector._capture_optic_state()
        num_rows = self.get_surface_count()
        insert_idx = num_rows - 1 if index == -1 or index >= num_rows else index
        if insert_idx <= 0:
            insert_idx = 1

        self._connector._optic.surfaces.add(
            surface_type="standard",
            radius=float("inf"),
            thickness=0.0,
            material="Air",
            comment="New Surface",
            index=insert_idx,
        )
        self._connector._optic.updater.update()
        self._connector._undo_redo_manager.add_state(old_state)
        self._connector.set_modified(True)
        self._connector.remap_surfaces(
            {old: old + 1 for old in range(insert_idx, num_rows)}
        )
        self._connector.notify_change("structure", surface_indices=(insert_idx,))

    def remove_surface(self, lde_row_index: int) -> None:
        """Remove a surface by its LDE row index.

        Object (row 0) and Image (last row) surfaces cannot be removed.

        Args:
            lde_row_index: LDE row index of the surface to remove.
        """
        if not (0 < lde_row_index < self.get_surface_count() - 1):
            logger.warning("SurfaceService: Cannot remove Object or Image surface.")
            return

        old_state = self._connector._capture_optic_state()
        num_rows = self.get_surface_count()
        mapping: dict[int, int | None] = {
            old: old - 1 for old in range(lde_row_index + 1, num_rows)
        }
        mapping[lde_row_index] = None
        try:
            self._connector._optic.surfaces.remove(lde_row_index)
            self._connector._optic.updater.update()
            self._connector._undo_redo_manager.add_state(old_state)
            self._connector.set_modified(True)
            self._connector.remap_surfaces(mapping)
            self._connector.notify_change("structure", surface_indices=(lde_row_index,))
        except Exception:
            self._connector._restore_optic_state(old_state)

    def set_stop_surface(self, row: int) -> None:
        """Set the surface at *row* as the aperture stop.

        Args:
            row: LDE row index of the surface to set as stop.
        """
        if not (0 < row < self.get_surface_count() - 1):
            logger.warning("SurfaceService: Stop must be an intermediate surface.")
            return
        if self._connector._optic.surfaces.stop_index == row:
            return

        old_state = self._connector._capture_optic_state()
        try:
            self._connector._optic.surfaces.stop_index = row
            self._connector._optic.updater.update()
            self._connector._undo_redo_manager.add_state(old_state)
            self._connector.set_modified(True)
            # The old stop label and system aperture information also change.
            self._connector.notify_change("optical")
        except Exception as exc:
            logger.warning("SurfaceService: Error setting stop surface: %s", exc)
            self._connector._restore_optic_state(old_state)

    # ------------------------------------------------------------------
    # Geometry parameter helpers (private)
    # ------------------------------------------------------------------

    def _parse_param_value(self, value_str: str) -> object:
        """Parse a string that may represent a list, tuple, or float.

        Args:
            value_str: The user-entered string to parse.

        Returns:
            A Python list/tuple (if the string starts with ``[`` or ``(``) or
            a float.
        """
        if isinstance(value_str, str):
            value_str = value_str.strip()
            if value_str.startswith(("[", "(")):
                return ast.literal_eval(value_str)
        return float(value_str)

    def _update_biconic_geometry(self, surface: object, params_dict: dict) -> None:
        """Replace a plane geometry with a biconic using values from *params_dict*.

        Args:
            surface: The surface whose geometry will be replaced.
            params_dict: Dict containing ``"Radius X"`` and ``"Conic X"`` keys.
        """
        radius_y = getattr(surface.geometry, "radius", float("inf"))
        conic_y = getattr(surface.geometry, "k", 0.0)
        radius_x = self._parse_param_value(params_dict.get("Radius X", float("inf")))
        conic_x = self._parse_param_value(params_dict.get("Conic X", 0.0))
        new_geo = BiconicGeometry(
            coordinate_system=surface.geometry.cs,
            radius_x=radius_x,
            radius_y=radius_y,
            conic_x=conic_x,
            conic_y=conic_y,
        )
        surface.geometry = new_geo

    # ------------------------------------------------------------------
    # Public geometry-params API
    # ------------------------------------------------------------------

    def get_surface_geometry_params(self, row: int) -> dict:
        """Return the extra geometry parameters for the surface properties box.

        Only surfaces with entries in :attr:`EXTRA_PARAM_MAP` return
        non-empty dicts.

        Args:
            row: LDE row index (Object and Image rows return ``{}``).

        Returns:
            A dict mapping human-readable parameter labels to their current
            values.
        """
        if not (0 < row < self.get_surface_count() - 1):
            return {}
        surface = self._connector._optic.surfaces.surfaces[row]
        geometry = surface.geometry
        geo_class_name = geometry.__class__.__name__

        if surface.surface_type == "biconic" and geo_class_name == "Plane":
            return {"Radius X": float("inf"), "Conic X": 0.0}

        params = {}
        if geo_class_name in self.EXTRA_PARAM_MAP:
            for label, attr_name in self.EXTRA_PARAM_MAP[geo_class_name].items():
                if hasattr(geometry, attr_name):
                    params[label] = getattr(geometry, attr_name)
        return params

    def _apply_extra_params(
        self, geometry: object, geo_class_name: str, params_dict: dict
    ) -> None:
        """Write each parsable labelled value onto *geometry*; skip bad ones."""
        names = self.EXTRA_PARAM_MAP[geo_class_name]
        for label, value_str in params_dict.items():
            attr_name = names.get(label)
            if not (attr_name and hasattr(geometry, attr_name)):
                continue
            try:
                new_value = self._parse_param_value(value_str)
                if attr_name == "Rx":
                    set_biconic_radius_x(geometry, new_value)
                else:
                    setattr(geometry, attr_name, be.array(new_value))
            except (ValueError, SyntaxError):
                continue

    def set_surface_geometry_params(self, row: int, params_dict: dict) -> None:
        """Apply extra geometry parameters from the surface properties box.

        Captures an undo state, applies all parameter values, updates the
        optic, and emits ``opticChanged``.

        Args:
            row: LDE row index (Object and Image rows are rejected).
            params_dict: A dict mapping human-readable labels to new values.
        """
        if not (0 < row < self.get_surface_count() - 1):
            return

        old_state = self._connector._capture_optic_state()
        try:
            surface = self._connector._optic.surfaces.surfaces[row]
            geometry = surface.geometry
            geo_class_name = geometry.__class__.__name__

            if surface.surface_type == "biconic" and geo_class_name == "Plane":
                self._update_biconic_geometry(surface, params_dict)
            elif geo_class_name in self.EXTRA_PARAM_MAP:
                self._apply_extra_params(geometry, geo_class_name, params_dict)

            self._connector._optic.updater.update()
            self._connector._undo_redo_manager.add_state(old_state)
            self._connector.set_modified(True)
            self._connector.notify_change("optical", surface_indices=(row,))

        except Exception as exc:
            logger.warning("SurfaceService: Error setting geometry params: %s", exc)
            self._connector._restore_optic_state(old_state)

    # ------------------------------------------------------------------
    # Surface Inspector parameter API
    # ------------------------------------------------------------------

    _LDE_COLUMNS = {
        "radius": "COL_RADIUS",
        "thickness": "COL_THICKNESS",
        "conic": "COL_CONIC",
        "material": "COL_MATERIAL",
        "semi_diameter": "COL_SEMI_DIAMETER",
    }

    def get_surface_parameters(self, row: int) -> list:
        """Return the Surface Inspector descriptors of one surface.

        Args:
            row: Surface index.

        Returns:
            A list of
            :class:`~optiland_gui.services.surface_parameters.ParameterDescriptor`.
        """
        from .surface_parameters import describe_surface

        self._ensure_types()
        optic = self._connector._optic
        return describe_surface(optic, row) if optic is not None else []

    def set_surface_parameter(self, row: int, key: str, value: float) -> bool:
        """Write one Inspector parameter with undo and a change notification.

        Values that have a Lens Data Editor column go through the editor's own
        write path, so both views always agree.

        Args:
            row: Surface index.
            key: Descriptor key, e.g. ``"coeff:1"``.
            value: The new numeric value.

        Returns:
            ``True`` if the value was applied.
        """
        from .surface_parameters import get_descriptor

        c = self._connector
        descriptor = get_descriptor(c._optic, row, key)
        if descriptor is None or not descriptor.editable:
            return False
        if descriptor.lde_column is not None:
            column = getattr(c, self._LDE_COLUMNS[descriptor.lde_column])
            self.set_surface_data(row, column, repr(float(value)))
            return True
        return self._apply_structural_edit(
            row, lambda optic: descriptor.setter(optic, float(value))
        )

    def add_coefficient_term(self, row: int) -> bool:
        """Append one coefficient term (an order for 2D polynomials)."""
        from .surface_parameters import add_term, supports_terms

        if not supports_terms(self._connector._optic, row):
            return False
        return self._apply_structural_edit(row, lambda optic: add_term(optic, row))

    def remove_coefficient_term(self, row: int) -> bool:
        """Remove the last coefficient term and any variable that pointed to it."""
        from .surface_parameters import (
            describe_surface,
            free_state,
            remove_term,
            supports_terms,
        )

        c = self._connector
        if not supports_terms(c._optic, row):
            return False
        before = [d for d in describe_surface(c._optic, row) if d.kind == "coefficient"]
        if not self._apply_structural_edit(row, lambda optic: remove_term(optic, row)):
            return False
        after = {d.key for d in describe_surface(c._optic, row)}
        variables = c.get_optimization_variables()
        stale = sorted(
            (
                state.index
                for d in before
                if d.key not in after
                and (state := free_state(variables, d)) is not None
            ),
            reverse=True,
        )
        # Part of the edit's history step, which already holds the variables.
        for index in stale:
            c.optimization_service.remove_variable(index)
        if stale:
            c.optimizationVariablesChanged.emit()
        return True

    def _apply_structural_edit(self, row: int, edit) -> bool:
        """Run *edit(optic)* with undo capture, rollback and notification."""
        c = self._connector
        old_state = c._capture_optic_state()
        try:
            edit(c._optic)
            c._optic.updater.update()
            c._undo_redo_manager.add_state(old_state)
            c.set_modified(True)
            c.notify_change("optical", surface_indices=(row,))
            return True
        except Exception as exc:
            logger.warning("SurfaceService: Error editing parameter: %s", exc)
            c._restore_optic_state(old_state)
            return False
