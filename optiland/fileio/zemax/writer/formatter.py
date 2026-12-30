"""Optic to Zemax Converter

Converts an Optiland Optic object into a ZemaxDataModel. This is the mirror
of ZemaxToOpticConverter and is the first stage of the write pipeline.

Kramer Harrison, 2024
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.apodization import GaussianApodization, UniformApodization
from optiland.fileio.common import (
    WL_D,
    _warn_unsupported_apodization,
    _warn_unsupported_coatings,
    compute_abbe_number,
    field_type_string,
    is_air,
    reject_unsupported_ideal_absorption,
    validate_material_propagation,
    warn_pickups_solves,
)
from optiland.fileio.zemax._tilts import reorder_tilts
from optiland.fileio.zemax.model import ZemaxDataModel
from optiland.fileio.zemax.surfaces import (
    CoordinateBreakSurfaceHandler,
    get_handler_for_optiland_type,
)
from optiland.interactions import RefractiveReflectiveModel, ThinLensInteractionModel
from optiland.materials.abbe import AbbeMaterial
from optiland.materials.agf import AGFMaterial
from optiland.materials.base import BaseMaterial
from optiland.materials.data import DataMaterial
from optiland.materials.material import Material
from optiland.materials.model_material import ModelMaterial

if TYPE_CHECKING:
    from optiland.optic import Optic

# Map from Optiland aperture type to Zemax operand string
_AP_TYPE_TO_OPERAND: dict[str, str] = {
    "EPD": "ENPD",
    "imageFNO": "FNUM",
    "paraxialImageFNO": "PFIL",
    "objectNA": "OBNA",
    "float_by_stop_size": "FLOA",
}

# Map from Optiland field type string to Zemax FTYP integer
_FIELD_TYPE_TO_FTYP: dict[str, int] = {
    "angle": 0,
    "object_height": 1,
    "paraxial_image_height": 2,
    "real_image_height": 3,
}

# Map from Optiland geometry str() to Optiland surface type string.
# "Planar" (flat surface) maps to "standard" since Zemax encodes it as
# TYPE STANDARD with CURV 0.
_GEOM_STR_TO_TYPE: dict[str, str] = {
    "Planar": "standard",
    "Standard": "standard",
    "Even Asphere": "even_asphere",
    "Odd Asphere": "odd_asphere",
    "Toroidal": "toroidal",
}


def _model_glass_values(mat: BaseMaterial) -> tuple[float, float, float]:
    """Return the three numbers that describe a material as a Zemax model glass.

    Args:
        mat: A material with no catalog entry.

    Returns:
        The d-line index, the d-line Abbe number and dPgF. ``ModelMaterial`` and
        ``AbbeMaterial`` are built from these numbers, so theirs are returned as
        stored; a ``ModelMaterial``'s infrared anchor (``P_ref``, ``lambda_ref``)
        has no field on the line and is not written. For any other material nd and
        Vd come from its dispersion (Vd is 0 if it has none, which OpticStudio
        reads as a constant index) and dPgF is 0.
    """
    if isinstance(mat, ModelMaterial):
        values = (mat.nd, mat.vd, mat.dPgf)
    elif isinstance(mat, AbbeMaterial):
        values = (mat.index, mat.abbe, 0.0)
    else:
        # The base method: AbbeMaterialE shadows ``abbe`` with its V_e.
        values = (mat.n(ModelMaterial.D_LINE), BaseMaterial.abbe(mat), 0.0)
    nd, vd, dpgf = (float(be.atleast_1d(value)[0]) for value in values)
    return nd, vd, dpgf


class OpticToZemaxConverter:
    """Converts an Optic object to a ZemaxDataModel.

    This is the mirror of ZemaxToOpticConverter and constitutes the first
    stage of the write pipeline (Optic -> ZemaxDataModel -> text lines).

    Args:
        optic: The Optic to convert.
    """

    def __init__(self, optic: Optic):
        self._optic = optic

    def convert(self) -> ZemaxDataModel:
        """Build and return the ZemaxDataModel for the optic.

        Returns:
            A populated ZemaxDataModel ready for ZemaxFileEncoder.
        """
        validate_material_propagation(self._optic)
        model = ZemaxDataModel()
        model.name = self._optic.name
        self._convert_aperture(model)
        self._convert_apodization(model)
        self._convert_fields(model)
        self._convert_wavelengths(model)
        self._convert_ray_aiming(model)
        self._warn_pickups_solves()
        _warn_unsupported_coatings(self._optic, ".zmx", stacklevel=2)
        self._convert_surfaces(model)
        return model

    # ------------------------------------------------------------------
    # Aperture
    # ------------------------------------------------------------------

    def _convert_aperture(self, model: ZemaxDataModel) -> None:
        ap = self._optic.aperture
        if ap is None:
            return
        operand = _AP_TYPE_TO_OPERAND.get(ap.ap_type)
        if operand is None:
            warnings.warn(
                f"Unknown aperture type '{ap.ap_type}'; skipping aperture export.",
                UserWarning,
                stacklevel=3,
            )
            return
        model.aperture[ap.ap_type] = float(ap.value)

    # ------------------------------------------------------------------
    # Apodization
    # ------------------------------------------------------------------

    def _convert_apodization(self, model: ZemaxDataModel) -> None:
        apod = self._optic.apodization
        if apod is None or type(apod) is UniformApodization:
            return
        if type(apod) is GaussianApodization:
            sigma = float(apod.sigma)
            if math.isnan(sigma) or sigma <= 0.0:
                raise ValueError(
                    "GaussianApodization sigma must be positive and finite, "
                    f"got {sigma!r}."
                )
            if math.isinf(sigma):
                return
            model.apodization = {"type": 1, "factor": 1.0 / (4.0 * sigma**2)}
            return
        _warn_unsupported_apodization(self._optic, ".zmx", stacklevel=3)

    # ------------------------------------------------------------------
    # Fields
    # ------------------------------------------------------------------

    def _convert_fields(self, model: ZemaxDataModel) -> None:
        field_type = field_type_string(self._optic)
        ftyp_int = _FIELD_TYPE_TO_FTYP.get(field_type, 0)

        fields = self._optic.fields
        n = fields.num_fields

        x_vals = [float(f.x) for f in fields]
        y_vals = [float(f.y) for f in fields]

        # Vignetting — try vx/vy, fallback to zeros
        try:
            vcx = [float(f.vx) for f in fields]
            vcy = [float(f.vy) for f in fields]
        except AttributeError:
            vcx = [0.0] * n
            vcy = [0.0] * n

        model.fields = {
            "num_fields": n,
            "type": field_type,
            "ftyp_int": ftyp_int,
            "x": x_vals,
            "y": y_vals,
            "weights": [1.0] * n,
            "vignette_compress_x": vcx,
            "vignette_compress_y": vcy,
            "vignette_decenter_x": [0.0] * n,
            "vignette_decenter_y": [0.0] * n,
            "vignette_tangent_angle": [0.0] * n,
        }

    # ------------------------------------------------------------------
    # Wavelengths
    # ------------------------------------------------------------------

    def _convert_wavelengths(self, model: ZemaxDataModel) -> None:
        wls = self._optic.wavelengths
        data: list[float] = []
        primary_index = 0
        for i, w in enumerate(wls):
            data.append(float(w.value))
            if w.is_primary:
                primary_index = i

        model.wavelengths = {
            "data": data,
            "num_wavelengths": len(data),
            "primary_index": primary_index,
        }

    # ------------------------------------------------------------------
    # Ray aiming
    # ------------------------------------------------------------------

    def _convert_ray_aiming(self, model: ZemaxDataModel) -> None:
        """Ask for real ray aiming if the lens aims its rays at the real stop.

        The "paraxial" mode of Optiland aims at the paraxial entrance pupil,
        which is Zemax without ray aiming. The other modes aim real rays.
        """
        mode = self._optic.ray_tracer.ray_aiming_config["mode"]
        model.ray_aiming = "off" if mode == "paraxial" else "real"

    # ------------------------------------------------------------------
    # Pickups / Solves warning
    # ------------------------------------------------------------------

    def _warn_pickups_solves(self) -> None:
        warn_pickups_solves(self._optic, ".zmx")

    # ------------------------------------------------------------------
    # Surfaces
    # ------------------------------------------------------------------

    def _convert_surfaces(self, model: ZemaxDataModel) -> None:
        """Iterate optic surfaces and populate model.surfaces.

        For surfaces with non-trivial coordinate systems (tilts/decenters),
        synthetic COORDBRK entries are inserted before and after. The one
        after the surface carries its thickness, unless that is infinite.
        """
        glass_catalogs: list[str] = []
        output_idx = 0
        cb_handler = CoordinateBreakSurfaceHandler()

        for surface in self._optic.surfaces:
            self._check_interaction(surface, output_idx)
            optiland_type = self._resolve_geometry_type(surface, output_idx)
            cs_angles = self._coordinate_break_angles(surface.geometry.cs)

            if cs_angles is not None:
                model.surfaces[output_idx] = cb_handler.format_cs(
                    dx=float(surface.geometry.cs.x),
                    dy=float(surface.geometry.cs.y),
                    dz=0.0,
                    rx_deg=cs_angles[0],
                    ry_deg=cs_angles[1],
                    rz_deg=cs_angles[2],
                )
                output_idx += 1

            raw = self._encode_surface_body(
                surface, optiland_type, output_idx, glass_catalogs
            )
            model.surfaces[output_idx] = raw
            output_idx += 1

            if cs_angles is not None:
                cs = surface.geometry.cs
                # The thickness runs along the untilted axis, so it follows the
                # break that undoes the tilt. An infinite one stays on the
                # surface: a break cannot move its frame to infinity.
                dz = 0.0
                if raw["DISZ"] != "INFINITY":
                    dz, raw["DISZ"] = raw["DISZ"], 0.0
                model.surfaces[output_idx] = cb_handler.format_cs(
                    dx=-float(cs.x),
                    dy=-float(cs.y),
                    dz=dz,
                    rx_deg=-cs_angles[0],
                    ry_deg=-cs_angles[1],
                    rz_deg=-cs_angles[2],
                    # Tilt, then decenter: in this order the negated values
                    # undo the break in front of the surface.
                    order=1,
                )
                output_idx += 1

        if glass_catalogs:
            # Unique catalog names, preserving order
            model.glass_catalogs = list(dict.fromkeys(glass_catalogs))

    def _check_interaction(self, surface: Any, output_idx: int) -> None:
        """Refuse interaction models the Zemax writer cannot represent."""
        interaction = surface.interaction_model
        if getattr(interaction, "phase_profile", None) is not None:
            raise NotImplementedError(
                f"Surface {output_idx}: phase profiles cannot be exported "
                "to Zemax; use native JSON."
            )
        if type(interaction) not in (
            RefractiveReflectiveModel,
            ThinLensInteractionModel,
        ):
            interaction_type = getattr(
                interaction, "interaction_type", type(interaction).__name__
            )
            raise NotImplementedError(
                f"Surface {output_idx}: interaction model '{interaction_type}' "
                "cannot be exported to Zemax; use native JSON."
            )

    def _resolve_geometry_type(self, surface: Any, output_idx: int) -> str:
        """Map a surface's geometry to a Zemax-supported Optiland type string."""
        geom_str = str(surface.geometry)
        if surface.interaction_model.interaction_type == "thin_lens":
            optiland_type = "paraxial"
        else:
            optiland_type = _GEOM_STR_TO_TYPE.get(geom_str)
        if optiland_type is None:
            raise NotImplementedError(
                f"Surface {output_idx}: geometry type '{geom_str}' "
                "is not supported by the Zemax writer."
            )
        return optiland_type

    def _coordinate_break_angles(self, cs: Any) -> tuple[float, float, float] | None:
        """Return a coordinate break's tilts in degrees, for order flag 0.

        None if *cs* has neither a tilt nor a decenter.
        """
        has_tilt = any(
            abs(float(getattr(cs, attr, 0.0))) > 1e-12 for attr in ("rx", "ry", "rz")
        )
        has_decenter = any(
            abs(float(getattr(cs, attr, 0.0))) > 1e-12 for attr in ("x", "y")
        )
        if not (has_tilt or has_decenter):
            return None
        tilts_deg = tuple(math.degrees(float(a)) for a in (cs.rx, cs.ry, cs.rz))
        return reorder_tilts(tilts_deg, "xyz", "XYZ")

    def _encode_surface_body(
        self,
        surface: Any,
        optiland_type: str,
        output_idx: int,
        glass_catalogs: list[str],
    ) -> dict[str, Any]:
        """Build the raw Zemax surface dict for a single optic surface."""
        handler = get_handler_for_optiland_type(optiland_type)
        try:
            raw = handler.format(surface)
        except NotImplementedError as exc:
            raise NotImplementedError(f"Surface {output_idx}: {exc}") from None

        thickness = float(be.atleast_1d(be.array(surface.thickness)).ravel()[0])
        raw["DISZ"] = "INFINITY" if be.isinf(thickness) else thickness

        if surface.is_stop:
            raw["STOP"] = True

        # Semi-aperture (DIAM)
        # For float_by_stop_size aperture, the stop surface must carry DIAM,
        # which is a semi-diameter; the aperture value is the full diameter.
        ap = self._optic.aperture
        if surface.is_stop and ap is not None and ap.ap_type == "float_by_stop_size":
            raw["DIAM"] = float(ap.value) / 2.0
        elif surface.semi_aperture is not None:
            raw["DIAM"] = float(surface.semi_aperture)

        # Physical aperture (CLAP)
        if surface.aperture is not None:
            raw["CLAP"] = surface.aperture

        # Glass — check the reflective flag first (mirror)
        is_reflective = getattr(
            getattr(surface, "interaction_model", None), "is_reflective", False
        )
        glass_entry = self._format_glass(
            surface.material_post, output_idx, glass_catalogs, is_reflective
        )
        if glass_entry is not None:
            raw["GLAS"] = glass_entry

        return raw

    def _format_glass(
        self,
        mat: Any,
        surf_idx: int,
        glass_catalogs: list[str],
        is_reflective: bool = False,
    ) -> dict[str, Any] | None:
        """Build a GLAS operand dict for a material.

        Args:
            mat: The surface material (post).
            surf_idx: Output surface index (used in warnings).
            glass_catalogs: Mutable list to accumulate catalog names.
            is_reflective: True if the surface is a reflective (mirror) surface.

        Returns:
            A dict with keys ``name`` and optionally ``catalog``,
            or None for air.
        """
        # Mirror surface — detected via interaction_model.is_reflective. This must
        # precede the air check: the material following a mirror is the ambient
        # medium, so is_air() is True for a mirror in air.
        if is_reflective:
            return {"name": "MIRROR"}

        reject_unsupported_ideal_absorption(mat)
        if isinstance(mat, DataMaterial):
            raise NotImplementedError(
                "This writer cannot preserve DataMaterial optical data; use native JSON"
            )

        if is_air(mat):
            return None

        # Mirror material string fallback
        if isinstance(mat, str) and mat.lower() == "mirror":
            return {"name": "MIRROR"}

        # Catalog glass. The reader resolves names strictly against GCAT, so
        # a Material without a reference exports the glass catalog and name
        # it resolved to; nd/vd let the reader pick between catalogs or model
        # the glass if neither is found.
        if isinstance(mat, Material):
            row = getattr(mat, "material_data", None) or {}
            is_glass = str(row.get("group", "")).lower() == "glass"
            catalog = mat.reference or (row.get("catalog_dir") if is_glass else None)
            # The file stem is the bare glass name ("N-BK7"); the name column
            # can carry a catalog suffix ("N-BK7 (SCHOTT)").
            stem = row.get("filename_no_ext")
            name = stem if is_glass and stem else mat.name
            n_d, v_d = compute_abbe_number(mat, WL_D)
            entry = {"name": name.upper(), "n": n_d, "V": v_d}
            if catalog:
                entry["catalog"] = catalog.upper()
                glass_catalogs.append(entry["catalog"])
            return entry

        # A glass read from an AGF catalog exports under that catalog.
        if isinstance(mat, AGFMaterial):
            n_d, v_d = compute_abbe_number(mat, WL_D)
            entry = {"name": mat.name.upper(), "n": n_d, "V": v_d}
            if mat.catalog:
                entry["catalog"] = mat.catalog.upper()
                glass_catalogs.append(entry["catalog"])
            return entry

        # AbbeMaterial or any other material -> MODEL glass
        n_d, v_num, dpgf = _model_glass_values(mat)

        mat_name = getattr(mat, "name", type(mat).__name__)
        warnings.warn(
            f"Surface {surf_idx}: glass '{mat_name}' has no Zemax catalog entry; "
            f"writing as MODEL glass (n={n_d:.6f}, V={v_num:.2f}). "
            "Round-trip fidelity is not guaranteed.",
            UserWarning,
            stacklevel=4,
        )
        return {"name": "___BLANK", "n": n_d, "V": v_num, "dPgF": dpgf}
