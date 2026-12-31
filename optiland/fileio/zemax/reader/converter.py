"""Zemax to Optic Converter

Converts a ZemaxDataModel into an Optiland Optic object. This module also
provides the ``load_zemax_file`` entry point for the reader path.

Kramer Harrison, 2024
"""

from __future__ import annotations

import math
import operator
import warnings
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.apodization import GaussianApodization
from optiland.coordinate_system import CoordinateSystem
from optiland.fileio._surface_common import remove_paraxial_shape
from optiland.fileio.base import BaseOpticReader
from optiland.fileio.zemax._tilts import reorder_tilts
from optiland.fileio.zemax.model import ZemaxDataModel
from optiland.fileio.zemax.reader._multiconfig import (
    link_configurations,
    warn_dropped_configurations,
)
from optiland.fileio.zemax.reader._pickups import add_pickups
from optiland.fileio.zemax.reader.parser import ZemaxDataParser
from optiland.fileio.zemax.reader.source import ZemaxFileSourceHandler
from optiland.optic import Optic

if TYPE_CHECKING:
    from optiland.multiconfig import MultiConfiguration


class ZemaxToOpticConverter(BaseOpticReader):
    """Converts a ZemaxDataModel into an Optic object.

    Also implements BaseOpticReader so that the full pipeline (source
    resolution -> parsing -> conversion) can be triggered via ``read()``.

    Args:
        zemax_data: A plain dict (legacy) or ZemaxDataModel containing the
            Zemax optical system data.
        agf_dirs: Folders to search for the file's GCAT catalogs as AGF
            files when reading; see ``optiland.materials.agf.agf_search_dirs``.

    Attributes:
        data: The Zemax data as a plain dict.
        optic: The Optic instance built by :py:meth:`convert`.
        current_cs: Running cumulative CoordinateSystem used when processing
            coordinate-break surfaces.
    """

    def __init__(self, zemax_data: dict[str, Any] | ZemaxDataModel, agf_dirs=None):
        self.agf_dirs = agf_dirs
        if isinstance(zemax_data, ZemaxDataModel):
            self.data = zemax_data.to_dict()
        else:
            self.data = zemax_data
        self.optic: Optic | None = None
        self.current_cs = CoordinateSystem()
        self.optic_surface_map: dict[int, int] = {}
        self.has_coordinate_breaks: bool = False

    # ------------------------------------------------------------------
    # BaseOpticReader
    # ------------------------------------------------------------------

    def read(self, source: str) -> Optic:
        """Read a Zemax file and return a fully-configured Optic.

        Args:
            source: Local file path or URL to a .zmx file.

        Returns:
            A configured Optic instance.
        """
        src_handler = ZemaxFileSourceHandler(source)
        filename = src_handler.get_local_file()
        try:
            data_model = ZemaxDataParser(filename, self.agf_dirs).parse()
            self.data = data_model.to_dict()
            self.current_cs = CoordinateSystem()
            return self.convert()
        finally:
            src_handler.cleanup()

    def read_multiconfig(self, source: str) -> MultiConfiguration:
        """Read all configurations of a Zemax file into a MultiConfiguration."""
        return _read_multiconfig(self, source)

    # ------------------------------------------------------------------
    # Conversion
    # ------------------------------------------------------------------

    def convert(self) -> Optic:
        """Convert the stored Zemax data dict into an Optic object.

        Returns:
            The fully-configured Optic instance.

        Raises:
            ValueError: If nonempty wavelength data has an explicitly invalid
                primary index, including None, a non-integer, or an out-of-range value.
        """
        mc_meta = self.data.get("multiconfig")
        if mc_meta and mc_meta.get("num_configs", 1) > 1:
            warn_dropped_configurations(
                mc_meta["num_configs"], mc_meta.get("active_config", 1)
            )
        self.optic = Optic(self.data.get("name"))
        self._configure_surfaces()
        self._configure_aperture()
        self._configure_fields()
        self._configure_wavelengths()
        self._configure_apodization()
        self._configure_ray_aiming()
        return self.optic

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _configure_surfaces(self) -> None:
        """Configure all surfaces on the optic, then the pickups between them."""
        has_cb = any(
            sd.get("type") == "coordinate_break"
            or "tilt_decenter_before" in sd
            or "tilt_decenter_after" in sd
            for sd in self.data["surfaces"].values()
        )

        if not has_cb:
            for idx, surf_data in self.data["surfaces"].items():
                self._configure_surface(idx, surf_data)
            optic_index = {idx: idx for idx in self.data["surfaces"]}
        else:
            optic_index = self._configure_tilted_surfaces()
        self.has_coordinate_breaks = has_cb
        self.optic_surface_map = optic_index
        add_pickups(self.optic, self.data["surfaces"], optic_index, tilted=has_cb)

    def _configure_tilted_surfaces(self) -> dict[int, int]:
        """Configure the surfaces of a system with coordinate breaks.

        Returns:
            The optic surface index of each surface that is not a coordinate
            break.
        """
        # Coordinate-break path: accumulate a running CoordinateSystem and
        # apply it as the geometry CS for each non-CB surface.
        optic_index = {}
        surf_idx = 0
        for idx in sorted(self.data["surfaces"].keys(), key=int):
            surf = self.data["surfaces"][idx]

            if surf.get("type") == "coordinate_break":
                self._consume_coordinate_break(surf)
                continue
            optic_index[idx] = surf_idx

            # A tilt and decenter attached to the surface (SCBD) is a
            # coordinate break in front of it, and one at its vertex that
            # comes before its thickness.
            before = surf.get("tilt_decenter_before")
            if before is not None:
                self._consume_coordinate_break({**before, "thickness": 0.0})
            after = surf.get("tilt_decenter_after")
            thickness = surf.get("thickness", 0.0)
            if after is not None and not be.isinf(float(thickness)):
                self._add_surface_with_current_cs({**surf, "thickness": 0.0}, surf_idx)
                self._consume_coordinate_break({**after, "thickness": thickness})
            else:
                self._add_surface_with_current_cs(surf, surf_idx)
            surf_idx += 1
        return optic_index

    def _consume_coordinate_break(self, surf: dict[str, Any]) -> None:
        """Fold a COORDBRK surface's transform into the running CoordinateSystem.

        With order flag (``PARM 6``) 0 the break decenters, then tilts; with any
        other value it tilts, then decenters in the tilted axes. The thickness
        comes last either way.
        """
        decenter = (float(surf.get("param_0", 0.0)), float(surf.get("param_1", 0.0)))
        dz = float(surf.get("thickness", 0.0))
        tilts_deg = tuple(float(surf.get(f"param_{n}", 0.0)) for n in (2, 3, 4))
        decenter_first = float(surf.get("param_5", 0.0)) == 0.0
        if decenter_first:
            # The order of the tilts depends on the flag too (see reorder_tilts).
            tilts_deg = reorder_tilts(tilts_deg, "XYZ", "xyz")
        rx, ry, rz = (be.deg2rad(tilt) for tilt in tilts_deg)

        no_decenter = (0.0, 0.0)
        before, after = (
            (decenter, no_decenter) if decenter_first else (no_decenter, decenter)
        )
        # Chain: decenter and tilt in their order, then the thickness (Z)
        cs_rot = CoordinateSystem(
            x=before[0],
            y=before[1],
            rx=rx,
            ry=ry,
            rz=rz,
            reference_cs=self.current_cs,
        )
        self.current_cs = CoordinateSystem(
            x=after[0],
            y=after[1],
            z=dz,
            reference_cs=cs_rot,
        )

    def _add_surface_with_current_cs(self, surf: dict[str, Any], surf_idx: int) -> None:
        """Add a non-CB surface, resolving its effective global CS first."""
        translation, _ = self.current_cs.get_effective_transform()
        rx_, ry_, rz_ = self.current_cs.get_effective_rotation_euler()
        coeffs = self._configure_surface_coefficients(surf)

        surface_params: dict[str, Any] = {
            "index": surf_idx,
            "surface_type": surf["type"],
            "conic": surf.get("conic"),
            "is_stop": surf.get("is_stop", False),
            "material": surf.get("material"),
        }

        if surf.get("aperture") is not None:
            surface_params["aperture"] = surf["aperture"]

        if surf["type"] == "paraxial":
            surface_params["f"] = float(surf.get("param_0", 0.0))

        if surf["type"] == "toroidal":
            surface_params["radius_y"] = surf["radius"]
            surface_params["toroidal_coeffs_poly_y"] = coeffs
            # PARM 1 (param_0) is the radius of rotation; 0 means infinite.
            radius_x = surf.get("param_0", 0.0)
            if radius_x == 0.0:
                radius_x = be.inf
            surface_params["radius_x"] = radius_x
        else:
            surface_params["radius"] = surf["radius"]
            if coeffs is not None:
                surface_params["coefficients"] = coeffs
        remove_paraxial_shape(surface_params)

        thickness = surf.get("thickness", 0.0)
        if be.isinf(float(thickness)):
            surface_params["thickness"] = thickness
            surface_params.update(
                {"rx": float(rx_), "ry": float(ry_), "rz": float(rz_)}
            )
        else:
            surface_params.update(
                {
                    "x": float(translation[0]),
                    "y": float(translation[1]),
                    "z": float(translation[2]),
                    "rx": float(rx_),
                    "ry": float(ry_),
                    "rz": float(rz_),
                }
            )

        self.optic.surfaces.add(**surface_params)

        dt = surf.get("thickness", 0.0)
        if not be.isinf(dt):
            self.current_cs = CoordinateSystem(
                x=0.0,
                y=0.0,
                z=dt,
                reference_cs=self.current_cs,
            )

    def _configure_surface(self, index: int, data: dict[str, Any]) -> None:
        """Configure a single surface without coordinate-break logic.

        Args:
            index: The surface index.
            data: The raw surface dict from the parser.
        """
        coefficients = self._configure_surface_coefficients(data)

        surface_params: dict[str, Any] = {
            "index": index,
            "surface_type": data["type"],
            "conic": data.get("conic"),
            "thickness": data.get("thickness"),
            "is_stop": data.get("is_stop", False),
            "material": data.get("material"),
        }

        if data.get("aperture") is not None:
            surface_params["aperture"] = data["aperture"]

        if data["type"] == "paraxial":
            surface_params["f"] = float(data.get("param_0", 0.0))

        if data["type"] == "toroidal":
            surface_params["toroidal_coeffs_poly_y"] = coefficients
        elif coefficients is not None:
            surface_params["coefficients"] = coefficients

        if data["type"] == "coordinate_break":
            surface_params["dx"] = data.get("param_0", 0.0)
            surface_params["dy"] = data.get("param_1", 0.0)
            surface_params["rx"] = be.deg2rad(be.array(data.get("param_2", 0.0)))
            surface_params["ry"] = be.deg2rad(be.array(data.get("param_3", 0.0)))
            surface_params["rz"] = be.deg2rad(be.array(data.get("param_4", 0.0)))
            surface_params["order_flag"] = data.get("param_5", 0.0)

        if data["type"] == "toroidal":
            # PARM 1 (param_0) is the radius of rotation; 0 means infinite.
            radius_x = data.get("param_0", 0.0)
            if radius_x == 0.0:
                radius_x = be.inf
            surface_params["radius_y"] = data["radius"]
            surface_params["radius_x"] = radius_x
        else:
            surface_params["radius"] = data["radius"]
        remove_paraxial_shape(surface_params)

        self.optic.surfaces.add(**surface_params)

    def _configure_surface_coefficients(
        self, data: dict[str, Any]
    ) -> list[float] | None:
        """Extract aspheric coefficients from a raw surface dict.

        Args:
            data: The surface data dict.

        Returns:
            A list of coefficient values, or None for surface types without
            coefficients.

        Raises:
            ValueError: If the surface type is not recognised.
        """
        surf_type = data["type"]
        if surf_type in ("standard", "coordinate_break", "paraxial"):
            return None

        if surf_type in ("even_asphere", "odd_asphere", "toroidal"):
            # Toroidal y^2, y^4, ... terms follow the radius of rotation, from
            # PARM 2 (param_1) on; asphere terms start at PARM 1 (param_0).
            start = 1 if surf_type == "toroidal" else 0
            return [data.get(f"param_{k}", 0.0) for k in range(start, start + 8)]

        raise ValueError(f"Unsupported Zemax surface type: {surf_type}")

    def _floating_stop_diameter(self) -> float:
        """Get the full diameter of the stop for a floating-stop aperture.

        DIAM holds the stop's semi-diameter; float_by_stop_size takes the full
        diameter.

        Returns:
            The stop diameter.

        Raises:
            ValueError: If no stop surface has a diameter.
        """
        for surf_data in self.data["surfaces"].values():
            if surf_data.get("is_stop") and "semi_diameter" in surf_data:
                return 2.0 * surf_data["semi_diameter"]
        raise ValueError("Floating stop aperture specified but no stop diameter found")

    def _configure_aperture(self) -> None:
        """Configure the system aperture on the optic."""
        aperture_data = self.data["aperture"]

        if aperture_data.get("floating_stop"):
            self.optic.set_aperture(
                aperture_type="float_by_stop_size",
                value=self._floating_stop_diameter(),
            )
            return
        for key, value in aperture_data.items():
            if key != "floating_stop":
                self.optic.set_aperture(aperture_type=key, value=value)
                return
        raise ValueError("No valid aperture type found in aperture_data.")

    def _configure_apodization(self) -> None:
        """Configure the pupil apodization (GFAC operand).

        Zemax's Gaussian apodization has amplitude ``exp(-G * rho**2)``, so
        intensity ``exp(-2 * G * rho**2)``; Optiland's ``GaussianApodization``
        has intensity ``exp(-rho**2 / (2 * sigma**2))``. They are equal for
        ``sigma = 1 / (2 * sqrt(G))``. A factor of 0 is uniform.
        """
        apodization = self.data.get("apodization")
        if not apodization or apodization["factor"] <= 0:
            return
        if apodization["type"] == 1:
            sigma = 1.0 / (2.0 * math.sqrt(apodization["factor"]))
            self.optic.updater.set_apodization(GaussianApodization(sigma=sigma))
        elif apodization["type"] == 2:
            warnings.warn(
                "Zemax cosine-cubed apodization is not supported; "
                "the pupil is uniform.",
                stacklevel=2,
            )

    def _configure_ray_aiming(self) -> None:
        """Use real ray aiming (Optiland's robust aimer) where the file asks for it."""
        if self.data.get("ray_aiming") == "real":
            self.optic.ray_tracer.set_aiming("robust")

    def _configure_fields(self) -> None:
        """Configure the field group on the optic."""
        self.optic.fields.set_type(field_type=self.data["fields"]["type"])

        field_x = self.data["fields"]["x"]
        field_y = self.data["fields"]["y"]

        vig_x = self.data["fields"].get("vignette_compress_x", [0.0] * len(field_x))
        vig_y = self.data["fields"].get("vignette_compress_y", [0.0] * len(field_y))

        try:
            dx = self.data["fields"]["vignette_decenter_x"]
            dy = self.data["fields"]["vignette_decenter_y"]
            if any(dx) or any(dy):
                print("Warning: Vignette decentering is not supported.")
        except KeyError:
            pass

        weights = self.data["fields"].get("weights", [1.0] * len(field_x))
        for k in range(len(field_x)):
            self.optic.fields.add(
                x=field_x[k],
                y=field_y[k],
                vx=vig_x[k],
                vy=vig_y[k],
                weight=weights[k],
            )

    def _configure_wavelengths(self) -> None:
        """Configure the wavelength group on the optic."""
        wl_data = self.data["wavelengths"]["data"]
        if len(wl_data) == 0:
            return
        try:
            primary_idx = operator.index(self.data["wavelengths"]["primary_index"])
        except TypeError as exc:
            raise ValueError("Primary wavelength index must be an integer.") from exc
        if not 0 <= primary_idx < len(wl_data):
            raise ValueError("Primary wavelength is not present in the active data.")
        wl_weights = self.data["wavelengths"].get("weights", [1.0] * len(wl_data))
        for idx, value in enumerate(wl_data):
            self.optic.wavelengths.add(
                value=value,
                is_primary=(idx == primary_idx),
                weight=wl_weights[idx],
            )


def _read_multiconfig(
    converter: ZemaxToOpticConverter, source: str
) -> MultiConfiguration:
    """Convert all configurations of ``source`` into a MultiConfiguration."""
    src_handler = ZemaxFileSourceHandler(source)
    filename = src_handler.get_local_file()
    try:
        models = ZemaxDataParser(filename, converter.agf_dirs).parse_configurations()
        optics, varied, has_cb = [], set(), False
        for idx, model in enumerate(models):
            converter.data = model.to_dict()
            converter.current_cs = CoordinateSystem()
            optics.append(converter.convert())
            has_cb = has_cb or converter.has_coordinate_breaks
            if idx == 0 and model.multiconfig:
                varied = {
                    (converter.optic_surface_map[s], a)
                    for s, a in model.multiconfig.get("varied_surface_attrs", [])
                    if s in converter.optic_surface_map
                }
        return link_configurations(optics, varied, has_cb)
    finally:
        src_handler.cleanup()
