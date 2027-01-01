"""OSLO to Optic Converter

Converts an OsloDataModel into an Optiland Optic object.

Kramer Harrison, 2026
"""

from __future__ import annotations

import cmath
import math
import re
import warnings
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.coatings import CartesianJonesCoating
from optiland.fields.field_types import ObjectHeightField
from optiland.fileio._surface_common import remove_paraxial_shape
from optiland.fileio.base import BaseOpticReader
from optiland.fileio.oslo.constants import (
    OBJECT_INFINITY_THRESHOLD,
    THICKNESS_INFINITY_THRESHOLD,
)
from optiland.fileio.oslo.reader._materials import (  # noqa: F401
    _MANUFACTURER_PREFIXES,
    _OSLO_GLASS_FALLBACK,
    _MaterialResolverMixin,
)
from optiland.fileio.oslo.reader.apertures import physical_aperture
from optiland.fileio.oslo.reader.configurations import select_configuration
from optiland.fileio.oslo.reader.coordinates import surface_coordinates
from optiland.fileio.oslo.reader.geometry import surface_geometry
from optiland.fileio.oslo.reader.parser import OsloDataParser
from optiland.fileio.oslo.reader.pickups import resolve_pickups
from optiland.fileio.oslo.reader.solves import SOLVES, apply_solve, check_solve
from optiland.fileio.oslo.validation import validate_object_na
from optiland.materials import BaseMaterial, IdealMaterial, Material
from optiland.optic import Optic
from optiland.phase import LinearGratingPhaseProfile

if TYPE_CHECKING:
    from collections.abc import Mapping

    from optiland.fileio.oslo.model import OsloDataModel


class OsloToOpticConverter(_MaterialResolverMixin, BaseOpticReader):
    """Converts an OsloDataModel into an Optic object.

    Args:
        oslo_data: OsloDataModel containing the OSLO optical system data.
    """

    def __init__(
        self,
        oslo_data: OsloDataModel | None = None,
        *,
        strict: bool = False,
        configuration: int = 1,
        material_overrides: Mapping[str, BaseMaterial] | None = None,
    ):
        self.data = oslo_data
        self.strict = strict
        self.configuration = configuration
        self.material_overrides = {}
        for name, material in (material_overrides or {}).items():
            if (
                not isinstance(name, str)
                or not name.strip()
                or not isinstance(material, BaseMaterial)
                or name.casefold() in self.material_overrides
            ):
                raise ValueError(
                    "material_overrides requires unique nonempty names "
                    "and material objects"
                )
            self.material_overrides[name.casefold()] = deepcopy(material)
        self._warned_missing_catalogs: set[str] = set()
        self.optic: Optic | None = None

    def read(self, source: str) -> Optic:
        """Read an OSLO file and return a fully-configured Optic.

        Args:
            source: Local file path to a .len file.

        Returns:
            A configured Optic instance.
        """
        self.data = OsloDataParser(source, strict=self.strict).parse()
        return self.convert()

    def convert(self) -> Optic:
        """Convert the stored OSLO data model into an Optic object.

        Returns:
            The fully-configured Optic instance.
        """
        if self.data is None:
            raise ValueError("No OSLO data to convert.")
        if self.strict and self.data.diagnostics:
            diagnostic = self.data.diagnostics[0]
            raise ValueError(
                f"OSLO {diagnostic.command} at line {diagnostic.line}, surface "
                f"{diagnostic.surface}: {diagnostic.message}; strict conversion "
                "requires a prescription without unsupported commands"
            )

        prescription = self.data
        try:
            self.data = select_configuration(prescription, self.configuration)
            self.data.surfaces = resolve_pickups(self.data.surfaces)
            self._validate_catalog_references()
            self._build_optic()
            self._apply_solves()
            self._apply_image_focus()
            return self.optic
        finally:
            # Overrides and solved values belong to this conversion only. The
            # next selection must start from the original base, even on failure.
            self.data = prescription

    def _apply_image_focus(self) -> None:
        """Move the detector by OSLO's defocus after nominal solves and pickups."""
        image_index = max(self.data.surfaces)
        shift = self.data.surfaces[image_index].get("TH", 0.0)
        image = self.optic.surfaces[image_index]
        image.thickness = 0.0
        if not shift:
            return
        if image_index < 2:
            raise ValueError("OSLO image focus shift requires an interior surface")
        if "GC" in self.data.surfaces[image_index]:
            raise ValueError(
                "OSLO image focus shift with a global reference is not mapped"
            )

        # Image TH adds to the preceding nominal gap; it does not advance a
        # nonexistent next surface. Apply it after solves so PY=0 may retain
        # deliberate defocus. Program Reference pp. 46 and 122:
        # https://lambdares.com/hubfs/Support/support/oslo/oslo_releases/OSLOProgramReference.pdf#page=60
        if self._coordinates:
            # Reuse the coordinate convention, including bends and returns,
            # rather than moving a tilted image leg along global z.
            surfaces = deepcopy(self.data.surfaces)
            previous = surfaces[image_index - 1]
            previous["TH"] = previous.get("TH", 0.0) + shift
            position = surface_coordinates(surfaces, self.data.units)[image_index]
            for axis in ("x", "y", "z"):
                setattr(image.geometry.cs, axis, be.array(position[axis]))
        else:
            image.geometry.cs.z = image.geometry.cs.z + shift * self.data.units
        self.optic.surfaces[image_index - 1].thickness += shift * self.data.units
        if image.is_stop:
            # Moving the stop moves its entrance pupil. Preserve OSLO's beam
            # specification with the new pupil while keeping nominal GIH fields.
            self._configure_aperture()
            self._configure_telecentric_launch()

    def _build_optic(self) -> None:
        """Build from the current resolved prescription without applying solves."""
        self.optic = Optic(self.data.name)
        self.optic.obj_space_telecentric = self.data.settings.get("telecentric", False)
        self.optic.fields.set_telecentric(self.optic.obj_space_telecentric)
        self._configure_surfaces()
        self._configure_wavelengths()
        self._configure_aperture()
        self._configure_fields()
        self._configure_telecentric_launch()

    def _configure_telecentric_launch(self) -> None:
        """Adapt supported TELE prescriptions to the native real-ray launcher."""
        if not self.optic.obj_space_telecentric:
            return
        if (
            self.optic.object_surface.is_infinite
            or not isinstance(self.optic.fields.field_definition, ObjectHeightField)
            or float(
                self.optic.object_surface.material_post.n(
                    self.optic.primary_wavelength
                ).item()
            )
            != 1
            or not self.optic.surfaces.build_paraxial_path().entry_is_positive_z
        ):
            message = (
                "OSLO TELE real-ray launch currently requires finite object-height "
                "fields in air and entry along +z"
            )
            if self.strict:
                raise ValueError(message)
            warnings.warn(message, UserWarning, stacklevel=3)
            return
        if self.optic.aperture.ap_type != "objectNA":
            # Keep the axial cone fixed while allowing every field point's
            # chief ray to launch parallel to the axis. The native TELE aimer
            # expects the cone's sine as an object-NA aperture in air.
            slope = abs(float(self.optic.paraxial.marginal_ray()[1][0].item()))
            self.optic.set_aperture("objectNA", math.sin(math.atan(slope)))
        if not 0 < self.optic.aperture.value < 1:
            raise ValueError(
                "OSLO TELE launch requires object NA strictly between 0 and 1"
            )

    def _configure_surfaces(self) -> None:
        """Configure all surfaces on the optic."""
        coordinate_commands = {
            "DCX",
            "DCY",
            "DCZ",
            "TLA",
            "TLB",
            "TLC",
            "GC",
            "RCO",
            "BEN",
            "TOX",
            "TOY",
            "TOZ",
        }
        has_coord_transform = any(
            coordinate_commands.intersection(sd) for sd in self.data.surfaces.values()
        )

        # Determine if any surface is explicitly marked as the stop
        has_stop = any(sd.get("AST", False) for sd in self.data.surfaces.values())
        self._coordinates = (
            surface_coordinates(self.data.surfaces, self.data.units)
            if has_coord_transform
            else {}
        )

        for idx in sorted(self.data.surfaces.keys()):
            surf_data = self.data.surfaces[idx]

            # OSLO convention: if no stop is specified, it's surface 1
            if not has_stop and idx == 1:
                surf_data["AST"] = True

            self._configure_surface(idx, surf_data, has_coord_transform)

    @staticmethod
    def _material_lookup(name: str, **kwargs: Any) -> Material:
        """Look a name up in the material database."""
        return Material(name, **kwargs)

    def _report(self, message: str, stacklevel: int) -> None:
        """Raise ``message`` as an error in strict mode, otherwise warn.

        Args:
            message: Text of the error or warning.
            stacklevel: Warning stack level, counted from this method.
        """
        if self.strict:
            raise ValueError(message)
        warnings.warn(message, UserWarning, stacklevel=stacklevel)

    def _check_low_order_sag(self, index: int, data: dict[str, Any]) -> None:
        """Report low-order asphere terms that native paraxial analysis ignores."""
        # Native scalar traces use the base radius only. Constant, linear and
        # quadratic sag terms can change the vertex, normal or paraxial power.
        low_order = {"ASR": (1,), "ARA": (1, 2), "ASX": tuple(range(6))}
        if any(data.get(f"AS{i}", 0) for i in low_order.get(data.get("ASP"), ())):
            self._report(
                f"OSLO asphere at surface {index} has low-order sag terms ignored "
                "by native paraxial analysis; real-ray geometry is retained, but "
                "paraxial pupils, fields and solves may be inaccurate",
                stacklevel=5,
            )

    @staticmethod
    def _surface_thickness(index: int, data: dict[str, Any]) -> float:
        """Return a surface thickness in lens units, mapping huge values to inf."""
        th = data.get("TH", 0.0)
        # Object conjugates have a documented cutoff below the large sentinel
        # used for other distances (sometimes saved as 9.9999999996e+09).
        infinity_threshold = (
            OBJECT_INFINITY_THRESHOLD if index == 0 else THICKNESS_INFINITY_THRESHOLD
        )
        if abs(th) >= infinity_threshold:
            th = be.inf if th > 0 else -be.inf
        return th

    def _apply_perfect_imagery(
        self, data: dict[str, Any], params: dict[str, Any], scale: float
    ) -> None:
        """Map a PFL perfect-imagery surface to a paraxial thin lens."""
        if "PFL" not in data:
            return
        self._report(
            "OSLO PFL perfect imagery is approximated by a paraxial thin lens",
            stacklevel=5,
        )
        params["surface_type"] = "paraxial"
        params["f"] = data["PFL"] * scale
        remove_paraxial_shape(params)

    def _apply_grating(
        self, data: dict[str, Any], params: dict[str, Any], scale: float
    ) -> None:
        """Map GSP/GOR grating spacing and order to a linear phase profile."""
        if "GSP" not in data and "GOR" not in data:
            return
        spacing, order = data.get("GSP", 0.0), data.get("GOR", 1)
        if int(order) != order or spacing < 0 or (spacing == 0 and order != 0):
            raise ValueError(
                "OSLO GSP requires positive spacing and GOR an integer order"
            )
        if spacing and order and params["surface_type"] == "paraxial":
            self._report(
                f"OSLO grating (GSP, GOR) at surface {params['index']} is ignored, "
                "because the surface is read as a paraxial thin lens (PFL)",
                stacklevel=5,
            )
        elif spacing and order:
            params["phase_profile"] = LinearGratingPhaseProfile(
                spacing * scale, angle=math.pi / 2, order=int(order)
            )

    def _configure_surface(
        self, index: int, data: dict[str, Any], has_coord_transform: bool
    ) -> None:
        scale = self.data.units
        surface_params = surface_geometry(data, scale)
        self._check_low_order_sag(index, data)
        surface_params["index"] = index
        surface_params["is_stop"] = data.get("AST", False)

        th = self._surface_thickness(index, data)
        surface_params["thickness"] = th * scale

        self._apply_perfect_imagery(data, surface_params, scale)
        self._apply_grating(data, surface_params, scale)

        # Handle material
        material_raw = data.get("material", "AIR")
        surface_params["material"] = self._resolve_material(
            material_raw, data.get("glass_wavelengths")
        )

        if any(re.fullmatch(r"J[AP][ABCD]", key) for key in data):
            if index == 0:
                raise ValueError("OSLO Jones elements on the object are not mapped")
            # Program Reference pp. 106-107: amplitudes, phase in degrees,
            # identity defaults and an unchanged local Z field component.
            surface_params["coating"] = CartesianJonesCoating(
                *(
                    data.get(f"JA{entry}", 1.0 if entry in "AD" else 0.0)
                    * cmath.exp(1j * math.radians(data.get(f"JP{entry}", 0.0)))
                    for entry in "ABCD"
                )
            )

        aperture_data = self._neutral_aperture_holes(index, data, surface_params)
        surface_params["aperture"] = physical_aperture(
            aperture_data, scale, self.data.settings.get("aperture_check", True)
        )

        if has_coord_transform:
            surface_params.pop("thickness")
            surface_params.update(self._coordinates[index])

        self.optic.surfaces.add(**surface_params)
        if has_coord_transform:
            self.optic.surfaces[index].thickness = th * scale

    @staticmethod
    def _is_vacuum(material: Any) -> bool:
        """Return True for an ideal material with n = 1 and k = 0."""
        return (
            type(material) is IdealMaterial
            and material.n(0.55).item() == 1
            and material.k(0.55).item() == 0
        )

    @classmethod
    def _is_plain_air_plane(
        cls, previous: Any, data: dict[str, Any], params: dict[str, Any]
    ) -> bool:
        """Return True for a standard flat air surface that follows vacuum."""
        material = params["material"]
        if not (isinstance(material, str) and material == "air"):
            return False
        if not cls._is_vacuum(previous):
            return False
        is_flat = (
            params["surface_type"] == "standard"
            and math.isinf(params["radius"])
            and "phase_profile" not in params
        )
        return is_flat and not any(re.fullmatch(r"J[AP][ABCD]", key) for key in data)

    def _neutral_aperture_holes(
        self, index: int, data: dict[str, Any], surface_params: dict[str, Any]
    ) -> dict[str, Any]:
        """Retain undeviated holes only on plain air-to-air planes.

        Their interior and exterior have identical interaction, so retaining
        a drawing outline is exact. Other holes require per-ray interaction
        and media decisions that a transmitting aperture cannot represent.
        """
        apertures = data.get("special_apertures", {})
        if not any(spec.get("AAC") == 1 for spec in apertures.values()):
            return data
        previous = self.optic.surfaces[index - 1].material_post if index else None
        neutral = self._is_plain_air_plane(previous, data, surface_params)
        if neutral:
            return data
        self._report(
            f"OSLO undeviated hole at surface {index} requires a plain air-to-air "
            "plane; powered, reflecting and polarization interactions are not mapped",
            stacklevel=4,
        )
        return {
            **data,
            "special_apertures": {
                key: spec for key, spec in apertures.items() if spec.get("AAC") != 1
            },
        }

    def _configure_aperture(self) -> None:
        aperture_data = self.data.aperture or {"EPD": 2.0}
        if (
            "FNO" in aperture_data
            and self.optic.object_surface.is_infinite
            and float(
                self.optic.surfaces[-1]
                .material_pre.n(self.optic.primary_wavelength)
                .item()
            )
            == 1.0
            and 0 < float(self.optic.paraxial.f2()) < math.inf
        ):
            self.optic.set_aperture("imageFNO", aperture_data["FNO"])
            return
        if "EPD" in aperture_data:
            # The shared model's EPD is twice OSLO's EBR, the radius at surface 1
            # (Program Reference p. 120). For finite objects, this plane need
            # not coincide with the entrance pupil.
            diameter = aperture_data["EPD"] * self.data.units
            self.optic.set_aperture("EPD", 1.0)
            if not self.optic.object_surface.is_infinite:
                height = abs(float(self.optic.paraxial.marginal_ray()[0][1].item()))
                if not math.isfinite(height) or height == 0:
                    raise ValueError("EBR requires a finite nonzero beam at surface 1")
                diameter /= 2 * height
            self.optic.set_aperture("EPD", diameter)

        if "NAO" in aperture_data:
            value = aperture_data["NAO"]
            validate_object_na(self.optic, value)
            self.optic.set_aperture("objectNA", value)
        if any(key in aperture_data for key in ("NAP", "FNO", "PUK")):
            # OSLO's image NA is an aplanatic paraxial specification. Scale a
            # unit pupil using its image-space reduced slope (n * u).
            self.optic.set_aperture("EPD", 1.0)
            _, slopes = self.optic.paraxial.marginal_ray()
            n_image = self.optic.surfaces[-1].material_pre.n(
                self.optic.primary_wavelength
            )
            reduced_slope = abs(float((n_image * slopes[-2]).item()))
            target = aperture_data.get("NAP")
            if "FNO" in aperture_data:
                target = 1 / (2 * aperture_data["FNO"])
            elif "PUK" in aperture_data:
                target = aperture_data["PUK"] * float(n_image.item())
            if reduced_slope == 0:
                raise ValueError("NAP cannot define an aperture for an afocal system")
            self.optic.set_aperture("EPD", target / reduced_slope)

    def _gaussian_field(self, y_coords: list[float]) -> tuple[str, list[float]]:
        """Convert a Gaussian image height to an angle or object height."""
        height = y_coords[0] * self.data.units
        if self.optic.object_surface.is_infinite:
            return "angle", [
                math.degrees(math.atan(height / float(self.optic.paraxial.f2())))
            ]
        return "object_height", [
            height / float(self.optic.paraxial.magnification()) / self.data.units
        ]

    def _scaled_field_coordinates(
        self, field_type: str, y_coords: list[float]
    ) -> tuple[str, list[float]]:
        """Map OSLO field values to Optiland's field type and units."""
        # If object is at infinity, ObjectHeightField is invalid in Optiland.
        # OSLO often uses OBH even for infinite objects, encoding the angle.
        # OSLO OBH sign convention: negative means below axis - take abs().
        if field_type == "object_height" and self.optic.object_surface.is_infinite:
            distance = self.data.surfaces[0].get("TH", 1e10)
            return "angle", [
                abs(float(be.degrees(be.arctan(y / distance)))) for y in y_coords
            ]
        if field_type == "angle":
            # ANG is always positive in OSLO for the max half-angle.
            return field_type, [abs(y) for y in y_coords]
        return field_type, [y * self.data.units for y in y_coords]

    def _add_field_points(
        self, field_type: str, points: dict[Any, Any], maximum: float
    ) -> None:
        """Add the explicit field table, given as fractions of the maximum field."""
        for point in points.values():
            coords = dict(point)
            for axis in ("x", "y"):
                fraction = point[axis]
                coords[axis] = (
                    math.degrees(math.atan(fraction * math.tan(math.radians(maximum))))
                    if field_type == "angle"
                    else fraction * maximum
                )
            self.optic.fields.add(**coords)

    def _configure_fields(self) -> None:
        field_data = self.data.fields
        field_type = field_data.get("type", "angle")
        y_coords = field_data.get("y", [0.0])

        if field_type == "gaussian_image_height":
            field_type, y_coords = self._gaussian_field(y_coords)
        field_type, y_coords = self._scaled_field_coordinates(field_type, y_coords)

        # The reference field must stay below 90 degrees even in OSLO's
        # separate WARM mode (Program Reference p. 215). Our ordinary field
        # mapping uses tan/atan, which would fold 100 degrees onto -80 degrees.
        # https://lambdares.com/hubfs/Support/support/oslo/oslo_releases/OSLOProgramReference.pdf#page=229
        if field_type == "angle" and any(abs(y) >= 90 for y in y_coords):
            raise ValueError("OSLO angular reference must be less than 90 degrees")

        self.optic.fields.set_type(field_type)

        if "points" in field_data:
            self._add_field_points(field_type, field_data["points"], y_coords[0])
            if self.optic.fields.num_fields:
                return

        # OSLO stores only the maximum field value.  Expand to three standard
        # field points (on-axis, 0.7×max, full field) for usable analysis.
        max_y = max((abs(y) for y in y_coords), default=0.0)
        fields_to_add = [0.0, round(0.7 * max_y, 8), max_y] if max_y > 0.0 else [0.0]

        for y in fields_to_add:
            self.optic.fields.add(y=y, x=0.0)

    def _apply_solves(self) -> None:
        """Apply surface-specific solves, retaining saved values on warned failures."""
        applied: list[tuple[int, str, float]] = []
        for index in sorted(self.data.surfaces):
            for command in SOLVES:
                if command in self.data.surfaces[index]:
                    self._apply_solve(index, command, applied)

    def _apply_solve(
        self, index: int, command: str, applied: list[tuple[int, str, float]]
    ) -> None:
        """Apply one solve, restoring the saved prescription if it fails."""
        data = self.data.surfaces[index]
        saved = self.optic.to_dict()
        saved_surfaces = deepcopy(self.data.surfaces)
        try:
            self._solve_and_verify(index, command, data, applied)
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            self.data.surfaces = saved_surfaces
            self.optic = Optic.from_dict(saved)
            message = f"OSLO {command} at surface {index}: {exc}"
            if self.strict:
                raise ValueError(message) from exc
            warnings.warn(
                message + "; retained saved prescription",
                UserWarning,
                stacklevel=4,
            )

    def _solve_and_verify(
        self,
        index: int,
        command: str,
        data: dict[str, Any],
        applied: list[tuple[int, str, float]],
    ) -> None:
        """Apply a solve, rebuild the optic and re-check every applied solve."""
        target = data[command]
        apply_solve(self.optic, index, command, target, self.data.units)
        key = "TH" if command in {"PY", "PYC", "EC"} else "RD"
        surface = self.optic.surfaces[index]
        value = surface.thickness if key == "TH" else surface.geometry.radius
        data[key] = float(be.asarray(value).item()) / self.data.units
        self.data.surfaces = resolve_pickups(self.data.surfaces)
        self._build_optic()
        # Recomputing dependent geometry, NAP/FNO/PUK or GIH may
        # change the rays used by this solve or an earlier one.
        # Accept only a prescription that still meets every target.
        pending = (index, command, target)
        for solve_index, solve_command, solve_target in [*applied, pending]:
            check_solve(
                self.optic,
                solve_index,
                solve_command,
                solve_target,
                self.data.units,
            )
        applied.append(pending)

    def _configure_wavelengths(self) -> None:
        wl_data = self.data.wavelengths
        values = wl_data.get("values", [0.58756])
        weights = wl_data.get("weights", [1.0] * len(values))
        primary_idx = wl_data.get("primary_index", 0)

        # OSLO wavelengths are in microns.
        for idx, val in enumerate(values):
            is_primary = idx == primary_idx
            w = weights[idx] if idx < len(weights) else 1.0
            self.optic.wavelengths.add(value=val, is_primary=is_primary, weight=w)
