"""Zemax Data Parser

Parses a Zemax OpticStudio .zmx file into a ZemaxDataModel. The parser uses
a dispatch table of per-operand handler methods to process each line.

Kramer Harrison, 2024
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.fileio.zemax.model import ZemaxDataModel
from optiland.fileio.zemax.reader._apertures import build_aperture
from optiland.fileio.zemax.reader._fields import (
    finalize_fields,
    publish_fields,
    publish_wavelengths,
)
from optiland.fileio.zemax.reader._glass import (
    GlassCatalogs,
    catalog_candidates,
    closest_to_line,
    is_placeholder,
    load_glass_catalogs,
    model_glass_values,
)
from optiland.fileio.zemax.reader._multiconfig import (
    ZemaxMultiConfigData,
    build_configuration_models,
    finalize_surfaces,
    warn_unsupported_operands,
)
from optiland.fileio.zemax.reader._pickups import (
    ZemaxPickup,
    renumber_pickup_sources,
)
from optiland.materials import (
    AbbeMaterial,
    BaseMaterial,
    IdealMaterial,
    OptilandMaterialWarning,
)
from optiland.materials.agf import agf_search_dirs

if TYPE_CHECKING:
    from optiland.physical_apertures import BaseAperture


class ZemaxDataParser:
    """Parses a Zemax .zmx file into a ZemaxDataModel.

    Args:
        filename: Path to the .zmx file to parse.
        agf_dirs: Folders to search for the GCAT catalogs as AGF files; see
            ``agf_search_dirs``. If None, ``OPTILAND_AGF_PATH`` is used.

    Attributes:
        filename: The file path being parsed.
        data_model: The ZemaxDataModel being populated during parsing.
    """

    def __init__(self, filename: str, agf_dirs=None) -> None:
        self.filename = filename
        self.agf_dirs = agf_search_dirs(agf_dirs)
        self._reset_state()

        # Operand dispatch table — maps operand string to handler method
        self._operand_table = {
            "NAME": self._read_name,
            "FNUM": self._read_fno,
            "ENPD": self._read_epd,
            "OBNA": self._read_object_na,
            "FLOA": self._read_floating_stop,
            "GFAC": self._read_apodization,
            "FTYP": self._read_config_data,
            "XFLD": self._read_x_fields,
            "YFLD": self._read_y_fields,
            "XFLN": self._read_x_fields,
            "YFLN": self._read_y_fields,
            "WAVL": self._read_wavelength_list,
            "WWGT": self._read_wavelength_weights,
            "WAVM": self._read_wavelength,
            "PWAV": self._read_primary_wave,
            "SURF": self._read_surface,
            "TYPE": self._read_surf_type,
            "PARM": self._read_surface_parameter,
            "SCBD": self._read_tilt_decenter,
            "CURV": self._read_radius,
            "DISZ": self._read_thickness,
            "CONI": self._read_conic,
            "PZUP": self._read_thickness_pickup,
            "PKUP": self._read_conic_pickup,
            "PPAR": self._read_parameter_pickup,
            "GLAS": self._read_glass,
            "STOP": self._read_stop,
            "HIDE": self._read_hide,
            "DIAM": self._read_diameter,
            "MODE": self._read_mode,
            "GCAT": self._read_glass_catalog,
            "RAIM": self._read_ray_aiming,
            "FWGN": self._read_field_weights,
            "VDXN": self._read_vignette_decenter_x,
            "VDYN": self._read_vignette_decenter_y,
            "VCXN": self._read_vignette_compress_x,
            "VCYN": self._read_vignette_compress_y,
            "VANN": self._read_vignette_tangent_angle,
            "CLAP": self._read_circular_aperture,
            "FLAP": self._read_floating_aperture,
            "OBSC": self._read_obscuration,
            "SQAP": self._read_rectangular_aperture,
            "SQOB": self._read_rectangular_obscuration,
            "ELAP": self._read_elliptical_aperture,
            "ELOB": self._read_elliptical_obscuration,
            "SPID": self._read_spider,
            "USAP": self._read_unsupported_aperture,
            "OBDC": self._read_aperture_decenter,
            "MNUM": self._read_multiconfig_header,
        }

    def _reset_state(self) -> None:
        """Start a new data model and clear the state of a parse in progress.

        Called before each encoding attempt, so that an attempt that fails
        part way through, or decodes to text without aperture data, leaves
        nothing behind for the next one.
        """
        self.data_model = ZemaxDataModel()
        self._current_surf = -1
        self._current_surf_data: dict[str, Any] = {}
        self._medium = "air"  # the medium before the in-progress surface
        self._current_aperture_offset = (0.0, 0.0)
        self._current_aperture_shape = None
        self._declared_field_count: int | None = None
        self._declared_wavelength_count: int | None = None
        self._raw_fields: dict[str, list[float]] = {}
        self._wavelength_slots: dict[int, tuple[float, float]] = {}
        self._indexed_slots: set[int] = set()  # slots given by a WAVM record
        self._listed_weights: dict[int, float] = {}  # from WWGT, by slot
        self._primary_wavelength_slot: int | None = None
        self._in_mce: bool = False
        self._multiconfig: ZemaxMultiConfigData | None = None
        self._read_config_data(["FTYP"])

    def _parse_lines(self) -> None:
        """Read and tokenize the file into raw, unfinalized parser state."""
        encodings = ["utf-16", "utf-8", "iso-8859-1"]
        success = False
        for encoding in encodings:
            # Decode the whole file before parsing any of it: the file is read
            # in chunks, so a decode error can come after lines were parsed.
            try:
                with open(self.filename, encoding=encoding) as fh:
                    lines = fh.readlines()
            except (UnicodeError, UnicodeDecodeError):
                continue

            self._reset_state()
            for line in lines:
                if self._in_mce:
                    if self._multiconfig is not None:
                        self._multiconfig.add_line(line)
                    continue
                tokens = line.split()
                if not tokens:
                    continue
                operand = tokens[0]
                if operand in self._operand_table:
                    self._operand_table[operand](tokens)

            if self.data_model.aperture:
                success = True
                break

        if not success:
            raise ValueError("Failed to read Zemax file.")

        self._finalize_surface()

    def parse(self) -> ZemaxDataModel:
        """Read the Zemax file and extract optical data into a ZemaxDataModel.

        Tries UTF-16 LE, UTF-8, and ISO-8859-1 encodings in that order.

        Returns:
            A populated ZemaxDataModel.

        Raises:
            ValueError: If the file cannot be read or contains no aperture data.
        """
        self._parse_lines()
        self._finalize_model(self.data_model, self._raw_fields, self._wavelength_slots)
        if self._multiconfig is not None and self._multiconfig.num_configs > 1:
            self.data_model.multiconfig = self._multiconfig.to_metadata()
        return self.data_model

    def parse_configurations(self) -> list[ZemaxDataModel]:
        """Parse every configuration defined in the file's MCE section."""
        self._parse_lines()
        mc = self._multiconfig
        if mc is None or mc.num_configs <= 1:
            if mc is not None:
                warn_unsupported_operands(mc.unsupported_operands)
            self._finalize_model(
                self.data_model, self._raw_fields, self._wavelength_slots
            )
            return [self.data_model]
        return build_configuration_models(
            self.data_model,
            mc,
            self._raw_fields,
            self._wavelength_slots,
            self._finalize_model,
        )

    def _read_multiconfig_header(self, data: list[str]) -> None:
        """Read ``MNUM <num_configs> <active_config>`` and enter MCE mode."""
        num_configs = int(data[1]) if len(data) > 1 else 1
        active_config = int(data[2]) if len(data) > 2 else 1
        self._multiconfig = ZemaxMultiConfigData(
            num_configs=max(1, num_configs),
            active_config=active_config,
        )
        self._in_mce = True

    # ------------------------------------------------------------------
    # Per-operand handlers
    # ------------------------------------------------------------------

    def _read_name(self, data: list[str]) -> None:
        self.data_model.name = " ".join(data[1:])

    def _read_fno(self, data: list[str]) -> None:
        if int(data[2]) == 0:
            self.data_model.aperture["imageFNO"] = float(data[1])
        elif int(data[2]) == 1:
            self.data_model.aperture["paraxialImageFNO"] = float(data[1])

    def _read_epd(self, data: list[str]) -> None:
        self.data_model.aperture["EPD"] = float(data[1])

    def _read_object_na(self, data: list[str]) -> None:
        if int(data[2]) == 0:
            self.data_model.aperture["objectNA"] = float(data[1])
        elif int(data[2]) == 1:
            self.data_model.aperture["object_cone_angle"] = float(data[1])

    def _read_apodization(self, data: list[str]) -> None:
        """Read the pupil apodization: ``GFAC <factor> <type>``.

        Type 0 is uniform, 1 Gaussian (amplitude ``exp(-G * rho**2)`` over the
        normalized pupil radius ``rho``, with ``G`` the factor) and 2 cosine
        cubed.
        """
        if len(data) < 3:
            return
        self.data_model.apodization = {
            "factor": float(data[1]),
            "type": int(float(data[2])),
        }

    def _read_floating_stop(self, data: list[str]) -> None:
        self.data_model.aperture["floating_stop"] = True

    def _read_config_data(self, data: list[str]) -> None:
        # Legacy ZEMAX files (e.g. VERS 6133) emit FTYP with only 1-2 tokens
        # where the current format has 8. Read defensively so a short FTYP
        # falls back to defaults instead of raising IndexError.
        def _safe_int(idx: int, default: int = 0) -> int:
            if idx >= len(data):
                return default
            tok = data[idx]
            if not tok:
                return default
            try:
                return int(tok)
            except ValueError:
                return default

        # Defaults describe legacy files; only declared non-negative counts
        # constrain incoming records. In particular, zero is authoritative.
        field_count = _safe_int(3, -1)
        wavelength_count = _safe_int(4, -1)
        self._declared_field_count = field_count if field_count >= 0 else None
        self._declared_wavelength_count = (
            wavelength_count if wavelength_count >= 0 else None
        )
        fields = self.data_model.fields
        fields["type"] = {
            0: "angle",
            1: "object_height",
            2: "paraxial_image_height",
            3: "real_image_height",
            4: "theodolite_angle",
        }.get(_safe_int(1, 0), "unsupported")
        fields["object_space_telecentric"] = _safe_int(2, 0) == 1
        fields["afocal_image_space"] = _safe_int(7, 0) == 1
        self._sync_fields()
        self._sync_wavelengths()

    def _read_field_column(self, key: str, data: list[str]) -> None:
        """Retain the latest full column so later declarations can expand it."""
        self._raw_fields[key] = [float(v) for v in data[1:]]
        self._sync_fields()

    def _sync_fields(self) -> None:
        """Publish bounded columns and align defaults only for omitted axes."""
        publish_fields(
            self.data_model.fields, self._raw_fields, self._declared_field_count
        )

    def _read_x_fields(self, data: list[str]) -> None:
        self._read_field_column("x", data)

    def _read_y_fields(self, data: list[str]) -> None:
        self._read_field_column("y", data)

    def _read_wavelength(self, data: list[str]) -> None:
        """Read one ``WAVM`` record: slot, wavelength in microns and weight."""
        slot = int(data[1])
        if slot < 1:
            return
        val = float(data[2])
        weight = float(data[3]) if len(data) > 3 else 1.0
        self._wavelength_slots[slot] = (val, weight)
        self._indexed_slots.add(slot)
        self._sync_wavelengths()

    def _read_wavelength_list(self, data: list[str]) -> None:
        """Read a legacy ``WAVL`` record: the wavelengths in microns of slots 1, 2...

        A slot given by a ``WAVM`` record keeps that record's values.
        """
        for slot, token in enumerate(data[1:], start=1):
            if slot not in self._indexed_slots:
                weight = self._listed_weights.get(slot, 1.0)
                self._wavelength_slots[slot] = (float(token), weight)
        self._sync_wavelengths()

    def _read_wavelength_weights(self, data: list[str]) -> None:
        """Read a legacy ``WWGT`` record: the weights of slots 1, 2..."""
        for slot, token in enumerate(data[1:], start=1):
            self._listed_weights[slot] = float(token)
            if slot in self._wavelength_slots and slot not in self._indexed_slots:
                value, _ = self._wavelength_slots[slot]
                self._wavelength_slots[slot] = (value, self._listed_weights[slot])
        self._sync_wavelengths()

    def _read_primary_wave(self, data: list[str]) -> None:
        self._primary_wavelength_slot = int(data[1])
        self._sync_wavelengths()

    def _sync_wavelengths(self) -> None:
        """Publish active slots in order without losing PWAV slot identity."""
        publish_wavelengths(
            self.data_model.wavelengths,
            self._wavelength_slots,
            self._declared_wavelength_count,
            self._primary_wavelength_slot,
        )

    def _read_surface(self, data: list[str]) -> None:
        self._store_current_surface()
        self._current_surf += 1
        self._current_aperture_offset = (0.0, 0.0)
        self._current_aperture_shape = None
        self._current_surf_data = {
            "type": "standard",
            "is_stop": False,
            "conic": 0.0,
            "material": "air",
            "aperture": None,
        }

    def _read_radius(self, data: list[str]) -> None:
        try:
            self._current_surf_data["radius"] = 1.0 / float(data[1])
        except ZeroDivisionError:
            self._current_surf_data["radius"] = be.inf
        # CURV <c> 4 <source> <scale> <column>: solve type 4 is a pickup. It
        # scales the source curvature and has no offset.
        if len(data) > 5 and data[2] == "4":
            source, scale, column = (float(v) for v in data[3:6])
            self._add_pickup("radius", source, scale, 0.0, column)

    def _read_thickness(self, data: list[str]) -> None:
        if data[1] == "INFINITY":
            self._current_surf_data["thickness"] = be.inf
        else:
            self._current_surf_data["thickness"] = float(data[1])

    def _read_conic(self, data: list[str]) -> None:
        self._current_surf_data["conic"] = float(data[1])

    def _read_thickness_pickup(self, data: list[str]) -> None:
        # PZUP <source> <scale> <offset> <column>
        source, scale, offset, column = (float(v) for v in data[1:5])
        self._add_pickup("thickness", source, scale, offset, column)

    def _read_conic_pickup(self, data: list[str]) -> None:
        # PKUP <source> <scale> <column>: there is no offset.
        source, scale, column = (float(v) for v in data[1:4])
        self._add_pickup("conic", source, scale, 0.0, column)

    def _read_parameter_pickup(self, data: list[str]) -> None:
        # PPAR <parameter> <source> <scale> <offset> <column>
        parameter = int(data[1])
        source, scale, offset, column = (float(v) for v in data[2:6])
        self._add_pickup(f"param_{parameter - 1}", source, scale, offset, column)

    def _add_pickup(
        self, key: str, source: float, scale: float, offset: float, column: float
    ) -> None:
        """Record a pickup of a value of the in-progress surface.

        Args:
            key: The surface value picked up: ``radius``, ``thickness``,
                ``conic``, ``glass`` or ``param_<n>``.
            source: The number of the source surface in the file.
            scale: The factor applied to the source value.
            offset: The value added after scaling.
            column: The source column; 0 picks up the same value.
        """
        self._current_surf_data.setdefault("pickups", []).append(
            ZemaxPickup(
                key=key,
                target=self._current_surf,
                source=int(source),
                scale=scale,
                offset=offset,
                column=int(column),
            )
        )

    def _read_glass(self, data: list[str]) -> None:
        # GLAS <name> <solve> <?> <nd> <vd> ...: solve 1 marks a model glass,
        # and solve 2 a pickup, whose third field is the source surface. The
        # name is resolved once the whole file is read, so the result does
        # not depend on where GCAT appears.
        material_name = data[1]
        if material_name.upper() == "MIRROR":
            self._current_surf_data["material"] = "mirror"
            return
        if len(data) > 3 and data[2] == "2":
            self._add_pickup("glass", float(data[3]), 1.0, 0.0, 0.0)

        self._current_surf_data["material"] = material_name
        self._current_surf_data["model_glass"] = (
            len(data) > 2 and data[2] == "1"
        ) or material_name == "___BLANK"
        try:
            self._current_surf_data["index"] = float(data[4].replace(",", "."))
            self._current_surf_data["abbe"] = float(data[5].replace(",", "."))
        except (IndexError, ValueError):
            self._current_surf_data["index"] = None
            self._current_surf_data["abbe"] = None

        if not self._current_surf_data["model_glass"] and is_placeholder(
            self._current_surf_data
        ):
            self._current_surf_data["index"] = None
            self._current_surf_data["abbe"] = None

    def _resolve_glasses(self, model: ZemaxDataModel | None = None) -> None:
        """Replace each surface's glass name with a material.

        Glasses resolve the way OpticStudio resolves them: the GCAT catalogs
        are searched by exact name only. A name found in several of them is
        settled by the nd/vd on the GLAS line, then by GCAT order (see
        ``closest_to_line``). A glass found in none of them, a MIL-number
        name (``517642`` means nd = 1.517, vd = 64.2) and an explicit model
        glass become a model glass built from nd/vd; vd = 0 gives an
        undispersed ``IdealMaterial``.
        A catalog glass that had to be modelled emits a warning. There is no
        fuzzy search across all catalogs, so ``Material(name)`` lookups are
        not used here.

        A GCAT catalog found as an AGF file in ``agf_dirs`` is searched there
        instead of in the material database, and its glasses are evaluated
        from the catalog's own formula and coefficients (``AGFMaterial``).
        """
        target = self.data_model if model is None else model
        catalogs = load_glass_catalogs(target.glass_catalogs or [], self.agf_dirs)
        for index, surf in target.surfaces.items():
            # Only surfaces with a GLAS line (or GLSS override) carry "model_glass".
            if "model_glass" in surf:
                surf["material"] = self._resolve_glass(index, surf, catalogs)

    @classmethod
    def _resolve_glass(
        cls,
        surf_index: int,
        surf: dict[str, Any],
        catalogs: GlassCatalogs,
    ) -> BaseMaterial:
        name = surf["material"]
        if not surf.get("model_glass"):
            candidates = catalog_candidates(name, catalogs)
            if candidates:
                return closest_to_line(candidates, surf)

        index, abbe, model = model_glass_values(name, surf)
        if index is None or abbe is None or index <= 1.0:
            raise ValueError(
                f"Surface {surf_index}: glass {name} is not in the GCAT catalogs "
                f"{catalogs.names} and the file gives no nd/vd to model it from."
                " (nd = 1.5, vd = 40 is OpticStudio's placeholder.)"
            )
        if not model:
            warnings.warn(
                f"Surface {surf_index}: glass {name} is not in the GCAT catalogs "
                f"{catalogs.names}; modelled from nd = {index}, vd = {abbe}.",
                OptilandMaterialWarning,
                stacklevel=5,
            )
        if abbe <= 0.0:
            return IdealMaterial(n=index)
        return AbbeMaterial(index, abbe, model="buchdahl")

    def _read_stop(self, data: list[str]) -> None:
        self._current_surf_data["is_stop"] = True

    def _read_hide(self, data: list[str]) -> None:
        # The sixth number of a HIDE line is "Ignore This Surface"; the other
        # numbers read here are not needed.
        if len(data) > 6 and data[6] == "1":
            self._current_surf_data["ignored"] = True

    def _read_diameter(self, data: list[str]) -> None:
        # DIAM <semi-diameter> <solve> ...: solve 1 is a user-fixed ("U")
        # semi-diameter, 0 an automatic one recomputed by OpticStudio.
        self._current_surf_data["semi_diameter"] = float(data[1])
        self._current_surf_data["semi_diameter_fixed"] = (
            len(data) > 2 and data[2] == "1"
        )

    def _read_mode(self, data: list[str]) -> None:
        if data[1] != "SEQ":
            raise ValueError("Only sequential mode is supported.")

    def _read_ray_aiming(self, data: list[str]) -> None:
        # RAIM 0 <mode> ...: OpticStudio writes 0 first; the mode is 0 (off),
        # 1 (paraxial) or 2 (real ray aiming).
        modes = {"0": "off", "1": "paraxial", "2": "real"}
        if len(data) > 2 and data[2] in modes:
            self.data_model.ray_aiming = modes[data[2]]

    def _read_glass_catalog(self, data: list[str]) -> None:
        self.data_model.glass_catalogs = data[1:]

    def _read_surf_type(self, data: list[str]) -> None:
        self._current_surf_data["type"] = {
            "STANDARD": "standard",
            "EVENASPH": "even_asphere",
            "ODDASPHE": "odd_asphere",
            "COORDBRK": "coordinate_break",
            "TOROIDAL": "toroidal",
        }.get(data[1], data[1].lower())

    def _read_surface_parameter(self, data: list[str]) -> None:
        key = f"param_{int(data[1]) - 1}"
        self._current_surf_data[key] = float(data[2])

    def _read_tilt_decenter(self, data: list[str]) -> None:
        """Read a tilt and decenter attached to the surface (``SCBD``).

        ``SCBD <1 before | 2 after> <order> <after status> dx dy tilt_x
        tilt_y tilt_z``: the parameters of a coordinate break, applied in
        front of the surface or after it.

        The codes are those of OpticStudio's surface properties (ZPL
        ``SETSURFACEPROPERTY``): order 0 decenters then tilts, and 1 tilts
        then decenters; after status 0 is explicit, and other values pick up
        or reverse a surface's tilt and decenter. The reader does not resolve
        those, and warns. Other ``SCBD`` lines are not read, and warn too.
        """
        values = [float(v) for v in data[1:9]]
        values += [0.0] * (8 - len(values))
        kind, _, status = (int(v) for v in values[:3])
        surface = self._current_surf
        key = {1: "tilt_decenter_before", 2: "tilt_decenter_after"}.get(kind)
        if key is None:
            warnings.warn(
                f"Surface {surface}: SCBD {kind} is not read; only SCBD 1 and 2 "
                "(tilt and decenter before and after the surface) are.",
                stacklevel=4,
            )
            return
        if kind == 2 and status != 0:
            warnings.warn(
                f"Surface {surface}: the tilt and decenter after the surface is "
                f"a pickup or reverse (SCBD status {status}), which the reader "
                "does not resolve; it uses the values in the file as explicit.",
                stacklevel=4,
            )
        self._current_surf_data[key] = {
            "param_0": values[3],
            "param_1": values[4],
            "param_2": values[5],
            "param_3": values[6],
            "param_4": values[7],
            "param_5": values[1],
        }

    def _read_field_weights(self, data: list[str]) -> None:
        self._read_field_column("weights", data)

    def _read_vignette_decenter_x(self, data: list[str]) -> None:
        self._read_field_column("vignette_decenter_x", data)

    def _read_vignette_decenter_y(self, data: list[str]) -> None:
        self._read_field_column("vignette_decenter_y", data)

    def _read_vignette_compress_x(self, data: list[str]) -> None:
        self._read_field_column("vignette_compress_x", data)

    def _read_vignette_compress_y(self, data: list[str]) -> None:
        self._read_field_column("vignette_compress_y", data)

    def _read_vignette_tangent_angle(self, data: list[str]) -> None:
        self._read_field_column("vignette_tangent_angle", data)

    def _read_circular_aperture(self, data: list[str]) -> None:
        self._set_aperture_shape("circular", float(data[1]), float(data[2]))

    def _read_floating_aperture(self, data: list[str]) -> None:
        # FLAP stores the clear semi-diameter in its second field; a floating
        # aperture clips rays outside it just like a circular aperture.
        self._set_aperture_shape("circular", 0.0, float(data[2]))

    def _read_obscuration(self, data: list[str]) -> None:
        # OBSC <r_min> <r_max>: the complement of a circular aperture. Rays
        # between the two radii are blocked; rays inside r_min or outside
        # r_max pass, with no outer limit.
        self._set_aperture_shape("obscuration", float(data[1]), float(data[2]))

    def _read_rectangular_aperture(self, data: list[str]) -> None:
        # SQAP <x_half> <y_half> <pickup>: passes rays inside the rectangle.
        # A nonzero last field picks the aperture up from that surface; the
        # half-widths on the line are then the picked-up values.
        self._set_aperture_shape("rectangular", float(data[1]), float(data[2]))

    def _read_rectangular_obscuration(self, data: list[str]) -> None:
        # SQOB <x_half> <y_half> <pickup>: blocks rays inside the rectangle.
        self._set_aperture_shape(
            "rectangular_obscuration", float(data[1]), float(data[2])
        )

    def _read_elliptical_aperture(self, data: list[str]) -> None:
        # ELAP <x_half> <y_half> <pickup>: passes rays inside the ellipse.
        self._set_aperture_shape("elliptical", float(data[1]), float(data[2]))

    def _read_elliptical_obscuration(self, data: list[str]) -> None:
        # ELOB <x_half> <y_half> <pickup>: blocks rays inside the ellipse.
        self._set_aperture_shape(
            "elliptical_obscuration", float(data[1]), float(data[2])
        )

    def _read_spider(self, data: list[str]) -> None:
        # SPID <width> <arms> <pickup>: blocks rays on the arms, half-lines of
        # the full width given from the centre, the first along local +x;
        # everything else passes, with no outer limit.
        self._set_aperture_shape("spider", float(data[1]), float(data[2]))

    def _set_aperture_shape(self, kind: str, first: float, second: float) -> None:
        self._current_aperture_shape = (kind, first, second)
        self._current_surf_data["aperture"] = self._build_aperture()

    def _build_aperture(self) -> BaseAperture:
        kind, first, second = self._current_aperture_shape
        return build_aperture(kind, first, second, self._current_aperture_offset)

    def _read_unsupported_aperture(self, data: list[str]) -> None:
        # An aperture type the reader cannot build yet. It still replaces the
        # fixed semi-diameter clip, as it does in OpticStudio.
        self._current_surf_data["unsupported_aperture"] = data[0]

    def _read_aperture_decenter(self, data: list[str]) -> None:
        offset_x = float(data[1])
        offset_y = float(data[2])
        self._current_aperture_offset = (offset_x, offset_y)
        if self._current_aperture_shape is None:
            return
        self._current_surf_data["aperture"] = self._build_aperture()

    # ------------------------------------------------------------------
    # Finalizers
    # ------------------------------------------------------------------

    def _finalize_model(
        self,
        model: ZemaxDataModel,
        raw_fields: dict[str, list[float]],
        wavelength_slots: dict[int, tuple[float, float]],
    ) -> dict[int, int]:
        """Finalize fields, wavelengths, surfaces, glasses, and pickup numbering."""
        publish_fields(model.fields, raw_fields, self._declared_field_count)
        finalize_fields(model.fields, self._declared_field_count)
        publish_wavelengths(
            model.wavelengths,
            wavelength_slots,
            self._declared_wavelength_count,
            self._primary_wavelength_slot,
        )
        model.surfaces = finalize_surfaces(model.surfaces)
        self._resolve_glasses(model)
        # Ignored surfaces leave gaps in the numbering; close them after the
        # glass warnings, which name surfaces as the file numbers them.
        file_to_final = {num: k for k, num in enumerate(model.surfaces)}
        renumber_pickup_sources(model.surfaces)
        model.surfaces = dict(enumerate(model.surfaces.values()))
        return file_to_final

    def _finalize_fields(self) -> None:
        """Deduplicate and sort fields by y-coordinate."""
        finalize_fields(self.data_model.fields, self._declared_field_count)

    def _finalize_surface(self) -> None:
        """Flush the last in-progress surface into the model."""
        self._store_current_surface()

    def _store_current_surface(self) -> None:
        """Store the in-progress surface in the raw surface map."""
        if self._current_surf < 0:
            return
        self.data_model.surfaces[self._current_surf] = self._current_surf_data
