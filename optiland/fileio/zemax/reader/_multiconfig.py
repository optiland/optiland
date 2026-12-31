"""Zemax Multi-Configuration Editor (MCE) parsing and application helpers.

Parses the ``MNUM`` section of a Zemax ``.zmx`` file and applies per-configuration
operand overrides to copies of the parsed optical system data before conversion
into :class:`~optiland.multiconfig.MultiConfiguration`.
"""

from __future__ import annotations

import copy
import shlex
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.fileio.zemax.model import ZemaxDataModel
from optiland.multiconfig import MultiConfiguration
from optiland.physical_apertures import RadialAperture

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland.fileio.zemax.reader._pickups import ZemaxPickup
    from optiland.optic import Optic

# MCE operands that Optiland maps onto its optical system model.
SUPPORTED_MCE_OPERANDS: frozenset[str] = frozenset(
    {
        "THIC",
        "CRVT",
        "CONI",
        "GLSS",
        "PRAM",
        "SDIA",
        "IGNR",
        "APER",
        "APTP",
        "XFIE",
        "YFIE",
        "FWGT",
        "FVCX",
        "FVCY",
        "FVDX",
        "FVDY",
        "FVAN",
        "WAVE",
        "WLWT",
    }
)

# Inactive / comment rows in Zemax MCE that should be ignored silently.
IGNORED_MCE_OPERANDS: frozenset[str] = frozenset({"MOFF"})

# Zemax APTP integer code -> Optiland aperture key.
_APERTURE_TYPES: dict[int, str] = {
    0: "EPD",
    1: "imageFNO",
    2: "objectNA",
    3: "floating_stop",
    4: "paraxialImageFNO",
    5: "object_cone_angle",
}

# Field MCE operand -> raw_fields column name and default fill value.
_FIELD_OPERANDS: dict[str, tuple[str, float]] = {
    "XFIE": ("x", 0.0),
    "YFIE": ("y", 0.0),
    "FWGT": ("weights", 1.0),
    "FVCX": ("vignette_compress_x", 0.0),
    "FVCY": ("vignette_compress_y", 0.0),
    "FVDX": ("vignette_decenter_x", 0.0),
    "FVDY": ("vignette_decenter_y", 0.0),
    "FVAN": ("vignette_tangent_angle", 0.0),
}

# MCE operand -> standard MultiConfiguration pickup attribute name.
_VARIED_PICKUP_ATTR: dict[str, str] = {
    "THIC": "thickness",
    "CRVT": "radius",
    "CONI": "conic",
}

_LINKED_GEOMETRY_ATTRS: tuple[tuple[str, str], ...] = (
    ("radius", "radius"),
    ("k", "conic"),
)

_FIELD_METADATA_KEYS: tuple[str, ...] = (
    "type",
    "object_space_telecentric",
    "afocal_image_space",
)


@dataclass
class MultiConfigEntry:
    """A single cell from the Zemax Multi-Configuration Editor."""

    operand: str
    int1: int
    config: int
    value: str
    int2: int = 0


@dataclass
class ZemaxMultiConfigData:
    """Parsed multi-configuration section from a Zemax ``.zmx`` file."""

    num_configs: int = 1
    active_config: int = 1
    entries: list[MultiConfigEntry] = field(default_factory=list)
    unsupported_operands: set[str] = field(default_factory=set)

    def add_line(self, line: str) -> None:
        """Parse and record one MCE line if valid and active."""
        entry = parse_mce_line(line, self.num_configs)
        if entry is None or entry.operand in IGNORED_MCE_OPERANDS:
            return
        if entry.operand in SUPPORTED_MCE_OPERANDS:
            self.entries.append(entry)
        else:
            self.unsupported_operands.add(entry.operand)

    def to_metadata(self) -> dict[str, Any]:
        """Return summary metadata for ``ZemaxDataModel.multiconfig``."""
        return {
            "num_configs": self.num_configs,
            "active_config": self.active_config,
            "unsupported_operands": sorted(self.unsupported_operands),
        }


@dataclass
class _ConfigState:
    """Mutable raw parser state for one configuration being materialized."""

    surfaces: dict[int, dict[str, Any]]
    aperture: dict[str, Any]
    raw_fields: dict[str, list[float]]
    wavelength_slots: dict[int, tuple[float, float]]


def _tokenize_mce_line(line: str) -> list[str]:
    """Split an MCE line while keeping double-quoted values together."""
    try:
        return shlex.split(line, posix=True)
    except ValueError:
        return [tok.strip('"') for tok in line.split()]


def parse_mce_line(line: str, num_configs: int) -> MultiConfigEntry | None:
    """Parse one line from the Zemax MCE section.

    Args:
        line: Raw line following ``MNUM``.
        num_configs: Number of configurations declared by ``MNUM``.

    Returns:
        A :class:`MultiConfigEntry`, or ``None`` if the line is blank or does
        not match the MCE cell layout.
    """
    tokens = _tokenize_mce_line(line)
    if len(tokens) < 4:
        return None
    operand = tokens[0].upper()
    try:
        int1 = int(tokens[1])
        config = int(tokens[2])
    except ValueError:
        return None
    if not 1 <= config <= num_configs:
        return None
    int2 = 0
    if len(tokens) > 5:
        try:
            int2 = int(tokens[5])
        except ValueError:
            int2 = 0
    return MultiConfigEntry(
        operand=operand,
        int1=int1,
        config=config,
        value=tokens[3],
        int2=int2,
    )


def warn_dropped_configurations(num_configs: int, active_config: int) -> None:
    """Warn when loading only one configuration of a multi-config file."""
    warnings.warn(
        f"Zemax file defines {num_configs} configurations; only configuration "
        f"{active_config} was loaded. Pass multiconfig=True to load all "
        "configurations into a MultiConfiguration.",
        stacklevel=3,
    )


def warn_unsupported_operands(unsupported: set[str]) -> None:
    """Emit a single warning listing any unsupported MCE operands."""
    if not unsupported:
        return
    names = ", ".join(sorted(unsupported))
    warnings.warn(
        f"Unsupported Zemax multi-configuration operands were skipped: {names}.",
        stacklevel=3,
    )


def finalize_surfaces(
    surfaces: dict[int, dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Drop ignored surfaces and apply fixed semi-diameter clips.

    Args:
        surfaces: Raw surface dicts keyed by file surface number.

    Returns:
        Kept surfaces keyed by their original file surface number.
    """
    kept: dict[int, dict[str, Any]] = {}
    medium = "air"
    for surf_num, surf in surfaces.items():
        if surf.get("ignored"):
            continue
        semi_diameter = surf.get("semi_diameter", 0.0)
        material = surf.get("material", "air")
        medium_before = medium
        if material != "mirror":
            medium = material
        bounds_solid = material == "mirror" or not (
            medium_before == "air" and medium == "air"
        )
        has_aperture = (
            surf.get("aperture") is not None or "unsupported_aperture" in surf
        )
        fixed_clip = bool(surf.get("semi_diameter_fixed")) and semi_diameter > 0.0
        if not has_aperture and fixed_clip and bounds_solid:
            surf["aperture"] = RadialAperture(r_min=0.0, r_max=semi_diameter)
        kept[surf_num] = surf
    return kept


def build_configuration_models(
    base_model: ZemaxDataModel,
    mc: ZemaxMultiConfigData,
    raw_fields: dict[str, list[float]],
    wavelength_slots: dict[int, tuple[float, float]],
    finalize: Callable[
        [ZemaxDataModel, dict[str, list[float]], dict[int, tuple[float, float]]],
        dict[int, int],
    ],
) -> list[ZemaxDataModel]:
    """Materialize one finalized :class:`ZemaxDataModel` per configuration."""
    warn_unsupported_operands(mc.unsupported_operands)
    raw_varied = varied_pickup_attrs(mc.entries)
    field_meta = {
        k: v for k, v in base_model.fields.items() if k in _FIELD_METADATA_KEYS
    }
    models: list[ZemaxDataModel] = []
    for config_num in range(1, mc.num_configs + 1):
        state = _ConfigState(
            surfaces=copy.deepcopy(base_model.surfaces),
            aperture=copy.deepcopy(base_model.aperture),
            raw_fields=copy.deepcopy(raw_fields),
            wavelength_slots=dict(wavelength_slots),
        )
        _apply_config_entries(mc.entries, config_num, state)
        cfg_model = ZemaxDataModel(
            name=base_model.name,
            aperture=state.aperture,
            fields=dict(field_meta),
            surfaces=state.surfaces,
            glass_catalogs=copy.deepcopy(base_model.glass_catalogs),
            apodization=copy.deepcopy(base_model.apodization),
            ray_aiming=base_model.ray_aiming,
            mode=base_model.mode,
        )
        file_to_final = finalize(cfg_model, state.raw_fields, state.wavelength_slots)
        if config_num == 1 and raw_varied:
            cfg_model.multiconfig = {
                "varied_surface_attrs": [
                    (file_to_final[s], attr)
                    for s, attr in raw_varied
                    if s in file_to_final
                ]
            }
        models.append(cfg_model)
    return models


def _apply_config_entries(
    entries: list[MultiConfigEntry],
    config_num: int,
    state: _ConfigState,
) -> set[tuple[int, str]]:
    """Apply all MCE entries for ``config_num`` to ``state``."""
    modified: set[tuple[int, str]] = set()
    for entry in entries:
        if entry.config != config_num:
            continue
        mod = _apply_single_entry(entry, state)
        if mod is not None:
            modified.add(mod)

    if modified:
        propagate_raw_pickups(state.surfaces, modified)
    return modified


def _apply_single_entry(
    entry: MultiConfigEntry, state: _ConfigState
) -> tuple[int, str] | None:
    """Apply one MCE entry; return ``(surf_num, key)`` if surface-scoped."""
    op = entry.operand
    surface_handler = _SURFACE_HANDLERS.get(op)
    if surface_handler is not None:
        surf = state.surfaces.get(entry.int1)
        if surf is None:
            return None
        key = surface_handler(entry, surf)
        return (entry.int1, key) if key is not None else None
    if op in ("APER", "APTP"):
        _apply_aperture_entry(entry, state.aperture)
        return None
    if op in _FIELD_OPERANDS:
        _apply_field_entry(entry, state.raw_fields)
        return None
    if op in ("WAVE", "WLWT"):
        _apply_wavelength_entry(entry, state.wavelength_slots)
        return None
    return None


def _set_thic(entry: MultiConfigEntry, surf: dict[str, Any]) -> str:
    surf["thickness"] = (
        be.inf if entry.value.upper() == "INFINITY" else float(entry.value)
    )
    return "thickness"


def _set_crvt(entry: MultiConfigEntry, surf: dict[str, Any]) -> str:
    curv = float(entry.value)
    surf["radius"] = be.inf if curv == 0.0 else 1.0 / curv
    return "radius"


def _set_coni(entry: MultiConfigEntry, surf: dict[str, Any]) -> str:
    surf["conic"] = float(entry.value)
    return "conic"


def _set_pram(entry: MultiConfigEntry, surf: dict[str, Any]) -> str | None:
    if entry.int2 < 1:
        return None
    key = f"param_{entry.int2 - 1}"
    surf[key] = float(entry.value)
    return key


def _set_glss(entry: MultiConfigEntry, surf: dict[str, Any]) -> str:
    name = entry.value.strip()
    if not name or name.upper() == "AIR":
        surf["material"] = "air"
        for field_name in ("model_glass", "index", "abbe"):
            surf.pop(field_name, None)
        return "glass"
    if name.upper() == "MIRROR":
        surf["material"] = "mirror"
        for field_name in ("model_glass", "index", "abbe"):
            surf.pop(field_name, None)
        return "glass"
    surf["material"] = name
    surf["model_glass"] = False
    surf["index"] = None
    surf["abbe"] = None
    return "glass"


def _set_sdia(entry: MultiConfigEntry, surf: dict[str, Any]) -> str:
    surf["semi_diameter"] = float(entry.value)
    return "semi_diameter"


def _set_ignr(entry: MultiConfigEntry, surf: dict[str, Any]) -> str:
    surf["ignored"] = int(float(entry.value)) != 0
    return "ignored"


_SURFACE_HANDLERS: dict[
    str, Callable[[MultiConfigEntry, dict[str, Any]], str | None]
] = {
    "THIC": _set_thic,
    "CRVT": _set_crvt,
    "CONI": _set_coni,
    "PRAM": _set_pram,
    "GLSS": _set_glss,
    "SDIA": _set_sdia,
    "IGNR": _set_ignr,
}


def _apply_aperture_entry(entry: MultiConfigEntry, aperture: dict[str, Any]) -> None:
    """Apply ``APER`` or ``APTP`` to the aperture dict."""
    if entry.operand == "APER":
        value = float(entry.value)
        for key in list(aperture):
            if key != "floating_stop":
                aperture[key] = value
                return
        return

    code = int(float(entry.value))
    new_key = _APERTURE_TYPES.get(code)
    if new_key is None:
        return
    if new_key == "floating_stop":
        aperture.clear()
        aperture["floating_stop"] = True
        return
    current_val = next(
        (v for k, v in aperture.items() if k != "floating_stop"),
        0.0,
    )
    aperture.clear()
    aperture[new_key] = current_val


def _apply_field_entry(
    entry: MultiConfigEntry, raw_fields: dict[str, list[float]]
) -> None:
    """Apply a field MCE operand (``XFIE``, ``YFIE``, ``FWGT``, ``FV*``)."""
    idx = entry.int1 - 1
    if idx < 0:
        return
    col_key, default_val = _FIELD_OPERANDS[entry.operand]
    col = raw_fields.setdefault(col_key, [])
    if len(col) <= idx:
        col.extend([default_val] * (idx + 1 - len(col)))
    col[idx] = float(entry.value)


def _apply_wavelength_entry(
    entry: MultiConfigEntry, wavelength_slots: dict[int, tuple[float, float]]
) -> None:
    """Apply ``WAVE`` or ``WLWT`` to the wavelength slots."""
    slot = entry.int1
    if slot < 1:
        return
    val = float(entry.value)
    if entry.operand == "WAVE":
        weight = wavelength_slots[slot][1] if slot in wavelength_slots else 1.0
        wavelength_slots[slot] = (val, weight)
    elif slot in wavelength_slots:
        wavelength_slots[slot] = (wavelength_slots[slot][0], val)


def propagate_raw_pickups(
    surfaces: dict[int, dict[str, Any]],
    modified: set[tuple[int, str]],
) -> None:
    """Propagate in-file surface pickups from MCE-modified source surfaces."""
    explicitly_set = set(modified)
    for _ in range(len(surfaces)):
        changed = False
        for target_num, surf in surfaces.items():
            for pickup in surf.get("pickups", []):
                if (
                    pickup.column != 0
                    or (target_num, pickup.key) in explicitly_set
                    or (pickup.source, pickup.key) not in modified
                ):
                    continue
                source_surf = surfaces.get(pickup.source)
                if source_surf is not None and _copy_pickup_value(
                    pickup, source_surf, surf
                ):
                    modified.add((target_num, pickup.key))
                    changed = True
        if not changed:
            break


def _copy_pickup_value(
    pickup: ZemaxPickup,
    source_surf: dict[str, Any],
    target_surf: dict[str, Any],
) -> bool:
    """Apply one pickup's scaled value from ``source_surf`` to ``target_surf``."""
    if pickup.key == "glass":
        new_mat = source_surf.get("material", "air")
        if target_surf.get("material") == new_mat:
            return False
        target_surf["material"] = new_mat
        for field_name in ("model_glass", "index", "abbe"):
            if field_name in source_surf:
                target_surf[field_name] = source_surf[field_name]
            else:
                target_surf.pop(field_name, None)
        return True

    if pickup.key == "radius":
        src_r = float(source_surf.get("radius", be.inf))
        new_r = (
            be.inf if pickup.scale == 0.0 or be.isinf(src_r) else src_r / pickup.scale
        )
        if target_surf.get("radius") == new_r:
            return False
        target_surf["radius"] = new_r
        return True

    src_val = source_surf.get(pickup.key)
    if src_val is None:
        return False
    new_val = (
        be.inf
        if be.isinf(float(src_val))
        else pickup.scale * float(src_val) + pickup.offset
    )
    if target_surf.get(pickup.key) == new_val:
        return False
    target_surf[pickup.key] = new_val
    return True


def varied_pickup_attrs(
    entries: list[MultiConfigEntry],
) -> set[tuple[int, str]]:
    """Return ``(file_surf_num, attr_type)`` pairs varied by MCE operands."""
    varied: set[tuple[int, str]] = set()
    for entry in entries:
        attr = _VARIED_PICKUP_ATTR.get(entry.operand)
        if attr is not None:
            varied.add((entry.int1, attr))
    return varied


def _link_one_config(
    base: Optic,
    target: Optic,
    varied_optic_attrs: set[tuple[int, str]],
    has_cb: bool,
) -> None:
    """Link unchanged standard surface properties from ``base`` to ``target``."""
    num_surfaces = len(base.surfaces)
    existing = {(p.target_surface_idx, p.attr_type) for p in target.pickups.pickups}
    for i, surf_s in enumerate(base.surfaces):
        for geom_attr, attr_type in _LINKED_GEOMETRY_ATTRS:
            if (
                hasattr(surf_s.geometry, geom_attr)
                and (i, attr_type) not in varied_optic_attrs
                and (i, attr_type) not in existing
            ):
                target.pickups.add(
                    source_surface_idx=i,
                    attr_type=attr_type,
                    target_surface_idx=i,
                    source_optic=base,
                )
        if (
            not has_cb
            and i < num_surfaces - 1
            and (i, "thickness") not in varied_optic_attrs
            and (i, "thickness") not in existing
        ):
            target.pickups.add(
                source_surface_idx=i,
                attr_type="thickness",
                target_surface_idx=i,
                source_optic=base,
            )


def link_configurations(
    optics: list[Optic],
    varied_optic_attrs: set[tuple[int, str]],
    has_cb: bool,
) -> MultiConfiguration:
    """Assemble ``optics`` into a :class:`MultiConfiguration` with shared links."""
    mc = MultiConfiguration(optics[0])
    if len(optics) <= 1:
        return mc

    mc.configurations.extend(optics[1:])
    base = optics[0]
    num_surfaces = len(base.surfaces)
    if any(len(opt.surfaces) != num_surfaces for opt in optics[1:]):
        return mc

    for target in optics[1:]:
        _link_one_config(base, target, varied_optic_attrs, has_cb)
    return mc
