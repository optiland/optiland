"""OSLO glass resolution: bindings, database lookup and historical fallbacks."""

from __future__ import annotations

import warnings
from copy import deepcopy
from typing import Any

from optiland.fileio.oslo.constants import DEFAULT_WAVELENGTHS_UM
from optiland.fileio.oslo.syntax import decode_text, tokenize
from optiland.materials import (
    AbbeMaterial,
    DataMaterial,
    IdealMaterial,
    MatchPolicy,
)

# ---------------------------------------------------------------------------
# Fallback glass catalog for OSLO glass names not in the refractiveindex.info
# database.  Values are (nd, Vd) sourced from Schott, Ohara, and CDGM
# historical datasheets.  Used only when Material() lookup fails entirely.
# ---------------------------------------------------------------------------
_OSLO_GLASS_FALLBACK: dict[str, tuple[float, float]] = {
    # --- Barium crown / flint ---
    "BAF13": (1.6670, 48.64),
    "BAF53": (1.7012, 41.47),
    "BAFN10": (1.6700, 47.21),
    "BAFN11": (1.6670, 48.45),
    "BALF51": (1.6035, 60.56),
    "BALKN3": (1.5180, 58.90),
    # --- Barium dense flint ---
    "BASF10": (1.7076, 30.05),
    "BASF51": (1.6692, 45.00),
    "BASF52": (1.7432, 39.17),
    "BASF56": (1.7847, 43.97),
    # --- Borosilicate crown ---
    "BK3": (1.4970, 66.10),
    # --- Fluorite crown ---
    "FK1": (1.4678, 67.81),
    # --- Crown flint ---
    "KF3": (1.5143, 56.47),
    "KZF6": (1.5193, 41.87),
    "KZFN1": (1.5688, 45.43),
    "KZFSN5": (1.5979, 42.08),
    # --- Lanthanum flint ---
    "LAF13": (1.7880, 47.46),
    "LAFN24": (1.7040, 39.10),
    "LAFN28": (1.8052, 25.43),
    # --- Lanthanum crown ---
    "LAK28": (1.7880, 47.35),
    "LAK31": (1.6935, 53.20),
    "LAKN6": (1.6400, 60.10),
    "LAKN12": (1.6779, 55.30),
    "LAKN13": (1.6935, 53.20),
    "LAKN16": (1.7130, 53.83),
    # --- Lanthanum dense flint ---
    "LASF8": (1.7847, 26.09),
    "LASFN31": (1.8830, 40.78),
    # --- Light flint ---
    "LLF7": (1.5750, 41.47),
    # --- Dense flint ---
    "SF16": (1.6200, 36.35),
    "SF17": (1.6517, 33.82),
    "SF18": (1.7215, 29.24),
    "SF53": (1.7280, 28.68),
    "SF62": (1.5163, 64.06),
    "SF63": (1.5677, 42.84),
    # --- Crown glasses ---
    "SK19": (1.6667, 41.99),
    "SKN18": (1.6385, 55.45),
    # --- Dense crown ---
    "SSK51": (1.6030, 38.03),
    "SSKN5": (1.6582, 44.84),
    # --- Special / thallium-free ---
    "TIF1": (1.5860, 41.45),
    # --- Short-flint crown ---
    "ZKN7": (1.5082, 65.49),
}

# Manufacturer prefixes used in OSLO glass names that should be stripped before
# retrying the lookup (e.g. H_LAF2 → LAF2, O_PBH1 → PBH1).
_MANUFACTURER_PREFIXES = ("H_", "O_", "P_", "J_", "E_", "K_")


# A resolved material with an optional warning message to emit for it.
_Found = tuple[Any, "str | None"]

_FIXED_MATERIALS = {"AIR": "air", "RFL": "mirror"}


class _MaterialResolverMixin:
    """Resolves OSLO material records into Optiland materials.

    The host class supplies ``_material_lookup``, ``data``, ``strict``,
    ``material_overrides`` and ``_warned_missing_catalogs``.
    """

    data: Any
    strict: bool
    material_overrides: dict[str, Any]
    _warned_missing_catalogs: set[str]

    def _resolve_material(
        self, material_raw: str, wavelengths: list[float] | None = None
    ) -> Any:
        """Resolve a surface material record such as ``GLA BK7`` or ``RFL``."""
        fixed = _FIXED_MATERIALS.get(material_raw)
        if fixed is not None:
            return fixed
        parts = (
            tokenize(material_raw[4:].strip())
            if material_raw.startswith("GLA ")
            else []
        )
        if not parts:
            return "air"
        return self._resolve_glass_tokens(parts, wavelengths)

    def _resolve_glass_tokens(
        self, parts: list[str], wavelengths: list[float] | None
    ) -> Any:
        """Resolve the tokens following GLA: catalog, direct or modeled glass."""
        # Modeled glass (e.g. GLA MOD G1 1.6489 1.662...).
        modeled = parts[0].upper() == "MOD"
        if modeled:
            parts = parts[1:]
        if not parts:
            raise ValueError("GLA MOD requires refractive-index data")
        name, parts = self._split_glass_name(parts)
        if not parts:
            if modeled:
                raise ValueError("GLA MOD requires refractive-index data")
            # Catalog glass (e.g. GLA BK7).
            return self._resolve_catalog_glass(name)
        # Direct indices (e.g. GLA 1.573 1.573 1.573), or index data
        # remaining after a named/model-glass prefix.
        indices = [float(value) for value in parts]
        if any(value <= 0 for value in indices):
            raise ValueError(
                f"OSLO glass {name!r} requires positive refractive indices"
            )
        if modeled and len(indices) == 2:
            return self._abbe_model_glass(indices)
        return self._sampled_glass(name, indices, wavelengths)

    @staticmethod
    def _split_glass_name(parts: list[str]) -> tuple[str, list[str]]:
        """Split an optional leading glass name from the numeric data."""
        try:
            float(parts[0])
        except ValueError:
            return decode_text(parts[0]), parts[1:]
        return "", parts

    def _abbe_model_glass(self, indices: list[float]) -> AbbeMaterial:
        """Build an interactive model glass given refractive index and Abbe number."""
        # Interactive model glass (e.g. GLA MOD 1.6 50) specifies
        # refractive index and Abbe number.
        # Saved legacy MOD records instead contain explicit index samples.
        if self.strict:
            raise ValueError("GLA MOD index/Abbe dispersion is approximate")
        warnings.warn(
            "OSLO GLA MOD index/Abbe uses Optiland's Buchdahl model",
            UserWarning,
            stacklevel=5,
        )
        return AbbeMaterial(*indices, model="buchdahl")

    @staticmethod
    def _sampled_glass(
        name: str, indices: list[float], wavelengths: list[float] | None
    ) -> IdealMaterial | DataMaterial:
        """Build a glass from direct refractive indices."""
        if len(set(indices)) == 1:
            return IdealMaterial(indices[0])
        wavelengths = wavelengths or list(DEFAULT_WAVELENGTHS_UM)
        if len(indices) != len(wavelengths):
            raise ValueError(f"OSLO glass {name!r} index/wavelength counts differ")
        return DataMaterial.from_samples(wavelengths, indices, name=name)

    def _validate_catalog_references(self) -> None:
        """Report all missing names together before constructing the optic."""
        missing = {}
        for surface in self.data.surfaces.values():
            raw = surface.get("material", "AIR")
            parts = tokenize(raw)
            if len(parts) != 2 or parts[0] != "GLA" or parts[1].upper() == "MOD":
                continue
            try:
                float(parts[1])
                continue
            except ValueError:
                name = decode_text(parts[1])
            key = name.casefold()
            if key not in self.material_overrides:
                missing[key] = name
        if self.strict and missing:
            raise ValueError(
                "OSLO glasses could not be resolved from material bindings: "
                + ", ".join(sorted(missing.values(), key=str.casefold))
                + ". Provide material_overrides."
            )

    def _resolve_catalog_glass(self, name: str) -> Any:
        """Prefer caller bindings and material data before permissive fallback."""
        if name.casefold() in self.material_overrides:
            return deepcopy(self.material_overrides[name.casefold()])
        if name.casefold() not in self._warned_missing_catalogs:
            warnings.warn(
                f"OSLO glass {name!r} has no definition in material bindings; "
                "using database/approximation fallback",
                UserWarning,
                stacklevel=4,
            )
            self._warned_missing_catalogs.add(name.casefold())

        # OSLO requires unique glass names across its installed catalogs. The
        # refractiveindex.info catalog has broader family names and author data;
        # strict import cannot silently accept a fuzzy or ambiguous identity.
        # https://lambdares.com/support-posts/editing-glass-catalogs
        for resolver in (self._database_glass, self._prefixed_glass, self._table_glass):
            found = resolver(name)
            if found is not None:
                material, message = found
                if message is not None:
                    warnings.warn(message, UserWarning, stacklevel=4)
                return material

        # Cannot resolve; warn and fall back to air.
        warnings.warn(
            f"OSLO glass '{name}' could not be resolved and will be treated as "
            "air. Provide material_overrides with a verified catalog definition.",
            UserWarning,
            stacklevel=5,
        )
        return "air"

    def _database_glass(self, name: str) -> _Found | None:
        """Look the glass up directly in the material database."""
        try:
            return self._material_lookup(name, match_policy=MatchPolicy.WARN), None
        except ValueError:
            return None

    def _prefixed_glass(self, name: str) -> _Found | None:
        """Strip a manufacturer prefix and retry the database, then the table."""
        prefix = next(
            (p for p in _MANUFACTURER_PREFIXES if name.upper().startswith(p)), None
        )
        if prefix is None:
            return None
        base = name[len(prefix) :]
        try:
            material = self._material_lookup(base)
        except ValueError:
            return self._table_glass(base, label=name)
        message = (
            f"OSLO glass {name!r} requires a manufacturer-prefix "
            "substitution; "
            "provide material_overrides to specify its catalog identity"
        )
        return material, message

    @staticmethod
    def _table_glass(name: str, label: str | None = None) -> _Found | None:
        """Look the glass up in the built-in OSLO fallback table.

        Args:
            name: Glass name to look up.
            label: Name to report in warnings; defaults to ``name``.

        Returns:
            The approximate Abbe material with its warning message, or None
            when the name is not listed.
        """
        entry = _OSLO_GLASS_FALLBACK.get(name.upper())
        if entry is None:
            return None
        message = (
            f"OSLO glass {label or name!r} uses approximate historical Abbe dispersion"
        )
        return AbbeMaterial(*entry, model="buchdahl"), message
