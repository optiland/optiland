"""Plain data contracts for the Materials workspace.

These types carry no Qt dependency so the service, the preview worker, the
finder and the widgets can share them, and so they can be pickled into a
worker process.
"""

from __future__ import annotations

import enum
import functools
import logging
import math
import pathlib
from dataclasses import dataclass, field
from enum import Flag, StrEnum
from typing import Any, Literal

logger = logging.getLogger(__name__)

#: Fraunhofer d line (helium), in micrometres.
WAVELENGTH_D = 0.5875618
#: Fraunhofer F line (hydrogen), in micrometres.
WAVELENGTH_F = 0.4861327
#: Fraunhofer C line (hydrogen), in micrometres.
WAVELENGTH_C = 0.6562725

VaryMode = Literal["off", "model", "substitute"]
Fidelity = Literal["coarse", "full"]


class GlassKind(StrEnum):
    """What a surface's material is, as far as the workspace is concerned."""

    CATALOG = "catalog"
    USER = "user"
    MODEL = "model"
    IDEAL = "ideal"
    AIR = "air"
    MIRROR = "mirror"
    UNKNOWN = "unknown"


#: Kinds that a glass substitution may be offered for.
SUBSTITUTABLE_KINDS = frozenset({GlassKind.CATALOG, GlassKind.USER, GlassKind.MODEL})


def _scalar(value: Any) -> float | None:
    """Return a finite Python float from a scalar or 1-element array."""
    try:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        if hasattr(value, "reshape"):
            value = value.reshape(-1)[0]
        result = float(value)
    except (TypeError, ValueError, IndexError):
        return None
    return result if math.isfinite(result) else None


def _material_nd_vd(material: Any) -> tuple[float | None, float | None]:
    """Return (nd, Vd) evaluated from a material's dispersion, or Nones."""
    try:
        nd = _scalar(material.n(WAVELENGTH_D))
        nf = _scalar(material.n(WAVELENGTH_F))
        nc = _scalar(material.n(WAVELENGTH_C))
    except Exception:
        logger.debug("No nd and Vd for a material.", exc_info=True)
        return None, None
    if nd is None or nf is None or nc is None or nf == nc:
        return nd, None
    return nd, (nd - 1.0) / (nf - nc)


def _resolved_file(material: Any) -> pathlib.PurePath | None:
    """Return the resolved data file of a file-backed material, if any."""
    filename = getattr(material, "filename", None)
    return pathlib.Path(str(filename)) if filename else None


def _resolved_catalog(material: Any) -> str | None:
    """Return the catalog a file-backed material was resolved from.

    Data files live at ``.../<catalog>/<name>.yml``, so the catalog is the
    parent folder name (same rule as ``Material._catalog_from_filename``).
    """
    catalog = getattr(material, "_catalog", None)
    if catalog:
        return str(catalog)
    path = _resolved_file(material)
    return path.parent.name or None if path is not None else None


@functools.cache
def _database_root() -> pathlib.Path:
    from importlib import resources

    return pathlib.Path(str(resources.files("optiland.database"))).resolve()


def is_builtin_file(material: Any) -> bool:
    """Return whether a material's data file ships with optiland."""
    path = _resolved_file(material)
    if path is None:
        return True
    try:
        pathlib.Path(path).resolve().relative_to(_database_root())
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class GlassRef:
    """A reference to one glass, independent of any optic object.

    Attributes:
        kind: The kind of material.
        name: Glass name (``"N-BK7"``), ``"Air"``, ``"Mirror"`` or a label.
        catalog: Catalog key (``"schott"``) or None when not catalog-backed.
        nd: Refractive index at the d line, if known.
        vd: Abbe number at the d line, if known.
        dpgf: Deviation of PgF from the normal line, if known.
    """

    kind: GlassKind
    name: str
    catalog: str | None
    nd: float | None = None
    vd: float | None = None
    dpgf: float | None = None

    @property
    def key(self) -> str:
        """Map key ``"{catalog}/{name}"`` (``"/{name}"`` without catalog)."""
        return f"{self.catalog or ''}/{self.name}"

    def label(self) -> str:
        """Return a short human-readable label, e.g. ``"N-BK7 (schott)"``."""
        if self.kind is GlassKind.MODEL and self.nd is not None and self.vd is not None:
            return f"Model {self.nd:.4f}/{self.vd:.1f}"
        if self.kind is GlassKind.IDEAL and self.nd is not None:
            return f"Ideal n={self.nd:.4f}"
        if self.catalog:
            return f"{self.name} ({self.catalog})"
        return self.name

    @classmethod
    def from_material(cls, material: Any, *, reflective: bool = False) -> GlassRef:
        """Describe an optic material.

        Args:
            material: A ``BaseMaterial`` instance (usually ``material_post``).
            reflective: True when the surface is a mirror.

        Returns:
            The reference. Unrecognised materials give ``GlassKind.UNKNOWN``.
        """
        from optiland.materials import AbbeMaterial, IdealMaterial, Material
        from optiland.materials.abbe import AbbeMaterialE

        if reflective:
            return cls(GlassKind.MIRROR, "Mirror", None)
        if isinstance(material, IdealMaterial):
            n = _scalar(material.index)
            if n is not None and math.isclose(n, 1.0):
                return cls(GlassKind.AIR, "Air", None, nd=1.0)
            return cls(GlassKind.IDEAL, "Ideal", None, nd=n)
        if isinstance(material, (AbbeMaterial, AbbeMaterialE)):
            nd, vd = _material_nd_vd(material)
            return cls(GlassKind.MODEL, "Model", None, nd=nd, vd=vd)
        if isinstance(material, Material):
            nd, vd = _material_nd_vd(material)
            catalog = _resolved_catalog(material)
            kind = GlassKind.CATALOG
            if not is_builtin_file(material):
                kind = GlassKind.USER
            return cls(kind, str(material.name), catalog, nd=nd, vd=vd)
        name = getattr(material, "display_name", None) or type(material).__name__
        nd, vd = _material_nd_vd(material)
        return cls(GlassKind.UNKNOWN, str(name), None, nd=nd, vd=vd)

    def to_material(self) -> Any:
        """Build a fresh optic material for this reference.

        Returns:
            ``Material(name, catalog=...)`` for catalog and user glasses,
            ``AbbeMaterial(nd, Vd, model="buchdahl")`` for model glasses and
            ``IdealMaterial`` for air and ideal indices.

        Raises:
            ValueError: For mirrors, unknown kinds or missing nd/Vd.
        """
        from optiland.materials import AbbeMaterial, IdealMaterial, Material

        if self.kind in (GlassKind.CATALOG, GlassKind.USER):
            return Material(self.name, catalog=self.catalog)
        if self.kind is GlassKind.MODEL:
            if self.nd is None or self.vd is None:
                raise ValueError("A model glass needs nd and Vd.")
            return AbbeMaterial(self.nd, self.vd, model="buchdahl")
        if self.kind is GlassKind.AIR:
            return IdealMaterial(n=1.0)
        if self.kind is GlassKind.IDEAL:
            if self.nd is None:
                raise ValueError("An ideal material needs nd.")
            return IdealMaterial(n=self.nd)
        raise ValueError(f"Cannot build a material for kind {self.kind.value!r}.")

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict."""
        return {
            "kind": self.kind.value,
            "name": self.name,
            "catalog": self.catalog,
            "nd": self.nd,
            "vd": self.vd,
            "dpgf": self.dpgf,
        }

    @classmethod
    def from_dict(cls, data: dict) -> GlassRef:
        """Inverse of :meth:`to_dict`."""
        return cls(
            GlassKind(data["kind"]),
            str(data["name"]),
            data.get("catalog"),
            data.get("nd"),
            data.get("vd"),
            data.get("dpgf"),
        )


class RowFlag(Flag):
    """Badges of a design glass row."""

    NONE = 0
    AMBIGUOUS = enum.auto()
    OUT_OF_RANGE = enum.auto()
    NO_ND = enum.auto()
    CONFIG_VARIES = enum.auto()
    VARIABLE = enum.auto()
    SOLVE_LOCKED = enum.auto()


@dataclass
class DesignGlassRow:
    """One glass-bearing (or listed) surface of the active configuration.

    Attributes:
        surface: Surface index whose ``material_post`` this row describes.
        element: ``(first, last)`` surface indices of the element, or None.
        ref: The glass.
        power: Thin-lens element power at the primary wavelength, or None.
        flags: Badges.
        vary: Optimization mode of the row.
    """

    surface: int
    element: tuple[int, int] | None
    ref: GlassRef
    power: float | None = None
    flags: RowFlag = RowFlag.NONE
    vary: VaryMode = "off"

    @property
    def substitutable(self) -> bool:
        """Whether apply/preview may be offered for this row."""
        return self.ref.kind in SUBSTITUTABLE_KINDS and not (
            self.flags & RowFlag.CONFIG_VARIES
        )


@dataclass
class Palette:
    """The set of glasses the user wants to design with.

    A glass is in the palette when its catalog is listed (or ``include``
    names it), it is not excluded, and, with ``preferred_only``, its sidecar
    status is preferred. Preferred status is resolved by the service, so
    ``contains`` ignores ``preferred_only``.

    Attributes:
        catalogs: Catalog keys, in ranking order.
        include: Extra ``(name, catalog)`` pairs outside those catalogs.
        exclude: ``(name, catalog)`` pairs removed from those catalogs.
        preferred_only: Keep only glasses with a preferred sidecar status.
    """

    catalogs: tuple[str, ...] = ()
    include: frozenset[tuple[str, str]] = field(default_factory=frozenset)
    exclude: frozenset[tuple[str, str]] = field(default_factory=frozenset)
    preferred_only: bool = False

    def contains(self, name: str, catalog: str) -> bool:
        """Return whether ``(name, catalog)`` is in the palette."""
        pair = (name, catalog)
        if pair in self.exclude:
            return False
        return catalog in self.catalogs or pair in self.include

    def catalog_rank(self, catalog: str | None) -> int:
        """Return the ranking position of a catalog (palette first)."""
        try:
            return self.catalogs.index(catalog) if catalog else len(self.catalogs)
        except ValueError:
            return len(self.catalogs)

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict with sorted pair lists."""
        return {
            "catalogs": list(self.catalogs),
            "include": sorted([list(p) for p in self.include]),
            "exclude": sorted([list(p) for p in self.exclude]),
            "preferred_only": self.preferred_only,
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> Palette:
        """Inverse of :meth:`to_dict`; None gives an empty palette."""
        data = data or {}
        return cls(
            catalogs=tuple(str(c) for c in data.get("catalogs", ())),
            include=frozenset(tuple(p) for p in data.get("include", ())),
            exclude=frozenset(tuple(p) for p in data.get("exclude", ())),
            preferred_only=bool(data.get("preferred_only", False)),
        )


class Compensation(StrEnum):
    """How a substitution is previewed and applied."""

    POWER_REFOCUS = "power_refocus"
    RAW = "raw"


@dataclass(frozen=True)
class PreviewRequest:
    """A request to the materials preview worker.

    Attributes:
        generation: Document generation the request was made for.
        config: Active configuration index.
        swaps: ``(surface, glass)`` substitutions.
        powers: Target element powers keyed by first surface (finder), or None.
        compensation: Compensation mode.
        fidelity: ``"coarse"`` (hover) or ``"full"`` (select).
    """

    generation: int
    config: int
    swaps: tuple[tuple[int, GlassRef], ...]
    powers: tuple[tuple[int, float], ...] | None = None
    compensation: Compensation = Compensation.POWER_REFOCUS
    fidelity: Fidelity = "coarse"


@dataclass
class PreviewResult:
    """What a preview found.

    Attributes:
        generation: Generation of the request it answers.
        headline_name: ``"Merit"`` or ``"RMS spot"``.
        headline_before: Headline value of the current design.
        headline_after: Headline value after the swap.
        d_axial: Change of paraxial axial colour.
        d_lateral: Change of paraxial lateral colour.
        d_secondary: Change of secondary spectrum.
        wfe_after: RMS wavefront error after (full fidelity only), or None.
        compensated: Whether power was held and focus refocused.
        coarse: Whether the coarse sampling was used.
        notes: Short notes for the HUD (e.g. ``"power not held: S4 constrained"``).
        error: Error message if the trace failed, else None.
    """

    generation: int
    headline_name: str = ""
    headline_before: float = math.nan
    headline_after: float = math.nan
    d_axial: float = math.nan
    d_lateral: float = math.nan
    d_secondary: float = math.nan
    wfe_after: float | None = None
    compensated: bool = False
    coarse: bool = True
    notes: tuple[str, ...] = ()
    error: str | None = None

    @property
    def headline_delta(self) -> float:
        """``headline_after - headline_before``."""
        return self.headline_after - self.headline_before


@dataclass
class FinderRequest:
    """A pair/triplet finder run.

    Attributes:
        surfaces: First surface of each selected element (2 or 3).
        config: Active configuration index.
        palette: Candidate glasses.
        top_k: Number of candidates to return.
    """

    surfaces: tuple[int, ...]
    config: int
    palette: Palette
    top_k: int = 20


@dataclass
class FinderCandidate:
    """One solution of the finder.

    Attributes:
        refs: Glass per selected element, in request order.
        powers: Solved element powers, in request order.
        secondary_residual: Remaining secondary spectrum sum.
        power_ratio_max: ``max |phi_k| / |Phi_group|``.
        preview: Full traced preview, filled lazily.
    """

    refs: tuple[GlassRef, ...]
    powers: tuple[float, ...]
    secondary_residual: float
    power_ratio_max: float
    preview: PreviewResult | None = None
