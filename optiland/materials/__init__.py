"""This package defines material types used in Optiland, including ideal
materials, materials based on Abbe numbers, and materials loaded from
refractiveindex.info data files."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .abbe import AbbeMaterial, AbbeMaterialE
from .agf import AGFMaterial
from .at_conditions import MaterialAtConditions
from .base import BaseMaterial
from .catalog import MaterialCatalog
from .data import DataMaterial
from .gradient_material import GradientMaterial
from .ideal import IdealMaterial
from .material import Material
from .material_file import MaterialFile
from .material_spec import MatchPolicy, MaterialSpec
from .material_utils import (
    downsample_glass_map,
    find_closest_glass,
    get_nd_vd,
    get_neighbour_glasses,
    glasses_selection,
    plot_glass_map,
    plot_nk,
)
from .model_material import ModelMaterial
from .offset import OffsetMaterial
from .registry import MaterialRegistry
from .warnings import OptilandMaterialWarning

if TYPE_CHECKING:
    from .glass_table import GlassTable


def __getattr__(name: str) -> type[GlassTable]:
    """Lazily expose :class:`GlassTable` (keeps pandas table I/O off import)."""
    if name == "GlassTable":
        from .glass_table import GlassTable

        return GlassTable
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # From abbe.py
    "AbbeMaterial",
    "AbbeMaterialE",
    # From model_material.py
    "ModelMaterial",
    # From agf.py
    "AGFMaterial",
    # From at_conditions.py
    "MaterialAtConditions",
    # From base.py
    "BaseMaterial",
    # From gradient_material.py
    "GradientMaterial",
    # From ideal.py
    "IdealMaterial",
    "DataMaterial",
    # From material.py
    "Material",
    # From material_file.py
    "MaterialFile",
    # From catalog.py
    "MaterialCatalog",
    # From material_spec.py
    "MatchPolicy",
    "MaterialSpec",
    # From glass_table.py (lazy)
    "GlassTable",
    # From material_utils.py
    "downsample_glass_map",
    "get_nd_vd",
    "get_neighbour_glasses",
    "glasses_selection",
    "plot_glass_map",
    "plot_nk",
    "find_closest_glass",
    # From offset.py
    "OffsetMaterial",
    # From registry.py
    "MaterialRegistry",
    # From warnings.py
    "OptilandMaterialWarning",
]
