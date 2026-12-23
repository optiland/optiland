"""Zemax glass resolution helpers

Catalog loading and candidate lookup for the glasses named on GLAS lines.

Kramer Harrison, 2024
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Any

import optiland.backend as be
from optiland.materials import (
    AGFMaterial,
    BaseMaterial,
    Material,
    OptilandMaterialWarning,
)
from optiland.materials.agf import find_agf_catalog, read_agf
from optiland.materials.material_spec import MatchPolicy
from optiland.materials.registry import MaterialRegistry

# Fraunhofer d-line (um), used to evaluate a candidate glass's index for
# comparison against the Nd recorded on a GLAS line.
_WL_D = 0.5875618

# The nd and vd OpticStudio writes beside the name of a catalog glass, whatever the
# glass is (N-BK7 too), so they say nothing about it.
_PLACEHOLDER_ND_VD = (1.5, 40.0)

# A six-digit MIL glass number, e.g. 517642 or 517.642: nd 1.517, vd 64.2.
_MIL_NUMBER = re.compile(r"(\d{3})\.?(\d{3})")


@dataclass(frozen=True)
class GlassCatalogs:
    """The GCAT catalogs a file's glasses are searched in.

    Attributes:
        names: Lower-case catalog names, in GCAT order.
        agf: For each catalog read from an AGF file, its glasses by
            lower-case name.
    """

    names: list[str] = field(default_factory=list)
    agf: dict[str, dict[str, Any]] = field(default_factory=dict)


def load_glass_catalogs(
    declared: list[str], agf_dirs: list[str] | None
) -> GlassCatalogs:
    """Resolve the declared GCAT catalogs to AGF files or database catalogs.

    A catalog found in neither emits a warning and is left out, so its
    glasses are modelled from the file's nd/vd.

    Args:
        declared: The catalog names on the GCAT line.
        agf_dirs: Folders to search for AGF files.

    Returns:
        The catalogs to search.
    """
    known = {c.lower() for c in MaterialRegistry.instance().list_catalogs()}
    agf: dict[str, dict[str, Any]] = {}
    names = []
    for catalog in declared:
        path = find_agf_catalog(catalog, agf_dirs)
        if path is not None:
            glasses = read_agf(path)
            agf[catalog.lower()] = {g.lower(): v for g, v in glasses.items()}
            names.append(catalog.lower())
        elif catalog.lower() in known:
            names.append(catalog.lower())
        else:
            where = "the material database"
            if agf_dirs:
                where += " or the AGF folders"
            warnings.warn(
                f"Glass catalog {catalog} is not in {where}; "
                "its glasses are modelled from the nd/vd in the file.",
                OptilandMaterialWarning,
                stacklevel=5,  # attributed to the caller of the parser
            )
    return GlassCatalogs(names, agf)


def catalog_candidates(name: str, catalogs: GlassCatalogs) -> list[BaseMaterial]:
    """Collect the glass called ``name`` from every catalog that has it.

    Args:
        name: The glass name.
        catalogs: The catalogs to search, in GCAT order.

    Returns:
        One material per catalog containing the glass.
    """
    candidates = []
    for catalog in catalogs.names:
        if catalog in catalogs.agf:
            glass = catalogs.agf[catalog].get(name.lower())
            if glass is not None:
                candidates.append(AGFMaterial.from_glass(glass))
            continue
        try:
            # reference names the catalog so the writer exports it.
            candidates.append(
                Material(
                    name,
                    reference=catalog,
                    catalog=catalog,
                    match_policy=MatchPolicy.STRICT,
                )
            )
        except ValueError:
            continue
    return candidates


def is_placeholder(surf: dict[str, Any]) -> bool:
    """Whether the GLAS line holds OpticStudio's placeholder instead of nd/vd.

    Args:
        surf: The raw surface data with the GLAS line's index and abbe.

    Returns:
        True for nd = 1.5 and vd = 40.
    """
    return (surf.get("index"), surf.get("abbe")) == _PLACEHOLDER_ND_VD


def model_glass_values(
    name: str, surf: dict[str, Any]
) -> tuple[float | None, float | None, bool]:
    """Get the nd, vd and model flag a glass is modelled from.

    A MIL-number name (``517642`` means nd = 1.517, vd = 64.2) on a surface
    that is not already a model glass supplies its own nd/vd.

    Args:
        name: The glass name.
        surf: The raw surface data with the GLAS line's index and abbe.

    Returns:
        The index, the Abbe number (either may be None) and whether the glass
        is a model glass.
    """
    index, abbe = surf.get("index"), surf.get("abbe")
    model = surf.get("model_glass")
    mil = _MIL_NUMBER.fullmatch(name)
    if mil and not model:
        index = 1.0 + int(mil[1]) / 1000.0
        abbe = int(mil[2]) / 10.0
        model = True
    return index, abbe, model


def closest_to_line(
    candidates: list[BaseMaterial], surf: dict[str, Any]
) -> BaseMaterial:
    """Pick the candidate whose nd/vd best match the GLAS line.

    A name can exist in several declared catalogs (e.g. "F2" in Schott
    and Hikari), and a .zmx file lists catalogs only once for the whole
    file. The nd/vd that OpticStudio and the writer store on the GLAS line
    identify which one a surface used. Without nd/vd (or with OpticStudio's
    placeholder, see ``is_placeholder``), or on a tie, the first catalog in
    GCAT order wins.

    Args:
        candidates: The materials sharing the glass name, in GCAT order.
        surf: The raw surface data with the GLAS line's index and abbe.

    Returns:
        The closest candidate.
    """
    index, abbe = surf.get("index"), surf.get("abbe")
    if len(candidates) == 1 or index is None or index <= 1.0:
        return candidates[0]

    def _scalar(value) -> float:
        return float(be.atleast_1d(be.array(value)).ravel()[0])

    def _distance(candidate: BaseMaterial) -> float:
        try:
            d_n = _scalar(candidate.n(_WL_D)) - index
            d_v = 0.0
            if abbe is not None:
                d_v = (_scalar(candidate.abbe()) - abbe) / 100.0
            return d_n**2 + d_v**2
        except Exception:
            return float("inf")

    return min(candidates, key=_distance)
