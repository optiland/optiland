"""A warning for analyses at wavelengths outside the data of a material.

An index outside the data range of its material is extrapolated or held at the
end value, and can be far off. The check runs when an analysis is created and
never while rays are traced.

Kramer Harrison, 2026
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

from optiland.diagnostics.checks import _materials_outside_range
from optiland.materials.warnings import OptilandMaterialWarning
from optiland.rays.ray_aiming._warnings import aiming_warnings_silenced

if TYPE_CHECKING:
    from collections.abc import Iterable

    from optiland.optic import Optic

# The (material, wavelength) pairs each lens was warned about.
_WARNED: WeakKeyDictionary[Optic, set[tuple[str, float]]] = WeakKeyDictionary()


def warn_if_outside_material_range(optic: Optic, wavelengths: Iterable[float]) -> None:
    """Warn if a material of a lens has no index data at a wavelength.

    Each pair of material and wavelength is reported once per lens. Silent in an
    optimization or a tolerancing run.

    Args:
        optic: The optical system.
        wavelengths: The wavelengths of the analysis in µm.
    """
    if aiming_warnings_silenced():
        return
    findings = _materials_outside_range(optic, wavelengths)
    if not findings:
        return

    warned = _WARNED.setdefault(optic, set())
    lines = []
    for index, name, low, high, value in findings:
        if (name, value) in warned:
            continue
        warned.add((name, value))
        lines.append(
            f"'{name}' (surface {index}) at {value:g} µm, data range "
            f"{low:g} to {high:g} µm"
        )
    if lines:
        warnings.warn(
            "Refractive index outside the data range of a material: "
            f"{'; '.join(lines)}. Results may be wrong.",
            OptilandMaterialWarning,
            stacklevel=3,
        )
