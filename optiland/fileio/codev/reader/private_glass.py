"""Private glass catalog (``PRV`` block) support for the CODE V reader."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from optiland.materials import DataMaterial, IdealMaterial

if TYPE_CHECKING:
    from optiland.materials import BaseMaterial


def _start_prv_block() -> None:
    """Warn that a ``PRV`` block is read as an exact table of indices."""
    warnings.warn(
        "Private glass catalog (PRV block) is read as a table of indices at "
        "the tabulated wavelengths.",
        UserWarning,
        stacklevel=3,
    )


def _read_row(tokens: list[str], private_glasses: dict[str, list[float]]):
    """Store one row of a ``PRV`` block.

    Args:
        tokens: Non-empty tokens of one logical line.
        private_glasses: Catalog being filled, mapping a glass name to one
            index per wavelength.

    Returns:
        The tabulated wavelengths in microns when the row is a ``PWL`` row,
        and ``None`` for a glass row.
    """
    if tokens[0].upper() == "PWL":
        return [float(v) / 1000.0 for v in tokens[1:]]

    name = tokens[0].strip("'\"")
    if not name or len(tokens) < 2:
        return None
    try:
        indices = [float(v) for v in tokens[1:]]
    except ValueError:
        return None
    private_glasses[name.upper()] = indices
    return None


def _material_from_row(
    name: str, private_glasses: dict[str, list[float]], wavelengths: list[float]
) -> BaseMaterial | None:
    """Build a material from a glass row of a ``PRV`` block.

    The row is an exact table of indices at the wavelengths the block
    tabulates, so it becomes a sampled material and evaluates to the listed
    values at those wavelengths, with no dispersion model fitted in between. A
    single index has nothing to sample, so it becomes a constant index.

    Args:
        name: Upper-case glass name from the surface line.
        private_glasses: Catalog read from the ``PRV`` block.
        wavelengths: Wavelengths the catalog is tabulated at, in microns.

    Returns:
        A ``DataMaterial``, an ``IdealMaterial`` for a single-index row, or
        ``None`` when the catalog holds no row for ``name``.

    Raises:
        ValueError: If the catalog holds a row for ``name`` that cannot be
            turned into a material, so the glass is not read as air.
    """
    row = private_glasses.get(name)
    if row is None:
        return None
    if not row or len(wavelengths) != len(row):
        raise ValueError(
            f"Private glass '{name}' has {len(row)} index values but the PRV "
            f"block tabulates {len(wavelengths)} wavelengths."
        )

    if len(row) == 1:
        if row[0] <= 1.0:
            raise ValueError(
                f"Private glass '{name}' has a single index of {row[0]}, which "
                "is not a glass."
            )
        return IdealMaterial(row[0])

    return DataMaterial.from_samples(
        list(wavelengths), list(row), name=name, bounds="raise"
    )
