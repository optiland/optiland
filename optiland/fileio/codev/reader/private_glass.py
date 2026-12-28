"""Private glass catalog (``PRV`` block) support for the CODE V reader."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from optiland.materials import AbbeMaterial

if TYPE_CHECKING:
    from optiland.materials import BaseMaterial

# Fraunhofer lines, in microns, that the Abbe number is defined at.
_D_LINE = 0.58756
_F_LINE = 0.48613
_C_LINE = 0.65627


def _start_prv_block() -> None:
    """Warn that a ``PRV`` block is read, and that its indices are a fit."""
    warnings.warn(
        "Private glass catalog (PRV block) is read as an Abbe fit at the "
        "tabulated wavelengths, so its indices are approximate.",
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


def _index_at(
    wavelength: float, wavelengths: list[float], indices: list[float]
) -> float | None:
    """Interpolate one index at ``wavelength`` from a glass row.

    Dispersion is close to linear in ``1 / wavelength**2``, so the row is
    interpolated in that variable, and extrapolated the same way beyond the
    outermost samples.

    Args:
        wavelength: Wavelength to evaluate at, in microns.
        wavelengths: Wavelengths of the row, in microns.
        indices: Refractive indices of the row.

    Returns:
        The interpolated index, or ``None`` if the row has too few samples.
    """
    if not wavelengths or len(wavelengths) != len(indices):
        return None
    pairs = sorted(
        (1.0 / (w * w), n) for w, n in zip(wavelengths, indices, strict=True) if w > 0
    )
    if len(pairs) < 2:
        return None

    x = 1.0 / (wavelength * wavelength)
    lower = pairs[0]
    for upper in pairs[1:]:
        if x <= upper[0]:
            break
        lower = upper
    else:
        upper = pairs[-1]
    (x0, n0), (x1, n1) = lower, upper
    if x1 == x0:
        return n0
    return n0 + (n1 - n0) * (x - x0) / (x1 - x0)


def _material_from_row(
    name: str, private_glasses: dict[str, list[float]], wavelengths: list[float]
) -> BaseMaterial | None:
    """Build a material from a glass row of a ``PRV`` block.

    Three or more indices are fitted to an Abbe number, with the index at the
    primary wavelength as n_d and the outermost indices as the F and C lines.

    Args:
        name: Upper-case glass name from the surface line.
        private_glasses: Catalog read from the ``PRV`` block.
        wavelengths: Wavelengths the catalog is tabulated at, in microns.

    Returns:
        An ``AbbeMaterial``, or ``None`` if the row cannot be fitted.
    """
    row = private_glasses.get(name)
    if row is None or len(row) < 3 or len(wavelengths) != len(row):
        return None

    n_d = _index_at(_D_LINE, wavelengths, row)
    n_f = _index_at(_F_LINE, wavelengths, row)
    n_c = _index_at(_C_LINE, wavelengths, row)
    if n_d is None or n_f is None or n_c is None or n_d <= 1.0 or n_f == n_c:
        return None
    return AbbeMaterial(n_d, (n_d - 1.0) / (n_f - n_c), model="buchdahl")
