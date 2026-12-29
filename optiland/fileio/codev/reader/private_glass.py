"""Private glass catalog (``PRV`` block) support for the CODE V reader."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from optiland.materials import AbbeMaterial, IdealMaterial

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
    interpolated in that variable and extrapolated the same way beyond the
    outermost samples rather than clamped to the end value.

    Args:
        wavelength: Wavelength to evaluate at, in microns.
        wavelengths: Wavelengths of the row, in microns.
        indices: Refractive indices of the row.

    Returns:
        The index at ``wavelength``, or ``None`` if the row has no usable
        sample.
    """
    if wavelength <= 0 or not wavelengths or len(wavelengths) != len(indices):
        return None
    pairs = sorted(
        (1.0 / (w * w), n) for w, n in zip(wavelengths, indices, strict=True) if w > 0
    )
    if not pairs:
        return None
    if len(pairs) == 1:
        return pairs[0][1]

    x = 1.0 / (wavelength * wavelength)
    if x <= pairs[0][0]:
        (x0, n0), (x1, n1) = pairs[0], pairs[1]
    elif x >= pairs[-1][0]:
        (x0, n0), (x1, n1) = pairs[-2], pairs[-1]
    else:
        (x0, n0), (x1, n1) = pairs[0], pairs[1]
        for left, right in zip(pairs, pairs[1:], strict=False):
            if left[0] <= x <= right[0]:
                (x0, n0), (x1, n1) = left, right
                break
    if x1 == x0:
        return n0
    return n0 + (n1 - n0) * (x - x0) / (x1 - x0)


def _material_from_row(
    name: str, private_glasses: dict[str, list[float]], wavelengths: list[float]
) -> BaseMaterial | None:
    """Build a material from a glass row of a ``PRV`` block.

    The row is a fit over the wavelengths the block tabulates, so ``n_d``,
    ``n_F`` and ``n_C`` are evaluated at the Fraunhofer D, F and C lines by
    interpolating the row in ``1 / wavelength**2``, and extrapolating it the
    same way when those lines fall outside the tabulated range. They are not
    the index at the primary wavelength. Three indices are fitted to an Abbe
    number; a row with a single index has no dispersion to fit, so it becomes
    a constant index.

    Args:
        name: Upper-case glass name from the surface line.
        private_glasses: Catalog read from the ``PRV`` block.
        wavelengths: Wavelengths the catalog is tabulated at, in microns.

    Returns:
        An ``AbbeMaterial``, an ``IdealMaterial`` for a single-index row, or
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

    n_d = _index_at(_D_LINE, wavelengths, row)
    n_f = _index_at(_F_LINE, wavelengths, row)
    n_c = _index_at(_C_LINE, wavelengths, row)
    if n_d is None or n_f is None or n_c is None:
        raise ValueError(f"Private glass '{name}' has no usable index samples.")
    if n_d <= 1.0 or n_f <= n_c:
        raise ValueError(
            f"Private glass '{name}' does not disperse normally over the "
            f"tabulated range (n_d={n_d:.6f}, n_F={n_f:.6f}, n_C={n_c:.6f})."
        )
    return AbbeMaterial(n_d, (n_d - 1.0) / (n_f - n_c), model="buchdahl")
