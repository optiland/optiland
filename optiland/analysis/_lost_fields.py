"""Warns about field points that an analysis cannot compute.

A ray fails by total internal reflection or by missing a surface. The centroid
of a field also fails if an aperture blocks all its rays. The coordinates are not
finite then, so the point is NaN in the results and a gap in the plot.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING
from warnings import warn

import optiland.backend as be
from optiland.rays.ray_aiming._warnings import aiming_warnings_silenced, field_text

if TYPE_CHECKING:
    from collections.abc import Iterator

    from optiland._types import BEArray
    from optiland.wavelength import Wavelength

# For callers that report lost fields in their own results.
_SILENT: ContextVar[bool] = ContextVar("optiland_silent_lost_fields", default=False)


def lost_fields_silenced() -> bool:
    """Whether lost fields must not be warned about.

    Returns:
        True in an optimization or tolerancing run, and in
        ``silence_lost_field_warnings``.
    """
    return aiming_warnings_silenced() or _SILENT.get()


@contextmanager
def silence_lost_field_warnings() -> Iterator[None]:
    """Run a block without warnings about lost fields, and only those."""
    token = _SILENT.set(True)
    try:
        yield
    finally:
        _SILENT.reset(token)


def warn_lost_fields(
    analysis: str,
    Hy: BEArray,
    lost: list[BEArray],
    wavelengths: list[Wavelength],
) -> None:
    """Warn once if any field point lost its rays at any wavelength.

    Args:
        analysis: Name of the analysis, to start the message.
        Hy: Normalized field of each point. Hx is 0.
        lost: One boolean mask over the field points for each wavelength, True
            where a ray failed to trace.
        wavelengths: The wavelengths of the analysis.
    """
    affected = [
        f"{wavelength.value:.4g}"
        for wavelength, mask in zip(wavelengths, lost, strict=True)
        if be.any(mask)
    ]
    if not affected:
        return

    any_lost = lost[0]
    for mask in lost[1:]:
        any_lost = any_lost | mask
    values = be.to_numpy(Hy)[be.to_numpy(any_lost)]
    low, high = field_text(0, values.min()), field_text(0, values.max())
    where = (
        f"The lost field is {low}"
        if len(values) == 1
        else f"The lost fields are between {low} and {high}"
    )
    if len(affected) < len(wavelengths):
        where += f", at {', '.join(affected)} µm"
    warn(
        f"{analysis}: {len(values)} of {be.size(Hy)} field points cannot be "
        "computed because their rays do not reach the image (total internal "
        "reflection, a missed surface or a blocking aperture). "
        f"{where}. These points are NaN in the results and missing in the plot.",
        UserWarning,
        # The caller of the analysis: this, _generate_data and two __init__.
        stacklevel=5,
    )
