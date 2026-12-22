"""Apertures the Zemax writer has no record for.

Leaving one out would save a lens that clips no rays at that surface, so the
writer raises and does not touch the destination. An ``UnclippedAperture``
blocks no rays, so leaving it out changes nothing.
"""

from __future__ import annotations

import warnings

import pytest

import optiland.backend as be
from optiland.fileio import load_zemax_file, save_zemax_file
from optiland.optic import Optic
from optiland.physical_apertures import (
    PolygonAperture,
    RadialAperture,
    RectangularAperture,
    RotatedAperture,
    UnclippedAperture,
)


def _polygon():
    return PolygonAperture([-4, 4, 0], [-3, -3, 4])


def _lens(aperture) -> Optic:
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(
        index=1,
        radius=60,
        thickness=6,
        material="N-BK7",
        is_stop=True,
        aperture=aperture,
    )
    optic.surfaces.add(index=2, radius=-60, thickness=80)
    optic.surfaces.add(index=3)
    optic.set_aperture(aperture_type="EPD", value=10)
    optic.fields.set_type(field_type="angle")
    optic.fields.add(y=0)
    optic.wavelengths.add(value=0.55, is_primary=True)
    return optic


@pytest.mark.parametrize(
    "make,name",
    [
        (_polygon, "PolygonAperture"),
        (
            lambda: RadialAperture(4) | RectangularAperture(-6, 6, -1, 1),
            "UnionAperture",
        ),
        (
            lambda: RadialAperture(4) & RectangularAperture(-6, 6, -1, 1),
            "IntersectionAperture",
        ),
        (lambda: RadialAperture(4) - RadialAperture(1), "DifferenceAperture"),
        (
            lambda: RotatedAperture(RectangularAperture(-4, 4, -1, 1), 0.5),
            "RotatedAperture",
        ),
    ],
)
def test_raises_and_leaves_the_file(tmp_path, make, name, set_test_backend):
    path = tmp_path / "existing.zmx"
    path.write_bytes(b"previous design")
    with pytest.raises(NotImplementedError, match=f"Surface 1: aperture type '{name}'"):
        save_zemax_file(_lens(make()), str(path))
    assert path.read_bytes() == b"previous design"


def test_unclipped_aperture_is_left_out_silently(tmp_path, set_test_backend):
    path = tmp_path / "unclipped.zmx"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_zemax_file(_lens(UnclippedAperture(_polygon())), str(path))
    assert load_zemax_file(str(path)).surfaces[1].aperture is None
