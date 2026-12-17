"""The Zemax writer saves UTF-16 with a byte order mark, as OpticStudio does."""

from __future__ import annotations

import numpy as np

from optiland.fileio import load_zemax_file, save_zemax_file
from optiland.optic import Optic


def _singlet():
    optic = Optic()
    optic.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    optic.surfaces.add(
        index=1, radius=50.0, thickness=4.0, material="N-BK7", is_stop=True
    )
    optic.surfaces.add(index=2, radius=-50.0, thickness=90.0)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def test_file_starts_with_a_utf16_byte_order_mark(tmp_path):
    path = tmp_path / "singlet.zmx"
    save_zemax_file(_singlet(), str(path))
    assert path.read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff")


def test_non_ascii_text_survives_a_round_trip(tmp_path):
    optic = _singlet()
    optic.name = "\u00d825.4 achromat"
    path = tmp_path / "singlet.zmx"
    save_zemax_file(optic, str(path))
    assert "\u00d825.4" in path.read_text(encoding="utf-16")
    assert load_zemax_file(str(path)).surfaces.num_surfaces == 4
