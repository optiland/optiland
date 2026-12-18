"""The Zemax writer keeps aspheric coefficients however small they are."""

from __future__ import annotations

import numpy as np

from optiland.fileio import load_zemax_file, save_zemax_file
from optiland.optic import Optic


def _asphere(coefficients):
    optic = Optic()
    optic.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    optic.surfaces.add(
        index=1,
        surface_type="even_asphere",
        radius=25.97,
        conic=-1.0,
        coefficients=coefficients,
        thickness=5.8,
        material="N-BK7",
        is_stop=True,
    )
    optic.surfaces.add(index=2, radius=np.inf, thickness=46.18)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(0.532, is_primary=True)
    return optic


def test_coefficients_of_1e_16_and_less_survive_a_round_trip(tmp_path):
    coefficients = [0.0, 3e-6, 7e-10, 2e-14, 5e-17, 1e-19]
    path = tmp_path / "asphere.zmx"
    save_zemax_file(_asphere(coefficients), str(path))
    reloaded = load_zemax_file(str(path)).surfaces[1].geometry.coefficients
    np.testing.assert_allclose(reloaded[:6], coefficients, rtol=1e-12, atol=0)
