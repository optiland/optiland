"""The Zemax reader reads the pupil apodization (GFAC)."""

from __future__ import annotations

import math

import pytest

import optiland.backend as be
from optiland.apodization import GaussianApodization
from optiland.fileio import load_zemax_file

LENS = """VERS 190513 80 123457
MODE SEQ
GCAT SCHOTT
UNIT MM
ENPD 5
{gfac}
FTYP 0 0 1 1 0 0 0
XFLN 0
YFLN 0
WAVM 1 0.5876 1
PWAV 1
SURF 0
  CURV 0.0
  DISZ INFINITY
SURF 1
  STOP
  CURV 0.02
  DISZ 4
  GLAS N-BK7 0 0 1.5168 64.17
SURF 2
  CURV 0.0
  DISZ 95
SURF 3
  CURV 0.0
  DISZ 0
"""


def load(tmp_path, gfac):
    path = tmp_path / "lens.zmx"
    path.write_text(LENS.format(gfac=gfac))
    return load_zemax_file(str(path))


def test_gaussian_apodization_is_read(tmp_path, set_test_backend):
    optic = load(tmp_path, "GFAC 1 1")

    assert isinstance(optic.apodization, GaussianApodization)
    # Zemax: amplitude exp(-G rho**2), so intensity 1/e**2 at the rim for G = 1
    rim = optic.apodization.get_intensity(be.array([1.0]), be.array([0.0]))
    assert float(be.to_numpy(rim)[0]) == pytest.approx(math.exp(-2.0))


@pytest.mark.parametrize("gfac", ["GFAC 0 0", "GFAC 1 0", "GFAC 0 1", ""])
def test_uniform_pupil_has_no_apodization(tmp_path, gfac, set_test_backend):
    assert load(tmp_path, gfac).apodization is None


def test_cosine_cubed_apodization_warns(tmp_path, set_test_backend):
    with pytest.warns(UserWarning, match="cosine-cubed"):
        optic = load(tmp_path, "GFAC 1 2")
    assert optic.apodization is None
