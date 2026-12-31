"""Ray aiming (RAIM) of a Zemax file is used on reading and kept on saving."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.fileio import load_zemax_file, save_zemax_file

from ..utils import assert_allclose

ZMX = """VERS 140730 64 26155
MODE SEQ
UNIT MM X W X CM MR CPMM
ENPD 10
RAIM 0 {aiming} 1 1 0 0 0 0 0
WAVM 1 0.5875618 1
PWAV 1
FTYP 0 0 2 1 0 0 0
XFLN 0 0
YFLN 0 10
VDXN 0 0
VDYN 0 -0.2
VCXN 0 0
VCYN 0 0.2
VANN 0 0
SURF 0
  TYPE STANDARD
  CURV 0.0 0 0 0 0 ""
  DISZ INFINITY
SURF 1
  TYPE STANDARD
  CURV 0.0 0 0 0 0 ""
  DISZ 50
  DIAM 5 1 0 0 1 ""
  STOP
SURF 2
  TYPE STANDARD
  CURV 0.0 0 0 0 0 ""
  DISZ 0
  DIAM 20 1 0 0 1 ""
"""


def _load(tmp_path, aiming):
    path = tmp_path / "window.zmx"
    path.write_text(ZMX.format(aiming=aiming))
    return load_zemax_file(str(path))


@pytest.mark.parametrize(
    ("aiming", "mode"), [(0, "paraxial"), (1, "paraxial"), (2, "robust")]
)
def test_real_ray_aiming_of_the_file_is_used(set_test_backend, tmp_path, aiming, mode):
    optic = _load(tmp_path, aiming=aiming)
    assert optic.ray_tracer.ray_aiming_config["mode"] == mode


# A 100 mm singlet with the stop 10 mm behind it: its pupil aberration puts the
# paraxially aimed chief ray of the 15 degree field 0.055 mm off the stop centre.
SINGLET = """VERS 140730 64 26155
MODE SEQ
UNIT MM X W X CM MR CPMM
{aperture}
RAIM 0 2 1 1 0 0 0 0 0
GCAT SCHOTT
WAVM 1 0.5875618 1
PWAV 1
FTYP 0 0 2 1 0 0 0
XFLN 0 0
YFLN 0 15
SURF 0
  TYPE STANDARD
  CURV 0.0 0 0 0 0 ""
  DISZ INFINITY
SURF 1
  TYPE STANDARD
  CURV 1.0E-2 0 0 0 0 ""
  DISZ 4
  GLAS N-BK7 0 0 1.5168 64.17 0 0 0 0 0 0
  DIAM 8 1 0 0 1 ""
SURF 2
  TYPE STANDARD
  CURV -1.0E-2 0 0 0 0 ""
  DISZ 10
  DIAM 8 1 0 0 1 ""
SURF 3
  TYPE STANDARD
  CURV 0.0 0 0 0 0 ""
  DISZ 90
  DIAM 4.5 1 0 0 1 ""
  STOP
SURF 4
  TYPE STANDARD
  CURV 0.0 0 0 0 0 ""
  DISZ 0
  DIAM 20 1 0 0 1 ""
"""


@pytest.mark.parametrize("aperture", ["ENPD 10", "FLOA"])
def test_real_ray_aiming_puts_the_chief_ray_through_the_stop_centre(
    set_test_backend, tmp_path, aperture
):
    path = tmp_path / "singlet.zmx"
    path.write_text(SINGLET.format(aperture=aperture))
    optic = load_zemax_file(str(path))
    optic.trace_generic(Hx=0.0, Hy=1.0, Px=0.0, Py=0.0, wavelength=0.5875618)
    assert_allclose(be.ravel(optic.surfaces[3].y)[0], 0.0, atol=1e-6)


@pytest.mark.parametrize(
    ("mode", "raim", "reloaded_mode"),
    [
        ("paraxial", "0", "paraxial"),
        ("iterative", "2", "robust"),
        ("robust", "2", "robust"),
    ],
)
def test_ray_aiming_is_saved(set_test_backend, tmp_path, mode, raim, reloaded_mode):
    optic = _load(tmp_path, aiming=0)
    optic.ray_tracer.set_aiming(mode)
    path = tmp_path / "saved.zmx"
    save_zemax_file(optic, str(path))

    lines = path.read_text(encoding="utf-16").splitlines()
    (words,) = [line.split() for line in lines if line.startswith("RAIM")]
    assert words[:3] == ["RAIM", "0", raim]
    reloaded = load_zemax_file(str(path))
    assert reloaded.ray_tracer.ray_aiming_config["mode"] == reloaded_mode


def test_saved_lens_still_aims_at_the_stop_centre(set_test_backend, tmp_path):
    source = tmp_path / "singlet.zmx"
    source.write_text(SINGLET.format(aperture="ENPD 10"))
    path = tmp_path / "saved.zmx"
    save_zemax_file(load_zemax_file(str(source)), str(path))

    optic = load_zemax_file(str(path))
    optic.trace_generic(Hx=0.0, Hy=1.0, Px=0.0, Py=0.0, wavelength=0.5875618)
    assert_allclose(be.ravel(optic.surfaces[3].y)[0], 0.0, atol=1e-6)
