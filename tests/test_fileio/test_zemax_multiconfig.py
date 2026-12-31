"""Zemax multi-configuration editor (MNUM) import into MultiConfiguration."""

from __future__ import annotations

import warnings

import pytest

import optiland.backend as be
from optiland.fileio import load_zemax_file
from optiland.multiconfig import MultiConfiguration
from tests.utils import assert_allclose

_BASE_HEADER = """VERS 140730
MODE SEQ
UNIT MM
ENPD 10
GCAT SCHOTT
FTYP 0 0 2 2 0 0 0
XFLN 0 0
YFLN 0 5
FWGN 1 1
WAVM 1 0.4861327 1
WAVM 2 0.5875618 1
PWAV 2
"""


def _write_zmx(tmp_path, content: str, name: str = "multiconfig.zmx") -> str:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return str(path)


def _scalar(value) -> float:
    return float(be.to_numpy(value).reshape(-1)[0])


def test_load_multiconfig_thickness_curvature_and_conic(set_test_backend, tmp_path):
    zmx = (
        _BASE_HEADER
        + """SURF 0
  TYPE STANDARD
  CURV 0
  DISZ INFINITY
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.02
  CONI 0
  DISZ 5
  GLAS N-BK7 0 0 1.5168 64.17 0
SURF 2
  TYPE STANDARD
  CURV -0.02
  DISZ 45
SURF 3
  TYPE STANDARD
  CURV 0.001
  CONI 0
  DISZ 0
MNUM 2 1
THIC 2 1 45.0 0 0 0 1 1 1.0 0.0 0 "" 0
THIC 2 2 60.0 0 0 0 1 1 1.0 0.0 0 "" 0
CRVT 1 1 0.02 0 0 0 1 1 1.0 0.0 0 "" 0
CRVT 1 2 0.025 0 0 0 1 1 1.0 0.0 0 "" 0
CONI 1 1 0.0 0 0 0 1 1 1.0 0.0 0 "" 0
CONI 1 2 -0.5 0 0 0 1 1 1.0 0.0 0 "" 0
"""
    )
    path = _write_zmx(tmp_path, zmx)

    mc = load_zemax_file(path, multiconfig=True)
    assert isinstance(mc, MultiConfiguration)
    assert len(mc.configurations) == 2

    c0, c1 = mc.configurations
    assert_allclose(_scalar(c0.surfaces.get_thickness(2)[0]), 45.0)
    assert_allclose(_scalar(c1.surfaces.get_thickness(2)[0]), 60.0)
    assert_allclose(_scalar(c0.surfaces[1].geometry.radius), 50.0)
    assert_allclose(_scalar(c1.surfaces[1].geometry.radius), 40.0)
    assert_allclose(_scalar(c0.surfaces[1].geometry.k), 0.0)
    assert_allclose(_scalar(c1.surfaces[1].geometry.k), -0.5)
    # CONI in MCE must not overwrite the last surface's conic constant.
    assert_allclose(_scalar(c0.surfaces[3].geometry.k), 0.0)
    assert_allclose(_scalar(c1.surfaces[3].geometry.k), 0.0)


def test_multiconfig_coordbrk_pram_and_ppar_pickup(set_test_backend, tmp_path):
    """Galvo-style COORDBRK tilt via PRAM with a PPAR return pickup."""
    zmx = """VERS 140730
MODE SEQ
UNIT MM
ENPD 4
FTYP 0 0 1 1 0 0 0
XFLN 0
YFLN 0
WAVM 1 0.5875618 1
PWAV 1
SURF 0
  TYPE STANDARD
  CURV 0
  DISZ INFINITY
SURF 1
  STOP
  TYPE STANDARD
  CURV 0
  DISZ 10
SURF 2
  TYPE COORDBRK
  CURV 0
  PARM 3 5.0
  DISZ 0
SURF 3
  TYPE STANDARD
  CURV 0
  DISZ 0
  GLAS MIRROR
SURF 4
  TYPE COORDBRK
  CURV 0
  PARM 3 -5.0
  PPAR 3 2 -1.0 0.0 0
  DISZ -20
SURF 5
  TYPE STANDARD
  CURV 0
  DISZ 0
MNUM 2 1
PRAM 2 1 5.0 0 3 0 1 1 1.0 0.0 0 "" 0
PRAM 2 2 10.0 0 3 0 1 1 1.0 0.0 0 "" 0
"""
    path = _write_zmx(tmp_path, zmx)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mc = load_zemax_file(path, multiconfig=True)

    assert len(mc.configurations) == 2
    c0, c1 = mc.configurations

    # Mirror tilt rx matches 5 deg in config 0 and 10 deg in config 1.
    assert_allclose(_scalar(c0.surfaces[2].geometry.cs.rx), float(be.deg2rad(5.0)))
    assert_allclose(_scalar(c1.surfaces[2].geometry.cs.rx), float(be.deg2rad(10.0)))

    # Chief ray reflects at 2 * tilt; image surface is perpendicular to the
    # returned axis (rx = 0 because PPAR propagated -tilt onto surface 4).
    assert_allclose(_scalar(c0.surfaces[3].geometry.cs.rx), 0.0, atol=1e-12)
    assert_allclose(_scalar(c1.surfaces[3].geometry.cs.rx), 0.0, atol=1e-12)
    rays0 = c0.trace_generic(Hx=0.0, Hy=0.0, Px=0.0, Py=0.0, wavelength=0.5875618)
    rays1 = c1.trace_generic(Hx=0.0, Hy=0.0, Px=0.0, Py=0.0, wavelength=0.5875618)
    assert abs(_scalar(rays1.y[0])) > abs(_scalar(rays0.y[0]))


def test_multiconfig_glass_aperture_fields_and_wavelengths(set_test_backend, tmp_path):
    zmx = (
        _BASE_HEADER
        + """SURF 0
  TYPE STANDARD
  CURV 0
  DISZ INFINITY
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.02
  DISZ 5
  GLAS N-BK7 0 0 1.5168 64.17 0
SURF 2
  TYPE STANDARD
  CURV -0.02
  DISZ 45
SURF 3
  TYPE STANDARD
  CURV 0
  DISZ 0
MNUM 3 1
GLSS 1 1 N-BK7 0 0 0 1 1 1.0 0.0 0 "" 0
GLSS 1 2 N-SF6 0 0 0 1 1 1.0 0.0 0 "" 0
GLSS 1 3 "" 0 0 0 1 1 1.0 0.0 0 "" 0
APER 0 1 10.0 0 0 0 1 1 1.0 0.0 0 "" 0
APER 0 2 16.0 0 0 0 1 1 1.0 0.0 0 "" 0
APER 0 3 8.0 0 0 0 1 1 1.0 0.0 0 "" 0
APTP 0 1 0 0 0 0 1 1 1.0 0.0 0 "" 0
APTP 0 2 0 0 0 0 1 1 1.0 0.0 0 "" 0
APTP 0 3 1 0 0 0 1 1 1.0 0.0 0 "" 0
XFIE 2 1 0.0 0 0 0 1 1 1.0 0.0 0 "" 0
XFIE 2 2 2.5 0 0 0 1 1 1.0 0.0 0 "" 0
YFIE 2 1 5.0 0 0 0 1 1 1.0 0.0 0 "" 0
YFIE 2 2 10.0 0 0 0 1 1 1.0 0.0 0 "" 0
FWGT 2 1 1.0 0 0 0 1 1 1.0 0.0 0 "" 0
FWGT 2 2 0.5 0 0 0 1 1 1.0 0.0 0 "" 0
FVCX 2 2 0.1 0 0 0 1 1 1.0 0.0 0 "" 0
WAVE 2 1 0.5875618 0 0 0 1 1 1.0 0.0 0 "" 0
WAVE 2 2 0.6562725 0 0 0 1 1 1.0 0.0 0 "" 0
WLWT 2 2 2.0 0 0 0 1 1 1.0 0.0 0 "" 0
"""
    )
    path = _write_zmx(tmp_path, zmx)

    mc = load_zemax_file(path, multiconfig=True)
    assert len(mc.configurations) == 3
    c0, c1, c2 = mc.configurations

    # Glass overrides: N-BK7 -> N-SF6 -> air
    n0 = _scalar(c0.surfaces[1].material_post.n(0.5875618))
    n1 = _scalar(c1.surfaces[1].material_post.n(0.5875618))
    n2 = _scalar(c2.surfaces[1].material_post.n(0.5875618))
    assert n1 > n0 > 1.5
    assert_allclose(n2, 1.0)

    # Aperture value and type overrides
    assert c0.aperture.ap_type == "EPD"
    assert_allclose(c0.aperture.value, 10.0)
    assert c1.aperture.ap_type == "EPD"
    assert_allclose(c1.aperture.value, 16.0)
    assert c2.aperture.ap_type == "imageFNO"
    assert_allclose(c2.aperture.value, 8.0)

    # Field overrides
    assert_allclose(c0.fields.y_fields, [0.0, 5.0])
    assert_allclose(c1.fields.x_fields, [0.0, 2.5])
    assert_allclose(c1.fields.y_fields, [0.0, 10.0])
    assert_allclose(c1.fields.fields[1].weight, 0.5)
    assert_allclose(c1.fields.fields[1].vx, 0.1)

    # Wavelength overrides
    assert_allclose(c0.primary_wavelength, 0.5875618)
    assert_allclose(c1.primary_wavelength, 0.6562725)
    assert_allclose(c1.wavelengths.wavelengths[1].weight, 2.0)


def test_multiconfig_sdia_and_ignr(set_test_backend, tmp_path):
    zmx = (
        _BASE_HEADER
        + """SURF 0
  TYPE STANDARD
  CURV 0
  DISZ INFINITY
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.02
  DISZ 5
  GLAS N-BK7 0 0 1.5168 64.17 0
  DIAM 6.0 1 0 0 1 ""
SURF 2
  TYPE STANDARD
  CURV 0
  DISZ 2
SURF 3
  TYPE STANDARD
  CURV -0.02
  DISZ 45
SURF 4
  TYPE STANDARD
  CURV 0
  DISZ 0
MNUM 2 1
SDIA 1 1 6.0 0 0 0 1 1 1.0 0.0 0 "" 0
SDIA 1 2 8.5 0 0 0 1 1 1.0 0.0 0 "" 0
IGNR 2 1 0 0 0 0 1 1 1.0 0.0 0 "" 0
IGNR 2 2 1 0 0 0 1 1 1.0 0.0 0 "" 0
"""
    )
    path = _write_zmx(tmp_path, zmx)

    mc = load_zemax_file(path, multiconfig=True)
    c0, c1 = mc.configurations
    assert len(c0.surfaces) == 5
    assert len(c1.surfaces) == 4
    assert_allclose(c0.surfaces[1].aperture.r_max, 6.0)
    assert_allclose(c1.surfaces[1].aperture.r_max, 8.5)


def test_unsupported_mce_operands_warn_and_skip(set_test_backend, tmp_path):
    zmx = (
        _BASE_HEADER
        + """SURF 0
  TYPE STANDARD
  CURV 0
  DISZ INFINITY
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.02
  DISZ 5
  GLAS N-BK7 0 0 1.5168 64.17 0
SURF 2
  TYPE STANDARD
  CURV -0.02
  DISZ 45
SURF 3
  TYPE STANDARD
  CURV 0
  DISZ 0
MNUM 2 1
THIC 2 1 45.0 0 0 0 1 1 1.0 0.0 0 "" 0
THIC 2 2 55.0 0 0 0 1 1 1.0 0.0 0 "" 0
TEMP 0 1 20.0 0 0 0 1 1 1.0 0.0 0 "" 0
TEMP 0 2 50.0 0 0 0 1 1 1.0 0.0 0 "" 0
PRES 0 1 1.0 0 0 0 1 1 1.0 0.0 0 "" 0
PRES 0 2 0.5 0 0 0 1 1 1.0 0.0 0 "" 0
"""
    )
    path = _write_zmx(tmp_path, zmx)

    with pytest.warns(UserWarning, match="PRES, TEMP"):
        mc = load_zemax_file(path, multiconfig=True)

    assert len(mc.configurations) == 2
    assert_allclose(_scalar(mc.configurations[0].surfaces.get_thickness(2)[0]), 45.0)
    assert_allclose(_scalar(mc.configurations[1].surfaces.get_thickness(2)[0]), 55.0)


def test_multiconfig_links_shared_properties_and_roundtrips(set_test_backend, tmp_path):
    zmx = (
        _BASE_HEADER
        + """SURF 0
  TYPE STANDARD
  CURV 0
  DISZ INFINITY
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.02
  DISZ 5
  GLAS N-BK7 0 0 1.5168 64.17 0
SURF 2
  TYPE STANDARD
  CURV -0.02
  DISZ 45
SURF 3
  TYPE STANDARD
  CURV 0
  DISZ 0
MNUM 2 1
THIC 2 1 45.0 0 0 0 1 1 1.0 0.0 0 "" 0
THIC 2 2 60.0 0 0 0 1 1 1.0 0.0 0 "" 0
"""
    )
    path = _write_zmx(tmp_path, zmx)
    mc = load_zemax_file(path, multiconfig=True)

    # Shared surface 1 radius is linked from config 0 to config 1.
    mc.set_radius(1, 80.0, configurations=[0])
    mc.configurations[0].updater.update()
    mc.configurations[1].updater.update()
    assert_allclose(_scalar(mc.configurations[1].surfaces[1].geometry.radius), 80.0)

    # Varied surface 2 thickness stays independent.
    mc.set_thickness(2, 50.0, configurations=[0])
    mc.configurations[0].updater.update()
    mc.configurations[1].updater.update()
    assert_allclose(_scalar(mc.configurations[0].surfaces.get_thickness(2)[0]), 50.0)
    assert_allclose(_scalar(mc.configurations[1].surfaces.get_thickness(2)[0]), 60.0)

    # MultiConfiguration serialization round-trip works cleanly.
    restored = MultiConfiguration.from_dict(mc.to_dict())
    assert len(restored.configurations) == 2
    assert_allclose(
        _scalar(restored.configurations[0].surfaces.get_thickness(2)[0]), 50.0
    )
    assert_allclose(
        _scalar(restored.configurations[1].surfaces.get_thickness(2)[0]), 60.0
    )


def test_multiconfig_false_warns_on_multiple_configs(set_test_backend, tmp_path):
    zmx = (
        _BASE_HEADER
        + """SURF 0
  TYPE STANDARD
  CURV 0
  DISZ INFINITY
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.02
  DISZ 5
  GLAS N-BK7 0 0 1.5168 64.17 0
SURF 2
  TYPE STANDARD
  CURV -0.02
  DISZ 45
SURF 3
  TYPE STANDARD
  CURV 0
  DISZ 0
MNUM 2 1
THIC 2 1 45.0 0 0 0 1 1 1.0 0.0 0 "" 0
THIC 2 2 60.0 0 0 0 1 1 1.0 0.0 0 "" 0
"""
    )
    path = _write_zmx(tmp_path, zmx)

    with pytest.warns(UserWarning, match="2 configurations"):
        optic = load_zemax_file(path)
    assert_allclose(_scalar(optic.surfaces.get_thickness(2)[0]), 45.0)


def test_single_config_file_no_warning_and_multiconfig_true(set_test_backend, tmp_path):
    zmx = (
        _BASE_HEADER
        + """SURF 0
  TYPE STANDARD
  CURV 0
  DISZ INFINITY
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.02
  DISZ 5
  GLAS N-BK7 0 0 1.5168 64.17 0
SURF 2
  TYPE STANDARD
  CURV -0.02
  DISZ 45
SURF 3
  TYPE STANDARD
  CURV 0
  DISZ 0
MNUM 1 1
MOFF 0 1 "" 0 0 0 1 1 0 0.0 "" 0
"""
    )
    path = _write_zmx(tmp_path, zmx)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_zemax_file(path)
    assert not caught

    mc = load_zemax_file(path, multiconfig=True)
    assert isinstance(mc, MultiConfiguration)
    assert len(mc.configurations) == 1
