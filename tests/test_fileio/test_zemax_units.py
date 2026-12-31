"""Lens units of a .zmx file (``UNIT``).

Optiland's lengths are millimetres. Each test writes a lens in another unit and
checks it against values in millimetres worked out by hand.
"""

from __future__ import annotations

import warnings

import pytest

import optiland.backend as be
from optiland.fileio import load_zemax_file
from tests.utils import assert_allclose

_MM_PER_UNIT = [("MM", 1.0), ("CM", 10.0), ("IN", 25.4), ("METER", 1000.0)]


def _surf(index: int, *lines: str) -> str:
    return f"SURF {index}\n" + "".join(f"  {line}\n" for line in lines)


def _load(tmp_path, unit: str | None, *surfaces: str, fields="FTYP 0 0 1 1 0 0 0\n"):
    text = (
        "VERS 1\nMODE SEQ\n"
        + (f"UNIT {unit} X W X CM MR CPMM\n" if unit else "")
        + f"ENPD 2\n{fields}WAVM 1 0.55 1\nPWAV 1\n"
        + "".join(surfaces)
    )
    path = tmp_path / "lens.zmx"
    path.write_text(text, encoding="utf-8")
    return load_zemax_file(str(path))


_OBJECT = _surf(0, "TYPE STANDARD", "CURV 0", "DISZ INFINITY")
_IMAGE = _surf(9, "TYPE STANDARD", "CURV 0", "DISZ 0")


@pytest.mark.parametrize("unit, mm", _MM_PER_UNIT)
def test_radius_thickness_and_pupil_are_in_mm(tmp_path, set_test_backend, unit, mm):
    lens = _load(
        tmp_path,
        unit,
        _OBJECT,
        _surf(
            1,
            "TYPE STANDARD",
            "STOP",
            "CURV 0.5",
            "CONI -0.7",
            "DISZ 0.25",
            "GLAS ___BLANK 1 0 1.5 0",
        ),
        _surf(2, "TYPE STANDARD", "CURV 0", "DISZ 3"),
        _IMAGE,
    )
    front = lens.surfaces[1]
    assert_allclose(front.geometry.radius, 2.0 * mm)
    assert_allclose(front.geometry.k, -0.7)
    assert_allclose(lens.surfaces.global_z_positions[2], 0.25 * mm)
    assert_allclose(lens.aperture.value, 2.0 * mm)
    # Plano-convex lens: f = R / (n - 1), with no unit in n.
    assert_allclose(lens.paraxial.f2(), 4.0 * mm)
    assert_allclose(lens.primary_wavelength, 0.55)


def test_file_without_units_is_in_mm(tmp_path):
    lens = _load(
        tmp_path, None, _OBJECT, _surf(1, "TYPE STANDARD", "CURV 0.5", "DISZ 3"), _IMAGE
    )
    assert_allclose(lens.surfaces[1].geometry.radius, 2.0)


def test_unknown_unit_warns_and_reads_mm(tmp_path):
    with pytest.warns(UserWarning, match="lens unit 'FURLONG' is unknown"):
        lens = _load(
            tmp_path,
            "FURLONG",
            _OBJECT,
            _surf(1, "TYPE STANDARD", "CURV 0.5", "DISZ 3"),
            _IMAGE,
        )
    assert_allclose(lens.surfaces[1].geometry.radius, 2.0)


@pytest.mark.parametrize(
    "surface_type, sag_in_inches",
    [
        # Flat base; the terms at a height of 0.5 inch on the y axis.
        ("EVENASPH", 0.01 * 0.5**2 + 0.02 * 0.5**4),
        ("ODDASPHE", 0.01 * 0.5 + 0.02 * 0.5**2),
    ],
)
def test_asphere_has_the_same_shape(
    tmp_path, set_test_backend, surface_type, sag_in_inches
):
    lens = _load(
        tmp_path,
        "IN",
        _OBJECT,
        _surf(
            1, f"TYPE {surface_type}", "CURV 0", "PARM 1 0.01", "PARM 2 0.02", "DISZ 1"
        ),
        _IMAGE,
    )
    sag = lens.surfaces[1].geometry.sag(be.array([0.0]), be.array([0.5 * 25.4]))
    assert_allclose(sag, [sag_in_inches * 25.4])


def test_toroid_has_the_same_shape(tmp_path, set_test_backend):
    lens = _load(
        tmp_path,
        "IN",
        _OBJECT,
        _surf(1, "TYPE TOROIDAL", "CURV 0", "PARM 1 4", "PARM 3 0.02", "DISZ 1"),
        _IMAGE,
    )
    geometry = lens.surfaces[1].geometry
    # A circle of radius 4 in along x and only the y^4 term along y.
    assert_allclose(geometry.R_rot, 4.0 * 25.4)
    sag = geometry.sag(be.array([0.0]), be.array([0.5 * 25.4]))
    assert_allclose(sag, [0.02 * 0.5**4 * 25.4])


def test_paraxial_focal_length_is_in_mm(tmp_path, set_test_backend):
    lens = _load(
        tmp_path,
        "CM",
        _OBJECT,
        _surf(1, "TYPE PARAXIAL", "STOP", "CURV 0", "PARM 1 5", "PARM 2 1", "DISZ 5"),
        _IMAGE,
    )
    assert_allclose(lens.paraxial.f2(), 50.0)


def test_apertures_are_in_mm(tmp_path, set_test_backend):
    lens = _load(
        tmp_path,
        "IN",
        _OBJECT,
        _surf(1, "TYPE STANDARD", "CURV 0", "DISZ 1", "CLAP 0.1 0.5", "OBDC 0.2 -0.1"),
        _surf(2, "TYPE STANDARD", "CURV 0", "DISZ 1", "SQAP 0.3 0.4"),
        _surf(3, "TYPE STANDARD", "CURV 0", "DISZ 1", "GLAS MIRROR", "DIAM 0.6 1"),
        _IMAGE,
    )
    ring, square, mirror = (lens.surfaces[i].aperture for i in (1, 2, 3))
    assert_allclose(
        [ring.r_min, ring.r_max, ring.offset_x, ring.offset_y],
        [2.54, 12.7, 5.08, -2.54],
    )
    assert_allclose([square.x_max, square.y_max], [7.62, 10.16])
    assert_allclose(mirror.r_max, 15.24)


@pytest.mark.parametrize("ftyp, expected", [(0, 0.4), (1, 10.16), (2, 10.16)])
def test_field_heights_are_in_mm_and_angles_unchanged(tmp_path, ftyp, expected):
    lens = _load(
        tmp_path,
        "IN",
        _surf(0, "TYPE STANDARD", "CURV 0", "DISZ 4"),
        _surf(1, "TYPE STANDARD", "STOP", "CURV 0", "DISZ 1"),
        _IMAGE,
        fields=f"FTYP {ftyp} 0 1 1 0 0 0\nXFLN 0\nYFLN 0.4\n",
    )
    assert_allclose(lens.fields[0].y, expected)


@pytest.mark.parametrize("record", ["break", "scbd"])
def test_decenters_are_in_mm_and_tilts_unchanged(tmp_path, set_test_backend, record):
    if record == "break":
        lines = ["TYPE COORDBRK", "PARM 1 0.1", "PARM 2 0.2", "PARM 3 10", "DISZ 0"]
        tilted = [_surf(1, *lines), _surf(2, "TYPE STANDARD", "CURV 0", "DISZ 1")]
    else:
        lines = ["TYPE STANDARD", "CURV 0", "SCBD 1 0 0 0.1 0.2 10 0 0", "DISZ 1"]
        tilted = [_surf(1, *lines)]
    lens = _load(tmp_path, "IN", _OBJECT, *tilted, _IMAGE)
    cs = lens.surfaces[1].geometry.cs
    assert_allclose([cs.x, cs.y], [2.54, 5.08])
    assert_allclose(cs.rx, be.deg2rad(be.array(10.0)))


def test_pickup_offsets_are_in_mm(tmp_path):
    lens = _load(
        tmp_path,
        "IN",
        _OBJECT,
        _surf(1, "TYPE EVENASPH", "CURV 0", "PARM 2 0.01", "DISZ 1"),
        _surf(
            2,
            "TYPE EVENASPH",
            "CURV 0",
            "PARM 2 0.03",
            "PPAR 2 1 2 0.01 0",
            "DISZ 2.5",
            "PZUP 1 2 0.5 0",
        ),
        _IMAGE,
    )
    lens.updater.update()
    # 2 * 1 + 0.5 in, and an r^4 coefficient of 2 * 0.01 + 0.01 in^-3.
    assert_allclose(lens.surfaces[2].thickness, 2.5 * 25.4)
    assert_allclose(lens.surfaces[2].geometry.coefficients[1], 0.03 / 25.4**3)


def test_known_units_do_not_warn(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _load(
            tmp_path,
            "IN",
            _OBJECT,
            _surf(1, "TYPE STANDARD", "CURV 0.5", "DISZ 3"),
            _IMAGE,
        )
