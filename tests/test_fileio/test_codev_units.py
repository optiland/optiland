"""Lens units of a .seq file (``DIM``).

Optiland's lengths are millimetres. Each test writes a lens in another unit and
checks it against values in millimetres worked out by hand.
"""

from __future__ import annotations

import warnings

import pytest

import optiland.backend as be
from optiland.fileio import load_codev_file
from optiland.fileio.codev import save_codev_file
from tests.utils import assert_allclose

_MM_PER_UNIT = [("M", 1.0), ("C", 10.0), ("I", 25.4)]


def _load(
    tmp_path, unit, *surfaces, aperture="EPD 2", fields="YAN 0", obj="SO 0 1E13"
):
    lines = ["RDM Y"] + ([f"DIM {unit}"] if unit else [])
    lines += [aperture, "WL 550", "REF 1", fields, obj, *surfaces, "SI 0 0", "GO"]
    path = tmp_path / "lens.seq"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_codev_file(str(path))


@pytest.mark.parametrize("unit, mm", _MM_PER_UNIT)
def test_radius_thickness_and_pupil_are_in_mm(tmp_path, set_test_backend, unit, mm):
    lens = _load(tmp_path, unit, "S 2 0.25 1.5:60", "STO", "K -0.7", "S 0 3")
    front = lens.surfaces[1]
    assert_allclose(front.geometry.radius, 2.0 * mm)
    assert_allclose(front.geometry.k, -0.7)
    assert_allclose(lens.surfaces.global_z_positions[2], 0.25 * mm)
    assert be.isinf(lens.surfaces[0].thickness)
    assert_allclose(lens.aperture.value, 2.0 * mm)
    # Plano-convex lens: f = R / (n - 1), with no unit in n.
    n = front.material_post.n(0.55)
    assert_allclose(lens.paraxial.f2(), 2.0 * mm / (n - 1.0))
    assert_allclose(lens.primary_wavelength, 0.55)


def test_curvatures_become_radii_in_mm(tmp_path, set_test_backend):
    path = tmp_path / "lens.seq"
    path.write_text(
        "RDM N\nDIM I\nEPD 1\nWL 550\nYAN 0\nSO 0 1E13\nS 0.5 1\nSTO\nSI 0 0\nGO\n"
    )
    lens = load_codev_file(str(path))
    assert_allclose(lens.surfaces[1].geometry.radius, 2.0 * 25.4)


def test_file_without_units_is_in_mm(tmp_path):
    lens = _load(tmp_path, None, "S 2 3")
    assert_allclose(lens.surfaces[1].geometry.radius, 2.0)


def test_unknown_unit_warns_and_reads_mm(tmp_path):
    with pytest.warns(UserWarning, match="lens unit 'DIM FURLONG' is unknown"):
        lens = _load(tmp_path, "FURLONG", "S 2 3")
    assert_allclose(lens.surfaces[1].geometry.radius, 2.0)


def test_known_units_do_not_warn(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _load(tmp_path, "I", "S 2 3")


def test_asphere_has_the_same_shape(tmp_path, set_test_backend):
    lens = _load(tmp_path, "I", "S 0 1", "ASP", "A 0.02", "B 0.03", "C -0.01")
    sag = lens.surfaces[1].geometry.sag(be.array([0.0]), be.array([0.5 * 25.4]))
    # Flat base; the r^4, r^6 and r^8 terms at a height of 0.5 inch.
    inches = 0.02 * 0.5**4 + 0.03 * 0.5**6 - 0.01 * 0.5**8
    assert_allclose(sag, [inches * 25.4])


def test_module_focal_length_is_in_mm(tmp_path, set_test_backend):
    lens = _load(tmp_path, "C", "S 0 5", "STO", "MFL 5")
    assert_allclose(lens.paraxial.f2(), 50.0)


def test_apertures_are_in_mm(tmp_path, set_test_backend):
    lens = _load(tmp_path, "I", "S 0 1", "CIR 0.5", "CIR OBS 0.1")
    aperture = lens.surfaces[1].aperture
    assert_allclose([aperture.r_min, aperture.r_max], [2.54, 12.7])


@pytest.mark.parametrize(
    "command, expected", [("YAN", 0.4), ("YOB", 10.16), ("YIM", 10.16)]
)
def test_field_heights_are_in_mm_and_angles_unchanged(tmp_path, command, expected):
    lens = _load(tmp_path, "I", "S 0 1", "STO", fields=f"{command} 0.4", obj="SO 0 4")
    assert_allclose(lens.fields[0].y, expected)
    assert_allclose(lens.surfaces[0].thickness, 4.0 * 25.4)


def test_f_number_is_unchanged(tmp_path):
    lens = _load(tmp_path, "I", "S 2 3", aperture="FNO 4")
    assert_allclose(lens.aperture.value, 4.0)


def test_decenters_are_in_mm_and_tilts_unchanged(tmp_path, set_test_backend):
    lens = _load(tmp_path, "I", "S 0 1", "XDE 0.1; YDE 0.2; ADE 10")
    cs = lens.surfaces[1].geometry.cs
    assert_allclose([cs.x, cs.y], [2.54, 5.08])
    # Only the size: the sign convention of ADE has nothing to do with units.
    assert_allclose(be.abs(cs.rx), be.deg2rad(be.array(10.0)))


def test_lens_in_inches_is_saved_in_mm(tmp_path, set_test_backend):
    lens = _load(tmp_path, "I", "S 2 0.25 1.5:60", "STO", "S 0 3")
    path = str(tmp_path / "saved.seq")
    save_codev_file(lens, path)
    saved = load_codev_file(path)
    assert_allclose(saved.surfaces[1].geometry.radius, 50.8)
    assert_allclose(saved.surfaces.global_z_positions[2], 6.35)
    assert_allclose(saved.aperture.value, 50.8)
