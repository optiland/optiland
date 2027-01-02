"""Tests that .zmx files keep the weights and object-space telecentricity."""

from __future__ import annotations

import pytest

from optiland.fileio import load_zemax_file, save_zemax_file
from optiland.fileio.zemax.model import ZemaxDataModel
from optiland.fileio.zemax.writer.encoder import ZemaxFileEncoder
from optiland.optic import Optic
from tests.utils import assert_allclose


def _singlet(telecentric: bool = False) -> Optic:
    lens = Optic()
    lens.surfaces.add(index=0, thickness=100)
    lens.surfaces.add(index=1, radius=50, thickness=5, material="N-BK7", is_stop=True)
    lens.surfaces.add(index=2, radius=-50, thickness=45)
    lens.surfaces.add(index=3)
    lens.set_aperture("objectNA", 0.05)
    lens.fields.set_type("object_height")
    lens.fields.add(y=0, weight=0.5)
    lens.fields.add(y=2, weight=3.0)
    lens.wavelengths.add(0.48, weight=0.2)
    lens.wavelengths.add(0.55, is_primary=True, weight=1.0)
    lens.wavelengths.add(0.65, weight=0.0)
    lens.obj_space_telecentric = telecentric
    return lens


def _round_trip(lens: Optic, tmp_path) -> Optic:
    path = str(tmp_path / "lens.zmx")
    save_zemax_file(lens, path)
    return load_zemax_file(path)


def test_weights_round_trip(tmp_path, set_test_backend):
    loaded = _round_trip(_singlet(), tmp_path)
    assert [float(w.weight) for w in loaded.wavelengths] == [0.2, 1.0, 0.0]
    assert [float(f.weight) for f in loaded.fields] == [0.5, 3.0]


@pytest.mark.parametrize("telecentric", [True, False])
def test_telecentric_round_trip(telecentric, tmp_path, set_test_backend):
    lens = _singlet(telecentric)
    loaded = _round_trip(lens, tmp_path)
    assert loaded.obj_space_telecentric is telecentric

    expected = lens.trace_generic(0, 1, 0, 0.5, 0.55)
    actual = loaded.trace_generic(0, 1, 0, 0.5, 0.55)
    assert_allclose(actual.y, expected.y)
    assert_allclose(actual.M, expected.M)


def _load_with_telecentric_flag(lens: Optic, tmp_path) -> Optic:
    """Save ``lens``, set the telecentric flag in its FTYP line, and load it."""
    path = tmp_path / "lens.zmx"
    save_zemax_file(lens, str(path))
    lines = path.read_text(encoding="utf-16").splitlines()
    for k, line in enumerate(lines):
        if line.startswith("FTYP "):
            tokens = line.split()
            tokens[2] = "1"
            lines[k] = " ".join(tokens)
    path.write_text("\n".join(lines) + "\n", encoding="utf-16")
    with pytest.warns(UserWarning, match="telecentric object space is left off"):
        return load_zemax_file(str(path))


def test_telecentric_flag_with_angle_fields_is_left_off(tmp_path, set_test_backend):
    lens = _singlet()
    lens.fields.set_type("angle")
    loaded = _load_with_telecentric_flag(lens, tmp_path)
    assert loaded.obj_space_telecentric is False

    expected = lens.trace_generic(0, 1, 0, 0.5, 0.55)
    actual = loaded.trace_generic(0, 1, 0, 0.5, 0.55)
    assert_allclose(actual.y, expected.y)


def test_telecentric_flag_with_epd_is_left_off(tmp_path, set_test_backend):
    lens = _singlet()
    lens.set_aperture("EPD", 5.0)
    loaded = _load_with_telecentric_flag(lens, tmp_path)
    assert loaded.obj_space_telecentric is False

    expected = lens.trace_generic(0, 1, 0, 0.5, 0.55)
    actual = loaded.trace_generic(0, 1, 0, 0.5, 0.55)
    assert_allclose(actual.y, expected.y)


def test_encoder_defaults_without_weights_and_telecentric_flag():
    model = ZemaxDataModel(
        fields={"num_fields": 1, "type": "object_height", "x": [0.0], "y": [0.0]},
        wavelengths={"data": [0.55], "primary_index": 0},
    )
    lines = ZemaxFileEncoder(model).encode()
    assert "FTYP 1 0 1 1 0 0 0" in lines
    wavm = next(line for line in lines if line.startswith("WAVM"))
    assert float(wavm.split()[3]) == 1.0
