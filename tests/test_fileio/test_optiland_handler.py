"""Tests for the Optiland JSON file handler.

Migrated from tests/test_fileio.py.
"""

from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pytest

import optiland
import optiland.backend as be
from optiland.fileio import load_optiland_file, save_optiland_file
from optiland.fileio.optiland_handler import load_obj_from_json, save_obj_to_json
from optiland.materials import Material
from optiland.optic import Optic
from optiland.samples.objectives import CookeTriplet, HeliarLens
from tests.utils import assert_allclose


def test_save_load_json_obj():
    mat = Material("SF11")
    with tempfile.NamedTemporaryFile(delete=False, mode="w", suffix=".json") as tmp:
        save_obj_to_json(mat, tmp.name)
    assert os.path.exists(tmp.name)
    mat2 = load_obj_from_json(Material, tmp.name)
    assert mat.to_dict() == mat2.to_dict()


def test_load_invalid_json():
    with pytest.raises(FileNotFoundError):
        load_obj_from_json(Material, "non_existent_file.json")


def test_save_load_optiland_file():
    lens = HeliarLens()
    with tempfile.NamedTemporaryFile(delete=False, mode="w", suffix=".json") as tmp:
        save_optiland_file(lens, tmp.name)
        lens2 = load_optiland_file(tmp.name)
    assert lens.to_dict() == lens2.to_dict()


def test_load_legacy_optiland_file_with_field_type():
    from optiland.fields import AngleField

    lens = HeliarLens()
    lens.fields.set_type("angle")
    modern_dict = lens.to_dict()

    legacy_dict = lens.to_dict()
    legacy_dict["fields"]["field_type"] = "angle"
    del legacy_dict["fields"]["field_definition"]

    with tempfile.NamedTemporaryFile(delete=False, mode="w", suffix=".json") as tmp:
        json.dump(legacy_dict, tmp)
        filepath = tmp.name

    loaded = load_optiland_file(filepath)
    assert isinstance(loaded.fields.field_definition, AngleField)
    assert modern_dict == loaded.to_dict()
    os.remove(filepath)


@pytest.mark.parametrize("value_type", ["numpy", "torch"])
def test_save_load_optiland_file_with_array(set_test_backend, value_type):
    scalar = np.array if value_type == "numpy" else pytest.importorskip("torch").tensor
    lens = HeliarLens()
    lens.surfaces.add(
        index=2,
        surface_type="even_asphere",
        radius=10.0,
        conic=-1.0,
        coefficients=[1.23, 1.23],
    )
    lens.surfaces[1].thickness = scalar(1.23)
    lens.surfaces[1].geometry.radius = scalar(1.23)
    lens.surfaces[2].geometry.coefficients = [scalar(1.23), scalar(1.23)]

    with tempfile.NamedTemporaryFile(delete=False, mode="w", suffix=".json") as tmp:
        save_optiland_file(lens, tmp.name)
        lens2 = load_optiland_file(tmp.name)

    assert abs(lens2.surfaces[1].thickness - 1.23) < 1e-6
    assert abs(lens2.surfaces[1].geometry.radius - 1.23) < 1e-6
    assert abs(lens2.surfaces[2].geometry.coefficients[0] - 1.23) < 1e-6
    os.remove(tmp.name)


def test_remove_surface_after_load(set_test_backend, tmp_path):
    lens = Optic(name="TestLens")
    lens.surfaces.add(index=0, thickness=be.inf, material="Air")
    lens.surfaces.add(
        index=1, surface_type="standard", material="Air", thickness=10, radius=150
    )
    lens.surfaces.add(
        index=2,
        surface_type="standard",
        material="N-BK7",
        thickness=10,
        radius=150,
        is_stop=True,
    )
    lens.surfaces.add(
        index=3, surface_type="standard", material="Air", thickness=20, radius=be.inf
    )
    lens.surfaces.add(index=4)
    lens.set_aperture("float_by_stop_size", 25)

    filepath = tmp_path / "lens.json"
    save_optiland_file(lens, filepath)
    loaded = load_optiland_file(filepath)
    loaded.surfaces.remove(1)

    positions = loaded.surfaces.positions.flatten()
    expected = be.array([0.0, 10.0, 30.0])
    assert_allclose(positions[1:], expected)


def test_zemax_to_optic_converter_shim():
    from optiland.fileio import ZemaxToOpticConverter, _make_deprecated_ztoc

    with pytest.warns(
        DeprecationWarning,
        match="Import ZemaxToOpticConverter from optiland.fileio.zemax",
    ):
        conv = _make_deprecated_ztoc({})
        assert isinstance(conv, ZemaxToOpticConverter)


def test_saved_lens_has_no_database_path(set_test_backend, tmp_path):
    # A saved lens must not contain the location of the glass database of the
    # machine that saved it, and must load back with the same materials.
    lens = CookeTriplet()
    filepath = tmp_path / "lens.json"
    save_optiland_file(lens, filepath)
    text = filepath.read_text(encoding="utf-8")

    package_dir = os.path.dirname(os.path.abspath(optiland.__file__))
    assert json.dumps(package_dir)[1:-1] not in text
    assert '"filename"' not in text

    loaded = load_optiland_file(filepath)
    assert len(loaded.surfaces) == len(lens.surfaces)
    for surf, surf_loaded in zip(lens.surfaces, loaded.surfaces, strict=True):
        mat, mat_loaded = surf.material_post, surf_loaded.material_post
        assert type(mat_loaded) is type(mat)
        assert getattr(mat_loaded, "name", None) == getattr(mat, "name", None)
        assert_allclose(mat_loaded.n(0.55), mat.n(0.55))
    assert_allclose(loaded.paraxial.f2(), lens.paraxial.f2())


def test_load_lens_file_with_legacy_material_filename(set_test_backend, tmp_path):
    # Files written by earlier versions have a "filename" entry in each catalog
    # material. They must still load and give the same lens.
    lens = CookeTriplet()
    data = lens.to_dict()
    n_catalog = 0
    for surf in data["surface_group"]["surfaces"]:
        mat = surf["material_post"]
        if mat["type"] == "Material":
            mat["filename"] = f"some/other/machine/{mat['name']}.yml"
            n_catalog += 1
    assert n_catalog > 0
    filepath = tmp_path / "legacy_lens.json"
    filepath.write_text(json.dumps(data), encoding="utf-8")

    loaded = load_optiland_file(filepath)
    assert len(loaded.surfaces) == len(lens.surfaces)
    for surf, surf_loaded in zip(lens.surfaces, loaded.surfaces, strict=True):
        mat, mat_loaded = surf.material_post, surf_loaded.material_post
        assert getattr(mat_loaded, "name", None) == getattr(mat, "name", None)
        assert_allclose(mat_loaded.n(0.55), mat.n(0.55))
    assert_allclose(loaded.paraxial.f2(), lens.paraxial.f2())
