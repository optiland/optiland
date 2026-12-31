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
from optiland.fileio import (
    load_optiland_file,
    load_zemax_file,
    save_optiland_file,
    save_zemax_file,
)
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


def _paraxial_lens() -> Optic:
    """A paraxial lens of focal length 100 in front of a flat mirror."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1, surface_type="paraxial", f=100.0, thickness=60.0, is_stop=True
    )
    lens.surfaces.add(index=2, thickness=-40.0, material="mirror", mirror_thickness=3.0)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.fields.add(y=5.0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _save_and_load(lens: Optic, tmp_path) -> Optic:
    filepath = tmp_path / "lens.json"
    save_optiland_file(lens, filepath)
    return load_optiland_file(filepath)


def test_surface_type_and_mirror_thickness_survive_save_and_load(
    set_test_backend, tmp_path
):
    lens = _paraxial_lens()
    loaded = _save_and_load(lens, tmp_path)

    # Negative behind the mirror, where the light travels along -z.
    assert_allclose(lens.paraxial.f2(), -100.0)
    assert_allclose(loaded.paraxial.f2(), -100.0)
    for surface, original in zip(loaded.surfaces, lens.surfaces, strict=True):
        assert surface.surface_type == original.surface_type
        assert surface.mirror_thickness == original.mirror_thickness
    assert loaded.to_dict() == lens.to_dict()


@pytest.mark.parametrize(
    "convert",
    [float, lambda value: be.array(value), lambda value: be.array([value])],
    ids=["float", "scalar array", "array of one"],
)
def test_set_semi_aperture_survives_save_and_load(set_test_backend, tmp_path, convert):
    lens = _paraxial_lens()
    for index, value in ((0, 20.0), (1, 12.0)):
        lens.surfaces[index].set_semi_aperture(convert(value))
        assert type(lens.surfaces[index].to_dict()["semi_aperture"]) is float
    loaded = _save_and_load(lens, tmp_path)

    # Set by the user, so a paraxial update leaves them as they are.
    loaded.updater.update_paraxial()
    for index, value in ((0, 20.0), (1, 12.0)):
        assert_allclose(loaded.surfaces[index].semi_aperture, value)
        assert not loaded.surfaces[index].semi_aperture_is_derived


def test_derived_semi_aperture_is_not_saved(set_test_backend, tmp_path):
    lens = _paraxial_lens()
    before = lens.to_dict()
    lens.updater.update_paraxial()
    assert lens.to_dict() == before

    loaded = _save_and_load(lens, tmp_path)
    assert all(surface.semi_aperture is None for surface in loaded.surfaces)
    loaded.updater.update_paraxial()
    for surface, original in zip(loaded.surfaces, lens.surfaces, strict=True):
        assert_allclose(surface.semi_aperture, original.semi_aperture)


def test_load_file_without_surface_type_and_apertures(set_test_backend, tmp_path):
    # Files written by earlier versions do not have these entries.
    lens = CookeTriplet()
    data = lens.to_dict()
    for surface in data["surface_group"]["surfaces"]:
        for key in ("surface_type", "semi_aperture", "mirror_thickness"):
            surface.pop(key, None)
    filepath = tmp_path / "legacy_lens.json"
    filepath.write_text(json.dumps(data), encoding="utf-8")

    loaded = load_optiland_file(filepath)
    for surface in loaded.surfaces:
        assert surface.surface_type is None
        assert surface.semi_aperture is None
        assert surface.mirror_thickness is None
    assert_allclose(loaded.paraxial.f2(), lens.paraxial.f2())


def _gaps(lens: Optic) -> list[float]:
    positions = be.to_numpy(lens.surfaces.positions).ravel()
    return [float(gap) for gap in positions[2:] - positions[1:-1]]


def _placed_by_z() -> Optic:
    lens = Optic()
    lens.surfaces.add(index=0, z=-be.inf)
    lens.surfaces.add(index=1, z=0, radius=50, material="N-BK7", is_stop=True)
    lens.surfaces.add(index=2, z=5, radius=-50)
    lens.surfaces.add(index=3, z=30)
    lens.surfaces.add(index=4, z=50)
    lens.set_aperture("EPD", 5)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _load_without_thicknesses(lens: Optic) -> Optic:
    """Load a lens from data as earlier versions saved it."""
    data = json.loads(json.dumps(lens.to_dict()))
    for surface in data["surface_group"]["surfaces"]:
        del surface["thickness"]
    return Optic.from_dict(data)


def test_an_edit_of_a_loaded_lens_keeps_the_other_gaps(set_test_backend):
    gaps = _gaps(CookeTriplet())
    lens = _load_without_thicknesses(CookeTriplet())
    lens.updater.set_thickness(6.1, 2)
    assert_allclose(_gaps(lens), [gaps[0], 6.1, *gaps[2:]])
    lens.surfaces.add(index=3, thickness=1.0)
    assert_allclose(_gaps(lens), [gaps[0], 6.1, 1.0, *gaps[2:]])
    lens.surfaces.remove(2)
    assert_allclose(_gaps(lens), [gaps[0], 1.0, *gaps[2:]])


def test_a_pickup_on_a_loaded_lens_keeps_the_other_gaps(set_test_backend):
    gaps = _gaps(CookeTriplet())
    lens = _load_without_thicknesses(CookeTriplet())
    lens.pickups.add(1, "thickness", 5)
    lens.updater.update()
    assert_allclose(_gaps(lens), [*gaps[:4], gaps[0], gaps[5]])


@pytest.mark.parametrize("saved", [False, True])
def test_an_edit_of_a_lens_placed_by_z_keeps_the_other_gaps(set_test_backend, saved):
    lens = _placed_by_z()
    if saved:
        lens = Optic.from_dict(json.loads(json.dumps(lens.to_dict())))
    lens.updater.set_thickness(6, 1)
    assert_allclose(_gaps(lens), [6, 25, 20])


@pytest.mark.parametrize("by_z", [False, True])
def test_zemax_files_have_the_gaps(set_test_backend, tmp_path, by_z):
    lens = _placed_by_z() if by_z else _load_without_thicknesses(CookeTriplet())
    save_zemax_file(lens, str(tmp_path / "lens.zmx"))
    assert_allclose(_gaps(load_zemax_file(str(tmp_path / "lens.zmx"))), _gaps(lens))


def test_loading_keeps_thicknesses_that_fit(set_test_backend):
    lens = CookeTriplet()
    loaded = Optic.from_dict(json.loads(json.dumps(lens.to_dict())))
    for surface, original in zip(loaded.surfaces, lens.surfaces, strict=True):
        assert surface.thickness == original.thickness


def test_a_folded_lens_keeps_its_stored_thicknesses(set_test_backend):
    # Behind the fold the beam runs along y, so all z values are the same.
    lens = Optic()
    lens.surfaces.add(index=0, z=-be.inf)
    lens.surfaces.add(index=1, z=0, is_stop=True)
    lens.surfaces.add(index=2, z=20, rx=be.pi / 4, material="mirror")
    lens.surfaces.add(index=3, z=20, y=-30, rx=be.pi / 2)
    data = lens.to_dict()
    data["surface_group"]["surfaces"][1]["thickness"] = 0.0
    assert Optic.from_dict(data).surfaces[1].thickness == 0.0
