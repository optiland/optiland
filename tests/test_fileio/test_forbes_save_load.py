"""Tests for saving and loading of Forbes surfaces."""

from __future__ import annotations

import copy
import json

import pytest

import optiland.backend as be
from optiland.fileio import load_optiland_file, save_optiland_file
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.samples.objectives import CookeTriplet
from tests.utils import assert_allclose

_CASES = {
    "forbes_qbfs": ("radial_terms", {0: 1e-2, 1: 1e-2}),
    "forbes_q2d": (
        "freeform_coeffs",
        {("a", 0, 1): 5e-3, ("a", 1, 1): 1e-2, ("b", 1, 1): 1e-2},
    ),
}


def _singlet(kind, norm_radius=20.0):
    attr, terms = _CASES[kind]
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(
        index=1,
        surface_type=kind,
        thickness=3,
        is_stop=True,
        material=IdealMaterial(1.5),
        radius=30.0,
        conic=0.0,
        norm_radius=norm_radius,
        **{attr: dict(terms)},
    )
    optic.surfaces.add(index=2, thickness=60)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 10)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def _trace(optic):
    values = []
    for px, py in ((0.0, 1.0), (1.0, 0.0), (0.6, -0.7)):
        rays = optic.trace_generic(0.0, 0.0, px, py, 0.55)
        values.append(be.stack([rays.x, rays.y, rays.L, rays.M]))
    return be.stack(values)


def _through_file(optic, tmp_path):
    path = tmp_path / "lens.json"
    save_optiland_file(optic, path)
    return load_optiland_file(path)


@pytest.mark.parametrize("kind", _CASES)
def test_file_round_trip(set_test_backend, tmp_path, kind):
    optic = _singlet(kind)
    loaded = _through_file(optic, tmp_path)
    assert_allclose(_trace(loaded), _trace(optic))


@pytest.mark.parametrize("kind", _CASES)
def test_values_changed_after_construction_are_saved(set_test_backend, tmp_path, kind):
    optic = _singlet(kind)
    before = _trace(optic)
    geometry = optic.surfaces[1].geometry
    terms = getattr(geometry, _CASES[kind][0])
    key = next(iter(terms))
    terms[key] = be.array(2e-2)
    geometry.set_radius(35.0)
    optic.updater.set_conic(-0.5, 1)
    optic.updater.set_norm_radius(18.0, 1)

    loaded = _through_file(optic, tmp_path)
    restored = loaded.surfaces[1].geometry

    assert_allclose(getattr(restored, _CASES[kind][0])[key], 2e-2)
    assert_allclose(restored.radius, 35.0)
    assert_allclose(restored.k, -0.5)
    assert_allclose(restored.norm_radius, 18.0)
    assert not be.allclose(_trace(optic), before)
    assert_allclose(_trace(loaded), _trace(optic))


@pytest.mark.parametrize("kind", _CASES)
def test_automatic_normalization_survives(set_test_backend, tmp_path, kind):
    optic = _singlet(kind, norm_radius=None)
    optic.update_paraxial()
    loaded = _through_file(optic, tmp_path)
    geometry = loaded.surfaces[1].geometry

    assert geometry.normalization_mode == "auto"
    assert_allclose(geometry.norm_radius, optic.surfaces[1].geometry.norm_radius)
    assert_allclose(_trace(loaded), _trace(optic))


@pytest.mark.parametrize("kind", _CASES)
def test_dict_round_trip_without_json(set_test_backend, kind):
    optic = _singlet(kind)
    data = optic.to_dict()
    original = copy.deepcopy(data)
    loaded = Optic.from_dict(data)

    assert data == original
    assert_allclose(_trace(loaded), _trace(optic))


@pytest.mark.parametrize("kind", _CASES)
def test_from_dict_accepts_int_and_tuple_keys(set_test_backend, kind):
    attr, terms = _CASES[kind]
    geometry = _singlet(kind).surfaces[1].geometry
    data = geometry.to_dict()
    data["surface_config"]["terms"] = dict(terms)
    original = copy.deepcopy(data)
    restored = type(geometry).from_dict(data)

    assert data == original
    assert set(getattr(restored, attr)) == set(terms)


def test_loads_saved_qbfs_string_keys(set_test_backend, tmp_path):
    """Files saved before hold the term keys as JSON strings."""
    optic = _singlet("forbes_qbfs")
    data = optic.to_dict()
    geometry = data["surface_group"]["surfaces"][1]["geometry"]
    geometry["surface_config"]["terms"] = {"0": 1e-2, "1": 1e-2}
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    assert_allclose(_trace(load_optiland_file(path)), _trace(optic))


def test_failed_save_keeps_the_old_file(tmp_path):
    path = tmp_path / "lens.json"
    save_optiland_file(CookeTriplet(), path)
    old = path.read_bytes()
    lens = CookeTriplet()
    lens.name = object()

    with pytest.raises(TypeError):
        save_optiland_file(lens, path)

    assert path.read_bytes() == old
