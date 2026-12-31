"""An automatic normalization radius stays automatic when a lens is loaded."""

from __future__ import annotations

import json

import pytest

import optiland.backend as be
from optiland.fileio import load_optiland_file, save_optiland_file
from optiland.optic import Optic
from tests.utils import assert_allclose

SURFACES = {
    "zernike": ({"coefficients": [0.0, 0.0, 0.0, 0.01, 0.02]}, ["norm_radius"]),
    "chebyshev": (
        {"coefficients": [[0.0, 0.0, 0.01], [0.0, 0.02, 0.0]]},
        ["norm_x", "norm_y"],
    ),
}


@pytest.fixture(params=list(SURFACES))
def surface_type(request):
    return request.param


def _lens(surface_type, **norms):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        surface_type=surface_type,
        radius=80,
        thickness=5,
        material="N-BK7",
        is_stop=True,
        **SURFACES[surface_type][0],
        **norms,
    )
    lens.surfaces.add(index=2, thickness=90)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    lens.updater.update()
    return lens


def _norms(lens, surface_type):
    geometry = lens.surfaces[1].geometry
    return [float(getattr(geometry, name)) for name in SURFACES[surface_type][1]]


def _widen(lens):
    lens.set_aperture("EPD", 20)
    lens.updater.update()


def test_loaded_automatic_normalization_follows_the_aperture(
    set_test_backend, tmp_path, surface_type
):
    """It is 1.25 times the semi-aperture, 5 mm first and then 10 mm."""
    lens = _lens(surface_type)
    path = str(tmp_path / "lens.json")
    save_optiland_file(lens, path)
    loaded = load_optiland_file(path)
    assert_allclose(_norms(loaded, surface_type), 6.25)

    _widen(lens)
    _widen(loaded)

    assert_allclose(_norms(loaded, surface_type), 12.5)
    rays, expected = (o.trace_generic(0.0, 0.0, 0.6, 0.8, 0.55) for o in (loaded, lens))
    assert_allclose(rays.x, expected.x, atol=1e-12)
    assert_allclose(rays.y, expected.y, atol=1e-12)


def test_loaded_given_normalization_stays_fixed(set_test_backend, surface_type):
    lens = _lens(surface_type, **dict.fromkeys(SURFACES[surface_type][1], 11.0))
    loaded = Optic.from_dict(lens.to_dict())
    _widen(loaded)
    assert_allclose(_norms(loaded, surface_type), 11.0)


def test_file_of_an_earlier_version_keeps_its_normalization(
    set_test_backend, tmp_path, surface_type
):
    path = tmp_path / "lens.json"
    save_optiland_file(_lens(surface_type), str(path))
    data = json.loads(path.read_text())
    data["surface_group"]["surfaces"][1]["geometry"].pop("normalization_mode", None)
    path.write_text(json.dumps(data))

    loaded = load_optiland_file(str(path))
    _widen(loaded)

    assert_allclose(_norms(loaded, surface_type), 6.25)
