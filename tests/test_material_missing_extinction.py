"""How a file material reports that its file has no extinction data."""

from __future__ import annotations

import warnings

import pytest

import optiland.backend as be
from optiland.materials import Material, MaterialFile, OptilandMaterialWarning
from tests.utils import assert_allclose

_TABLE = "DATA:\n- type: tabulated n\n  data: |\n    0.4 1.6\n    0.8 1.4\n"


def _write(tmp_path) -> str:
    path = tmp_path / "glass.yml"
    path.write_text(_TABLE, encoding="utf-8")
    return str(path)


def test_missing_extinction_warns_once_and_prints_nothing(
    tmp_path, set_test_backend, capsys
):
    material = MaterialFile(_write(tmp_path))

    with pytest.warns(
        OptilandMaterialWarning,
        match="No extinction coefficient data found for glass.yml",
    ):
        assert material.k(0.5) == 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("error", OptilandMaterialWarning)
        # Other wavelengths, so that the cached value is not what answers.
        assert material.k(0.6) == 0.0
        assert_allclose(material.k(be.array([0.5, 0.7])), [0.0, 0.0])

    assert capsys.readouterr().out == ""


def test_missing_extinction_warning_names_a_catalog_material(
    tmp_path, set_test_backend, monkeypatch
):
    path = _write(tmp_path)
    monkeypatch.setattr(Material, "_retrieve_file", lambda self: (path, {}))
    material = Material("test glass")

    with pytest.warns(OptilandMaterialWarning, match="found for test glass"):
        material.k(0.5)
