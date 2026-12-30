"""Strict lookup of an ambiguous name only suggests inputs that really load."""

from __future__ import annotations

import ast
import re

import pytest

from optiland.materials import Material, MatchPolicy
from optiland.materials.registry import MaterialRegistry


@pytest.fixture
def user_registry(monkeypatch):
    """Give the test an empty registry of its own to register materials in."""
    registry = MaterialRegistry()
    monkeypatch.setattr(MaterialRegistry, "_instance", registry)
    return registry


def _strict(name, **kwargs):
    return Material(name, match_policy=MatchPolicy.STRICT, **kwargs)


def _strict_error(name, **kwargs):
    with pytest.raises(ValueError) as excinfo:
        _strict(name, **kwargs)
    return str(excinfo.value)


def _references(message):
    """Return the references that a single-catalog message lists."""
    return ast.literal_eval(re.search(r"one of: (\[.*?\])\.", message).group(1))


def _exact_files(name, catalog):
    """Return the files of ``catalog`` whose entry carries exactly ``name``."""
    df = MaterialRegistry.instance()._get_combined_df()
    df = df[df["catalog_dir"].str.lower() == catalog.lower()]
    columns = ["category_name", "name", "filename_no_ext"]
    exact = df[columns].apply(lambda c: c.str.lower() == name.lower()).any(axis=1)
    return set(df.loc[exact, "filename"])


@pytest.mark.parametrize("name", ["CaF2", "MgF2", "SiO2", "Au", "Ag"])
def test_every_suggested_reference_loads(name):
    """Following the message, with or without catalog=, gives each file."""
    for scope in ({}, {"catalog": name}):
        message = _strict_error(name, **scope)
        assert f"in catalog '{name}'" in message
        assert "multiple catalogs" not in message
        assert "No exact match" not in message

        loaded = [
            _strict(name, reference=reference, **scope).material_data["filename"]
            for reference in _references(message)
        ]
        assert len(loaded) == len(set(loaded))
        assert set(loaded) == _exact_files(name, name)


def test_reference_that_is_part_of_another_one_is_made_specific():
    """'Li' is also found in 'Malitson', so 'Li' alone is not suggested."""
    message = _strict_error("CaF2", reference="Li")
    references = _references(message)
    assert "Li" not in references
    files = {_strict("CaF2", reference=r).material_data["filename"] for r in references}
    assert files == {"main/CaF2/Li.yml", "main/CaF2/Malitson.yml"}


@pytest.mark.parametrize("name", ["F5", "BaF2", "LaF3", "SF5"])
def test_every_suggested_catalog_loads(name):
    """A catalog with several exact files is listed with its references."""
    message = _strict_error(name)
    catalogs = ast.literal_eval(
        re.search(r"multiple catalogs: (\[.*?\])\.", message).group(1)
    )
    assert len(catalogs) > 1
    needs_reference = {
        catalog: ast.literal_eval(references)
        for catalog, references in re.findall(
            r"For catalog '(.*?)', also pass reference=<value>, "
            r"one of: (\[.*?\])\.",
            message,
        )
    }
    assert set(needs_reference) == {
        c for c in catalogs if len(_exact_files(name, c)) > 1
    }
    for catalog in catalogs:
        for reference in needs_reference.get(catalog, [None]):
            material = _strict(name, catalog=catalog, reference=reference)
            assert material.material_data["catalog_dir"] == catalog


def test_catalogs_that_differ_only_in_case_are_one_catalog(user_registry):
    """catalog= ignores case, so it cannot tell 'CaF2' from 'caf2'."""
    data = {
        "REFERENCE": "in-house melt",
        "DATA": [
            {"type": "formula 1", "wavelength_range": "0.3 2", "coefficients": "0"}
        ],
    }
    user_registry.register("CaF2", "CaF2", data)
    message = _strict_error("CaF2")
    assert "multiple catalogs" not in message
    references = _references(message)
    assert "in-house melt" in references
    for reference in references:
        _strict("CaF2", reference=reference)


def test_entries_without_a_reference_are_suggested_by_file_name(
    user_registry, tmp_path
):
    """A user catalog may leave the reference column blank."""
    (tmp_path / "catalog.csv").write_text(
        "group,category_name,category_name_full,reference,name,filename,"
        "min_wavelength,max_wavelength,filename_no_ext,catalog_dir\n"
        "user,XG1,XG1,,melt a,a.yml,0.3,2,a,inhouse\n"
        "user,XG1,XG1,,melt b,b.yml,0.3,2,b,inhouse\n",
        encoding="utf-8",
    )
    user_registry.load_catalog(tmp_path)
    assert _references(_strict_error("XG1")) == ["a.yml", "b.yml"]


def test_inexact_name_in_a_catalog_keeps_its_message():
    """A name that really is inexact is still reported as such."""
    message = _strict_error("N-BK", catalog="schott")
    assert message.startswith("No exact match for 'N-BK' in catalog 'schott'.")
