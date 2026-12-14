from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from optiland.materials import GlassTable, MaterialRegistry, OptilandMaterialWarning
from optiland.materials import _glass_spec_parser as parser
from optiland.materials.glass_table import _read_builtin_frame

from .utils import assert_allclose

COLUMNS = [
    "name",
    "catalog",
    "nd",
    "ne",
    "vd",
    "ve",
    "pgf",
    "dpgf",
    "dn_dt",
    "density",
    "lambda_min",
    "lambda_max",
    "has_k",
    *(
        f"provenance_{f}"
        for f in ("nd", "ne", "vd", "ve", "pgf", "dpgf", "dn_dt", "density")
    ),
]


@pytest.fixture
def table() -> GlassTable:
    return GlassTable.load(include_user_catalogs=False)


@pytest.fixture
def clean_registry():
    """Restore the registry's user entries and the table cache."""
    reg = MaterialRegistry.instance()
    saved = (list(reg._user_entries), reg._combined_cache)
    yield reg
    reg._user_entries[:] = saved[0]
    reg._combined_cache = saved[1]
    reg._match_cache.clear()
    GlassTable._clear_cache()


def _bk7_like(nd_shift: float = 0.0) -> dict:
    return {
        "DATA": [
            {
                "type": "formula 2",
                "wavelength_range": "0.3 2.5",
                "coefficients": f"0 {1.03961212 + nd_shift} 0.00600069867 "
                "0.231792344 0.0200179144 1.01046945 103.560653",
            }
        ],
        "SPECS": {"nd": 1.5168 + nd_shift, "Vd": 64.17},
    }


def test_columns_and_provenance_values(table):
    frame = table.frame
    assert list(frame.columns) == COLUMNS
    assert len(frame) > 1500
    for col in frame.columns:
        if col.startswith("provenance_"):
            assert set(frame[col]) <= {"catalog", "derived", "missing"}
    # provenance matches NaN-ness
    for f in ("nd", "ne", "vd", "ve", "pgf", "dpgf", "dn_dt", "density"):
        assert (frame[f].isna() == (frame[f"provenance_{f}"] == "missing")).all()


def test_n_bk7_row(table):
    row = table.lookup("N-BK7", "schott")
    assert row["nd"] == pytest.approx(1.5168)
    assert row["vd"] == pytest.approx(64.17)
    assert row["provenance_nd"] == "catalog"
    assert row["provenance_ne"] == "derived"
    assert row["density"] == pytest.approx(2.51)
    assert row["dpgf"] == pytest.approx(-0.0009)
    assert row["provenance_dpgf"] == "catalog"
    assert row["has_k"]
    assert row["lambda_min"] == pytest.approx(0.3)
    assert row["dn_dt"] == pytest.approx(1.2e-6, rel=0.2)


def test_derived_dpgf_matches_normal_line(table):
    derived = table.frame[table.frame["provenance_dpgf"] == "derived"]
    assert len(derived) > 0
    expected = derived["pgf"] - (0.6438 - 0.001682 * derived["vd"])
    assert_allclose(derived["dpgf"].to_numpy(), expected.to_numpy(), rtol=1e-9)


def test_catalog_dpgf_close_to_derived_definition(table):
    cat = table.frame[table.frame["provenance_dpgf"] == "catalog"].dropna(
        subset=["pgf", "vd"]
    )
    diff = cat["dpgf"] - (cat["pgf"] - (0.6438 - 0.001682 * cat["vd"]))
    assert np.nanmedian(np.abs(diff)) < 5e-3


def test_lookup_case_insensitive_catalog_and_errors(table):
    assert table.lookup("n-bk7")["name"] == "N-BK7"
    assert table.lookup("N-BK7", catalog="SCHOTT")["catalog"] == "schott"
    with pytest.raises(ValueError, match="No glass named"):
        table.lookup("NotAGlass123")
    with pytest.raises(ValueError, match="catalog 'ohara'"):
        table.lookup("N-BK7", catalog="ohara")


def test_filter(table):
    sub = table.filter(catalog="schott", vd=(60, 70))
    assert len(sub) > 0
    assert (sub.frame["catalog"] == "schott").all()
    assert sub.frame["vd"].between(60, 70).all()
    assert len(table.filter(catalog=["schott", "ohara"])) > len(sub)
    assert len(table.filter(vd=(None, 20))) == (table.frame["vd"] <= 20).sum()
    with pytest.raises(KeyError):
        table.filter(bogus=1)


def test_cache_and_csv_reload(table):
    assert GlassTable.load(include_user_catalogs=False) is table
    assert len(_read_builtin_frame()) == len(table)


def test_not_imported_by_import_optiland():
    code = (
        "import sys, optiland; "
        "assert 'optiland.materials.glass_table' not in sys.modules; "
        "from optiland.materials import GlassTable; "
        "assert 'optiland.materials.glass_table' in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_materials_unknown_attribute():
    import optiland.materials as m

    with pytest.raises(AttributeError):
        m.NotAThing  # noqa: B018


def test_user_catalog_merge_and_collision(clean_registry, set_test_backend):
    clean_registry.register("MyGlass", "mycat", _bk7_like())
    t = GlassTable.load()
    row = t.lookup("MyGlass", "mycat")
    assert row["provenance_nd"] == "user"
    assert row["provenance_pgf"] == "user"
    assert row["nd"] == pytest.approx(1.5168)
    assert len(t) == len(GlassTable.load(include_user_catalogs=False)) + 1

    # Same (name, catalog) as a built-in: both kept, warning issued.
    with pytest.warns(OptilandMaterialWarning):
        clean_registry.register("N-BK7", "schott", _bk7_like(0.01))
        t2 = GlassTable.load()
    both = t2.frame[(t2.frame["name"] == "N-BK7") & (t2.frame["catalog"] == "schott")]
    assert set(both["provenance_nd"]) == {"catalog", "user"}
    assert t2.lookup("N-BK7", "schott")["provenance_nd"] == "catalog"


def test_user_derived_values_use_formula(clean_registry):
    data = _bk7_like()
    del data["SPECS"]
    clean_registry.register("NoSpecs", "mycat", data)
    row = GlassTable.load().lookup("NoSpecs", "mycat")
    assert row["nd"] == pytest.approx(1.5168, abs=2e-4)
    assert row["vd"] == pytest.approx(64.17, abs=0.1)
    assert np.isnan(row["density"])
    assert row["provenance_density"] == "missing"


def test_strip_unit_and_split_floats():
    assert parser.strip_unit("2.51 g/cm<sup>3</sup>") == pytest.approx(2.51)
    assert parser.strip_unit("7.1e-06 K<sup>-1</sup>") == pytest.approx(7.1e-06)
    assert parser.strip_unit(None) is None
    assert parser.strip_unit(True) is None
    assert parser.strip_unit("abc") is None
    assert parser.split_floats("1.0 x", 3) == [1.0, None, None]


def test_parse_specs_dn_dt():
    data = {
        "SPECS": {
            "nd": 1.5168,
            "thermal_dispersion": [
                {
                    "type": "Schott formula",
                    "coefficients": (
                        "1.86e-06 1.31e-08 -1.37e-11 4.34e-07 6.27e-10 0.17"
                    ),
                }
            ],
        }
    }
    out = parser.parse_specs(data)
    expect = (
        (1.5168**2 - 1) / (2 * 1.5168) * (1.86e-6 + 4.34e-7 / (0.5875618**2 - 0.17**2))
    )
    assert out["dn_dt"] == pytest.approx(expect)
    assert parser.parse_specs({})["dn_dt"] is None


def test_filter_tuple_of_strings_is_membership(table):
    sub = table.filter(catalog=("schott", "ohara"))
    assert set(sub.frame["catalog"]) == {"schott", "ohara"}


def test_numeric_looking_names_kept_verbatim(table):
    names = table.frame["name"]
    assert names.map(type).eq(str).all()
    numeric = names[names.str.fullmatch(r"\d+")]
    assert numeric.map(lambda s: isinstance(s, str)).all()


def test_malformed_user_file_skipped_with_warning(clean_registry, tmp_path):
    bad = tmp_path / "bad.yml"
    bad.write_text("DATA: [unclosed\n  : :\n", encoding="utf-8")
    clean_registry._user_entries.append(
        {
            "filename": str(bad),
            "name": "Bad",
            "filename_no_ext": "Bad",
            "catalog_dir": "mycat",
        }
    )
    with pytest.warns(OptilandMaterialWarning, match="bad.yml"):
        t = GlassTable.load()
    assert len(t) == len(GlassTable.load(include_user_catalogs=False))


def test_overwritten_user_file_invalidates_cache(clean_registry, tmp_path):
    import yaml

    path = tmp_path / "Mine.yml"
    path.write_text(yaml.dump(_bk7_like()), encoding="utf-8")
    clean_registry.register_file(path)
    first = GlassTable.load()
    assert first.lookup("Mine", tmp_path.name)["nd"] == pytest.approx(1.5168)
    path.write_text(yaml.dump(_bk7_like(0.05)), encoding="utf-8")
    second = GlassTable.load()
    assert second is not first
    assert second.lookup("Mine", tmp_path.name)["nd"] == pytest.approx(1.5668)
