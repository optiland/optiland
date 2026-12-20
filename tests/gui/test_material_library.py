"""Tests for the GUI glass library: index, sidecar, import, embedding."""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import pytest

from optiland.materials import Material
from optiland.materials.registry import MaterialRegistry
from optiland_gui.services import material_library as lib
from optiland_gui.services.materials_model import GlassKind, Palette

SELLMEIER = {
    "REFERENCE": "test",
    "DATA": [
        {
            "type": "formula 2",
            "wavelength_range": "0.3 2.5",
            "coefficients": "0 1.03961212 0.00600069867 0.231792344 0.0200179144 "
            "1.01046945 103.560653",
        }
    ],
}


def make_frame(rows):
    cols = ["name", "catalog", "nd", "vd", "pgf", "dpgf", "lambda_min", "lambda_max"]
    return pd.DataFrame(rows, columns=cols)


@pytest.fixture()
def small_index():
    rows = [
        ("N-BK7", "schott", 1.5168, 64.17, 0.53, 0.0, 0.3, 2.5),
        ("N-SF11", "schott", 1.7847, 25.68, 0.62, 0.01, 0.3, 2.5),
        ("BK7", "hoya", 1.5168, 64.2, 0.53, 0.0, 0.4, 0.7),
        ("N-BK7", "mycat", 1.5168, 64.17, 0.53, 0.0, 0.3, 2.5),
        ("F2", "schott", 1.62, 36.4, 0.58, 0.0, 0.3, 2.5),
        ("NOND", "schott", math.nan, math.nan, math.nan, math.nan, math.nan, math.nan),
    ]
    return lib.GlassIndex(make_frame(rows), user_catalogs=["mycat"])


def names(hits):
    return [(h.ref.name, h.ref.catalog) for h in hits]


def test_search_tiers_and_squash(small_index):
    hits = small_index.search("n-bk7")
    assert names(hits)[0][0] == "N-BK7" and hits[0].tier == 0
    assert [h.tier for h in small_index.search("nbk7")][0] == 3
    assert small_index.search("zzzz") == []
    assert small_index.search("bk")[0].tier in (1, 2)


def test_palette_first_and_dimmed(small_index):
    pal = Palette(catalogs=("hoya",))
    hits = small_index.search("bk7", palette=pal)
    assert hits[0].ref.catalog == "hoya" and hits[0].in_palette
    assert not any(h.in_palette for h in hits if h.ref.catalog != "hoya")


def test_exact_match_beats_palette(small_index):
    pal = Palette(catalogs=("hoya",))
    assert names(small_index.search("n-bk7", palette=pal))[0][0] == "N-BK7"


def test_catalog_filter_and_exact_name(small_index):
    hits = small_index.search("bk7", catalog="schott")
    assert {h.ref.catalog for h in hits} == {"schott"}
    both = small_index.search("N-BK7", exact_name=True)
    assert {h.ref.catalog for h in both} == {"schott", "mycat"}


def test_user_kind_and_ambiguity(small_index):
    user = [h for h in small_index.search("n-bk7") if h.ref.catalog == "mycat"][0]
    assert user.ref.kind is GlassKind.USER
    assert small_index.is_ambiguous("n-bk7")
    assert not small_index.is_ambiguous("F2")


def test_no_nd_glass_searchable(small_index):
    hit = small_index.search("nond")[0]
    assert hit.ref.nd is None and hit.lambda_min is None


def test_nearest_respects_palette_and_excludes(small_index):
    pal = Palette(catalogs=("schott",))
    near = small_index.nearest(
        1.5168, 64.17, k=3, palette=pal, exclude=("N-BK7", "schott")
    )
    assert near and all(h.ref.catalog == "schott" for h in near)
    assert ("N-BK7", "schott") not in names(near)


def test_search_under_5ms_at_10k():
    rng = np.random.default_rng(1)
    n = 10_000
    letters = np.array(list("ABCDEFGHKLNPSTUVXZ"))
    frame = pd.DataFrame(
        {
            "name": [
                "".join(rng.choice(letters, 2))
                + "-"
                + "".join(rng.choice(letters, 3))
                + str(i % 97)
                for i in range(n)
            ],
            "catalog": [f"cat{i % 12}" for i in range(n)],
            "nd": rng.uniform(1.4, 2.0, n),
            "vd": rng.uniform(20, 90, n),
            "pgf": 0.5,
            "dpgf": 0.0,
            "lambda_min": 0.3,
            "lambda_max": 2.5,
        }
    )
    index = lib.GlassIndex(frame)
    pal = Palette(catalogs=("cat1", "cat2"))
    queries = ["n", "bk", "ab-c", "n-bk7", "zq9x", "ab12", "k"]
    for q in queries:  # warm-up: first calls pay one-off cache costs
        index.search(q, palette=pal)
    # Best of 5 per query (the timeit convention) measures the search, not a
    # GC pause or a busy CI runner; the budget applies to the slowest query.
    worst = 0.0
    for q in queries:
        best = math.inf
        for _ in range(5):
            t = time.perf_counter()
            hits = index.search(q, palette=pal)
            best = min(best, (time.perf_counter() - t) * 1000)
            assert len(hits) <= 50
        worst = max(worst, best)
    print(f"worst search ms at 10k: {worst:.2f}")
    assert worst < 5.0


def test_status_sidecar(tmp_path):
    cat = tmp_path / "mycat"
    cat.mkdir()
    assert lib.read_status(cat) == {}
    (cat / "status.yml").write_text(
        "N-BK7: {status: preferred, relative_price: 1.5}\nF2: obsolete\n",
        encoding="utf-8",
    )
    status = lib.read_status(cat)
    assert status["N-BK7"].preferred and status["N-BK7"].relative_price == 1.5
    assert status["F2"].status == "obsolete" and not status["F2"].preferred
    (cat / "status.yml").write_text("a: [unclosed", encoding="utf-8")
    assert lib.read_status(cat) == {}
    assert lib.load_statuses(tmp_path / "missing") == {}


def test_status_reaches_hits(tmp_path):
    cat = tmp_path / "mycat"
    cat.mkdir()
    (cat / "status.yml").write_text("N-BK7: {status: preferred}\n", encoding="utf-8")
    idx = lib.GlassIndex(
        make_frame([("N-BK7", "mycat", 1.5, 60, 0.5, 0, 0.3, 2.5)]),
        statuses=lib.load_statuses(tmp_path),
    )
    assert idx.search("n-bk7")[0].status.preferred


def test_csv_import_and_write(tmp_path):
    f = tmp_path / "glass.csv"
    f.write_text(
        "wavelength_um,n,k\n0.4,1.53,0.0\n0.5,1.52,0.0\n0.6,1.515,0.0\n0.7,1.512,0.0\n"
    )
    (g,) = lib.parse_csv(f, name="MyGlass")
    assert g.lambda_min == 0.4 and g.lambda_max == 0.7
    reg = MaterialRegistry()
    root = tmp_path / "lib"
    rep = lib.write_catalog(root, "newcat", [g], registry=reg)
    assert len(rep.written) == 1 and (root / "newcat" / "MyGlass.yml").is_file()
    assert reg.list_materials("newcat") == ["MyGlass"]
    again = lib.write_catalog(root, "newcat", [g], registry=reg)
    assert again.skipped == ["MyGlass"]


def test_csv_rejects_bad_file(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("hello\nworld\n")
    with pytest.raises(ValueError):
        lib.parse_csv(f)


def test_yaml_import_nd_vd(tmp_path):
    import yaml

    f = tmp_path / "SF.yml"
    f.write_text(yaml.safe_dump(SELLMEIER))
    (g,) = lib.parse_rii_yaml(f)
    assert g.nd == pytest.approx(1.5168, abs=2e-4)
    assert g.vd == pytest.approx(64.2, abs=0.3)
    w, n = g.curve()
    assert w.size and n.size


def test_agf_import_exact_and_sampled(tmp_path):
    f = tmp_path / "tiny.agf"
    f.write_text(
        "NM N-BK7 2 517642.251 1.5168 64.17 0 0 1 0 0 0\n"
        "LD 0.3 2.5\n"
        "CD 1.03961212 0.00600069867 0.231792344 0.0200179144 1.01046945 103.560653\n"
        "NM HERZ 3 500500.0 1.5 50 0 0 1 0 0 0\n"
        "LD 0.4 0.8\n"
        "CD 2.2 0.01 0.0001 0.0001 0.0 0.0\n",
        encoding="utf-8",
    )
    glasses = {g.name: g for g in lib.parse_agf(f)}
    assert glasses["N-BK7"].nd == pytest.approx(1.5168, abs=2e-4)
    assert glasses["N-BK7"].note == ""
    if "HERZ" in glasses:
        assert "sampled" in glasses["HERZ"].note


@pytest.fixture()
def clean_registry():
    reg = MaterialRegistry.instance()
    saved = (list(reg._user_entries), list(reg._user_temp_files))
    yield reg
    reg._user_entries, reg._user_temp_files = saved
    reg.clear_cache()


def _user_glass(tmp_path, reg, name="XGLASS", catalog="xcat", coeffs=None):
    import yaml

    data = {**SELLMEIER}
    if coeffs:
        data = {
            "REFERENCE": "t",
            "DATA": [{**SELLMEIER["DATA"][0], "coefficients": coeffs}],
        }
    d = tmp_path / catalog
    d.mkdir(exist_ok=True)
    (d / f"{name}.yml").write_text(yaml.safe_dump(data))
    reg.register_file(d / f"{name}.yml")
    reg.clear_cache()
    return Material(name, catalog=catalog)


class _Surf:
    def __init__(self, m):
        self.material_pre = None
        self.material_post = m


class _Group:
    def __init__(self, ms):
        self.surfaces = [_Surf(m) for m in ms]


class _Optic:
    def __init__(self, ms):
        self.surface_group = _Group(ms)


def test_embed_only_non_builtin(tmp_path, clean_registry):
    user = _user_glass(tmp_path, clean_registry)
    optic = _Optic([Material("N-BK7", catalog="schott"), user])
    found = lib.collect_embedded(optic)
    assert [e.key for e in found] == ["xcat/XGLASS"]
    gui = {}
    assert lib.embed_in_gui(gui, optic) == 1
    assert gui["materials"]["embedded"][0]["name"] == "XGLASS"
    clean = {}
    assert lib.embed_in_gui(clean, _Optic([Material("N-BK7", catalog="schott")])) == 0
    assert clean == {}


def test_register_embedded_roundtrip_and_clash(tmp_path, clean_registry):
    user = _user_glass(tmp_path, clean_registry)
    entries = [e.to_dict() for e in lib.collect_embedded(_Optic([user]))]
    # Same definition already local: present, nothing registered.
    rep = lib.register_embedded(entries, clean_registry)
    assert rep.present == ["xcat/XGLASS"] and rep.loaded == 0
    # Forget the local glass: registered session-scoped, usable by Material().
    clean_registry._user_entries = [
        e for e in clean_registry._user_entries if e["filename_no_ext"] != "XGLASS"
    ]
    clean_registry.clear_cache()
    rep = lib.register_embedded(entries, clean_registry)
    assert rep.registered == ["xcat/XGLASS"] and rep.loaded == 1
    m = Material("XGLASS", catalog="xcat")
    assert np.asarray(m.n(0.5875618)).item() == pytest.approx(1.5168, abs=2e-4)
    # Different local definition: file's version wins, reported as clash.
    other = [dict(entries[0])]
    other[0]["definition"] = lib.definition_dict_from_file(
        _write(tmp_path, "0 1.2 0.006 0.2 0.02 1.0 100")
    )
    rep = lib.register_embedded(other, clean_registry)
    assert rep.clashes == ["xcat/XGLASS"]
    assert np.asarray(
        Material("XGLASS", catalog="xcat").n(0.5875618)
    ).item() != pytest.approx(1.5168, abs=1e-3)


def _write(tmp_path, coeffs):
    import yaml

    p = tmp_path / "other.yml"
    p.write_text(
        yaml.safe_dump({"DATA": [{**SELLMEIER["DATA"][0], "coefficients": coeffs}]})
    )
    return p


def test_register_embedded_bad_entry_reports_failure(clean_registry):
    rep = lib.register_embedded([{"name": "A", "catalog": "c"}], clean_registry)
    assert rep.failed and rep.loaded == 0


def test_legacy_bare_name_ambiguity(small_index):
    assert lib.is_legacy_bare_name(Material("N-BK7"), small_index) is True
    assert (
        lib.is_legacy_bare_name(Material("N-BK7", catalog="schott"), small_index)
        is False
    )
    assert lib.is_legacy_bare_name(Material("F2"), small_index) is False


def test_add_embedded_to_library(tmp_path, clean_registry):
    user = _user_glass(tmp_path, clean_registry)
    entries = [e.to_dict() for e in lib.collect_embedded(_Optic([user]))]
    rep = lib.add_embedded_to_library(
        entries, tmp_path / "libroot", registry=MaterialRegistry()
    )
    assert len(rep.written) == 1 and rep.written[0].parent.name == "xcat"


def test_file_service_embeds_and_registers_on_load(
    highlighting_connector, tmp_path, clean_registry
):
    import json

    c = highlighting_connector
    toasts = []

    class _Toasts:
        def notify(self, message, severity, sub_message=None):
            toasts.append((message, severity))

    c.toast_manager = _Toasts()
    user = _user_glass(tmp_path, clean_registry, name="SAVEME", catalog="savecat")
    c.get_optic().surfaces.surfaces[1].material_post = user
    path = tmp_path / "lens.json"
    c._file_service.save(str(path))
    data = json.loads(path.read_text())
    emb = data["gui"]["materials"]["embedded"]
    assert [e["name"] for e in emb] == ["SAVEME"]
    # Forget the glass locally, then load: it is registered and announced.
    clean_registry._user_entries = [
        e for e in clean_registry._user_entries if e["filename_no_ext"] != "SAVEME"
    ]
    clean_registry.clear_cache()
    toasts.clear()
    c._file_service.load(str(path))
    assert any("1 custom glass loaded from file" in m for m, _ in toasts)
    assert c._file_service.pending_embedded
    assert c.get_surface_glass(1)[0].name == "SAVEME"
    n = c._file_service.add_embedded_to_library(str(tmp_path / "libroot"))
    assert n == 1


def test_builtin_only_lens_saves_without_embedded(highlighting_connector, tmp_path):
    import json

    path = tmp_path / "plain.json"
    highlighting_connector._file_service.save(str(path))
    gui = json.loads(path.read_text()).get("gui", {})
    assert "embedded" not in (gui.get("materials") or {})


def test_pending_embedded_cleared_by_later_loads(
    highlighting_connector, tmp_path, clean_registry
):
    c = highlighting_connector
    fs = c._file_service
    user = _user_glass(tmp_path, clean_registry, name="PENDA", catalog="pcat")
    c.get_optic().surfaces.surfaces[1].material_post = user
    a = tmp_path / "a.json"
    fs.save(str(a))
    c.get_optic().surfaces.surfaces[1].material_post = Material(
        "N-BK7", catalog="schott"
    )
    b = tmp_path / "b.json"
    fs.save(str(b))
    fs.load(str(a))
    assert fs.pending_embedded
    fs.load(str(b))
    assert fs.pending_embedded == []
    fs.load(str(a))
    fs.new_system()
    assert fs.pending_embedded == []
