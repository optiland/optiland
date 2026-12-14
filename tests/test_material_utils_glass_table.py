"""get_nd_vd answers from the glass table and still matches the YAML path."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
import yaml

from optiland.materials import Material, MaterialRegistry, material_utils
from optiland.materials.glass_table import GlassTable

PINNED_ND_VD = {
    "N-BK7": (1.5168, 64.17),
    "N-SF11": (1.78472, 25.68),
    "FK3": (1.4645, 65.77),
    "FK5HTi": (1.48748, 70.47),
    "K10": (1.50137, 56.41),
    "N-LAK7": (1.6516, 58.52),
    "N-SK11": (1.56384, 60.8),
    "N-PSK3": (1.55232, 63.46),
    "LASF35": (2.02204, 29.06),
    "N-BAF10": (1.67003, 47.11),
}


def _yaml_nd_vd(glass: str) -> tuple[float, float]:
    """The pre-table implementation, kept here as the reference."""
    path, _ = Material(glass)._retrieve_file()
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    try:
        return data["SPECS"]["nd"], data["SPECS"]["Vd"]
    except KeyError:
        return 0, 0


@pytest.mark.parametrize("glass,expected", list(PINNED_ND_VD.items()))
def test_pinned_values_exact(glass, expected, set_test_backend):
    assert material_utils.get_nd_vd(glass) == expected
    assert material_utils._table_nd_vd(glass) == expected  # served by the table


def test_table_path_equals_yaml_path(set_test_backend):
    sample = sorted(GlassTable.load(include_user_catalogs=False).frame["name"])[::97]
    for glass in sample:
        try:
            reference = _yaml_nd_vd(glass)
        except ValueError:
            # The file path cannot resolve names with regex characters, e.g.
            # "K-PBK50(M)"; the table answers them instead of raising.
            assert material_utils.get_nd_vd(glass) != (0, 0), glass
            continue
        assert material_utils.get_nd_vd(glass) == reference, glass


def test_returns_python_floats(set_test_backend):
    nd, vd = material_utils.get_nd_vd("N-BK7")
    assert type(nd) is float and type(vd) is float


def test_unknown_glass_still_raises_like_before(set_test_backend):
    with pytest.raises(ValueError):
        material_utils.get_nd_vd("ThisGlassDoesNotExistAnywhere123")


def test_ambiguous_name_falls_back_to_yaml_path(set_test_backend):
    table = GlassTable.load(include_user_catalogs=False).frame
    dup = table["name"][table["name"].duplicated()].iloc[0]
    assert material_utils._table_nd_vd(dup) is None
    assert material_utils.get_nd_vd(dup) == _yaml_nd_vd(dup)


def test_user_entries_disable_fast_path(set_test_backend):
    reg = MaterialRegistry.instance()
    saved = list(reg._user_entries)
    try:
        reg._user_entries.append({"filename": "x.yml", "name": "x"})
        assert material_utils._table_nd_vd("N-BK7") is None
    finally:
        reg._user_entries[:] = saved
        reg._combined_cache = None


def test_get_nd_vd_at_least_50x_faster_than_yaml(set_test_backend):
    names = list(PINNED_ND_VD)
    material_utils.get_nd_vd(names[0])  # warm the cache (CSV read)
    reps = 200

    t0 = time.perf_counter()
    for _ in range(reps):
        for g in names:
            material_utils.get_nd_vd(g)
    fast = (time.perf_counter() - t0) / (reps * len(names))

    t0 = time.perf_counter()
    for g in names:
        _yaml_nd_vd(g)
    slow = (time.perf_counter() - t0) / len(names)

    speedup = slow / fast
    print(
        f"get_nd_vd: table {fast * 1e6:.1f} us, yaml {slow * 1e6:.0f} us, "
        f"speedup {speedup:.0f}x"
    )
    assert speedup >= 50
