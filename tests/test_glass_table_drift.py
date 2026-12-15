"""Drift guard: the committed CSV must match a fresh rebuild of sampled YAMLs.

A full rebuild stays a manual step: ``python scripts/build_glass_table.py``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optiland.materials import GlassTable

from .utils import assert_allclose

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_glass_table.py"
_VALUE_COLS = [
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
]


@pytest.fixture(scope="module")
def build_script():
    spec = importlib.util.spec_from_file_location("build_glass_table", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_glass_table"] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop("build_glass_table", None)


def _sample(entries: list, n: int = 25) -> list:
    """Pick ``n`` entries spread evenly over catalogs (deterministic)."""
    by_cat: dict[str, list] = {}
    for e in entries:
        by_cat.setdefault(e[2], []).append(e)
    cats = sorted(by_cat)
    picked: list = []
    rank = 0
    while len(picked) < n:
        for cat in cats:
            group = by_cat[cat]
            if rank < len(group) and len(picked) < n:
                picked.append(group[(rank * 7) % len(group)])
        rank += 1
    return picked


def test_sample_rows_match_csv(build_script, set_test_backend):
    entries = build_script.glass_entries()
    sample = _sample(entries)
    assert len(sample) == 25
    assert len({e[2] for e in sample}) >= 10  # spread over catalogs

    table = GlassTable.load(include_user_catalogs=False).frame
    for entry in sample:
        rebuilt = build_script.row_for(entry)
        _, name, catalog, _, _ = entry
        rows = table[(table["name"] == name) & (table["catalog"] == catalog)]
        assert len(rows) == 1, (name, catalog)
        stored = rows.iloc[0]
        for col in _VALUE_COLS:
            a, b = float(rebuilt[col]), float(stored[col])
            assert np.isnan(a) == np.isnan(b), (name, col)
            if not np.isnan(a):
                assert_allclose(a, b, rtol=1e-9, atol=0.0)
        for col in table.columns:
            if col.startswith("provenance_") or col in ("has_k",):
                assert rebuilt[col] == stored[col], (name, col)


def test_csv_covers_every_catalog_file(build_script):
    table = GlassTable.load(include_user_catalogs=False).frame
    keys = {(e[1], e[2]) for e in build_script.glass_entries()}
    assert keys == set(zip(table["name"], table["catalog"], strict=True))
    assert isinstance(table, pd.DataFrame)
