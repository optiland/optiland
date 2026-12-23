"""Equally good name matches keep the database's order on every machine."""

from __future__ import annotations

import pandas as pd

from optiland.materials import Material
from optiland.materials.registry import MaterialRegistry


def test_ties_between_equal_name_matches_use_a_stable_sort(monkeypatch):
    kinds = []
    original = pd.DataFrame.sort_values

    def recording(frame, by, *args, **kwargs):
        if by == "similarity_score":
            kinds.append(kwargs.get("kind"))
        return original(frame, by, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "sort_values", recording)
    # The scoring is cached per process: an earlier lookup of F2 would skip the sort.
    MaterialRegistry.instance().clear_cache()
    Material("F2")
    assert kinds
    assert set(kinds) == {"stable"}
