"""Tests for the limits of ``scripts/quality/ratchet.py``."""

from __future__ import annotations

import pytest

from scripts.quality.ratchet import FILE_CAP, LINE_GRACE, failures, lowered


def test_new_hit_and_growth_past_the_cap_fail():
    current = {("a.py", "SLF001"): 1, ("a.py", "lines"): FILE_CAP + 1}
    assert len(failures(current, {}, [])) == 2


@pytest.mark.parametrize("path", ["a.py", "a.py::A"])
def test_length_over_the_cap_may_grow_only_by_the_grace(path):
    key = (path, "lines")
    baseline = {key: FILE_CAP + 10}
    assert not failures({key: FILE_CAP + 10 + LINE_GRACE}, baseline, [])
    longer = {key: FILE_CAP + 11 + LINE_GRACE}
    assert failures(longer, baseline, [])
    # The baseline stays where it is, so the grace cannot add up.
    assert lowered(longer, baseline) == baseline
    entry = {"path": path, "metric": "lines", "limit": longer[key], "reason": "r"}
    assert not failures(longer, baseline, [entry])


def test_rule_counts_get_no_grace():
    key = ("a.py", "SLF001")
    assert failures({key: 3}, {key: 2}, [])


def test_update_never_raises_a_value():
    baseline = {("a.py", "SLF001"): 2, ("b.py", "SLF001"): 2}
    current = {("a.py", "SLF001"): 5, ("b.py", "SLF001"): 1, ("c.py", "SLF001"): 1}
    assert lowered(current, baseline) == {
        ("a.py", "SLF001"): 2,
        ("b.py", "SLF001"): 1,
    }
