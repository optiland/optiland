"""Tests of the GUI state registry."""

from __future__ import annotations

import pytest

from optiland_gui.services.gui_state import GuiStateRegistry


class _Section:
    schema = 1

    def __init__(self, name):
        self.name = name
        self.data = {}

    def capture(self):
        return dict(self.data)

    def restore(self, data):
        if data and data.get("bad"):
            raise ValueError("bad")
        self.data = {k: v for k, v in (data or {}).items() if k != "schema"}

    def remap_surfaces(self, mapping):
        return [f"{self.name}: {k}" for k, v in mapping.items() if v is None]


def _registry():
    registry = GuiStateRegistry()
    sections = [_Section("optimization"), _Section("tolerancing")]
    for section in sections:
        section.data = {"value": section.name}
        registry.register(section)
    return registry, sections


def test_round_trip():
    registry, (first, second) = _registry()
    data = registry.capture()
    assert data["schema"] == 1
    first.data = second.data = {}
    assert registry.restore(data) == []
    assert first.data == {"value": "optimization"}
    assert second.data == {"value": "tolerancing"}


def test_missing_state_resets_silently():
    registry, sections = _registry()
    assert registry.restore(None) == []
    assert [s.data for s in sections] == [{}, {}]


def test_newer_schema_is_skipped_with_one_warning():
    registry, sections = _registry()
    warnings = registry.restore({"schema": 99, "tolerancing": {"schema": 1}})
    assert len(warnings) == 1
    assert "newer version" in warnings[0]
    assert sections[1].data == {}


@pytest.mark.parametrize("data", [{}, {"schema": "1"}, {"schema": None}])
def test_missing_or_non_int_schema_is_unreadable(data):
    registry, sections = _registry()
    warnings = registry.restore(data)
    assert warnings == ["Saved GUI setup is unreadable and was skipped"]
    assert [s.data for s in sections] == [{}, {}]


@pytest.mark.parametrize("payload", [{"schema": 1, "bad": True}, "junk", {}])
def test_bad_section_leaves_others(payload):
    registry, (first, second) = _registry()
    data = registry.capture()
    data["tolerancing"] = payload
    warnings = registry.restore(data)
    assert len(warnings) == 1
    assert "tolerancing" in warnings[0]
    assert first.data == {"value": "optimization"}
    assert second.data == {}


def test_duplicate_name_rejected():
    registry, _ = _registry()
    with pytest.raises(ValueError):
        registry.register(_Section("tolerancing"))


def test_remap_collects_removals():
    registry, _ = _registry()
    assert registry.remap_surfaces({2: None}) == [
        "optimization: 2",
        "tolerancing: 2",
    ]
