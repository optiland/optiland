"""Tests for the table of configurations, its goals and its saved section."""

from __future__ import annotations

import json
import math

import pytest

from optiland_gui.configurations import goals
from optiland_gui.configurations.model import (
    Cell,
    Configuration,
    ConfigurationSet,
    Freedom,
    ParameterKey,
    ParameterRow,
)
from optiland_gui.configurations.section import ConfigurationSection
from optiland_gui.services._optimization_definitions import (
    is_valid_setup,
    remap_operand,
)
from optiland_gui.services.file_service import SpecialFloatEncoder, json_inf_nan_hook
from optiland_gui.services.gui_state import GuiStateRegistry

GAP = ParameterKey("surface", "thickness", 2)
RADIUS = ParameterKey("surface", "radius", 3)
FIELD = ParameterKey("system", "max_field")


@pytest.fixture()
def table():
    """Wide (active), mid and tele, which differ in a gap and the field."""
    wide, mid, tele = (Configuration(i, i.title()) for i in ("wide", "mid", "tele"))
    keys = (GAP, FIELD)
    cells = {
        (GAP, "mid"): Cell(12.0, Freedom(8.0, None)),
        (GAP, "tele"): Cell(30.0),
        (FIELD, "mid"): Cell(7.0),
        (FIELD, "tele"): Cell(2.0),
    }
    rows = tuple(ParameterRow(key, key.name) for key in keys)
    return ConfigurationSet((wide, mid, tele), "wide", rows, cells)


def _ids(table):
    return [c.id for c in table.configurations]


class TestInvariants:
    def test_a_new_lens_has_one_configuration_and_no_rows(self):
        single = ConfigurationSet.single()
        assert single.is_single
        assert single.active is single.configurations[0]
        assert single.keys == ()

    def test_the_active_column_has_no_cells(self, table):
        with pytest.raises(ValueError, match="in the lens"):
            table.column("wide")
        with pytest.raises(ValueError, match="in the lens"):
            table.set_cell(GAP, "wide", Cell(1.0))

    @pytest.mark.parametrize("key", [(GAP, "wide"), (RADIUS, "mid"), (GAP, "gone")])
    def test_a_stray_cell_is_refused(self, table, key):
        with pytest.raises(ValueError, match="do not match"):
            ConfigurationSet(
                table.configurations,
                "wide",
                table.rows,
                {**table.cells, key: Cell(1.0)},
            )

    def test_a_missing_cell_is_refused(self, table):
        cells = dict(table.cells)
        del cells[GAP, "mid"]
        with pytest.raises(ValueError, match="do not match"):
            ConfigurationSet(table.configurations, "wide", table.rows, cells)

    def test_a_single_configuration_has_no_rows(self, table):
        with pytest.raises(ValueError, match="no rows"):
            ConfigurationSet(table.configurations[:1], "wide", table.rows)

    @pytest.mark.parametrize(
        "changes",
        [
            {"name": ""},
            {"weight": -1.0},
            {"weight": math.nan},
            {"weight": math.inf},
            {"enabled": "no"},
            {"id": "other"},
        ],
    )
    def test_a_bad_configuration_is_refused(self, table, changes):
        with pytest.raises(ValueError):
            table.update("mid", **changes)

    @pytest.mark.parametrize("value", [math.nan, "3", None, True])
    def test_a_cell_needs_a_number(self, value):
        with pytest.raises(ValueError):
            Cell(value)

    def test_new_configurations_have_different_ids(self):
        assert Configuration.new("A").id != Configuration.new("A").id


class TestEdits:
    def test_add_places_the_copy_and_its_cells(self, table):
        copy = Configuration.new("Mid 2")
        added = table.add(copy, table.column("mid"), index=2)
        assert _ids(added) == ["wide", "mid", copy.id, "tele"]
        assert added.column(copy.id) == table.column("mid")
        assert len(table.configurations) == 3  # the old set is unchanged

    def test_remove_drops_the_cells(self, table):
        removed = table.remove("mid")
        assert _ids(removed) == ["wide", "tele"]
        assert removed.column("tele") == table.column("tele")

    def test_removing_down_to_one_drops_the_rows(self, table):
        last = table.remove("mid").remove("tele")
        assert last.is_single
        assert last.rows == ()

    def test_the_active_configuration_cannot_be_removed(self, table):
        with pytest.raises(ValueError):
            table.remove("wide")

    def test_move_keeps_the_values(self, table):
        moved = table.move("tele", 0)
        assert _ids(moved) == ["tele", "wide", "mid"]
        assert moved.cells == table.cells

    def test_activate_exchanges_the_columns(self, table):
        leaving = {GAP: Cell(3.0, Freedom()), FIELD: Cell(20.0)}
        switched = table.activate("tele", leaving)
        assert switched.active_id == "tele"
        assert switched.column("wide") == leaving
        assert switched.column("mid") == table.column("mid")
        assert switched.activate("wide", table.column("tele")) == table

    def test_activate_needs_every_row(self, table):
        with pytest.raises(ValueError, match="do not match"):
            table.activate("tele", {GAP: Cell(3.0)})

    def test_rows_start_equal_and_can_be_shared_again(self, table):
        added = table.add_row(ParameterRow(RADIUS, "Radius"), Cell(math.inf))
        assert added.column("mid")[RADIUS] == added.column("tele")[RADIUS]
        assert added.remove_row(RADIUS) == table

    def test_a_row_cannot_occur_twice(self, table):
        with pytest.raises(ValueError, match="twice"):
            table.add_row(ParameterRow(GAP), Cell(1.0))


class TestRemap:
    def test_insert_and_move_carry_the_row(self, table):
        moved = table.remap_surfaces({2: 5, 5: 2})
        assert moved.keys == (ParameterKey("surface", "thickness", 5), FIELD)
        assert moved.column("mid")[moved.keys[0]] == table.column("mid")[GAP]

    def test_rows_can_exchange_surfaces(self, table):
        other = ParameterKey("surface", "thickness", 3)
        two = table.add_row(ParameterRow(other), Cell(99.0))
        swapped = two.remap_surfaces({2: 3, 3: 2})
        assert swapped.column("mid")[GAP].value == 99.0
        assert swapped.column("mid")[other].value == 12.0

    def test_delete_drops_the_row(self, table):
        assert table.remap_surfaces({2: None, 3: 2}).keys == (FIELD,)

    def test_the_section_reports_what_was_lost(self, table):
        section = ConfigurationSection()
        section.configurations = table
        assert section.remap_surfaces({2: 3}) == []
        assert section.remap_surfaces({3: None}) == ["1 configuration row"]


class TestSection:
    def _registry(self, table, restored):
        registry = GuiStateRegistry()
        section = ConfigurationSection(lambda: restored.append(1))
        section.configurations = table
        registry.register(section)
        return registry, section

    def test_file_round_trip_with_infinity(self, table):
        table = table.add_row(ParameterRow(RADIUS, "Radius"), Cell(math.inf))
        table = table.set_cell(RADIUS, "mid", Cell(-math.inf, Freedom(-math.inf, 1.0)))
        registry, section = self._registry(table, [])
        text = json.dumps(registry.capture(), cls=SpecialFloatEncoder)
        assert "NaN" not in text
        section.configurations = ConfigurationSet.single()
        assert registry.restore(json.loads(text, object_hook=json_inf_nan_hook)) == []
        assert section.configurations == table

    def test_a_lens_without_configurations_saves_nothing(self):
        section = ConfigurationSection()
        assert section.capture() == {}

    def test_an_old_file_opens_with_one_configuration(self, table):
        restored = []
        registry, section = self._registry(table, restored)
        registry.restore(None)
        assert section.configurations.is_single
        assert restored == [1]

    def test_restoring_the_same_set_reports_no_change(self, table):
        restored = []
        registry, _ = self._registry(table, restored)
        registry.restore(registry.capture())
        assert restored == []

    @pytest.mark.parametrize(
        "damage",
        [
            lambda data: data.update(active="gone"),
            lambda data: data.pop("rows"),
            lambda data: data["rows"][0]["cells"].pop("mid"),
            lambda data: data["rows"][0].update(surface=1.5),
            lambda data: data["rows"][0]["cells"].update(mid={"value": "x"}),
            lambda data: data["rows"][0]["cells"].update(mid={"value": 1, "free": 3}),
            lambda data: data["configurations"].append(None),
            lambda data: data.update(configurations=None),
            lambda data: data.pop("configurations"),
        ],
    )
    def test_malformed_data_is_refused_and_changes_nothing(self, table, damage):
        section = ConfigurationSection()
        section.configurations = table
        data = json.loads(json.dumps(table.to_dict()))
        damage(data)
        with pytest.raises(ValueError):
            section.restore(data)
        assert section.configurations is table

    def test_a_newer_section_is_not_read(self, table):
        registry, section = self._registry(table, [])
        state = json.loads(json.dumps(registry.capture()))
        state["configurations"]["schema"] = 99
        assert registry.restore(state)  # a warning
        assert section.configurations.is_single


class TestGoals:
    WIDE = Configuration("wide", "Wide")
    TELE = Configuration("tele", "Tele", weight=0.5)

    def _goal(self):
        return {
            "type": "f2",
            "target": 50.0,
            "min_val": None,
            "max_val": None,
            "weight": 2.0,
            "input_data": {},
        }

    def test_a_plain_goal_applies_everywhere(self):
        goal = self._goal()
        assert goals.resolve(goal, self.WIDE) == goal

    def test_the_configuration_weight_multiplies(self):
        assert goals.resolve(self._goal(), self.TELE)["weight"] == 1.0
        goal = goals.set_override(self._goal(), "tele", weight=6.0)
        assert goals.resolve(goal, self.TELE)["weight"] == 3.0

    def test_a_goal_can_be_off_in_one_configuration(self):
        goal = goals.set_override(self._goal(), "tele", enabled=False)
        assert goals.resolve(goal, self.TELE) is None
        assert goals.resolve(goal, self.WIDE) == self._goal()

    def test_a_target_differs(self):
        goal = goals.set_override(self._goal(), "tele", target=80.0)
        assert goals.resolve(goal, self.TELE)["target"] == 80.0
        assert goals.resolve(goal, self.WIDE)["target"] == 50.0

    def test_limits_replace_a_target_and_the_other_way(self):
        limited = goals.set_override(self._goal(), "tele", min_val=70.0)
        seen = goals.resolve(limited, self.TELE)
        assert (seen["target"], seen["min_val"]) == (None, 70.0)
        base = {**self._goal(), "target": None, "min_val": 1.0, "max_val": 2.0}
        seen = goals.resolve(goals.set_override(base, "tele", target=3.0), self.TELE)
        assert (seen["target"], seen["min_val"], seen["max_val"]) == (3.0, None, None)

    def test_an_unknown_field_is_refused(self):
        with pytest.raises(ValueError, match="type"):
            goals.set_override(self._goal(), "tele", type="f1")

    def test_overrides_follow_their_configuration(self):
        goal = goals.set_override(self._goal(), "tele", target=80.0)
        (copied,) = goals.copy_configuration([goal], "tele", "new")
        assert copied[goals.KEY]["new"] == {"target": 80.0}
        assert copied[goals.KEY]["new"] is not copied[goals.KEY]["tele"]
        (left,) = goals.remove_configuration([copied], "tele")
        assert list(left[goals.KEY]) == ["new"]
        assert goals.clear_overrides(left) == self._goal()

    def test_collapse_keeps_what_the_last_configuration_sees(self):
        changed = goals.set_override(self._goal(), "tele", target=80.0)
        off = goals.set_override(self._goal(), "tele", enabled=False)
        assert goals.collapse([changed, off], "tele") == [
            {**self._goal(), "target": 80.0}
        ]

    def test_the_setup_keeps_overrides(self):
        goal = {**self._goal(), "input_data": {"surface_number": 2}}
        goal = goals.set_override(goal, "tele", target=80.0)
        assert is_valid_setup([], [goal], None, {})
        moved, changed = remap_operand(goal, {2: 3})
        assert changed
        assert moved[goals.KEY] == goal[goals.KEY]
