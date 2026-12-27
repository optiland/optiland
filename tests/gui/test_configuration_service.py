"""Editing the configurations of the open lens and switching between them."""

from __future__ import annotations

import json
import math

import pytest

from optiland.fileio import load_optiland_file
from optiland.samples.objectives import CookeTriplet
from optiland_gui.configurations import goals
from optiland_gui.configurations.model import Freedom, ParameterKey
from optiland_gui.services.history_service import same_state
from optiland_gui.services.tune_service import TuneService
from tests.gui.configurations_bench import (
    APERTURE,
    GAP2,
    GAP4,
    MAX_FIELD,
    RADIUS,
    goal,
    open_bench,
    variable,
)


@pytest.fixture()
def bench(qapp):
    with open_bench(qapp) as opened:
        yield opened


def _gap(bench, row):
    return float(bench.document.optic.surfaces.get_thickness(row)[0])


# ---------------------------------------------------------------- one lens


def test_one_configuration_changes_no_file_and_no_undo_entry(bench, tmp_path):
    path = tmp_path / "plain.json"
    bench.connector.save_optic_to_file(str(path))
    assert "configurations" not in json.loads(path.read_text())["gui"]
    bench.connector.set_surface_data(1, bench.connector.COL_RADIUS, "30")
    assert "configurations" not in bench.document.undo_stack.peek("undo")["gui"]
    bench.connector.load_optic_from_file(str(path))
    assert bench.table.is_single and bench.toasts[-1][0].startswith("Opened")


def test_one_configuration_has_nothing_to_vary_or_delete(bench):
    assert not bench.cells.add_row(GAP2)
    assert not bench.service.remove(bench.ids[0])
    assert not bench.document.undo_stack.can_undo()


# ---------------------------------------------------------------- switching


def test_a_shared_edit_reaches_all_and_a_row_edit_only_one(bench):
    ids = bench.add_two(GAP2)
    bench.connector.set_surface_data(2, bench.connector.COL_THICKNESS, "9")
    bench.connector.set_surface_data(1, bench.connector.COL_RADIUS, "30")
    old = CookeTriplet().surfaces.get_thickness(2)[0]
    gaps, radii = [], []
    for configuration_id in ids:
        assert bench.service.activate(configuration_id)
        gaps.append(bench.value(GAP2))
        radii.append(float(bench.document.optic.surfaces[1].geometry.radius))
    assert gaps == pytest.approx([9, old, old])
    assert radii == [30, 30, 30]


def test_edit_switch_undo_redo_keeps_lens_and_active_marker_together(bench):
    wide, mid, _ = bench.add_two(GAP2)
    bench.cells.set_values({(GAP2, mid): 8.0})
    before = bench.everything()
    bench.connector.set_surface_data(2, bench.connector.COL_THICKNESS, "9")
    bench.service.activate(mid)
    after = bench.everything()

    def check(active, wide_gap):
        assert bench.table.active_id == active
        assert bench.value(GAP2, wide) == pytest.approx(wide_gap)
        assert bench.value(GAP2, mid) == pytest.approx(8.0)
        gap = bench.document.optic.surfaces.get_thickness(2)[0]
        assert gap == pytest.approx(wide_gap if active == wide else 8.0)

    check(mid, 9.0)
    bench.document.undo()
    check(wide, before["optic"]["surface_group"]["surfaces"][2]["thickness"])
    assert same_state(bench.everything(), before)
    bench.document.redo()
    check(mid, 9.0)
    assert same_state(bench.everything(), after)


def test_listeners_never_see_the_marker_of_another_lens(bench):
    """The service signals after lens and table agree, also during undo."""
    wide, mid, _ = bench.add_two(GAP2)
    bench.cells.set_values({(GAP2, mid): 8.0})
    seen = []
    bench.service.changed.connect(
        lambda: seen.append((bench.table.active_id, round(bench.value(GAP2), 6)))
    )
    bench.connector.set_surface_data(2, bench.connector.COL_THICKNESS, "9")
    bench.service.activate(mid)
    bench.document.undo()
    bench.document.redo()
    assert {pair for pair in seen if pair[0] == mid} == {(mid, 8.0)}
    assert (wide, 8.0) not in seen


def test_switching_leaves_no_undo_step_and_no_unsaved_mark(bench, tmp_path):
    bench.add_two(GAP2)
    bench.connector.save_optic_to_file(str(tmp_path / "lens.json"))
    depth = bench.document.undo_stack.depth
    bench.service.activate_neighbour(-1)
    assert bench.table.active.name == "Tele"
    bench.service.activate_neighbour(1)
    assert bench.table.active.name == "Wide"
    assert bench.document.undo_stack.depth == depth
    assert not bench.connector.is_modified()


@pytest.mark.parametrize("link", [None, "quick_focus", "marginal_ray_height"])
def test_there_and_back_restores_the_lens_exactly(qapp, link):
    lens = CookeTriplet()
    if link:
        lens.solves.add(link, *(() if link == "quick_focus" else (7, 0.0)))
        lens.pickups.add(1, "radius", 6, scale=-1.1)
    keys = [ParameterKey("surface", "thickness", row) for row in range(1, 6)]
    keys += [RADIUS, ParameterKey("surface", "conic", 3), APERTURE]
    keys += [ParameterKey("pose", "tilt_x", 4)]
    with open_bench(qapp, lens) as bench:
        wide, mid, _ = bench.add_two(*keys)
        changed = {(key, mid): bench.value(key) * 1.07 + 0.01 for key in keys}
        assert bench.cells.set_values(changed)
        if link == "quick_focus":
            # The solve finds its gap again, which can move the last digit once.
            found = _gap(bench, 6)
            assert bench.service.activate(mid) and bench.service.activate(wide)
            assert _gap(bench, 6) == pytest.approx(found, rel=1e-14)
        before = bench.everything()
        assert bench.service.activate(mid)
        assert bench.value(GAP4) == changed[GAP4, mid]
        assert not same_state(bench.document.capture(), before["optic"])
        assert bench.service.activate(wide)
        assert same_state(bench.everything(), before)


def test_the_field_comes_back_to_rounding(bench):
    wide, mid, _ = bench.add_two(MAX_FIELD)
    before = [float(f.y) for f in bench.document.optic.fields.fields]
    bench.cells.set_values({(MAX_FIELD, mid): 7.3})
    bench.service.activate(mid)
    assert float(bench.document.optic.fields.max_field) == pytest.approx(7.3)
    bench.service.activate(wide)
    after = [float(f.y) for f in bench.document.optic.fields.fields]
    assert after == pytest.approx(before, rel=1e-14)


def test_a_failed_write_keeps_the_open_configuration(bench, monkeypatch):
    wide, mid, _ = bench.add_two(GAP2, RADIUS)
    bench.cells.set_values({(GAP2, mid): 8.0, (RADIUS, mid): 40.0})
    before, depth = bench.everything(), bench.document.undo_stack.depth
    # The radius is written first, so the lens is half changed at the failure.
    updater = type(bench.document.optic.updater)

    def fail(*_args):
        raise ValueError("The gap does not fit.")

    with monkeypatch.context() as patch:
        patch.setattr(updater, "set_thickness", fail)
        assert not bench.service.activate(mid)
    assert bench.toasts[-1] == ("Mid cannot be opened", "The gap does not fit.")
    assert bench.table.active_id == wide
    assert same_state(bench.everything(), before)
    assert bench.document.undo_stack.depth == depth
    assert bench.service.activate(mid)


def test_switching_waits_for_a_run_and_for_history(bench, monkeypatch):
    _, mid, _ = bench.add_two(GAP2)
    monkeypatch.setattr(bench.connector.history, "busy", True)
    assert "undo" in bench.service.blocker
    assert not bench.service.activate(mid)
    assert not bench.service.remove(bench.table.active_id)
    monkeypatch.setattr(bench.connector.history, "busy", False)
    monkeypatch.setattr(bench.optimization, "_request", object())
    assert "optimization" in bench.service.blocker
    assert not bench.service.activate(mid)


# ---------------------------------------------------------------- free cells


def test_free_values_follow_the_switch_and_shared_ones_stay(bench):
    bench.optimization.add_variable(variable("radius", 1))
    bench.optimization.add_variable(variable("thickness", 2, 1.0, 9.0))
    wide, mid, tele = bench.add_two(GAP2)
    assert bench.service.column(tele)[GAP2].freedom == Freedom(1.0, 9.0)
    bench.cells.set_freedom(GAP2, None, (tele,))
    bench.cells.set_freedom(GAP2, Freedom(2.0, None), (mid,))
    original = bench.optimization.get_variables()
    bench.service.activate(tele)
    assert bench.optimization.get_variables() == [variable("radius", 1)]
    assert bench.service.column(wide)[GAP2].freedom == Freedom(1.0, 9.0)
    bench.service.activate(mid)
    assert bench.optimization.get_variables() == [
        variable("radius", 1),
        variable("thickness", 2, 2.0, None),
    ]
    bench.service.activate(wide)
    assert bench.optimization.get_variables() == original


def test_free_in_all_keeps_the_bounds_that_exist(bench):
    wide, mid, tele = bench.add_two(GAP2)
    bench.cells.set_freedom(GAP2, Freedom(1.0, 9.0), (mid,))
    bench.cells.set_free_everywhere(GAP2, True)
    cells = {i: bench.service.column(i)[GAP2].freedom for i in bench.ids}
    assert cells == {wide: Freedom(), mid: Freedom(1.0, 9.0), tele: Freedom()}
    assert bench.optimization.get_variables() == [variable("thickness", 2)]
    bench.document.undo()
    assert bench.optimization.get_variables() == []
    bench.cells.set_free_everywhere(GAP2, False)
    assert bench.service.column(mid)[GAP2].freedom is None


def test_a_value_the_optimizer_cannot_change_stays_fixed(bench):
    wide, *_ = bench.add_two(APERTURE)
    assert not bench.cells.set_freedom(APERTURE, Freedom(), (wide,))
    assert "optimizer" in bench.toasts[-1][1]


# ---------------------------------------------------------------- the table


def test_every_edit_is_one_undo_step(bench):
    bench.optimization.add_operand(goal())
    wide, mid, tele = bench.add_two(GAP2, GAP4)
    bench.cells.set_values({(GAP2, mid): 8.0})
    edits = [
        lambda: bench.service.add(mid),
        lambda: bench.service.remove(tele),
        lambda: bench.service.remove(wide),
        lambda: bench.service.move(wide, 1),
        lambda: bench.service.update(mid, name="Middle", weight=2.0),
        lambda: bench.cells.remove_row(GAP4),
        lambda: bench.cells.set_values({(GAP2, wide): 7.0, (GAP2, mid): 9.0}),
        lambda: bench.cells.copy_value(GAP2, mid),
        lambda: bench.cells.set_values({(GAP2, wide): 7.0}, {(0, tele): 80.0}),
        lambda: bench.cells.set_freedom(GAP2, Freedom(1, 2), (wide, mid)),
        lambda: bench.cells.set_goal(0, tele, enabled=False),
    ]
    for edit in edits:
        before, depth = bench.everything(), bench.document.undo_stack.depth
        edit()
        after = bench.everything()
        assert not same_state(after, before)
        assert bench.document.undo_stack.depth == depth + 1
        bench.document.undo()
        assert same_state(bench.everything(), before)
        bench.document.redo()
        assert same_state(bench.everything(), after)
        bench.document.undo()


def test_a_refused_value_changes_nothing_and_says_why(bench):
    wide, mid, _ = bench.add_two(GAP2, RADIUS)
    before = bench.everything()
    for configuration_id in (wide, mid):
        values = {(GAP2, wide): 7.0, (RADIUS, configuration_id): 0.0}
        assert not bench.cells.set_values(values)
        assert "zero" in bench.toasts[-1][1]
        assert same_state(bench.everything(), before)
    assert not bench.cells.set_values({(GAP2, mid): math.inf})


def test_copies_get_new_names(bench):
    bench.add_two()
    bench.service.add(bench.ids[1])
    bench.service.add(bench.ids[1])
    bench.service.add()
    assert bench.names == [
        "Wide",
        "Mid",
        "Mid copy 2",
        "Mid copy",
        "Tele",
        "Configuration 6",
    ]


def test_a_blocked_value_cannot_vary(bench):
    bench.document.optic.pickups.add(1, "radius", 3)
    bench.add_two()
    assert not bench.cells.add_row(ParameterKey("surface", "radius", 3))
    assert "pickup" in bench.toasts[-1][1]


def test_a_row_that_a_pickup_takes_over_is_skipped_and_named(bench):
    wide, mid, _ = bench.add_two(GAP2)
    bench.cells.set_values({(GAP2, mid): 8.0})
    bench.document.optic.pickups.add(4, "thickness", 2)
    assert GAP2 not in bench.service.column(wide)
    assert bench.service.activate(mid)
    assert bench.toasts[-1][0] == "Not applied: Thickness, S2"
    assert "pickup" in bench.toasts[-1][1]
    assert bench.value(GAP2, wide) == 8.0


def test_deleting_down_to_one_leaves_its_own_goals(bench):
    bench.optimization.add_operand(goal(target=50))
    bench.optimization.add_operand(goal("total_track", 60))
    wide, mid, tele = bench.add_two(GAP2)
    bench.cells.set_values({(GAP2, mid): 8.0}, {(0, mid): 48.0})
    bench.cells.set_goal(1, mid, enabled=False)
    before = bench.everything()
    bench.service.remove(tele)
    bench.service.remove(wide)
    assert bench.table.is_single and bench.table.active_id == mid
    assert bench.table.rows == ()
    (kept,) = bench.optimization.get_operands()
    assert kept["target"] == 48.0 and goals.KEY not in kept
    assert bench.document.optic.surfaces.get_thickness(2)[0] == pytest.approx(8.0)
    bench.document.undo()
    bench.document.undo()
    assert same_state(bench.everything(), before)


def test_a_goal_can_be_shared_again(bench):
    bench.optimization.add_operand(goal(target=50))
    _, mid, tele = bench.add_two()
    bench.cells.set_values({}, {(0, mid): 48.0, (0, tele): 52.0})
    bench.cells.share_goal(0, tele)
    (shared,) = bench.optimization.get_operands()
    assert shared["target"] == 52.0 and goals.KEY not in shared


# ---------------------------------------------------------------- the file


def test_a_file_restores_everything_and_opens_in_core(bench, tmp_path):
    bench.optimization.add_operand(goal())
    wide, mid, tele = bench.add_two(GAP2, RADIUS)
    bench.cells.set_values(
        {(GAP2, mid): 8.0, (RADIUS, tele): math.inf}, {(0, tele): 60.0}
    )
    bench.cells.set_freedom(GAP2, Freedom(2.0, 9.0), (wide, mid))
    bench.service.activate(mid)
    path = tmp_path / "zoom.json"
    bench.connector.save_optic_to_file(str(path))
    saved = bench.everything()
    bench.connector.new_system()
    assert bench.table.is_single
    bench.connector.load_optic_from_file(str(path))
    assert same_state(bench.everything(), saved)
    assert bench.table.active.name == "Mid"
    assert bench.value(RADIUS, tele) == math.inf
    lens = load_optiland_file(str(path))
    assert lens.surfaces.get_thickness(2)[0] == pytest.approx(8.0)


def test_a_damaged_table_opens_as_one_lens_with_a_warning(bench, tmp_path):
    bench.add_two(GAP2)
    path = tmp_path / "zoom.json"
    bench.connector.save_optic_to_file(str(path))
    data = json.loads(path.read_text())
    data["gui"]["configurations"]["active"] = "gone"
    path.write_text(json.dumps(data))
    bench.toasts.clear()
    bench.connector.load_optic_from_file(str(path))
    assert bench.table.is_single
    assert any("configurations" in message for message, _ in bench.toasts)


# ---------------------------------------------------------------- surfaces


def test_rows_follow_their_surfaces_and_undo_brings_them_back(bench):
    wide, mid, _ = bench.add_two(GAP2, GAP4)
    bench.cells.set_values({(GAP2, mid): 8.0})
    before = bench.everything()
    bench.connector.add_surface(1)
    assert [key.surface for key in bench.table.keys] == [3, 5]
    bench.document.undo()
    assert same_state(bench.everything(), before)
    bench.toasts.clear()
    bench.connector.remove_surface(2)
    assert [key.surface for key in bench.table.keys] == [3]
    assert any("1 configuration row" in message for message, _ in bench.toasts)
    assert bench.service.activate(mid) and bench.service.activate(wide)
    bench.document.undo()
    assert same_state(bench.everything(), before)


def test_live_tune_changes_only_the_open_configuration(bench):
    """A tuned row value belongs to the active column, also after a switch."""
    ids = bench.add_two(GAP2)
    before = bench.value(GAP2)
    tune = TuneService(bench.connector)
    tune.set_active(True)
    try:
        tune.set_hold_focus(False)
        assert tune.add(2, "thickness")
        tune.set_value(0, before + 0.5)
        assert [bench.value(GAP2, i) for i in ids] == [before] * 3, "only a preview"
        assert tune.commit()
        changed = bench.value(GAP2)
        assert changed == pytest.approx(before + 0.5)
        assert [bench.value(GAP2, i) for i in ids[1:]] == [before] * 2
        assert bench.service.activate(ids[1])
        assert tune.knobs[0].value == pytest.approx(before)
        assert bench.service.activate(ids[0])
        assert bench.value(GAP2) == changed
    finally:
        tune.set_active(False)
