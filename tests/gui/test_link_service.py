"""Undoable link edits on the open lens, and links in the other edits."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from optiland.samples.objectives import CookeTriplet
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.services.surface_links import (
    FollowSpec,
    LinkConflictError,
    LinkError,
    SolveSpec,
    find_links,
    read_value,
)

RADIUS = {"type": "radius", "surface_number": 2, "min_val": None, "max_val": None}


@pytest.fixture
def connector(qapp):
    connector = OptilandConnector()
    connector.load_optic_from_object(CookeTriplet())
    connector.toast_manager = MagicMock()
    return connector


@pytest.fixture
def service(connector):
    return connector.link_service


def cells(connector):
    return set(find_links(connector.get_optic()))


def value(connector, row, parameter="radius"):
    return read_value(connector.get_optic(), row, parameter)


def marginal_height(connector, surface):
    return float(connector.get_optic().paraxial.marginal_ray()[0][surface].item())


def state(connector):
    return json.dumps(connector.document.capture(), default=str, sort_keys=True)


# ----------------------------------------------------------------------
# Create, edit, remove
# ----------------------------------------------------------------------


def test_preview_leaves_the_lens_alone(connector, service):
    before = state(connector)
    preview = service.preview(FollowSpec(4, "radius", 3, scale=-1))
    assert preview.before == pytest.approx(20.29192)
    assert preview.after == pytest.approx(22.21328)
    assert state(connector) == before


def test_preview_warns_about_a_negative_thickness(service):
    preview = service.preview(FollowSpec(4, "thickness", 1, scale=-1))
    assert "negative" in preview.warning


def test_create_edit_and_remove_are_one_undo_step_each(connector, service):
    original = value(connector, 4)
    service.apply(FollowSpec(4, "radius", 3, scale=-1))
    service.apply(FollowSpec(4, "radius", 3, scale=-2), replace=True)
    service.remove(4, "radius")
    assert cells(connector) == set()
    assert value(connector, 4) == pytest.approx(44.42656)

    connector.undo()
    assert service.link(4, "radius").spec.scale == -2
    connector.undo()
    assert service.link(4, "radius").spec.scale == -1
    assert value(connector, 4) == pytest.approx(22.21328)
    connector.undo()
    assert cells(connector) == set()
    assert value(connector, 4) == pytest.approx(original)
    connector.redo()
    assert service.link(4, "radius").spec.scale == -1


def test_removed_solve_keeps_the_thickness(connector, service):
    service.apply(SolveSpec(6, "marginal_ray_height", 0))
    solved = value(connector, 6, "thickness")
    service.remove(6, "thickness")
    connector.set_surface_data(1, connector.COL_THICKNESS, "3.0")
    assert value(connector, 6, "thickness") == pytest.approx(solved)


@pytest.mark.parametrize(
    "spec",
    [
        FollowSpec(2, "radius", 2),
        FollowSpec(2, "radius", 1, scale=0),
        SolveSpec(3, "chief_ray_height", 2.0),
    ],
)
def test_refused_link_changes_nothing(connector, service, spec):
    before = state(connector)
    with pytest.raises(LinkError):
        service.apply(spec)
    assert state(connector) == before
    assert not connector.document.undo_stack.can_undo()


def test_second_link_on_a_cell_needs_consent(connector, service):
    service.apply(FollowSpec(2, "radius", 1))
    with pytest.raises(LinkConflictError):
        service.apply(SolveSpec(2, "marginal_ray_angle", -0.05))
    service.apply(SolveSpec(2, "marginal_ray_angle", -0.05), replace=True)
    optic = connector.get_optic()
    assert len(optic.pickups) == 0
    assert len(optic.solves) == 1


# ----------------------------------------------------------------------
# Links and variables
# ----------------------------------------------------------------------


def test_link_replaces_a_variable_only_with_consent(connector, service):
    connector.add_optimization_variable(dict(RADIUS))
    with pytest.raises(LinkConflictError, match="free for optimization"):
        service.apply(FollowSpec(2, "radius", 1))
    assert len(connector.get_optimization_variables()) == 1

    service.apply(FollowSpec(2, "radius", 1), replace=True)
    assert connector.get_optimization_variables() == []
    connector.undo()
    assert cells(connector) == set()
    assert len(connector.get_optimization_variables()) == 1


def test_variable_on_a_linked_cell_is_refused_with_a_reason(connector, service):
    service.apply(FollowSpec(2, "radius", 1))
    connector.toast_manager.reset_mock()
    connector.add_optimization_variable(dict(RADIUS))
    assert connector.get_optimization_variables() == []
    message = connector.toast_manager.notify.call_args
    assert "Surface 2 radius is linked" in message.args[0]
    assert "Follows surface 1 radius" in message.kwargs["sub_message"]


def test_variable_replaces_a_link_in_one_undo_step(connector, service):
    service.apply(FollowSpec(2, "radius", 1))
    refreshed = MagicMock()
    connector.optimizationVariablesChanged.connect(refreshed)
    service.replace_with_variable(2, "radius")
    assert cells(connector) == set()
    assert len(connector.get_optimization_variables()) == 1
    refreshed.assert_called()
    connector.undo()
    assert cells(connector) == {(2, "radius")}
    assert connector.get_optimization_variables() == []


# ----------------------------------------------------------------------
# Other edits
# ----------------------------------------------------------------------


def test_typed_value_does_not_reach_a_linked_cell(connector, service):
    service.apply(FollowSpec(2, "radius", 1))
    before = state(connector)
    connector.set_surface_data(2, connector.COL_RADIUS, "50")
    assert state(connector) == before


def test_links_follow_source_edits_and_aperture_changes(connector, service):
    service.apply(FollowSpec(3, "radius", 1, scale=-1))
    service.apply(SolveSpec(6, "marginal_ray_height", 1.0))
    connector.set_surface_data(1, connector.COL_RADIUS, "25")
    assert value(connector, 3) == pytest.approx(-25)
    assert marginal_height(connector, 7) == pytest.approx(1.0)

    # The system panel changes the lens and commits, without the updater.
    before = connector.document.capture()
    connector.get_optic().set_aperture("EPD", 6.0)
    connector.document.commit(before)
    assert marginal_height(connector, 7) == pytest.approx(1.0)


def test_edit_that_breaks_a_link_is_taken_back(connector, service):
    service.apply(SolveSpec(6, "marginal_ray_height", 1.0))
    solved = value(connector, 6, "thickness")
    failed = MagicMock()
    connector.document.linksFailed.connect(failed)
    old = connector.document.capture()
    mirror = connector.get_optic().surfaces[3]
    mirror.geometry.cs.rx += 0.2
    mirror.interaction_model.is_reflective = True
    with pytest.raises(LinkError):
        connector.document.commit(old)
    failed.assert_called_once()
    assert "folded or tilted" in failed.call_args.args[0]
    assert not connector.get_optic().surfaces[3].interaction_model.is_reflective
    assert value(connector, 6, "thickness") == pytest.approx(solved)
    assert cells(connector) == {(6, "thickness")}


def test_lens_that_arrives_with_a_broken_link_can_be_repaired(connector, service):
    optic = CookeTriplet()
    optic.pickups.add(1, "radius", 2, scale=0)
    optic.pickups.add(1, "radius", 3, scale=0)
    connector.load_optic_from_object(optic)
    connector.set_surface_data(1, connector.COL_CONIC, "0.5")
    assert value(connector, 1, "conic") == 0.5
    service.remove(2, "radius")
    assert cells(connector) == {(3, "radius")}


# ----------------------------------------------------------------------
# Structure, with the core as it is and with a core that renumbers links
# ----------------------------------------------------------------------


@pytest.fixture(params=["core leaves links", "core renumbers links"])
def core(request, connector, monkeypatch):
    """Run a test with both possible behaviours of ``surfaces.add`` / ``remove``."""
    if request.param == "core leaves links":
        return request.param
    group = type(connector.get_optic().surfaces)
    add, remove = group.add, group.remove

    def renumber(number):
        optic = connector.get_optic()
        kept = []
        for pickup in optic.pickups.pickups:
            ends = [
                number(pickup.source_surface_idx),
                number(pickup.target_surface_idx),
            ]
            if None not in ends:
                pickup.source_surface_idx, pickup.target_surface_idx = ends
                kept.append(pickup)
        optic.pickups.pickups = kept
        kept = []
        for solve in optic.solves.solves:
            surface = getattr(solve, "surface_idx", 0)
            if number(surface) is not None:
                if hasattr(solve, "surface_idx"):
                    solve.surface_idx = number(surface)
                kept.append(solve)
        optic.solves.solves = kept

    def new_add(self, *args, **kwargs):
        add(self, *args, **kwargs)
        if self is connector.get_optic().surfaces and kwargs.get("index") is not None:
            renumber(lambda i: i + (i >= kwargs["index"]))

    def new_remove(self, index):
        remove(self, index)
        if self is connector.get_optic().surfaces:
            renumber(lambda i: None if i == index else i - (i > index))

    monkeypatch.setattr(group, "add", new_add)
    monkeypatch.setattr(group, "remove", new_remove)
    return request.param


def test_links_follow_inserted_and_deleted_rows(connector, service, core):
    service.apply(FollowSpec(5, "radius", 3, scale=-1))
    service.apply(SolveSpec(4, "marginal_ray_height", 4.5))
    connector.add_surface(2)
    assert service.link(6, "radius").spec == FollowSpec(6, "radius", 4, -1.0, 0.0)
    assert service.link(5, "thickness").spec == SolveSpec(5, "marginal_ray_height", 4.5)
    assert marginal_height(connector, 6) == pytest.approx(4.5)
    assert value(connector, 6) == pytest.approx(-value(connector, 4))

    connector.remove_surface(1)
    assert service.link(5, "radius").spec == FollowSpec(5, "radius", 3, -1.0, 0.0)
    assert marginal_height(connector, 5) == pytest.approx(4.5)
    connector.undo()
    connector.undo()
    assert cells(connector) == {(5, "radius"), (4, "thickness")}


def test_focus_solve_stays_with_the_image(connector, service, core):
    service.apply(SolveSpec(6, "marginal_ray_height", 0))
    solved = value(connector, 6, "thickness")
    connector.add_surface(7)
    assert cells(connector) == {(7, "thickness")}
    assert value(connector, 6, "thickness") == pytest.approx(solved)
    assert marginal_height(connector, 8) == pytest.approx(0, abs=1e-6)
    assert connector.get_surface_data(7, connector.COL_THICKNESS) == "0.0000"
    connector.remove_surface(7)
    assert cells(connector) == {(6, "thickness")}
    assert value(connector, 6, "thickness") == pytest.approx(solved)


def test_links_of_a_deleted_row_go_and_the_user_is_told(connector, service, core):
    service.apply(FollowSpec(5, "radius", 3))
    service.apply(SolveSpec(2, "marginal_ray_height", 4.0))
    radius, gap = value(connector, 5), value(connector, 2, "thickness")
    connector.remove_surface(3)
    assert cells(connector) == set()
    assert value(connector, 4) == pytest.approx(radius)
    assert value(connector, 2, "thickness") == pytest.approx(gap)
    connector.toast_manager.notify.assert_called_with(
        "Links removed: surface 4 radius, surface 2 thickness",
        "info",
        sub_message="The values stay as they were. Ctrl+Z to undo",
    )
    connector.undo()
    assert cells(connector) == {(5, "radius"), (2, "thickness")}


def test_type_change_drops_a_link_it_cannot_keep(connector, service):
    service.apply(FollowSpec(4, "conic", 3))
    service.apply(FollowSpec(4, "radius", 3))
    connector.set_surface_type(4, "paraxial")
    assert cells(connector) == set()
    connector.undo()
    assert cells(connector) == {(4, "conic"), (4, "radius")}


# ----------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------


def test_every_kind_of_link_survives_saving_and_undo(connector, tmp_path):
    optic = CookeTriplet()
    optic.pickups.add(1, "surface_group.surfaces[i].geometry.radius", 2, scale=-1)
    optic.pickups.add(1, "conic", 3)
    optic.solves.add("chief_ray_angle", 5, 0.3)
    optic.solves.add("quick_focus")
    connector.load_optic_from_object(optic)
    expected = {(2, "radius"), (3, "conic"), (5, "radius"), (6, "thickness")}
    assert cells(connector) == expected

    path = str(tmp_path / "linked.json")
    connector.save_optic_to_file(path)
    connector.load_optic_from_file(path)
    assert cells(connector) == expected
    connector.set_surface_data(1, connector.COL_RADIUS, "23")
    assert value(connector, 2) == pytest.approx(-23)
    connector.add_surface(3)
    connector.undo()
    assert cells(connector) == expected
