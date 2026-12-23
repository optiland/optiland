"""Tests for saving, undoing and remapping GUI state through the connector."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from optiland_gui.optiland_connector import OptilandConnector
from tests.gui.test_calculation_jobs import wait_for

# A cold calculation worker imports optiland before its first job: 10-15 s
# measured on a slow laptop, against the 15 s default of wait_for.
WORKER_TIMEOUT = 60


class RowsSection:
    """A stand-in tolerancing section: a list of toleranced surface numbers."""

    name = "tolerancing"
    schema = 1

    def __init__(self):
        """Start empty."""
        self.surfaces = []
        self.restored = 0

    def capture(self):
        """Return the rows."""
        return {"surfaces": list(self.surfaces)}

    def restore(self, data):
        """Replace the rows."""
        self.surfaces = [] if data is None else [int(s) for s in data["surfaces"]]
        self.restored += 1

    def remap_surfaces(self, mapping):
        """Follow surfaces."""
        kept = [mapping.get(s, s) for s in self.surfaces]
        removed = kept.count(None)
        self.surfaces = [s for s in kept if s is not None]
        return [f"{removed} tolerances"] if removed else []


@pytest.fixture
def connector(qapp, minimal_optic):
    connector = OptilandConnector()
    connector.gui_state.register(RowsSection())
    connector.load_optic_from_object(minimal_optic)
    connector.set_modified(False)
    yield connector
    for lane in (connector.calculation_jobs, connector.tolerancing_lane):
        lane.shutdown()
    wait_for(qapp, lambda: connector.calculation_jobs._process is None)


def rows(connector):
    return connector.gui_state._sections["tolerancing"]


def tolerance(connector, *surfaces):
    with connector.gui_state_edit("tolerance"):
        rows(connector).surfaces = list(surfaces)


def setup_both(connector):
    tolerance(connector, 1, 2)
    connector.add_optimization_variable({"surface_number": 2, "type": "radius"})
    connector.add_optimization_operand(
        {"type": "f2", "target": 50.0, "weight": 1.0, "input_data": {}}
    )


def write(path, connector, gui):
    data = connector._capture_optic_state()
    if gui is not None:
        data["gui"] = gui
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def test_save_and_load_round_trip(connector, tmp_path):
    setup_both(connector)
    saved = connector.gui_state.capture()
    path = str(tmp_path / "lens.json")
    connector.save_optic_to_file(path)

    connector.new_system()
    assert rows(connector).surfaces == []
    assert connector.get_optimization_variables() == []
    connector.load_optic_from_file(path)

    assert connector.gui_state.capture() == saved
    assert not connector.is_modified()


def test_lens_saved_without_gui_resets_silently(connector, tmp_path):
    path = write(tmp_path / "plain.json", connector, None)
    setup_both(connector)
    connector.toast_manager = MagicMock()

    connector.load_optic_from_file(path)

    assert rows(connector).surfaces == []
    assert connector.get_optimization_operands() == []
    assert [c.args[1] for c in connector.toast_manager.notify.call_args_list] == [
        "info"
    ]


@pytest.mark.parametrize(
    ("gui", "text", "variables"),
    [
        ({"schema": 99}, "newer version", 0),
        (
            {
                "schema": 1,
                "tolerancing": {"schema": 1, "surfaces": "x"},
                "optimization": {
                    "schema": 1,
                    "variables": [{"surface_number": 1, "type": "radius"}],
                    "operands": [],
                },
            },
            "tolerancing",
            1,
        ),
    ],
)
def test_bad_gui_state_warns_and_loads_the_lens(
    connector, tmp_path, gui, text, variables
):
    path = write(tmp_path / "bad.json", connector, gui)
    connector.toast_manager = MagicMock()

    connector.load_optic_from_file(path)

    messages = [c.args[0] for c in connector.toast_manager.notify.call_args_list]
    assert any(text in message for message in messages)
    assert any("Opened" in message for message in messages)
    assert len(connector.get_optimization_variables()) == variables


def test_background_load_carries_gui_state(qapp, connector, tmp_path):
    setup_both(connector)
    path = str(tmp_path / "lens.json")
    connector.save_optic_to_file(path)
    connector.new_system()

    connector.file_operations.request_load(path)
    wait_for(qapp, lambda: not connector.file_operations.busy, WORKER_TIMEOUT)

    assert rows(connector).surfaces == [1, 2]
    assert len(connector.get_optimization_variables()) == 1


def test_gui_edit_is_one_undo_step_and_keeps_calculations_valid(connector):
    token = connector.document_state.token
    edit_token = connector.document_state.edit_token
    changes = []
    connector.document_state.committed.connect(changes.append)
    optic = connector.get_optic()

    tolerance(connector, 1)
    with connector.gui_state_edit("nothing"):
        pass

    assert len(connector._undo_redo_manager._undo_stack) == 1
    assert connector.document_state.token == token
    assert connector.document_state.edit_token != edit_token
    assert connector.is_modified()
    assert [set(c.categories) for c in changes] == [{"gui"}]

    connector.undo()
    assert rows(connector).surfaces == []
    assert connector.get_optic() is optic
    assert connector.document_state.token == token
    connector.redo()
    assert rows(connector).surfaces == [1]
    assert connector.get_optic() is optic


def test_failed_edit_is_rolled_back(connector):
    with (
        pytest.raises(RuntimeError),
        connector.gui_state_edit("broken"),
    ):
        rows(connector).surfaces = [1]
        raise RuntimeError

    assert rows(connector).surfaces == []
    assert not connector._undo_redo_manager.can_undo()


def test_interactive_undo_of_a_gui_edit_needs_no_worker(connector):
    tolerance(connector, 1)
    finished = []
    connector.history.finished.connect(lambda status, _: finished.append(status))

    assert connector.request_undo() is None

    assert finished == ["succeeded"]
    assert rows(connector).surfaces == []
    assert not connector.history.busy


def test_interactive_undo_of_a_lens_edit_restores_both(qapp, connector):
    tolerance(connector, 2)
    connector.add_surface(1)
    assert rows(connector).surfaces == [3]

    assert connector.request_undo() is not None
    wait_for(qapp, lambda: not connector.history.busy, WORKER_TIMEOUT)

    assert connector.get_surface_count() == 4
    assert rows(connector).surfaces == [2]


def test_legacy_plain_optic_state_leaves_gui_state_alone(connector):
    tolerance(connector, 1)
    connector._undo_redo_manager.clear_stacks()
    state = connector._capture_optic_state()
    connector._undo_redo_manager._undo_stack.append(state)

    connector.undo()

    assert rows(connector).surfaces == [1]


def test_insert_shifts_surfaces_and_one_undo_restores(connector):
    setup_both(connector)
    remaps = []
    connector.surfacesRemapped.connect(remaps.append)

    connector.add_surface(1)

    assert remaps == [{1: 2, 2: 3, 3: 4}]
    assert rows(connector).surfaces == [2, 3]
    assert connector.get_optimization_variables()[0]["surface_number"] == 3
    connector.undo()
    assert rows(connector).surfaces == [1, 2]
    assert connector.get_optimization_variables()[0]["surface_number"] == 2


def test_delete_drops_rows_with_a_toast_and_undo_restores(connector):
    setup_both(connector)
    connector.add_optimization_operand(
        {"type": "AOI", "input_data_str": '{"surface_number": 2}'}
    )
    connector.toast_manager = MagicMock()

    connector.remove_surface(2)

    assert rows(connector).surfaces == [1]
    assert connector.get_optimization_variables() == []
    assert [o["type"] for o in connector.get_optimization_operands()] == ["f2"]
    connector.toast_manager.notify.assert_called_once()
    text = connector.toast_manager.notify.call_args.args[0]
    assert "1 tolerances removed with S2" in text
    assert "1 optimization variable removed with S2" in text

    connector.undo()
    assert rows(connector).surfaces == [1, 2]
    assert len(connector.get_optimization_variables()) == 1
    assert len(connector.get_optimization_operands()) == 2


def test_panel_follows_restored_definitions_and_optimizer(connector, tmp_path):
    from optiland_gui.optimization_panel import OptimizationPanel

    panel = OptimizationPanel(connector)
    panel.optimizer_form.cmbAlgorithm.setCurrentIndex(2)
    panel.optimizer_form.param_widgets["maxiter"].setValue(17)
    setup_both(connector)
    path = str(tmp_path / "lens.json")
    connector.save_optic_to_file(path)
    connector.new_system()
    assert panel.optimizer_form.cmbAlgorithm.currentIndex() == 1
    assert panel.tblOperands.rowCount() == 0

    connector.load_optic_from_file(path)

    assert panel.optimizer_form.cmbAlgorithm.currentIndex() == 2
    assert panel.optimizer_form.settings()["maxiter"] == 17
    assert panel.tblVariables.rowCount() == 1
    assert panel.tblOperands.rowCount() == 1

    # The algorithm is a preference: undo leaves the current choice alone.
    connector.add_optimization_variable({"surface_number": 1, "type": "radius"})
    panel.optimizer_form.cmbAlgorithm.setCurrentIndex(3)
    connector.undo()
    assert panel.optimizer_form.cmbAlgorithm.currentIndex() == 3
    assert panel.tblVariables.rowCount() == 1
    panel.deleteLater()


@pytest.mark.parametrize("edit", ["add_surface", "remove_surface"])
def test_surface_remap_keeps_the_optimizer_choice(connector, edit):
    from optiland_gui.optimization_panel import OptimizationPanel

    panel = OptimizationPanel(connector)
    connector.add_optimization_variable({"surface_number": 2, "type": "radius"})
    panel.optimizer_form.cmbAlgorithm.setCurrentIndex(2)
    panel.optimizer_form.param_widgets["maxiter"].setValue(17)

    getattr(connector, edit)(1)

    assert panel.optimizer_form.cmbAlgorithm.currentIndex() == 2
    assert panel.optimizer_form.settings()["maxiter"] == 17
    panel.deleteLater()


def test_tuple_variable_arguments_survive_save_and_load(connector, tmp_path):
    connector.add_optimization_variable(
        {"surface_number": 1, "type": "forbes_q2d_coeff", "coeff_tuple": ("a", 1, 2)}
    )
    path = str(tmp_path / "lens.json")
    connector.save_optic_to_file(path)

    connector.load_optic_from_file(path)

    variable = connector.get_optimization_variables()[0]
    assert variable["coeff_tuple"] == ("a", 1, 2)


def test_same_state_compares_grad_tracking_tensors():
    torch = pytest.importorskip("torch")
    from optiland_gui.services.history_service import same_state

    first = torch.tensor([1.0, float("nan")], requires_grad=True)

    assert same_state({"radius": first}, {"radius": first.clone()})
    assert not same_state(first, torch.tensor([2.0, float("nan")]))
