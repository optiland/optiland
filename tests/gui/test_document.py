"""Tests for the way services and panels edit the lens through Document."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from optiland.samples.objectives import CookeTriplet
from optiland_gui.optiland_connector import OptilandConnector


@pytest.fixture
def connector(qapp):
    """A connector with a clean, saved-looking Cooke triplet."""
    connector = OptilandConnector()
    connector.load_optic_from_object(CookeTriplet())
    connector.set_modified(False)
    yield connector
    connector.calculation_jobs.shutdown()


def _radius(connector):
    return float(connector.document.optic.surfaces[1].geometry.radius)


def test_commit_makes_one_undo_step_and_one_change_signal(connector):
    document = connector.document
    changed = MagicMock()
    connector.opticChanged.connect(changed)
    original = _radius(connector)
    token = document.state.token

    before = document.capture()
    document.optic.updater.set_radius(50.0, 1)
    document.optic.updater.update()
    document.commit(before, surface_indices=(1,))

    changed.assert_called_once_with()
    assert document.undo_stack.depth == 1
    assert connector.is_modified() and connector.edits_since_save() == 1
    assert document.state.token != token
    connector.undo()
    assert _radius(connector) == pytest.approx(original)
    connector.redo()
    assert _radius(connector) == pytest.approx(50.0)


def test_external_emit_counts_as_an_edit(connector):
    token = connector.document_state.token
    connector.opticChanged.emit()
    edited = connector.document_state.token
    assert edited.document_id == token.document_id
    assert edited.revision == token.revision + 1


def test_assigned_optic_counts_as_a_replacement(connector):
    token = connector.document_state.token
    connector._optic = CookeTriplet()
    connector.opticChanged.emit()
    assert connector.document_state.token.document_id != token.document_id
