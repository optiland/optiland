"""Text parsing and edit reporting of the analysis settings form."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from optiland.analysis import RayFan
from optiland_gui._analysis_params import pair_text_error, parse_param_text
from optiland_gui.widgets.analysis_settings_form import AnalysisSettingsForm


@pytest.fixture
def form(qapp):
    connector = SimpleNamespace(
        get_field_options=lambda: [("all", "all"), ("Field 1", "[(0.0, 0.5)]")],
        get_wavelength_options=lambda: [("all", "all"), ("primary", "primary")],
    )
    form = AnalysisSettingsForm(connector)
    form.show_analysis(RayFan, "Ray Fan")
    yield form
    form.deleteLater()


@pytest.mark.parametrize(
    ("name", "text", "value"),
    [
        ("field", " 0, 0.7 ", (0.0, 0.7)),
        ("field", "0", None),
        ("res", "128, 64", (128, 64)),
        ("res", "1.5, 2", None),
        ("max_freq", "80", 80),
        ("max_freq", "cutoff", "cutoff"),
        ("cross_section", "Cross-X, 12", ("cross-x", 12)),
        ("cross_section", "cross-x, a", "cross-x, a"),
        ("title", "  ", None),
        ("title", "text", "text"),
    ],
)
def test_parameter_text_is_parsed_by_name(name, text, value):
    assert parse_param_text(name, text) == value


def test_pair_errors_name_the_parameter():
    assert pair_text_error("field", "0, 1") is None
    assert pair_text_error("field", "0,") == (
        "Invalid 'field'. Expected 'x, y' format."
    )
    assert pair_text_error("pupil", "0, 2") == "'pupil' coord 2.0 outside [-1, 1]."
    assert pair_text_error("res", "128, 128") is None


def test_values_survive_a_round_trip_through_the_form(form):
    form.set_values({"num_points": 64, "fields": [[0.0, 0.5]], "unknown": 1})
    constructor_args, view_args = form.values()
    assert constructor_args["num_points"] == 64
    assert constructor_args["fields"] == [(0.0, 0.5)]
    assert "unknown" not in {**constructor_args, **view_args}


def test_each_change_is_reported_unless_the_form_is_blocked(form):
    edited = Mock()
    form.edited.connect(edited)
    form.inputs["num_points"].setValue(48)
    edited.assert_called_once_with()
    form.blockSignals(True)
    form.set_values({"num_points": 32})
    form.blockSignals(False)
    edited.assert_called_once_with()
    assert form.inputs["num_points"].value() == 32


def test_an_unknown_analysis_clears_the_form(form):
    form.show_analysis(None, "")
    assert form.inputs == {}
    assert form.values() == ({}, {})
