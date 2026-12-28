"""Ray aiming switch and live status of the Aperture page."""

from __future__ import annotations

import json
import threading
import warnings

import pytest

from optiland.samples.objectives import CookeTriplet, ReverseTelephoto
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.services import _aiming_report
from optiland_gui.services.aiming_status import (
    CHECKING_TEXT,
    UNAVAILABLE_TEXT,
    status_text,
)
from optiland_gui.services.job_records import JobResult, OpticSnapshot
from optiland_gui.system_properties_panel import SystemPropertiesPanel

MISS = {
    "state": "unaimed",
    "good": False,
    "miss": 0.75,
    "lost": 0,
    "field": 3,
}


@pytest.fixture
def panel(qapp):
    connector = OptilandConnector()
    connector.load_optic_from_object(CookeTriplet())
    widget = SystemPropertiesPanel(connector)
    widget.load_properties()
    yield widget.apertureEditor.rayAiming, connector
    widget.deleteLater()
    connector.calculation_jobs.shutdown()
    connector.deleteLater()


def config(connector):
    return connector.get_optic().ray_tracer.ray_aiming_config


def test_switch_is_one_undo_step_and_is_saved(panel, tmp_path):
    section, connector = panel
    assert not section.chkAiming.isChecked()
    depth = len(connector.document.undo_stack._undo_stack)

    section.chkAiming.setChecked(True)

    assert config(connector)["mode"] == "robust"
    assert len(connector.document.undo_stack._undo_stack) == depth + 1
    path = tmp_path / "lens.json"
    connector.save_optic_to_file(str(path))
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["ray_tracer"]["ray_aiming_config"]["mode"] == "robust"

    connector.undo()
    assert config(connector)["mode"] == "paraxial"
    assert not section.chkAiming.isChecked()


def test_iterative_shows_on_and_is_unchanged_until_touched(panel):
    section, connector = panel
    optic = CookeTriplet()
    optic.ray_tracer.set_aiming("iterative")
    connector.load_optic_from_object(optic)

    assert section.chkAiming.isChecked()
    assert not section.lblLegacy.isHidden()
    assert section.lblLegacy.text() == "legacy iterative mode"
    section.apply_advanced()
    assert config(connector)["mode"] == "iterative"

    section.chkAiming.setChecked(False)
    assert config(connector)["mode"] == "paraxial"
    assert section.lblLegacy.isHidden()


def test_lens_at_startup_starts_on(qapp):
    assert config(OptilandConnector())["mode"] == "robust"


def test_new_lens_starts_on_and_opened_file_keeps_its_setting(panel, tmp_path):
    section, connector = panel
    path = tmp_path / "lens.json"
    connector.save_optic_to_file(str(path))

    connector.new_system()
    assert config(connector)["mode"] == "robust"
    assert section.chkAiming.isChecked()

    connector.load_optic_from_file(str(path))
    assert config(connector)["mode"] == "paraxial"
    assert not section.chkAiming.isChecked()


def test_a_precise_tolerance_is_not_rounded(panel):
    section, connector = panel
    connector.get_optic().ray_tracer.set_aiming("robust", tol=1.23456789e-5)
    section.load()
    section.apply_advanced()
    assert config(connector)["tol"] == 1.23456789e-5


def test_tolerance_and_iteration_limit(panel):
    section, connector = panel
    assert section.advanced.isHidden()
    section.btnAdvanced.setChecked(True)
    assert not section.advanced.isHidden()
    assert section.edtTolerance.text() == ""
    assert section.edtTolerance.placeholderText() == "relative"

    section.edtTolerance.setText("1e-4")
    section.spnIterations.setValue(25)
    section.apply_advanced()
    assert config(connector)["tol"] == 1e-4
    assert config(connector)["max_iter"] == 25

    section.edtTolerance.setText("-1")
    section.apply_advanced()
    assert section.edtTolerance.property("invalid")
    assert config(connector)["tol"] == 1e-4

    section.edtTolerance.setText("")
    section.apply_advanced()
    assert config(connector)["tol"] == 1e-6


@pytest.mark.parametrize(
    ("status", "text"),
    [
        (
            {"state": "traced", "lost": 0, "total": 381, "field": 1},
            "Stop filled. No rays lost.",
        ),
        (
            {"state": "traced", "lost": 11, "total": 635, "field": 3},
            "Stop filled. 11 of 635 rays cannot reach the stop (field 3).",
        ),
        (MISS, "Paraxial aiming misses the stop by 75% at field 3."),
        (
            {**MISS, "miss": 0.1, "lost": 2},
            "Paraxial aiming loses rays before the stop at field 3.",
        ),
        ({"state": "unavailable"}, UNAVAILABLE_TEXT),
    ],
)
def test_status_texts(status, text):
    assert status_text(status) == text


def test_turn_on_button(panel):
    section, connector = panel
    section.show_status(MISS)
    assert not section.btnTurnOn.isHidden()

    section.btnTurnOn.click()

    assert config(connector)["mode"] == "robust"
    assert section.lblStatus.text() == CHECKING_TEXT
    assert section.btnTurnOn.isHidden()


def test_stale_result_is_dropped(panel):
    section, connector = panel
    service = section.status_service
    service._submit()
    old = service._request
    section.chkAiming.setChecked(True)

    service._on_finished(JobResult(old, "succeeded", MISS))

    assert section.lblStatus.text() == CHECKING_TEXT
    service._submit()
    service._on_finished(JobResult(service._request, "succeeded", MISS))
    assert section.lblStatus.text() == status_text(MISS)


@pytest.mark.parametrize("mode", ["paraxial", "iterative", "robust"])
def test_worker_status_of_a_good_lens(mode):
    optic = CookeTriplet()
    optic.ray_tracer.set_aiming(mode)

    status = _aiming_report.prepare_aiming_status(
        OpticSnapshot.capture(optic), {}, None, threading.Event()
    )

    if mode == "paraxial":
        assert status["state"] == "unaimed"
        assert status["good"]
    else:
        assert status["lost"] == 0
        assert status["total"] == 127 * len(optic.fields.get_field_coords())


def test_worker_counts_lost_rays():
    class Aimer:
        class last_report:  # noqa: N801
            num_rays = 127
            num_converged = 120

    optic = CookeTriplet()
    optic.ray_tracer.set_aiming("robust")

    def trace(*args):
        warnings.warn("lost", stacklevel=1)
        optic.ray_tracer.ray_generator.aimer = Aimer()
        raise ValueError("no ray")

    optic.trace = trace

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        status = _aiming_report.aiming_status(optic)

    assert status == {"state": "traced", "lost": 21, "total": 381, "field": 1}


def test_worker_status_of_a_lens_that_cannot_be_evaluated():
    optic = ReverseTelephoto()
    optic.ray_tracer.set_aiming("robust")
    optic.surfaces.surfaces[optic.surfaces.stop_index].is_stop = False

    assert _aiming_report.aiming_status(optic) == {"state": "unavailable"}
