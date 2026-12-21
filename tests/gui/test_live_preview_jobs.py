"""The live preview draws the viewer's ray set, and only accepted iterates."""

from __future__ import annotations

import threading

import pytest

from optiland.optimization.optimizer.scipy import LeastSquares
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.services.job_records import OpticSnapshot
from optiland_gui.services.optimization_jobs import optimize


def _parameters(optimizer, kwargs, preview):
    return {
        "optimizer": optimizer,
        "optimizer_kwargs": kwargs,
        "variables": [
            {"surface_number": 1, "type": "thickness", "min_val": 1.0, "max_val": 15.0}
        ],
        "operands": [
            {
                "type": "total_track",
                "target": 53.0,
                "weight": 1.0,
                "input_data_str": "{}",
            }
        ],
        "operand_metadata": {},
        "preview": {"enabled": True, "frequency": 10_000, **preview},
    }


def _run(optic, optimizer, kwargs, preview):
    frames = []

    def progress(stage, details=None, **_kw):
        if details and "preview" in details:
            frames.append(details)

    optimize(
        OpticSnapshot.capture(optic),
        _parameters(optimizer, kwargs, preview),
        progress,
        threading.Event(),
    )
    return frames


def _ray_lines(scene):
    return [p for p in scene["primitives"] if p["role"] == "ray"]


@pytest.mark.parametrize("num_rays,distribution", [(3, "line_y"), (7, "line_y")])
def test_preview_uses_the_viewer_ray_settings(
    set_test_backend, minimal_optic, num_rays, distribution
):
    frames = _run(
        minimal_optic,
        "optiland_gui.services.optimization_jobs:DampedLeastSquares",
        {"maxiter": 30},
        {"num_rays": num_rays, "distribution": distribution},
    )
    assert frames
    expected = len(_ray_lines(frames[0]["preview"]))
    # One field, one wavelength: one path per ray.
    assert expected == num_rays
    assert all(len(_ray_lines(f["preview"])) == expected for f in frames)


def test_native_solver_previews_accepted_steps_only(set_test_backend, minimal_optic):
    frames = _run(
        minimal_optic,
        "optiland_gui.services.optimization_jobs:DampedLeastSquares",
        {"maxiter": 40},
        {"num_rays": 3, "distribution": "line_y"},
    )
    iterations = [f["iteration"] for f in frames]
    # The starting design, then at most one frame per accepted step.
    assert iterations[0] == 0
    assert iterations == sorted(set(iterations))


def test_trial_points_are_not_previewed(set_test_backend, minimal_optic):
    # SciPy's least squares has no accepted-step hook; a frame is drawn only when
    # an evaluation sets a new best merit, never on a worse line-search trial.
    frames = _run(
        minimal_optic,
        f"{LeastSquares.__module__}:{LeastSquares.__qualname__}",
        {"maxiter": 30},
        {"num_rays": 3, "distribution": "line_y"},
    )
    merits = [f["merit"] for f in frames[1:]]
    assert all(b < a for a, b in zip(merits, merits[1:], strict=False))
    assert all(m < frames[0]["merit"] for m in merits)


def test_frames_without_preview_enabled_carry_no_scene(set_test_backend, minimal_optic):
    params = _parameters(
        "optiland_gui.services.optimization_jobs:DampedLeastSquares",
        {"maxiter": 10},
        {},
    )
    params["preview"]["enabled"] = False
    seen = []
    optimize(
        OpticSnapshot.capture(minimal_optic),
        params,
        lambda stage, details=None, **_kw: seen.append(details or {}),
        threading.Event(),
    )
    assert not any("preview" in d for d in seen)


def test_service_sends_viewer_ray_settings(qapp, minimal_optic):
    connector = OptilandConnector()
    try:
        service = connector._optimization_service
        service.preview_options = {"enabled": True, "frequency": 4}
        assert service._preview_parameters() == {"enabled": True, "frequency": 4}
        service.layout_options_provider = lambda: {
            "num_rays": 9,
            "distribution": "hexapolar",
            "other": 1,
        }
        assert service._preview_parameters() == {
            "num_rays": 9,
            "distribution": "hexapolar",
            "enabled": True,
            "frequency": 4,
        }
        service.layout_options_provider = lambda: 1 / 0  # a broken provider
        assert service._preview_parameters()["frequency"] == 4
    finally:
        connector.calculation_jobs.shutdown()


def test_viewer_registers_its_ray_settings(qapp, minimal_optic):
    from optiland_gui.viewer_panel import MatplotlibViewer

    connector = OptilandConnector()
    try:
        viewer = MatplotlibViewer(connector)
        viewer.num_rays_spinbox.setValue(5)
        provider = connector._optimization_service.layout_options_provider
        assert provider() == {
            "num_rays": 5,
            "distribution": "line_y",
            "color_mode": "field",
        }
        viewer.dist_combo.setCurrentText("line_x")
        assert provider()["distribution"] == "line_x"
        viewer.deleteLater()
    finally:
        connector.calculation_jobs.shutdown()
