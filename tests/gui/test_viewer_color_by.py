"""Tests for Viewer Color by: Field / Wavelength and Viewer preferences."""

from __future__ import annotations

from threading import Event

import pytest

from optiland.samples.objectives import CookeTriplet
from optiland.visualization.system.rays import Rays2D
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.services.job_records import OpticSnapshot
from optiland_gui.services.layout_rays import trace_layout_rays, wavelength_to_srgb
from optiland_gui.services.layout_tasks import prepare_2d
from optiland_gui.services.preferences import preferences, registered_prefs
from optiland_gui.viewer_panel import MatplotlibViewer
from optiland_gui.viewer_prefs import (
    PREF_DISTRIBUTION,
    PREF_HIGHLIGHT_CHIEF,
    PREF_NUM_RAYS,
    PREF_QUALITY_3D,
    PREF_RAY_COLOR_MODE,
    PREF_SHOW_CHIEF,
)


def test_wavelength_to_srgb_visible_uv_ir() -> None:
    rgb_green, ls_green = wavelength_to_srgb(0.550)
    assert ls_green == "-"
    assert rgb_green[1] > rgb_green[0] and rgb_green[1] > rgb_green[2]

    rgb_380, ls_380 = wavelength_to_srgb(0.380)
    rgb_uv, ls_uv = wavelength_to_srgb(0.248)
    assert ls_380 == "-"
    assert ls_uv == "--"
    assert rgb_uv == pytest.approx(rgb_380)
    assert rgb_uv[2] > 0 and rgb_uv[0] > 0 and rgb_uv[1] == 0.0

    rgb_780, ls_780 = wavelength_to_srgb(0.780)
    rgb_ir, ls_ir = wavelength_to_srgb(1.064)
    assert ls_780 == "-"
    assert ls_ir == "--"
    assert rgb_ir == pytest.approx(rgb_780)
    assert rgb_ir[0] > 0 and rgb_ir[1] == 0.0 and rgb_ir[2] == 0.0


def test_trace_layout_rays_field_vs_wavelength() -> None:
    optic = CookeTriplet()
    rays = Rays2D(optic)
    cancel = Event()

    field_paths = trace_layout_rays(
        rays, 3, "line_y", lambda *a, **k: None, cancel, color_mode="field"
    )
    assert field_paths
    assert all("color" not in p for p in field_paths)
    assert all(p["linestyle"] == "-" for p in field_paths)

    wl_paths = trace_layout_rays(
        rays, 3, "line_y", lambda *a, **k: None, cancel, color_mode="wavelength"
    )
    num_wls = len(optic.wavelengths.wavelengths)
    num_fields = len(optic.fields)
    assert len(wl_paths) == 3 * num_wls * num_fields
    assert all("color" in p for p in wl_paths)


def test_prepare_2d_wavelength_mode_passes_color_and_linestyle() -> None:
    optic = CookeTriplet()
    optic.add_wavelength(value=1.064, is_primary=False)
    snapshot = OpticSnapshot.capture(optic)
    data = prepare_2d(
        snapshot,
        {"num_rays": 3, "distribution": "line_y", "color_mode": "wavelength"},
        lambda *a, **k: None,
        Event(),
    )
    ray_prims = [p for p in data["primitives"] if p["role"] == "ray"]
    assert ray_prims
    assert any(p["linestyle"] == "--" for p in ray_prims)
    assert any(p["linestyle"] == "-" for p in ray_prims)
    assert all("color" in p for p in ray_prims)


def test_viewer_prefs_registered_and_synced(qapp) -> None:
    by_key = {p.key: p for p in registered_prefs()}
    for pref in (
        PREF_RAY_COLOR_MODE,
        PREF_NUM_RAYS,
        PREF_DISTRIBUTION,
        PREF_SHOW_CHIEF,
        PREF_HIGHLIGHT_CHIEF,
        PREF_QUALITY_3D,
    ):
        assert pref.key in by_key
        assert by_key[pref.key].section == "Viewer"

    prefs = preferences()
    orig_mode = prefs.get(PREF_RAY_COLOR_MODE.key)
    orig_num = prefs.get(PREF_NUM_RAYS.key)
    orig_chief = prefs.get(PREF_HIGHLIGHT_CHIEF.key)
    try:
        prefs.set(PREF_RAY_COLOR_MODE.key, "wavelength")
        prefs.set(PREF_NUM_RAYS.key, 5)
        prefs.set(PREF_HIGHLIGHT_CHIEF.key, False)

        connector = OptilandConnector()
        viewer = MatplotlibViewer(connector)

        assert viewer.color_by_combo.currentData() == "wavelength"
        assert viewer.num_rays_spinbox.value() == 5
        assert viewer.chief_ray_checkbox.isChecked() is False
        assert viewer._layout_parameters()["color_mode"] == "wavelength"

        prefs.set(PREF_RAY_COLOR_MODE.key, "field")
        assert viewer.color_by_combo.currentData() == "field"
        assert viewer._layout_parameters()["color_mode"] == "field"
    finally:
        viewer.deleteLater()
        prefs.set(PREF_RAY_COLOR_MODE.key, orig_mode)
        prefs.set(PREF_NUM_RAYS.key, orig_num)
        prefs.set(PREF_HIGHLIGHT_CHIEF.key, orig_chief)


def test_ray_settings_reach_an_open_viewer(qapp) -> None:
    prefs = preferences()
    connector = OptilandConnector()
    viewer = MatplotlibViewer(connector)
    plots = []
    viewer.plot_optic = lambda: plots.append(viewer._layout_parameters())
    try:
        prefs.set(PREF_DISTRIBUTION.key, "hexapolar")
        prefs.set(PREF_NUM_RAYS.key, 19)
        assert plots[-1]["distribution"] == "hexapolar" and plots[-1]["num_rays"] == 19
        count = len(plots)
        prefs.set(PREF_SHOW_CHIEF.key, True)
        assert viewer.show_chief_checkbox.isChecked() and len(plots) == count
        second = MatplotlibViewer(connector)
        assert second._layout_parameters()["num_rays"] == 19
        assert second.show_chief_checkbox.isChecked()
        second.deleteLater()
    finally:
        viewer.deleteLater()
        for pref in (PREF_DISTRIBUTION, PREF_NUM_RAYS, PREF_SHOW_CHIEF):
            prefs.reset(pref.key)
