"""Preferences of the system viewer, shown in Settings under Viewer."""

from __future__ import annotations

from optiland_gui.services.preferences import Pref, register_pref

PREF_RAY_COLOR_MODE = Pref(
    "viewer/ray_color_mode",
    str,
    "field",
    "Ray color mode",
    "",
    "Viewer",
    choices=(("field", "Field"), ("wavelength", "Wavelength")),
)
PREF_NUM_RAYS = Pref(
    "viewer/num_rays",
    int,
    3,
    "Number of rays",
    "",
    "Viewer",
    minimum=1,
    maximum=101,
)
PREF_DISTRIBUTION = Pref(
    "viewer/distribution",
    str,
    "line_y",
    "Ray distribution",
    "",
    "Viewer",
    choices=(
        ("line_y", "Line in Y"),
        ("line_x", "Line in X"),
        ("hexapolar", "Hexapolar"),
        ("random", "Random"),
    ),
)
PREF_SHOW_CHIEF = Pref(
    "viewer/show_chief_ray",
    bool,
    False,
    "Show chief ray",
    "",
    "Viewer",
    description="Draw the ray through the pupil center of each field in 2D.",
)
PREF_HIGHLIGHT_CHIEF = Pref(
    "viewer/highlight_chief_ray",
    bool,
    True,
    "Highlight chief ray",
    "",
    "Viewer",
    enabled_by=PREF_SHOW_CHIEF.key,
)
PREF_QUALITY_3D = Pref(
    "viewer/quality_3d",
    str,
    "medium",
    "3D quality",
    "",
    "Viewer",
    choices=(("low", "Low"), ("medium", "Medium"), ("high", "High")),
)


def _register_viewer_prefs() -> None:
    """Register Viewer preferences into the global registry."""
    for pref in (
        PREF_RAY_COLOR_MODE,
        PREF_NUM_RAYS,
        PREF_DISTRIBUTION,
        PREF_SHOW_CHIEF,
        PREF_HIGHLIGHT_CHIEF,
        PREF_QUALITY_3D,
    ):
        register_pref(pref)


_register_viewer_prefs()
