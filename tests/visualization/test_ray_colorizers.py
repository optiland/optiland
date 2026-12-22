"""Tests for coloring rays by field, wavelength and transmitted intensity."""

from __future__ import annotations

import warnings
from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import pytest
from matplotlib.colors import to_rgba

from optiland.coatings import SimpleCoating
from optiland.colorimetry.core import wavelength_to_srgb
from optiland.physical_apertures import RadialAperture
from optiland.samples.objectives import CookeTriplet
from optiland.samples.simple import CementedAchromat
from optiland.visualization.coloring import (
    ColorScale,
    FieldRayColorizer,
    IntensityRayColorizer,
    WavelengthRayColorizer,
)
from optiland.visualization.system import OpticViewer3D
from optiland.visualization.themes import get_active_theme, theme_context

matplotlib.use("Agg")

VIRIDIS = matplotlib.colormaps["viridis"]
GREY = to_rgba("0.5")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _draw(optic, **kwargs):
    """Draw in 2D; return the figure and the color of each ray, in drawing order."""
    fig, ax = optic.draw(show=False, show_apertures=False, **kwargs)
    rays = [line for line in ax.lines if not line.get_label().startswith("Surface")]
    return fig, [to_rgba(line.get_color()) for line in rays]


def _draw_3d(optic, **kwargs):
    """Draw in 3D; return the opaque actor colors and the number of scalar bars."""
    viewer = OpticViewer3D(optic)
    with patch.object(viewer.iren, "Start"), patch.object(viewer.ren_win, "Render"):
        viewer.view(num_rays=6, **kwargs)
    renderer = viewer.ren_win.GetRenderers().GetFirstRenderer()
    actors = renderer.GetActors()
    actors.InitTraversal()
    found = [actors.GetNextActor() for _ in range(actors.GetNumberOfItems())]
    colors = {
        tuple(round(c, 4) for c in actor.GetProperty().GetColor())
        for actor in found
        if actor.GetProperty().GetOpacity() == 1.0
    }
    return colors, renderer.GetActors2D().GetNumberOfItems()


def _rounded(color):
    return tuple(round(c, 4) for c in to_rgba(color)[:3])


def _cycle(index):
    return to_rgba(get_active_theme().parameters["ray_cycle"][index])


def _coated_achromat():
    """An achromat whose first surface transmits 40%.

    The glass absorbs less than 0.1% on top, which stays within the same step of
    a 256-color map.
    """
    optic = CementedAchromat()
    optic.surfaces[1].interaction_model.coating = SimpleCoating(0.4, 0.6)
    return optic


class TestFieldRayColorizer:
    @pytest.mark.parametrize("theme", ["light", "dark"])
    def test_matches_default_colors_with_several_fields(self, set_test_backend, theme):
        with theme_context(theme):
            _, default = _draw(CookeTriplet(), wavelengths="all", reference="chief")
            fig, colors = _draw(
                CookeTriplet(),
                wavelengths="all",
                reference="chief",
                ray_colorizer=FieldRayColorizer(),
            )
        assert len(set(colors)) == 3
        assert colors == default
        assert len(fig.axes) == 1  # no colorbar

    def test_single_field_has_one_color(self, set_test_backend):
        kwargs = {"fields": [(0, 0)], "wavelengths": "all"}
        _, default = _draw(CementedAchromat(), **kwargs)
        _, colors = _draw(
            CementedAchromat(), ray_colorizer=FieldRayColorizer(), **kwargs
        )
        assert len(set(default)) == 3  # the default colors by wavelength here
        assert set(colors) == {_cycle(0)}

    def test_3d(self, set_test_backend):
        colors, bars = _draw_3d(CookeTriplet(), ray_colorizer=FieldRayColorizer())
        assert {_rounded(_cycle(i)) for i in range(3)} <= colors
        assert bars == 0


class TestWavelengthRayColorizer:
    WAVELENGTHS = (0.48613270, 0.58756180, 0.65627250)  # CementedAchromat

    def test_true_color(self, set_test_backend):
        fig, colors = _draw(
            CementedAchromat(),
            wavelengths="all",
            num_rays=3,
            ray_colorizer=WavelengthRayColorizer(),
        )
        per_field = [
            to_rgba(wavelength_to_srgb(w)) for w in self.WAVELENGTHS for _ in range(3)
        ]
        assert colors == per_field * 3
        assert len(fig.axes) == 1  # no colorbar

    def test_cycle_colors(self, set_test_backend):
        _, colors = _draw(
            CementedAchromat(),
            wavelengths="all",
            num_rays=3,
            ray_colorizer=WavelengthRayColorizer(true_color=False),
        )
        assert colors == [_cycle(i) for i in range(3) for _ in range(3)] * 3

    def test_3d(self, set_test_backend):
        colors, bars = _draw_3d(
            CementedAchromat(),
            wavelengths="all",
            ray_colorizer=WavelengthRayColorizer(),
        )
        assert {_rounded(wavelength_to_srgb(w)) for w in self.WAVELENGTHS} <= colors
        assert bars == 0

    def test_invisible_wavelengths_are_grey_and_warn_once_per_draw(
        self, set_test_backend
    ):
        colorizer = WavelengthRayColorizer()
        for _ in range(2):  # the second drawing must warn again
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _, colors = _draw(
                    CementedAchromat(),
                    wavelengths=[0.5875618, 0.9, 1.1],
                    ray_colorizer=colorizer,
                )
            messages = [str(w.message) for w in caught if w.category is UserWarning]
            assert len([m for m in messages if "drawn in grey" in m]) == 1
            assert set(colors) == {to_rgba(wavelength_to_srgb(0.5875618)), GREY}

    def test_cycle_colors_do_not_warn_for_invisible_wavelengths(self, set_test_backend):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*drawn in grey")
            _, colors = _draw(
                CementedAchromat(),
                wavelengths=[1.1],
                ray_colorizer=WavelengthRayColorizer(true_color=False),
            )
        assert set(colors) == {_cycle(0)}


class TestIntensityRayColorizer:
    def test_partially_reflecting_coating(self, set_test_backend):
        colorizer = IntensityRayColorizer()
        _, bare = _draw(CementedAchromat(), ray_colorizer=colorizer)
        fig, coated = _draw(_coated_achromat(), ray_colorizer=colorizer)

        assert fig.axes[-1].get_ylabel() == "Relative intensity"
        assert fig.axes[-1].get_ylim() == (0.0, 1.0)
        # Viridis runs from dark to bright, so its green channel orders the values.
        assert max(c[1] for c in coated) < min(c[1] for c in bare)
        assert set(coated) == {VIRIDIS(0.4)}

    def test_vignetted_rays_keep_the_default_color(self, set_test_backend):
        def clipped():
            optic = CookeTriplet()
            optic.surfaces[1].aperture = RadialAperture(r_max=5.0)
            return optic

        _, default = _draw(clipped(), num_rays=5)
        _, colors = _draw(clipped(), num_rays=5, ray_colorizer=IntensityRayColorizer())
        kept = [c == d for c, d in zip(colors, default, strict=True)]
        assert 0 < sum(kept) < len(kept)

    def test_user_scale(self, set_test_backend):
        scale = ColorScale(cmap="plasma", vmin=0.2, label="T")
        colorizer = IntensityRayColorizer(scale)
        fig, _ = _draw(_coated_achromat(), ray_colorizer=colorizer)
        assert colorizer.scale == ColorScale("plasma", 0.2, 1.0, label="T")
        assert fig.axes[-1].get_ylabel() == "T"
        assert scale.vmax is None  # the caller's scale is unchanged

    def test_log_scale_needs_a_positive_vmin(self, set_test_backend):
        assert IntensityRayColorizer(ColorScale(vmin=1e-3, log=True)).scale.vmax == 1.0
        with pytest.raises(ValueError, match="positive"):
            IntensityRayColorizer(ColorScale(log=True))

    def test_3d(self, set_test_backend):
        colors, bars = _draw_3d(
            _coated_achromat(), ray_colorizer=IntensityRayColorizer()
        )
        assert _rounded(VIRIDIS(0.4)) in colors
        assert bars == 1
