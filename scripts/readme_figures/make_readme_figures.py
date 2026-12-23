"""Regenerate the images shown in the project README.

Every figure is drawn with Optiland's own plotting code, once with a light and
once with a dark theme, and written to ``docs/images/readme/``. Run from the
repository root::

    python scripts/readme_figures/make_readme_figures.py

Pass figure names (e.g. ``layout psf``) to regenerate only those.
"""

from __future__ import annotations

import sys
import tempfile
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import vtk
from cycler import cycler
from matplotlib.colors import to_rgba
from PIL import Image, ImageDraw

from optiland.iso10110 import DrawingSpec, ElementDrawing
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem, minimize
from optiland.physical_apertures import RadialAperture
from optiland.psf import FFTPSF
from optiland.samples.objectives import (
    CookeTriplet,
    DoubleGauss,
    ObjectiveUS008879901,
    ReverseTelephoto,
)
from optiland.visualization import OpticViewer3D
from optiland.visualization.coloring import (
    ComponentColorizer,
    RayColorizer,
    UniformColorizer,
)
from optiland.visualization.themes import Theme, register_theme, theme_context

if TYPE_CHECKING:
    from collections.abc import Callable

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "images" / "readme"
FIGSIZE = (8.0, 5.0)
DPI = 150  # 1200 x 750 px, shown at about half that width in the README
MAX_BYTES = 300_000

PALETTES = {
    "light": {
        "background": "#ffffff",
        "axis": "#424a53",
        "text": "#1f2328",
        "grid": "#d0d7de",
        "lens": "#d6e7f7",
        "edges": "#57728f",
        "ray_cycle": ["#1668c7", "#e8710a", "#1a8f4c", "#c9313d", "#7a4fd0"],
    },
    "dark": {
        "background": "#0d1117",
        "axis": "#9da7b3",
        "text": "#e6edf3",
        "grid": "#30363d",
        "lens": "#1d3349",
        "edges": "#8fb4d9",
        "ray_cycle": ["#4aa3ff", "#ffa94d", "#4fd18b", "#ff6b6b", "#b197fc"],
    },
}


def _register_themes() -> None:
    """Register the two README themes, named ``readme_<mode>``."""
    for mode, palette in PALETTES.items():
        name = f"readme_{mode}"
        register_theme(name, Theme(name, f"README figures, {mode}.", palette))


def _rc_params(mode: str) -> dict:
    """Matplotlib settings matching a README theme, for analysis plots.

    Args:
        mode: ``"light"`` or ``"dark"``.

    Returns:
        A dictionary suitable for ``matplotlib.rc_context``.
    """
    palette = PALETTES[mode]
    theme = Theme(mode, "", palette)
    params = {k: v for k, v in theme.parameters.items() if k in plt.rcParams}
    params["axes.prop_cycle"] = cycler(color=palette["ray_cycle"])
    params["font.size"] = 12
    return params


def _write_png(image: Image.Image, name: str, mode: str) -> None:
    """Write a palette-compressed PNG to the output directory.

    Args:
        image: RGBA image.
        name: Figure name.
        mode: ``"light"`` or ``"dark"``.
    """
    path = OUTPUT_DIR / f"{name}_{mode}.png"
    image.save(path, optimize=True)
    if path.stat().st_size > MAX_BYTES:
        image.quantize(colors=256, method=Image.Quantize.FASTOCTREE).save(
            path, optimize=True
        )
    print(f"{path.name}: {path.stat().st_size / 1024:.0f} kB")


def _save(fig: plt.Figure, name: str, mode: str) -> None:
    """Save a Matplotlib figure with a transparent background and close it.

    Args:
        fig: Figure to save.
        name: Figure name.
        mode: ``"light"`` or ``"dark"``.
    """
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "figure.png"
        fig.savefig(raw, dpi=DPI, transparent=True)
        with Image.open(raw) as image:
            _write_png(image.convert("RGBA"), name, mode)
    plt.close(fig)


class _ColorByField(RayColorizer):
    """Gives each field its own color from the theme's ray cycle."""

    def __init__(self, mode: str) -> None:
        self._cycle = PALETTES[mode]["ray_cycle"]

    def ray_colors(self, bundle, rays) -> np.ndarray:
        color = to_rgba(self._cycle[bundle.field_index % len(self._cycle)])
        return np.tile(color, (rays.num_rays, 1))


class _ColorByElement(ComponentColorizer):
    """Tints neighbouring lens elements differently so they can be told apart."""

    TINTS = ("#38bdf8", "#a78bfa", "#2dd4bf", "#f472b6")

    def color_for(self, ref):
        if ref.kind != "lens_element":
            return to_rgba("#94a3b8")
        return to_rgba(self.TINTS[(ref.surface_indices[0] // 2) % len(self.TINTS)])


def _span_image(lens: Optic) -> Optic:
    """Size the image surface so that it covers every field's rays.

    Without a physical aperture, the image plane is drawn as a small schematic
    marker that off-axis fields can miss.

    Args:
        lens: System to modify.

    Returns:
        The same system.
    """
    image = lens.surfaces[-1]
    radius = 0.0
    for field in lens.fields.get_field_coords():
        lens.trace(*field, lens.primary_wavelength, 6, "hexapolar")
        x = lens.surfaces.x[-1] - image.geometry.cs.x
        y = lens.surfaces.y[-1] - image.geometry.cs.y
        radius = max(radius, float(np.nanmax(np.hypot(x, y))))
    image.aperture = RadialAperture(r_max=1.05 * radius)
    return lens


def _mirror_fields(lens: Optic) -> Optic:
    """Add the negative of every off-axis field, for a symmetric drawing.

    Args:
        lens: System with fields along y.

    Returns:
        The same system.
    """
    for y in [f.y for f in lens.fields.fields if f.y > 0]:
        lens.fields.add(y=-y)
    return lens


def _draw_layout(
    lens: Optic,
    name: str,
    mode: str,
    num_rays: int,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    """Draw a 2D layout, rays colored by field, without axes.

    Args:
        lens: System to draw.
        name: Figure name.
        mode: ``"light"`` or ``"dark"``.
        num_rays: Rays per field.
        xlim: Horizontal limits in mm.
        ylim: Vertical limits in mm.
    """
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes((0.01, 0.01, 0.98, 0.98))
    with theme_context(f"readme_{mode}"):
        _span_image(lens).draw(
            num_rays=num_rays,
            ax=ax,
            xlim=xlim,
            ylim=ylim,
            ray_colorizer=_ColorByField(mode),
        )
    ax.set_axis_off()
    _save(fig, name, mode)


class _Viewer3D(OpticViewer3D):
    """3D viewer with a chosen camera angle, thick rays and glassy surfaces."""

    def __init__(
        self, optic: Optic, azimuth: float, elevation: float, opacity: float
    ) -> None:
        super().__init__(optic)
        self._azimuth = azimuth
        self._elevation = elevation
        self._opacity = opacity

    def _apply_camera(self, renderer, camera: str = "default") -> None:
        super()._apply_camera(renderer, "side")
        view = renderer.GetActiveCamera()
        view.Azimuth(self._azimuth)
        view.Elevation(self._elevation)
        view.OrthogonalizeViewUp()
        renderer.ResetCamera()

        actors = renderer.GetActors()
        actors.InitTraversal()
        for _ in range(actors.GetNumberOfItems()):
            actor = actors.GetNextActor()
            mapper = actor.GetMapper()
            mapper.Update()
            prop = actor.GetProperty()
            data = vtk.vtkPolyData.SafeDownCast(mapper.GetInput())
            if data.GetNumberOfPolys() or data.GetNumberOfStrips():
                prop.SetOpacity(self._opacity)
                prop.SetAmbient(0.35)
                prop.SetDiffuse(0.65)
            else:
                prop.SetLineWidth(3.0)
                prop.SetLighting(False)
        renderer.ResetCameraClippingRange()


def _fit(image: Image.Image, margin: int = 16) -> Image.Image:
    """Crop transparent borders and center the content on the README canvas.

    Args:
        image: RGBA render.
        margin: Smallest border to keep, in pixels.

    Returns:
        An RGBA image of the README size.
    """
    width, height = int(FIGSIZE[0] * DPI), int(FIGSIZE[1] * DPI)
    content = image.crop(image.getchannel("A").getbbox())
    scale = min(
        (width - 2 * margin) / content.width, (height - 2 * margin) / content.height
    )
    content = content.resize(
        (round(content.width * scale), round(content.height * scale)),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    canvas.paste(
        content, ((width - content.width) // 2, (height - content.height) // 2)
    )

    # VTK renders over transparent black, which leaves colors premultiplied by
    # alpha. Undo that, or translucent surfaces turn muddy on a light page.
    pixels = np.asarray(canvas, dtype=float)
    alpha = pixels[..., 3:] / 255.0
    pixels[..., :3] = np.clip(pixels[..., :3] / np.maximum(alpha, 1 / 255), 0, 255)
    return Image.fromarray(pixels.astype(np.uint8), "RGBA")


def _render_3d(
    lens: Optic,
    name: str,
    mode: str,
    azimuth: float,
    elevation: float,
    colorizer: ComponentColorizer,
    opacity: float,
    num_rays: int,
) -> None:
    """Render a system off-screen with VTK. No window is opened.

    Args:
        lens: System to render.
        name: Figure name.
        mode: ``"light"`` or ``"dark"``.
        azimuth: Camera azimuth from the side view, in degrees.
        elevation: Camera elevation, in degrees.
        colorizer: Colors of lenses and mirrors.
        opacity: Opacity of lenses and mirrors.
        num_rays: Rays per field, placed on the pupil rim.
    """
    viewer = _Viewer3D(_span_image(lens), azimuth, elevation, opacity)
    with tempfile.TemporaryDirectory() as tmp:
        raw = viewer.save_image(
            Path(tmp) / "render.png",
            figsize=(2400, 1500),
            transparent=True,
            num_rays=num_rays,
            distribution="ring",
            ray_colorizer=_ColorByField(mode),
            component_colorizer=colorizer,
            show_colorbar=False,
        )
        with Image.open(raw) as image:
            _write_png(_fit(image.convert("RGBA")), name, mode)


def layout(mode: str) -> None:
    """Multi-element objective with five fields.

    Args:
        mode: ``"light"`` or ``"dark"``.
    """
    lens = _mirror_fields(ObjectiveUS008879901())
    _draw_layout(lens, "layout", mode, 7, (-14, 90), (-25, 25))


def telephoto_3d(mode: str) -> None:
    """Reverse telephoto objective in 3D, each element tinted differently.

    Args:
        mode: ``"light"`` or ``"dark"``.
    """
    _render_3d(
        ReverseTelephoto(), "telephoto_3d", mode, 155, 15, _ColorByElement(), 0.4, 14
    )


def _three_mirror_telescope() -> Optic:
    """Off-axis three-mirror system with XY polynomial surfaces.

    Same prescription as the ``three_mirror_anastigmat`` gallery notebook.

    Returns:
        The telescope.
    """
    lens = Optic(name="TMA")
    lens.set_aperture(aperture_type="EPD", value=10)
    lens.fields.set_type("angle")
    for y in (0, 1.5, -1.5):
        lens.fields.add(y=y)
    lens.wavelengths.add(value=0.587, is_primary=True)
    lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)

    c1 = [
        [2.05790534e-05, -2.04095791e-05, 4.55045366e-05, 1.47183545e-05],
        [3.64010850e-08, -9.18266382e-06, 3.12457789e-07, -3.43010757e-08],
        [-1.18212287e-04, 2.97963986e-06, -1.31354947e-06, 7.34797747e-07],
        [-1.09979245e-06, 8.55358588e-07, -3.94583506e-07, -5.01115270e-08],
    ]
    c2 = [
        [-2.05802662e-05, 2.05376130e-05, -2.91883756e-05, 4.01274602e-05],
        [-2.94473576e-08, -1.63268440e-06, -5.35655902e-06, -1.50920309e-05],
        [4.87006021e-05, -1.70308923e-05, 2.12362562e-05, 1.51092539e-05],
        [-1.04657810e-05, -2.25376153e-05, -8.02314506e-06, 3.02373985e-06],
    ]
    c3 = [
        [2.05787912e-05, -2.05604065e-05, 2.54616632e-05, -3.62841214e-05],
        [6.24577550e-10, 1.09936457e-07, -2.69199040e-06, -1.05068667e-05],
        [-3.28005504e-05, 1.88336844e-05, -3.34058539e-05, 4.93261709e-06],
        [6.09659324e-07, -1.58589636e-06, -1.16163570e-05, -2.26243673e-05],
    ]
    mirrors = [
        (-99.9773, -20.0003, 2.35645e-06, -0.261801, 0.0, c1),
        (-100.019, 20.0003, -2.21455e-07, -0.174532, -11.5, c2),
        (-99.9774, -20.0003, 5.32063e-08, -0.0174547, -15.0, c3),
    ]
    for i, (radius, thickness, conic, rx, dy, coeffs) in enumerate(mirrors, 1):
        lens.surfaces.add(
            index=i,
            radius=radius,
            thickness=thickness,
            conic=conic,
            material="mirror",
            rx=rx,
            dy=dy,
            is_stop=i == 1,
            surface_type="polynomial",
            coefficients=np.array(coeffs),
        )
    lens.surfaces.add(index=4, dy=-19.3)
    return lens


def telescope(mode: str) -> None:
    """Off-axis freeform three-mirror telescope in 3D.

    Args:
        mode: ``"light"`` or ``"dark"``.
    """
    color = "#b9c8da" if mode == "dark" else "#6b7f99"
    _render_3d(
        _three_mirror_telescope(),
        "telescope",
        mode,
        125,
        18,
        UniformColorizer(color),
        0.8,
        16,
    )


def psf(mode: str) -> None:
    """On-axis diffraction PSF of a Cooke triplet, log scale, full bleed.

    Args:
        mode: ``"light"`` or ``"dark"``.
    """
    with plt.rc_context({"image.cmap": "inferno"}):
        analysis = FFTPSF(
            CookeTriplet(),
            field=(0, 0),
            wavelength=0.55,
            num_rays=256,
            grid_size=2048,
        )
        fig, ax = analysis.view(
            log=True, num_points=1024, threshold=0.001, figsize=FIGSIZE
        )
        for other in list(fig.axes):
            if other is not ax:
                other.remove()
        for text in list(fig.texts):
            text.remove()
        image = ax.images[0]
        image.set_clim(2e-5, image.get_array().max())
        half = 0.75 * image.get_extent()[1]
        ax.set(title="", xlim=(-half, half), ylim=(-half / 1.6, half / 1.6))
        ax.set_facecolor("black")
        ax.set_axis_off()
        ax.set_position((0, 0, 1, 1))
        _save(fig, "psf", mode)


def through_focus(mode: str) -> None:
    """Through-focus spot diagrams of a Cooke triplet.

    Args:
        mode: ``"light"`` or ``"dark"``.
    """
    from optiland.analysis.through_focus_spot_diagram import ThroughFocusSpotDiagram

    with plt.rc_context(_rc_params(mode)):
        lens = CookeTriplet()
        analysis = ThroughFocusSpotDiagram(lens, delta_focus=0.2, num_steps=5)
        fig = plt.figure(figsize=FIGSIZE)
        analysis.view(fig_to_plot_on=fig, show=False)

        grid = np.array(fig.get_axes()).reshape(len(analysis.fields), -1)
        for ax in grid.flat:
            ax.set(title="", xlabel="", ylabel="", xticklabels=[], yticklabels=[])
            ax.tick_params(length=0)
        offsets = (np.arange(grid.shape[1]) - grid.shape[1] // 2) * 0.2
        for ax, offset in zip(grid[0], offsets, strict=True):
            ax.set_title(f"{offset:+.1f} mm" if offset else "focus", fontsize=12)
        for ax, field in zip(grid[:, 0], lens.fields.fields, strict=True):
            ax.set_ylabel(f"{field.y:g}°", fontsize=12)

        handles = grid[0, 0].collections
        labels = [f"{w.value * 1000:.0f} nm" for w in lens.wavelengths]
        for legend in list(fig.legends):
            legend.remove()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        _save(fig, "through_focus", mode)


def _crop_to_cross_section(page: Image.Image) -> Image.Image:
    """Cut a drawing sheet down to the dimensioned cross-section.

    Args:
        page: RGB rendering of the sheet.

    Returns:
        The cross-section and its dimensions, tightly cropped.
    """
    width, height = page.size
    # The cross-section sits in the middle of the upper part of the sheet,
    # clear of the focal length note and the footnote in the left margin.
    region = page.crop(
        (int(0.3 * width), int(0.07 * height), int(0.75 * width), int(0.455 * height))
    )
    ink = Image.fromarray(np.uint8(255 - np.asarray(region.convert("L"))))
    return region.crop(ink.point(lambda v: 255 if v > 15 else 0).getbbox())


def _clear_labels(figure: plt.Figure) -> None:
    """Move the effective-aperture labels off the optical axis.

    The renderer writes them at axis height, where the axis line and its caption
    run through them. They sit just as well lower down on their brackets.

    Args:
        figure: Rendered drawing sheet, modified in place.
    """
    ax = figure.axes[0]
    for text in ax.texts:
        if text.get_text().startswith("Øₑ"):
            x, y = text.get_position()
            text.set_position((x, y - 7.0))
            text.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 0.5})


def iso10110(mode: str) -> None:
    """ISO 10110 fabrication drawing of a Double Gauss element, zoomed.

    The drawing is made for white paper; the dark variant inverts lightness and
    keeps hue.

    Args:
        mode: ``"light"`` or ``"dark"``.
    """
    spec = DrawingSpec(DoubleGauss(), project_name="Double Gauss objective")
    index = 3
    element = spec.elements[index]
    for surface in element.surface_indices:
        spec.set_surface(
            surface, irregularity=0.5, centration=1.0, imperfections="2x0.04"
        )
    drawing = ElementDrawing(
        element, spec, element_index=index, orientation="landscape"
    )

    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "drawing.png"
        figure = drawing._mpl_figure()
        _clear_labels(figure)
        figure.savefig(raw, dpi=500, facecolor="white")
        plt.close(figure)
        with Image.open(raw) as image:
            content = _crop_to_cross_section(image.convert("RGB"))

    width, height = int(FIGSIZE[0] * DPI), int(FIGSIZE[1] * DPI)
    content.thumbnail((width - 60, height - 60), Image.Resampling.LANCZOS)
    sheet = Image.new("RGB", (width, height), "white")
    sheet.paste(content, ((width - content.width) // 2, (height - content.height) // 2))

    if mode == "dark":
        rgb = np.asarray(sheet, dtype=float)
        inverted = rgb + 255 - rgb.max(-1, keepdims=True) - rgb.min(-1, keepdims=True)
        paper, pen = (
            np.array(to_rgba(PALETTES[mode][key])[:3]) * 255
            for key in ("background", "text")
        )
        sheet = Image.fromarray(np.uint8(paper + inverted / 255 * (pen - paper)))
    ImageDraw.Draw(sheet).rectangle(
        (0, 0, width - 1, height - 1), outline=PALETTES[mode]["grid"], width=2
    )
    _write_png(sheet.convert("RGBA"), "iso10110", mode)


def singlet(mode: str) -> None:
    """The optimized lens from the README quickstart.

    Args:
        mode: ``"light"`` or ``"dark"``.
    """
    lens = Optic()
    lens.surfaces.add(index=0, thickness=float("inf"))
    lens.surfaces.add(
        index=1, radius=25.0, thickness=6.0, material="N-BK7", is_stop=True
    )
    lens.surfaces.add(index=2, radius=-75.0, thickness=34.0)
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=20)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=5)
    lens.wavelengths.add(value=0.587, is_primary=True)

    spot = {
        "optic": lens,
        "surface_number": -1,
        "Hx": 0,
        "Hy": 0,
        "wavelength": 0.587,
        "distribution": "hexapolar",
        "num_rays": 6,
    }
    problem = OptimizationProblem()
    problem.add_variable(lens, "radius", surface_number=1)
    problem.add_variable(lens, "radius", surface_number=2)
    problem.add_variable(lens, "thickness", surface_number=2)
    problem.add_operand("f2", target=50.0, input_data={"optic": lens})
    problem.add_operand("rms_spot_size", target=0.0, weight=10, input_data=spot)
    minimize(problem)

    _draw_layout(lens, "singlet", mode, 7, (-10, 60), (-17, 17))


FIGURES: dict[str, Callable[[str], None]] = {
    "layout": layout,
    "telephoto_3d": telephoto_3d,
    "telescope": telescope,
    "psf": psf,
    "through_focus": through_focus,
    "iso10110": iso10110,
    "singlet": singlet,
}


def main(names: list[str]) -> None:
    """Render the requested figures in both themes.

    Args:
        names: Keys of ``FIGURES``; empty means all of them.
    """
    warnings.filterwarnings("ignore")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _register_themes()
    for name in names or list(FIGURES):
        for mode in PALETTES:
            FIGURES[name](mode)


if __name__ == "__main__":
    main(sys.argv[1:])
