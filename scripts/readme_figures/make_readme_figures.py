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
from cycler import cycler
from PIL import Image, ImageDraw

from optiland.coordinate_system import CoordinateSystem
from optiland.iso10110 import DrawingSpec, DrawingStyle, ElementDrawing
from optiland.nonsequential import (
    CollimatedSourceConfig,
    IrradianceDetectorConfig,
    LensConfig,
    NSQScene,
    Spectrum,
)
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem, minimize
from optiland.psf import FFTPSF
from optiland.samples.objectives import CookeTriplet, DoubleGauss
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
        lens.draw(num_rays=num_rays, ax=ax, xlim=xlim, ylim=ylim)
    ax.set_axis_off()
    _save(fig, name, mode)


def layout(mode: str) -> None:
    """Double Gauss objective with three fields.

    Args:
        mode: ``"light"`` or ``"dark"``.
    """
    _draw_layout(DoubleGauss(), "layout", mode, 9, (-22, 146), (-37, 31))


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
    """Off-axis freeform three-mirror telescope.

    Args:
        mode: ``"light"`` or ``"dark"``.
    """
    _draw_layout(
        _three_mirror_telescope(), "telescope", mode, 7, (-34, 12), (-23.5, 7.5)
    )


def psf(mode: str) -> None:
    """Diffraction PSF of the Double Gauss at 70% field, log scale.

    Args:
        mode: ``"light"`` or ``"dark"``.
    """
    with plt.rc_context(_rc_params(mode)):
        analysis = FFTPSF(
            DoubleGauss(),
            field=(0, 0.7),
            wavelength=0.55,
            num_rays=256,
            grid_size=1024,
        )
        fig, ax = analysis.view(log=True, num_points=512, figsize=FIGSIZE)
        ax.set_title("")
        for text in list(fig.texts):
            text.remove()
        fig.tight_layout()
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


def _ghost_scene() -> NSQScene:
    """Two lenses and a detector at the image plane.

    Returns:
        The non-sequential scene.
    """
    scene = NSQScene()
    scene.add_source(
        "source",
        CoordinateSystem(z=-30),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55),
            total_flux=1.0,
            aperture_radius=10.0,
        ),
    )
    for name, z, r1, r2, glass in (
        ("L1", 0.0, 50, -50, "N-BK7"),
        ("L2", 40.0, -80, 80, "N-SF5"),
    ):
        scene.add_lens(
            name,
            CoordinateSystem(z=z),
            LensConfig(
                r1=r1,
                r2=r2,
                thickness=5,
                material=glass,
                front_aperture_radius=12.5,
            ),
        )
    scene.add_detector(
        "image",
        CoordinateSystem(z=60),
        IrradianceDetectorConfig(width=24, height=24, num_pixels_x=64, num_pixels_y=64),
    )
    return scene


def nonsequential(mode: str) -> None:
    """Non-sequential trace showing ghost reflections between lens faces.

    Only a sample of paths is drawn: some direct rays and some that reflected
    at least twice on the way.

    Args:
        mode: ``"light"`` or ``"dark"``.
    """
    scene = _ghost_scene()
    result = scene.trace(num_rays=6000, max_depth=16, seed=3, record_paths=True)
    events = result.ray_paths["events"]

    ids, counts = np.unique(events["ray_id"], return_counts=True)
    # A direct ray has a birth, five hits and at most one closing event.
    direct = ids[counts <= 7]
    ghosts = ids[counts >= 9]
    keep = np.concatenate(
        [
            direct[:: max(1, len(direct) // 25)],
            ghosts[:: max(1, len(ghosts) // 45)],
        ]
    )
    result.ray_paths = {"events": events[np.isin(events["ray_id"], keep)]}

    with theme_context(f"readme_{mode}"), plt.rc_context(_rc_params(mode)):
        fig = plt.figure(figsize=FIGSIZE)
        ax = fig.add_axes((0.01, 0.01, 0.98, 0.98))
        scene.view(
            result,
            ax=ax,
            num_rays=len(keep),
            color_by="bounce",
            title=" ",
            xlim=(-32, 63),
            ylim=(-24, 24),
        )
        ax.set_axis_off()
        ax.set_position((0.01, 0.01, 0.98, 0.98))
        _save(fig, "nonsequential", mode)


def iso10110(mode: str) -> None:
    """ISO 10110 fabrication drawing of the Double Gauss front element.

    The drawing is black on white; the dark variant maps that ink onto the dark
    theme colors.

    Args:
        mode: ``"light"`` or ``"dark"``.
    """
    spec = DrawingSpec(DoubleGauss(), project_name="Double Gauss objective")
    index = 0
    element = spec.elements[index]
    for surface in element.surface_indices:
        spec.set_surface(
            surface, irregularity=0.5, centration=1.0, imperfections="2x0.04"
        )
    spec.set_element(index, birefringence=10, bubbles="1x0.16", homogeneity_grade=2)
    spec.set_title(index, part_number="DG-001", drawn_by="Optiland", revision="A")
    drawing = ElementDrawing(
        element,
        spec,
        element_index=index,
        orientation="landscape",
        style=DrawingStyle(table_body_scale=1.15, dimension_scale=1.15),
    )

    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "drawing.png"
        drawing.save_png(raw, dpi=150)
        with Image.open(raw) as image:
            page = image.convert("L")

    width, height = int(FIGSIZE[0] * DPI), int(FIGSIZE[1] * DPI)
    page.thumbnail((width, height), Image.Resampling.LANCZOS)
    ink = 1.0 - np.asarray(page, dtype=float)[..., None] / 255.0
    paper, pen = (
        np.array(Image.new("RGB", (1, 1), PALETTES[mode][key]).getpixel((0, 0)))
        for key in ("background", "text")
    )
    sheet = Image.fromarray(np.uint8(paper + ink * (pen - paper)), "RGB")
    ImageDraw.Draw(sheet).rectangle(
        (0, 0, sheet.width - 1, sheet.height - 1),
        outline=PALETTES[mode]["grid"],
        width=2,
    )
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    canvas.paste(sheet, ((width - sheet.width) // 2, (height - sheet.height) // 2))
    _write_png(canvas, "iso10110", mode)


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
    "telescope": telescope,
    "psf": psf,
    "through_focus": through_focus,
    "nonsequential": nonsequential,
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
