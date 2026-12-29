"""OPD map and OPD fan behaviour when the pupil is obscured or vignetted."""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.interpolate import griddata

import optiland.backend as be
from optiland.physical_apertures import RadialAperture
from optiland.samples.objectives import CookeTriplet
from optiland.wavefront import OPD, OPDFan, WavefrontData

FIELD = (0.0, 0.0)
WAVELENGTH = 0.55
NUM_RINGS = 15
NUM_POINTS = 101
# Ring spacing of a hexapolar pupil, in normalized pupil units.
SPACING = 1 / NUM_RINGS


def _lens(r_max: float | None = None, r_min: float = 0.0) -> CookeTriplet:
    lens = CookeTriplet()
    if r_max is not None:
        stop = lens.surfaces[lens.surfaces.stop_index]
        stop.aperture = RadialAperture(r_max=r_max, r_min=r_min)
    return lens


def _opd(lens: CookeTriplet, field: tuple[float, float] = FIELD) -> OPD:
    return OPD(lens, field, WAVELENGTH, num_rays=NUM_RINGS)


def _samples(analysis: OPD) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = analysis.get_data(analysis.fields[0], analysis.wavelengths[0])
    return (
        be.to_numpy(analysis.distribution.x),
        be.to_numpy(analysis.distribution.y),
        be.to_numpy(data.intensity) > 0,
    )


def _synthetic(x: list[float], y: list[float], opd: list[float]) -> OPD:
    """Build an OPD with chosen samples, without tracing."""
    zeros = be.array(np.zeros(len(x)))
    data = WavefrontData(
        pupil_x=be.array(x),
        pupil_y=be.array(y),
        pupil_z=zeros,
        opd=be.array(opd),
        intensity=be.array(np.ones(len(x))),
        radius=1.0,
    )
    analysis = OPD.__new__(OPD)
    analysis.fields = [FIELD]
    analysis.wavelengths = [WAVELENGTH]
    analysis.distribution = SimpleNamespace(x=be.array(x), y=be.array(y))
    analysis.data = {(FIELD, WAVELENGTH): data}
    return analysis


def test_central_obscuration_is_empty_and_annulus_unchanged(set_test_backend):
    analysis = _opd(_lens(20.0, 2.0))
    x, y, usable = _samples(analysis)
    hole = np.hypot(x[~usable], y[~usable]).max()

    result = analysis.generate_opd_map(NUM_POINTS)
    full = _opd(_lens()).generate_opd_map(NUM_POINTS)
    radius = np.hypot(result["x"], result["y"])

    assert np.isnan(result["z"][radius < hole - SPACING]).all()
    # The blocked area, read back as a radius, is right to one ray spacing.
    assert abs(radius[np.isnan(result["z"]) & (radius < 0.7)].max() - hole) < SPACING
    annulus = (radius > hole + SPACING) & (radius < 1 - SPACING)
    assert np.isfinite(result["z"][annulus]).all()
    # Away from the hole the cubic fit barely depends on the removed samples.
    # 0.01 waves is its interpolation error at this ray spacing.
    far = (radius > hole + 3 * SPACING) & (radius < 1 - SPACING)
    np.testing.assert_allclose(result["z"][far], full["z"][far], rtol=0, atol=0.01)


def test_complete_pupil_matches_direct_interpolation(set_test_backend):
    analysis = _opd(_lens())
    x, y, usable = _samples(analysis)
    assert usable.all()
    data = analysis.get_data(analysis.fields[0], analysis.wavelengths[0])

    result = analysis.generate_opd_map(NUM_POINTS)
    expected = griddata(
        np.column_stack((x, y)),
        be.to_numpy(data.opd),
        (result["x"], result["y"]),
        method="cubic",
    )

    np.testing.assert_array_equal(result["z"], expected)


def test_edge_vignetting_off_axis_is_empty(set_test_backend):
    analysis = _opd(_lens(3.0), field=(0.0, 1.0))
    x, y, usable = _samples(analysis)
    assert 0 < usable.sum() < usable.size

    result = analysis.generate_opd_map(NUM_POINTS)

    grid = np.stack((result["x"], result["y"]), axis=-1)
    distance = np.linalg.norm(grid[:, :, None] - np.column_stack((x, y)), axis=-1)
    lost = ~usable[distance.argmin(axis=-1)]
    assert lost.any()
    assert np.isnan(result["z"][lost]).all()
    assert np.isfinite(result["z"][~lost]).any()


def test_lost_ray_with_nan_opd_does_not_spread(set_test_backend):
    ticks = np.linspace(-0.6, 0.6, 5)
    x, y = (a.ravel() for a in np.meshgrid(ticks, ticks))
    opd = np.full(x.size, 0.5)
    opd[12] = np.nan  # the centre sample, still with positive intensity
    analysis = _synthetic(list(x), list(y), list(opd))

    result = analysis.generate_opd_map(21)

    radius = np.hypot(result["x"], result["y"])
    assert np.isnan(result["z"][radius < 0.1]).all()
    square = np.maximum(np.abs(result["x"]), np.abs(result["y"])) <= 0.6
    around = square & (radius > 0.25)
    np.testing.assert_allclose(result["z"][around], 0.5, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "x, y",
    [
        ([0.0], [0.0]),
        ([-0.5, 0.5, 0.0], [0.0, 0.0, 0.5]),
        ([-0.5, -0.2, 0.2, 0.5], [0.0, 0.0, 0.0, 0.0]),
    ],
    ids=["one", "three", "collinear"],
)
def test_too_few_rays_raise(set_test_backend, x, y):
    analysis = _synthetic(x, y, [0.1] * len(x))

    with pytest.raises(ValueError, match=f"{len(x)} of {len(x)} rays are usable"):
        analysis.generate_opd_map(9)


@pytest.mark.parametrize("projection", ["2d", "3d"])
def test_failed_view_leaves_figures_alone(set_test_backend, projection):
    analysis = _opd(_lens(0.1))
    plt.close("all")
    with pytest.raises(ValueError, match="1 of 721 rays are usable"):
        analysis.view(projection=projection)
    assert not plt.get_fignums()

    fig = plt.figure()
    fig.add_subplot(111)
    axes = list(fig.axes)
    with pytest.raises(ValueError):
        analysis.view(fig_to_plot_on=fig, projection=projection)
    assert fig.axes == axes
    plt.close(fig)


@pytest.mark.parametrize("projection", ["2d", "3d"])
def test_view_with_hole(set_test_backend, projection):
    fig, ax = _opd(_lens(20.0, 2.0)).view(projection=projection, num_points=32)
    fig.canvas.draw()

    mappable = ax.images[0] if projection == "2d" else ax.collections[0]
    assert np.isfinite(mappable.get_clim()).all()
    assert len(fig.axes) == 2  # the map and its colorbar
    plt.close(fig)


def test_opd_fan_view_keeps_stored_data(set_test_backend):
    fan = OPDFan(_lens(20.0, 2.0), fields=[FIELD], wavelengths=[WAVELENGTH])
    data = fan.get_data(fan.fields[0], fan.wavelengths[0])
    stored = be.to_numpy(data.opd).copy()
    blocked = be.to_numpy(data.intensity) == 0
    assert blocked.any()

    lines = []
    for _ in range(2):
        fig, axs = fan.view()
        lines.append([ax.lines[0].get_ydata() for ax in axs.flat])
        plt.close(fig)

    np.testing.assert_array_equal(be.to_numpy(data.opd), stored)
    for first, second in zip(*lines, strict=True):
        np.testing.assert_array_equal(first, second)
    # Left panel is the y arm (first half of the samples), right is the x arm.
    for line, arm in zip(lines[0], np.split(np.arange(stored.size), 2), strict=True):
        np.testing.assert_array_equal(np.isnan(line), blocked[arm])
        np.testing.assert_array_equal(line[~blocked[arm]], stored[arm][~blocked[arm]])
