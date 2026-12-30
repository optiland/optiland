"""Spot-based analyses with rays that fail to trace."""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

import optiland.backend as be
from optiland.analysis import EncircledEnergy, RmsSpotSizeVsField, SpotDiagram
from optiland.analysis.field_map.metrics import RmsSpotMetric
from optiland.mtf import GeometricMTF
from optiland.optic import Optic
from optiland.rays.ray_aiming._warnings import silence_aiming_warnings
from optiland.samples.objectives import CookeTriplet
from tests.utils import assert_allclose

LOST = "rays failed"


def _lens(surfaces, epd):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    for index, kwargs in enumerate(surfaces, start=1):
        lens.surfaces.add(index=index, **kwargs)
    lens.set_aperture("EPD", epd)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _partial_loss():
    return _lens(
        [
            {"thickness": 5, "material": "N-BK7", "is_stop": True},
            {"radius": -7, "thickness": 20},
            {},
        ],
        epd=10,
    )


def _total_loss():
    return _lens(
        [
            {"z": 0, "material": "N-BK7", "is_stop": True},
            {"z": 20, "rx": np.radians(50)},
            {"z": 60},
        ],
        epd=4,
    )


def _lost_messages(record):
    return [str(w.message) for w in record if LOST in str(w.message)]


def _catch(function):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = function()
    return result, record


def test_partial_loss_uses_surviving_rays(set_test_backend):
    spot, record = _catch(lambda: SpotDiagram(_partial_loss()))

    assert spot.lost_rays == [[36]]
    data = spot.data[0][0]
    assert be.size(data.x) == 127 - 36
    assert bool(be.all(be.isfinite(data.x) & be.isfinite(data.y)))
    assert bool(be.isfinite(spot.rms_spot_radius()[0][0]))
    assert bool(be.isfinite(spot.geometric_spot_radius()[0][0]))
    messages = _lost_messages(record)
    assert len(messages) == 1
    assert "36 of 127" in messages[0]
    assert "total internal reflection or missed surface" in messages[0]


def test_failed_rays_with_nan_intensity_are_counted(set_test_backend):
    # Absorption along an undefined path makes the intensity NaN as well.
    lens = CookeTriplet()
    lens.updater.set_radius(2.0, 1)
    spot, record = _catch(lambda: SpotDiagram(lens, fields=[(0, 0)], num_rings=5))

    for lost, data in zip(spot.lost_rays[0], spot.data[0], strict=True):
        assert lost > 0
        assert lost + be.size(data.x) == 91
    assert len(_lost_messages(record)) == 1


def test_lost_rays_is_read_only(set_test_backend):
    spot, _ = _catch(lambda: SpotDiagram(_partial_loss()))
    with pytest.raises(AttributeError):
        spot.lost_rays = []


def test_vignetting_does_not_warn(set_test_backend):
    lens = _lens([{"thickness": 20, "is_stop": True, "aperture": 4.0}, {}], epd=10)
    spot, record = _catch(lambda: SpotDiagram(lens))

    assert spot.lost_rays == [[0]]
    assert be.size(spot.data[0][0].x) < 127
    assert not _lost_messages(record)


def test_no_warning_in_optimization_runs(set_test_backend):
    with silence_aiming_warnings():
        spot, record = _catch(lambda: SpotDiagram(_partial_loss()))

    assert spot.lost_rays == [[36]]
    assert not _lost_messages(record)


@pytest.mark.parametrize(
    "analysis",
    [
        lambda lens: EncircledEnergy(lens, num_rays=200),
        lambda lens: RmsSpotSizeVsField(lens, num_fields=2),
        lambda lens: GeometricMTF(lens, num_points=16),
    ],
    ids=["encircled_energy", "rms_vs_field", "geometric_mtf"],
)
def test_subclasses_warn_once(set_test_backend, analysis):
    _, record = _catch(lambda: analysis(_partial_loss()))
    assert len(_lost_messages(record)) == 1


@pytest.mark.parametrize("reference", ["chief_ray", "centroid"])
def test_total_loss_gives_nan_and_plots(set_test_backend, reference):
    def run():
        spot = SpotDiagram(_total_loss(), reference=reference)
        cx, cy = spot.centroid()[0]
        values = [
            cx,
            cy,
            spot.rms_spot_radius()[0][0],
            spot.geometric_spot_radius()[0][0],
        ]
        spot.view(show=False)
        spot.view(add_airy_disk=True, show=False)
        spot.to_dict()
        return spot, values

    (spot, values), record = _catch(run)
    plt.close("all")

    assert spot.lost_rays == [[127]]
    assert all(bool(be.isnan(v)) for v in values)
    assert not [w for w in record if "empty slice" in str(w.message)]
    assert not [w for w in record if "chief ray" in str(w.message)]


def test_failed_field_leaves_other_fields_plotted(set_test_backend):
    spot, _ = _catch(lambda: SpotDiagram(_partial_loss(), fields=[(0, 0), (0, 0)]))
    empty = spot.data[0][0]
    empty.x = empty.x[:0]
    empty.y = empty.y[:0]
    empty.intensity = empty.intensity[:0]

    fig, axs = spot.view(show=False)

    assert len(axs[1].collections[0].get_offsets()) == 127 - 36
    assert np.isfinite(axs[1].get_xlim()).all()
    plt.close(fig)


def test_failed_chief_ray_falls_back_to_centroid(set_test_backend, monkeypatch):
    lens = _partial_loss()
    spot, _ = _catch(lambda: SpotDiagram(lens))
    trace_generic = lens.trace_generic

    def failing_chief(**kwargs):
        rays = trace_generic(**kwargs)
        rays.x = rays.x * float("nan")
        return rays

    monkeypatch.setattr(lens, "trace_generic", failing_chief)

    def run():
        spot.rms_spot_radius()
        return spot._get_reference_centers(spot.data)

    centers, record = _catch(run)

    assert_allclose(centers[0][0], spot.centroid()[0][0])
    assert_allclose(centers[0][1], spot.centroid()[0][1])
    messages = [str(w.message) for w in record if "chief ray" in str(w.message)]
    assert len(messages) == 1
    assert "(0, 0)" in messages[0]


def test_encircled_energy_is_a_fraction(set_test_backend):
    def run():
        analysis = EncircledEnergy(_partial_loss(), num_rays=500)
        return analysis, analysis.view(show=False)

    (analysis, (fig, ax)), _ = _catch(run)

    curve = ax.lines[0].get_ydata()
    assert_allclose(curve[-1], 1.0)
    assert np.all((curve >= 0) & (curve <= 1))
    assert bool(be.isfinite(analysis.centroid()[0][0]))
    plt.close(fig)


def test_encircled_energy_without_energy(set_test_backend):
    def run():
        analysis = EncircledEnergy(_total_loss(), num_rays=200)
        analysis.centroid()
        return analysis.view(show=False)

    (fig, ax), record = _catch(run)

    assert np.all(np.isfinite(ax.lines[0].get_ydata()))
    assert np.all(np.isfinite(ax.lines[0].get_xdata()))
    assert not [w for w in record if issubclass(w.category, RuntimeWarning)]
    plt.close(fig)


def test_rms_spot_metric_stays_nan_and_silent(set_test_backend):
    value, record = _catch(
        lambda: RmsSpotMetric().evaluate(_partial_loss(), 0.0, 0.0, 0.55)
    )

    assert np.isnan(value.magnitude)
    assert not _lost_messages(record)


def test_lost_rays_reach_readers_that_see_no_warning(set_test_backend):
    pytest.importorskip("PySide6")
    from optiland_gui.services.dash_tasks import spot_summary

    lens = _partial_loss()
    result, _ = _catch(lambda: SpotDiagram(lens).to_dict())
    assert result["results"]["spots"][0][0]["lost_rays"] == 36
    summary, _ = _catch(lambda: spot_summary(lens))
    assert np.isnan(summary["fields"][0]["rms"])
