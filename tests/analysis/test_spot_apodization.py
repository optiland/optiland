"""Tests for the pupil apodization weighting of spot centroid and RMS radius."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland import analysis
from optiland.apodization import GaussianApodization
from optiland.coatings import SimpleCoating
from optiland.distribution import create_distribution
from optiland.optic import Optic

from tests.utils import assert_allclose

WAVELENGTH = 0.55
NUM_RINGS = 6


def singlet(coating=None):
    """A singlet with spherical aberration and coma."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        radius=50.0,
        thickness=6.0,
        material="N-BK7",
        is_stop=True,
        coating=coating,
    )
    lens.surfaces.add(index=2, thickness=92.0)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 25.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.fields.add(y=3.0)
    lens.wavelengths.add(WAVELENGTH, is_primary=True)
    return lens


def weighted_reference(lens, Hy):
    """Centroid and RMS radius of a trace, weighted by the apodization at each
    pupil point (not by the image intensity, which includes absorption)."""
    pupil = create_distribution("hexapolar")
    pupil.generate_points(NUM_RINGS)
    weight = be.to_numpy(lens.apodization.get_intensity(pupil.x, pupil.y))
    rays = lens.trace(0, Hy, WAVELENGTH, NUM_RINGS, "hexapolar")
    x, y = be.to_numpy(rays.x), be.to_numpy(rays.y)
    cx = (weight * x).sum() / weight.sum()
    cy = (weight * y).sum() / weight.sum()
    r2 = (x - cx) ** 2 + (y - cy) ** 2
    return cx, cy, ((weight * r2).sum() / weight.sum()) ** 0.5


def spot_diagram(lens, **kwargs):
    return analysis.SpotDiagram(lens, num_rings=NUM_RINGS, **kwargs)


class TestSpotApodization:
    @pytest.mark.parametrize("Hy_index, Hy", [(0, 0.0), (1, 1.0)])
    def test_centroid_and_rms_are_weighted(self, set_test_backend, Hy_index, Hy):
        lens = singlet()
        lens.updater.set_apodization(GaussianApodization(sigma=0.5))
        spot = spot_diagram(lens, reference="centroid")
        cx, cy, rms = weighted_reference(lens, Hy)

        centroid = spot.centroid()[Hy_index]
        assert_allclose(centroid[0], cx, atol=1e-10)
        assert_allclose(centroid[1], cy, atol=1e-10)
        assert_allclose(spot.rms_spot_radius()[Hy_index][0], rms, rtol=1e-6)

    def test_apodization_shrinks_an_aberrated_spot(self, set_test_backend):
        lens = singlet()
        even = spot_diagram(lens).rms_spot_radius()[0][0]
        lens.updater.set_apodization(GaussianApodization(sigma=0.5))
        apodized = spot_diagram(lens).rms_spot_radius()[0][0]
        assert be.to_numpy(apodized) < 0.8 * be.to_numpy(even)

    def test_losses_do_not_change_the_weights(self, set_test_backend):
        lossy = singlet(coating=SimpleCoating(transmittance=0.5))
        plain = singlet()
        for lens in (plain, lossy):
            lens.updater.set_apodization(GaussianApodization(sigma=0.5))
        assert_allclose(
            spot_diagram(lossy).rms_spot_radius()[1][0],
            spot_diagram(plain).rms_spot_radius()[1][0],
        )
        assert_allclose(
            spot_diagram(lossy).data[0][0].weight,
            spot_diagram(plain).data[0][0].weight,
        )

    def test_no_apodization_keeps_equal_weights(self, set_test_backend):
        spot = spot_diagram(singlet())
        data = spot.data[0][0]
        assert data.weight is None
        x, y = be.to_numpy(data.x), be.to_numpy(data.y)
        # chief-ray reference: the chief ray lands on the axis
        expected = (x**2 + y**2).mean() ** 0.5
        assert_allclose(spot.rms_spot_radius()[0][0], expected)

    def test_rms_vs_field_is_weighted(self, set_test_backend):
        lens = singlet()
        lens.updater.set_apodization(GaussianApodization(sigma=0.5))
        vs_field = analysis.RmsSpotSizeVsField(lens, num_fields=2)
        spot = spot_diagram(lens)
        for i in range(2):
            assert_allclose(vs_field._spot_size[i, 0], spot.rms_spot_radius()[i][0])
