"""Tests for ghost analysis and point source transmittance.

The ghost focus oracle is a paraxial y-u trace written out here, which shares
no code with the non-sequential tracer. The PST oracle is the overlap of the
detector with the shifted shadow of a tube's opening.
"""

from __future__ import annotations

import itertools
import math

import matplotlib.pyplot as plt
import numpy as np
import pytest

import optiland.backend as be
from optiland.backend.utils import to_numpy
from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import (
    CollimatedSourceConfig,
    IrradianceDetectorConfig,
    LensConfig,
    NSQScene,
    Spectrum,
)
from optiland.nonsequential.analysis import (
    GhostReport,
    PSTResult,
    ghost_analysis,
    point_source_transmittance,
)
from optiland.nonsequential.analysis.stray import _best_focus, _peak_irradiance
from optiland.nonsequential.bsdf import LambertianBSDF
from optiland.nonsequential.components.absorbing import AbsorbingComponent
from optiland.nonsequential.components.configs import SurfaceConfig
from optiland.nonsequential.components.geometry.analytic import (
    CylindricalFrustumGeometry,
)
from optiland.optic import Optic
from optiland.samples.objectives import CookeTriplet

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*refractive surface.*:UserWarning"  # bare Fresnel is intended here
)

# Converted surface names of the triplet, in sequential order.
TRIPLET_FACES = ("L1.front", "L1.back", "L3.front", "L3.back", "L5.front", "L5.back")


def _f(value) -> float:
    return float(np.squeeze(to_numpy(value)))


def _singlet() -> Optic:
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1, radius=50.0, thickness=5.0, material="N-BK7", is_stop=True
    )
    lens.surfaces.add(index=2, radius=-50.0, thickness=46.0)
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=10.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.fields.add(y=5.0)
    lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


def _paraxial_ghost_focus(optic: Optic, late: int, early: int) -> float:
    """Focus of the ghost reflected at surface ``late``, then at ``early``.

    Traces a marginal ray to ``late``, back to ``early`` and forward again.
    ``u`` is the slope dy/dz of the ray's line whichever way it travels, so
    refraction is ``n (u + y/R) = n' (u' + y/R)`` in both directions, and
    reflection mirrors the line about the normal: ``u' = -u - 2 y/R``.

    Returns:
        Signed distance from the image surface to the focus [mm].
    """
    surfaces = optic.surfaces.surfaces
    image = len(surfaces) - 1
    wavelength = optic.primary_wavelength
    radius = [_f(s.geometry.radius) for s in surfaces]
    z = [_f(s.geometry.cs.z) for s in surfaces]
    index = [_f(s.material_post.n(wavelength)) for s in surfaces]

    y, u, position = 1.0, 0.0, z[1]
    order = [
        *range(1, late + 1),
        *range(late - 1, early - 1, -1),
        *range(early + 1, image),
    ]
    mirrors = {late - 1, 2 * late - early - 1}  # steps, not surfaces
    forward = True
    for step, i in enumerate(order):
        y += u * (z[i] - position)
        position = z[i]
        if step in mirrors:
            u = -u - 2.0 * y / radius[i]
            forward = not forward
            continue
        n_in, n_out = index[i - 1], index[i]
        if not forward:
            n_in, n_out = n_out, n_in
        u = (n_in * u - y * (n_out - n_in) / radius[i]) / n_out
    return position - y / u - z[image]


class TestGhostAnalysis:
    def test_triplet_finds_every_second_order_ghost(self, set_test_backend):
        """Six faces give 15 reflection pairs, each hit back face first."""
        report = ghost_analysis(CookeTriplet(), num_rays=30_000)
        expected = {
            f"{late} R, {early} R"
            for early, late in itertools.combinations(TRIPLET_FACES, 2)
        }
        assert {g.path for g in report.ghosts} == expected
        assert all(g.order == 2 for g in report.ghosts)
        fluxes = [g.row.flux for g in report.ghosts]
        assert fluxes == sorted(fluxes, reverse=True)
        assert report.reason == ""

    def test_focus_matches_reverse_paraxial_trace(self, set_test_backend):
        """A thin axial beam focuses each ghost where paraxial optics says."""
        optic = CookeTriplet()
        report = ghost_analysis(optic, num_rays=30_000, beam_diameter=0.2)
        assert len(report.ghosts) == 15
        face_index = {name: i + 1 for i, name in enumerate(TRIPLET_FACES)}
        for ghost in report.ghosts:
            late, early = (face_index[e[:-2]] for e in ghost.path.split(", "))
            expected = _paraxial_ghost_focus(optic, late, early)
            assert ghost.best_focus == pytest.approx(expected, abs=1.0), ghost.path

    def test_nominal_flux_of_uncoated_singlet(self, set_test_backend):
        """Two bare faces pass (1 - R)^2, times the glass's own absorption."""
        optic = _singlet()
        report = ghost_analysis(optic, num_rays=40_000, beam_diameter=1.0)
        glass = optic.surfaces.surfaces[1].material_post
        n, k = _f(glass.n(0.55)), _f(glass.k(0.55))
        r = ((n - 1.0) / (n + 1.0)) ** 2
        bulk = math.exp(-4.0 * math.pi * k * 5.0 / 0.55e-3)
        assert report.nominal_flux == pytest.approx((1 - r) ** 2 * bulk, rel=5e-3)
        # The only second-order ghost reflects once more at each face.
        (ghost,) = report.ghosts
        assert ghost.path == "L1.back R, L1.front R"
        assert ghost.relative_flux == pytest.approx(
            (r * bulk) ** 2, rel=4 * ghost.row.relative_error + 5e-3
        )

    def test_no_light_passes_around_the_elements(self, set_test_backend):
        """Without mounts, light missing the small middle lens is a halo."""
        report = ghost_analysis(CookeTriplet(), num_rays=30_000)
        flux = report.nominal.flux
        x, y = np.meshgrid(report.nominal.x_coords, report.nominal.y_coords)
        assert flux[np.hypot(x, y) > 2.0].sum() == 0.0
        # The stop, not the front lens, limits the axial beam (EPD 10).
        front = CookeTriplet()
        semi = report.scene.surfaces[0].bounding_box.xmax
        share = (_f(front.paraxial.EPD()) / 2.0 / semi) ** 2
        assert 0.6 * share < report.nominal_flux < share

    @pytest.mark.parametrize("field", [(0.0, 0.7), (0.0, 1.0), (0.7, 0.0)])
    def test_field_lands_on_the_sequential_image_point(self, set_test_backend, field):
        optic = CookeTriplet()
        report = ghost_analysis(
            optic, field=field, num_rays=4_000, beam_diameter=0.5, num_pixels=256
        )
        optic.trace_generic(*field, 0.0, 0.0, 0.55)
        expected = [_f(optic.surfaces.x[-1]), _f(optic.surfaces.y[-1])]
        image = report.nominal
        iy, ix = np.unravel_index(np.argmax(image.flux), image.flux.shape)
        pixel = image.x_coords[1] - image.x_coords[0]
        found = [image.x_coords[ix], image.y_coords[iy]]
        assert found == pytest.approx(expected, abs=1.5 * pixel)

    def test_finite_object(self, set_test_backend):
        optic = Optic()
        optic.surfaces.add(index=0, thickness=100.0)
        optic.surfaces.add(
            index=1, radius=50.0, thickness=5.0, material="N-BK7", is_stop=True
        )
        optic.surfaces.add(index=2, radius=-50.0, thickness=92.0)
        optic.surfaces.add(index=3)
        optic.set_aperture(aperture_type="EPD", value=8.0)
        optic.fields.set_type("object_height")
        optic.fields.add(y=0.0)
        optic.fields.add(y=5.0)
        optic.wavelengths.add(value=0.55, is_primary=True)
        report = ghost_analysis(optic, field=(0, 1), num_rays=20_000, beam_diameter=1.0)
        optic.trace_generic(0.0, 1.0, 0.0, 0.0, 0.55)
        image = report.nominal
        centroid = image.flux.sum(axis=1) @ image.y_coords / image.flux.sum()
        pixel = image.y_coords[1] - image.y_coords[0]
        assert centroid == pytest.approx(_f(optic.surfaces.y[-1]), abs=pixel)
        assert report.ghosts

    def test_second_pass_repeats_the_first(self, set_test_backend):
        """Each imaged ghost holds exactly the rays its ranking row counted."""
        report = ghost_analysis(CookeTriplet(), num_rays=20_000, detector_size=200.0)
        for ghost in report.ghosts:
            assert ghost.image.num_rays_hit == ghost.row.num_rays
            assert ghost.image.total_flux == pytest.approx(ghost.row.flux, rel=1e-5)

    def test_first_pass_closes_the_energy_ledger(self, set_test_backend, monkeypatch):
        results = []
        trace = NSQScene.trace

        def spy(scene, *args, **kwargs):
            results.append(trace(scene, *args, **kwargs))
            return results[-1]

        monkeypatch.setattr(NSQScene, "trace", spy)
        ghost_analysis(CookeTriplet(), num_rays=5_000)
        for result in results:
            assert abs(float(result.flux_conservation_error)) < 0.02

    def test_top_k_and_max_order(self, set_test_backend):
        optic = _singlet()
        assert len(ghost_analysis(CookeTriplet(), num_rays=20_000, top_k=3).ghosts) == 3
        report = ghost_analysis(
            optic, num_rays=40_000, max_order=4, beam_diameter=1.0, detector_size=60.0
        )
        assert {g.order for g in report.ghosts} == {2, 4}

    def test_empty_reports_say_why(self, set_test_backend):
        report = ghost_analysis(_singlet(), num_rays=2_000, max_order=1)
        assert report.ghosts == ()
        assert "max_order=1" in report.reason
        assert report.reason in report.table()
        assert report.to_dataframe().empty
        few = ghost_analysis(_singlet(), num_rays=2)
        assert "num_rays" in few.reason

    def test_report_outputs(self, set_test_backend):
        report = ghost_analysis(_singlet(), num_rays=5_000)
        assert isinstance(report, GhostReport)
        assert "L1.back R, L1.front R" in report.table()
        assert list(report.to_dataframe()["order"]) == [2]
        figure = report.plot()
        assert figure.axes[0].get_title() == "nominal"
        plt.close(figure)

    def test_bad_arguments(self, set_test_backend):
        with pytest.raises(ValueError, match="'image'"):
            ghost_analysis(_singlet(), detector="film")
        with pytest.raises(ValueError, match="max_order"):
            ghost_analysis(_singlet(), max_order=0)


class TestGhostStatistics:
    def test_best_focus_of_a_perfect_cone(self):
        rng = np.random.default_rng(0)
        slopes = rng.uniform(-0.1, 0.1, (50, 2))
        xy = 7.0 * slopes + [1.0, -2.0]  # focused 7 mm in front
        focus, rms = _best_focus(xy, slopes, rng.uniform(0.5, 1.0, 50))
        assert focus == pytest.approx(-7.0)
        assert rms > 0.0

    def test_best_focus_limits(self):
        xy = np.random.default_rng(1).normal(size=(10, 2))
        collimated = np.full((10, 2), 0.05)
        assert _best_focus(xy, collimated, np.ones(10))[0] == math.inf
        assert math.isnan(_best_focus(xy[:2], collimated[:2], np.ones(2))[0])

    def test_peak_of_flat_light_is_not_biased_by_noise(self):
        """The brightest raw pixel overestimates flat irradiance several-fold."""
        from optiland.nonsequential.results.irradiance_map import IrradianceMap

        counts = np.random.default_rng(2).poisson(0.5, (64, 64)).astype(float)
        coords = np.arange(64) + 0.5
        image = IrradianceMap(
            irradiance=counts,
            x_coords=coords,
            y_coords=coords,
            total_flux=counts.sum(),
            num_rays_hit=int(counts.sum()),
            data=counts.ravel(),
            flux_sq=counts,
            num_rays_launched=int(counts.sum()),
        )
        assert counts.max() >= 2.0
        assert _peak_irradiance(image, image.num_rays_hit) == pytest.approx(
            0.5, rel=0.35
        )


# ---------------------------------------------------------------------------
# Point source transmittance
# ---------------------------------------------------------------------------

_RADIUS, _LENGTH, _SIDE = 10.0, 40.0, 14.0


def _tube(wall_bsdf=None) -> NSQScene:
    """An absorbing tube with a square detector inscribed in its far end."""
    scene = NSQScene()
    wall = CylindricalFrustumGeometry(
        r_front=_RADIUS, r_back=_RADIUS, z_front=0.0, z_back=_LENGTH
    )
    origin = CoordinateSystem()
    scene.add_component("wall", AbsorbingComponent(origin, wall, name="wall"))
    scene.add_source(
        "lamp",
        CoordinateSystem(z=-5.0),
        CollimatedSourceConfig(spectrum=Spectrum.monochromatic(0.55), total_flux=3.0),
    )
    scene.add_detector(
        "image",
        CoordinateSystem(z=_LENGTH),
        IrradianceDetectorConfig(
            width=_SIDE, height=_SIDE, num_pixels_x=8, num_pixels_y=8
        ),
    )
    return scene


def _tube_pst(angle_deg: float) -> float:
    """cos(angle) times the lit share of the detector.

    The opening's shadow is a disk of the same radius, shifted by
    ``L tan(angle)`` along y. The overlap is integrated by columns.
    """
    shift = _LENGTH * math.tan(math.radians(angle_deg))
    half = _SIDE / 2.0
    x = (np.arange(200_000) + 0.5) / 200_000 * _SIDE - half
    chord = np.sqrt(_RADIUS**2 - x**2)
    lit = np.minimum(half, shift + chord) - np.maximum(-half, shift - chord)
    share = np.clip(lit, 0.0, None).mean() / _SIDE
    return share * math.cos(math.radians(angle_deg))


class TestPointSourceTransmittance:
    @pytest.mark.parametrize("azimuth", [0.0, 90.0])
    def test_bare_tube_matches_the_geometric_shadow(self, set_test_backend, azimuth):
        angles = [0.0, 5.0, 10.0, 15.0, 20.0, 30.0]
        result = point_source_transmittance(
            _tube(), angles, azimuth_deg=azimuth, num_rays=60_000
        )
        expected = np.array([_tube_pst(a) for a in angles])
        assert expected[3] > 0.0 == expected[-1]
        error = np.abs(result.total - expected)
        assert np.all(error <= 4.0 * result.nominal_error + 1e-6)
        assert np.all(result.nominal_error < 0.02)
        assert np.all(result.stray == 0.0)
        assert list(result.in_field) == list(expected > 0.0)

    def test_scene_is_left_alone(self, set_test_backend):
        scene = _tube()
        policy = scene.sampling_policy
        point_source_transmittance(scene, [0.0, 10.0], num_rays=500)
        assert scene.source_names == ["lamp"]
        assert scene.detector_names == ["image"]
        assert scene.component_names == ["wall"]
        assert scene.sampling_policy == policy

    def test_split_by_origin(self, set_test_backend):
        """A scattering window: nominal, ghost and scatter all show up."""
        scene = NSQScene()
        scene.add_lens(
            "window",
            CoordinateSystem(),
            LensConfig(
                r1=math.inf,
                r2=math.inf,
                thickness=3.0,
                material="N-BK7",
                front_aperture_radius=10.0,
                back=SurfaceConfig(
                    bsdf=LambertianBSDF(
                        reflectance_value=1.0, transmissive_fraction=1.0
                    ),
                    scatter_fraction=0.3,
                ),
            ),
        )
        scene.add_detector(
            "film",
            CoordinateSystem(z=20.0),
            IrradianceDetectorConfig(
                width=10.0, height=10.0, num_pixels_x=4, num_pixels_y=4
            ),
        )
        result = point_source_transmittance(
            scene, [0.0], num_rays=60_000, wavelength=0.55
        )
        assert result.nominal[0] == pytest.approx(0.7 * 0.917, abs=0.02)
        # Two reflections of about 4 % each, less what scatters on the way.
        assert 0.0 < result.ghost[0] < 5e-3
        assert result.scatter[0] > 10.0 * result.ghost[0]
        assert result.total[0] == pytest.approx(
            result.nominal[0] + result.ghost[0] + result.scatter[0]
        )

    def test_lens_out_of_field(self, set_test_backend):
        """Far out of field a triplet has ghosts only."""
        result = point_source_transmittance(
            CookeTriplet(), [0.0, 45.0], num_rays=40_000
        )
        assert isinstance(result, PSTResult)
        assert list(result.in_field) == [True, False]
        assert 0.0 < result.stray[1] < result.nominal[0]

    def test_outputs(self, set_test_backend):
        result = point_source_transmittance(_tube(), [0.0, 5.0], num_rays=500)
        frame = result.to_dataframe()
        assert list(frame["angle_deg"]) == [0.0, 5.0]
        figure = result.plot()
        assert figure.axes[0].get_yscale() == "log"
        plt.close(figure)

    def test_bad_arguments(self, set_test_backend):
        with pytest.raises(ValueError, match="between -90 and 90"):
            point_source_transmittance(_tube(), [90.0])
        with pytest.raises(ValueError, match="No detector named 'film'"):
            point_source_transmittance(_tube(), [0.0], detector="film")
        scene = _tube()
        scene.remove_source("lamp")
        with pytest.raises(ValueError, match="no source"):
            point_source_transmittance(scene, [0.0])
        with pytest.raises(ValueError, match="no bounded component"):
            point_source_transmittance(NSQScene(), [0.0], wavelength=0.55)
