from __future__ import annotations

import math

import pytest

import optiland.backend as be
from optiland.coatings import SimpleCoating
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import Plane
from optiland.interactions import ThinLensInteractionModel
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.phase import RadialPhaseProfile
from optiland.rays import ParaxialRays, RealRays
from optiland.surfaces import Surface
from optiland.wavefront import Wavefront

from .utils import assert_allclose


@pytest.fixture
def surface(set_test_backend):
    cs = CoordinateSystem()
    focal_length = 42
    geometry = Plane(cs)
    material_pre = IdealMaterial(1, 0)
    material_post = IdealMaterial(1.5, 0)
    aperture = None
    coating = SimpleCoating(0.5, 0.5)
    bsdf = None
    interaction_model = ThinLensInteractionModel(
        parent_surface=None,
        focal_length=focal_length,
        is_reflective=True,
        coating=coating,
        bsdf=bsdf,
    )
    surf = Surface(
        previous_surface=None,
        geometry=geometry,
        material_post=material_post,
        is_stop=True,
        aperture=aperture,
        interaction_model=interaction_model,
        surface_type="paraxial",
    )
    interaction_model.parent_surface = surf
    return surf


class TestThinLensInteractionModel:
    def test_init(self, surface):
        assert surface.interaction_model.f == be.array(42)
        assert surface.geometry is not None
        assert surface.material_pre is not None
        assert surface.material_post is not None
        assert surface.aperture is None
        assert surface.interaction_model.coating is not None
        assert surface.interaction_model.bsdf is None
        assert surface.interaction_model.is_reflective is True
        assert surface.surface_type == "paraxial"

    def test_trace_paraxial_rays(self, surface):
        y = be.array([1])
        u = be.array([0])
        z = be.array([-10])
        w = be.array([1])
        rays = ParaxialRays(y, u, z, w)
        traced_rays = surface.trace(rays)
        assert isinstance(traced_rays, ParaxialRays)

    def test_trace_real_rays(self, surface):
        x = be.random_uniform(size=10)
        rays = RealRays(x, x, x, x, x, x, x, x)
        traced_rays = surface.trace(rays)
        assert isinstance(traced_rays, RealRays)

    @pytest.mark.parametrize(
        "focal_length, n1, n2",
        [
            (50.0, 1.0, 1.0),
            (50.0, 1.5, 2.0),
            (50.0, 2.0, 1.5),
            (-50.0, 1.0, 1.0),
            (-50.0, 1.5, 2.0),
            (-50.0, 2.0, 1.5),
        ],
    )
    def test_paraxial_surface_perfect_imaging_refraction(
        self, focal_length, n1, n2, set_test_backend
    ):
        lens = Optic()

        # add surfaces
        lens.surfaces.add(index=0, thickness=be.inf, material=IdealMaterial(n1))
        lens.surfaces.add(
            index=1,
            surface_type="paraxial",
            material=IdealMaterial(n2),
            thickness=focal_length * n2,
            f=focal_length,
            is_stop=True,
        )
        lens.surfaces.add(index=2)

        # add aperture
        lens.set_aperture(aperture_type="EPD", value=20)

        # add field
        lens.fields.set_type(field_type="angle")
        lens.fields.add(y=0)

        # add wavelength
        lens.wavelengths.add(value=0.55, is_primary=True)

        rays = lens.trace(
            Hx=0,
            Hy=0,
            wavelength=0.55,
            distribution="uniform",
            num_rays=32,
        )

        # confirm all points exactly on axis
        assert_allclose(rays.y, 0)

        # confirm all points at exact same z
        assert_allclose(rays.z, focal_length * n2)

    @pytest.mark.parametrize("rx", [0.0, math.pi, -math.pi])
    def test_paraxial_surface_refraction_survives_flip(self, rx, set_test_backend):
        """A thin lens has no front or back: rotating the surface by 180 deg
        must not flip its power (issue #1108 regression)."""
        focal_length = 50.0
        lens = Optic()

        # add surfaces; the image plane sits at global z = focal_length in
        # every orientation because the rotation maps the local -z
        # transmission side back onto global +z
        lens.surfaces.add(index=0, thickness=be.inf)
        lens.surfaces.add(
            index=1,
            surface_type="paraxial",
            f=focal_length,
            is_stop=True,
            rx=rx,
        )
        lens.surfaces.add(index=2, z=focal_length)

        # add aperture
        lens.set_aperture(aperture_type="EPD", value=20)

        # add field
        lens.fields.set_type(field_type="angle")
        lens.fields.add(y=0)

        # add wavelength
        lens.wavelengths.add(value=0.55, is_primary=True)

        rays = lens.trace(
            Hx=0,
            Hy=0,
            wavelength=0.55,
            distribution="uniform",
            num_rays=32,
        )

        # confirm all points exactly on axis
        assert_allclose(rays.y, 0)

        # confirm all points at exact same z
        assert_allclose(rays.z, focal_length)

    @pytest.mark.parametrize("rx", [math.pi / 2, -math.pi / 2])
    def test_paraxial_surface_refraction_survives_fold(self, rx, set_test_backend):
        """A 45 deg mirror folds the beam onto +y and into a paraxial lens
        mounted with rx = +/- pi/2 (issue #1108): the beam reaches the lens
        along its local -z for rx = +pi/2 and along its local +z for
        rx = -pi/2, and both mounts must focus with f = +25 along the
        folded arm."""
        focal_length = 25.0
        fold_gap = 10.0
        lens = Optic()

        # object -> 45 deg fold mirror: +z in, +y out
        lens.surfaces.add(index=0, thickness=be.inf)
        lens.surfaces.add(
            index=1,
            x=0.0,
            y=0.0,
            z=0.0,
            rx=math.pi / 4,
            material="mirror",
        )
        # paraxial focuser on the folded arm, image plane f past it
        lens.surfaces.add(
            index=2,
            surface_type="paraxial",
            f=focal_length,
            is_stop=True,
            x=0.0,
            y=fold_gap,
            z=0.0,
            rx=rx,
        )
        lens.surfaces.add(
            index=3,
            x=0.0,
            y=fold_gap + focal_length,
            z=0.0,
            rx=-math.pi / 2,
        )

        lens.set_aperture(aperture_type="EPD", value=10)
        lens.fields.set_type(field_type="angle")
        lens.fields.add(y=0)

        lens.wavelengths.add(value=0.55, is_primary=True)

        rays = lens.trace(
            Hx=0,
            Hy=0,
            wavelength=0.55,
            distribution="uniform",
            num_rays=32,
        )

        # the folded axis runs along +y at x = z = 0: every ray lands on the
        # image plane at y = fold_gap + f, focused back onto the axis
        assert_allclose(rays.x, 0)
        assert_allclose(rays.z, 0)
        assert_allclose(rays.y, fold_gap + focal_length)

    @pytest.mark.parametrize(
        "focal_length, n1",
        [
            (50.0, 1.0),
            (50.0, 1.5),
            (50.0, 2.0),
            (-50.0, 1.0),
            (-50.0, 1.5),
            (-50.0, 2.0),
        ],
    )
    def test_paraxial_surface_perfect_imaging_reflection(
        self, focal_length, n1, set_test_backend
    ):
        lens = Optic()

        # add surfaces
        lens.surfaces.add(index=0, thickness=be.inf, material=IdealMaterial(n1))
        lens.surfaces.add(
            index=1,
            surface_type="paraxial",
            material="mirror",
            thickness=focal_length,
            f=focal_length,
            is_stop=True,
        )
        lens.surfaces.add(index=2)

        # add aperture
        lens.set_aperture(aperture_type="EPD", value=20)

        # add field
        lens.fields.set_type(field_type="angle")
        lens.fields.add(y=0)

        # add wavelength
        lens.wavelengths.add(value=0.55, is_primary=True)

        rays = lens.trace(
            Hx=0,
            Hy=0,
            wavelength=0.55,
            distribution="uniform",
            num_rays=32,
        )

        # confirm all points exactly on axis
        assert_allclose(rays.y, 0)

        # confirm all points at exact same z
        assert_allclose(rays.z, focal_length)

    @pytest.mark.parametrize("n1, n2", [(1.0, 1.0), (2.0, 1.5), (1.5, 2.0)])
    def test_plane_paraxial_surface_refraction(self, n1, n2, set_test_backend):
        lens = Optic()

        # add surfaces
        lens.add_surface(index=0, thickness=be.inf, material=IdealMaterial(n1))
        lens.add_surface(
            index=1,
            surface_type="paraxial",
            material=IdealMaterial(n2),
            thickness=0.0,
            f=be.inf,
            is_stop=True,
        )
        lens.add_surface(index=2, material=IdealMaterial(n2))

        model = lens.surface_group.surfaces[1].interaction_model
        assert isinstance(model, ThinLensInteractionModel)

        ray_in = RealRays(0.0, 0.0, -1.0, 0.1, 0.2, 1.0, intensity=1.0, wavelength=0.55)
        ray_out = RealRays(
            0.0, 0.0, -1.0, 0.1, 0.2, 1.0 * n2 / n1, intensity=1.0, wavelength=0.55
        )
        ray_out.normalize()
        model.interact_real_rays(ray_in)

        assert_allclose(
            [ray_in.x, ray_in.y, ray_in.z, ray_in.L, ray_in.M, ray_in.N],
            [ray_out.x, ray_out.y, ray_out.z, ray_out.L, ray_out.M, ray_out.N],
        )

    @pytest.mark.parametrize("focal_length", [50.0, 100.0])
    def test_paraxial_surface_constant_opd(self, focal_length, set_test_backend):
        """All rays through an ideal thin lens in air must arrive with equal OPD."""
        lens = Optic()
        lens.surfaces.add(index=0, thickness=be.inf)
        lens.surfaces.add(
            index=1,
            surface_type="paraxial",
            thickness=focal_length,
            f=focal_length,
            is_stop=True,
        )
        lens.surfaces.add(index=2)
        lens.set_aperture(aperture_type="EPD", value=20)
        lens.fields.set_type(field_type="angle")
        lens.fields.add(y=0)
        lens.wavelengths.add(value=0.55, is_primary=True)

        rays = lens.trace(
            Hx=0, Hy=0, wavelength=0.55, distribution="uniform", num_rays=32
        )
        assert_allclose(rays.opd, rays.opd[0], atol=1e-10)

    @pytest.mark.parametrize("start_z", [0.0, 5.0], ids=["at_lens", "virtual"])
    def test_surface_phase_with_virtual_propagation(
        self, start_z: float, set_test_backend
    ) -> None:
        """Lens phase equalizes focal OPL even after virtual incident travel."""
        air = IdealMaterial(1.0)
        lens = Surface(
            None,
            air,
            Plane(CoordinateSystem()),
            interaction_model=ThinLensInteractionModel(None, 20.0, False),
        )
        focus = Surface(lens, air, Plane(CoordinateSystem(z=20.0)))
        rays = RealRays(
            x=be.zeros(2),
            y=be.array([0.0, 3.0]),
            z=be.full(2, start_z),
            L=be.zeros(2),
            M=be.zeros(2),
            N=be.ones(2),
            intensity=be.ones(2),
            wavelength=be.full(2, 0.55),
        )

        lens.trace(rays)
        assert_allclose(rays.z, 0.0, rtol=0, atol=1e-12)
        focus.trace(rays)

        assert_allclose(rays.x, 0.0, rtol=0, atol=1e-12)
        assert_allclose(rays.y, 0.0, rtol=0, atol=1e-12)
        assert_allclose(rays.z, 20.0, rtol=0, atol=1e-12)
        # The lens compensates the longer off-axis path to the same focus.
        assert_allclose(rays.opd, rays.opd[0], rtol=0, atol=1e-12)
        # The axial ray has zero lens phase and travels 20 - start_z in air.
        assert_allclose(rays.opd, 20.0 - start_z, rtol=0, atol=1e-12)

    @pytest.mark.parametrize("focal_length", [-40.0, 40.0], ids=["virtual", "real"])
    def test_equal_opl_at_virtual_and_real_focus(
        self, focal_length: float, set_test_backend
    ) -> None:
        """Lens phase equalizes pupil-dependent travel to either kind of focus."""
        air = IdealMaterial(1.0)
        lens = Surface(
            None,
            air,
            Plane(CoordinateSystem()),
            interaction_model=ThinLensInteractionModel(None, focal_length, False),
        )
        focus = Surface(lens, air, Plane(CoordinateSystem(z=focal_length)))
        rays = RealRays(
            x=be.zeros(3),
            y=be.array([0.0, 3.0, 7.0]),
            z=be.full(3, -5.0),
            L=be.zeros(3),
            M=be.zeros(3),
            N=be.ones(3),
            intensity=be.ones(3),
            wavelength=be.full(3, 0.55),
        )

        lens.trace(rays)
        focus.trace(rays)

        assert_allclose(rays.x, 0.0, rtol=0, atol=1e-12)
        assert_allclose(rays.y, 0.0, rtol=0, atol=1e-12)
        assert_allclose(rays.z, focal_length, rtol=0, atol=1e-12)
        # Equal phase at the ideal focus includes the signed off-axis paths.
        assert_allclose(rays.opd, rays.opd[0], rtol=0, atol=1e-12)
        # The axial ray has zero lens phase: 5 mm incident plus oriented f.
        # For these ~40 mm float64 paths, 1e-12 mm allows only roundoff.
        assert_allclose(rays.opd, 5.0 + focal_length, rtol=0, atol=1e-12)

    def test_flip(self, surface):
        f_initial = be.copy(surface.interaction_model.f)
        surface.interaction_model.flip()
        assert_allclose(surface.interaction_model.f, f_initial)

    def test_to_dict(self, surface):
        data = surface.interaction_model.to_dict()
        assert "focal_length" in data
        assert data["focal_length"] == 42

    def test_from_dict(self, surface):
        data = surface.interaction_model.to_dict()
        data["material_pre"] = None
        assert surface.interaction_model.from_dict(data, None)


WAVELENGTH = 0.85


def ideal_lens_system(
    object_distance=be.inf,
    image_distance=12.5,
    n_image=1.0,
    focal_length=12.5,
    stop_distance=0.0,
    field=("angle", 5.0),
):
    """An ideal lens behind the stop, with a field on axis and one off axis."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=object_distance)
    lens.surfaces.add(index=1, thickness=stop_distance, is_stop=True)
    lens.surfaces.add(
        index=2,
        surface_type="paraxial",
        f=focal_length,
        thickness=image_distance,
        material=IdealMaterial(n_image),
    )
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=4.0)
    lens.fields.set_type(field_type=field[0])
    lens.fields.add(y=0)
    lens.fields.add(y=field[1])
    lens.wavelengths.add(value=WAVELENGTH, is_primary=True)
    return lens


def rms_wavefront(lens, field):
    """RMS wavefront error in waves."""
    wavefront = Wavefront(lens, num_rays=8, distribution="hexapolar")
    opd = be.to_numpy(wavefront.get_data(field, WAVELENGTH).opd)
    return float(opd.std())


def singlet_and_ideal_lens():
    """An aberrated, dispersive singlet that leaves a converging beam."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=60.0)
    lens.surfaces.add(index=1, radius=30.0, thickness=4.0, material="N-SF11")
    lens.surfaces.add(index=2, radius=-40.0, thickness=5.0, is_stop=True)
    lens.surfaces.add(index=3, surface_type="paraxial", f=20.0, thickness=10.0)
    lens.surfaces.add(index=4)
    lens.set_aperture(aperture_type="EPD", value=6.0)
    lens.fields.set_type(field_type="object_height")
    lens.fields.add(y=0)
    lens.fields.add(y=3)
    lens.wavelengths.add(value=WAVELENGTH, is_primary=True)
    return lens


class TestRefractedPath:
    """An ideal lens images every object point without wavefront error."""

    @pytest.mark.parametrize("field", [(0, 0), (0, 1)], ids=["axis", "off_axis"])
    @pytest.mark.parametrize("stop_distance", [0.0, 12.5, 30.0])
    def test_collimated_light(self, stop_distance, field, set_test_backend):
        lens = ideal_lens_system(stop_distance=stop_distance)
        assert rms_wavefront(lens, field) < 1e-5

    @pytest.mark.parametrize("field", [(0, 0), (0, 1)], ids=["axis", "off_axis"])
    def test_finite_object(self, field, set_test_backend):
        lens = ideal_lens_system(25.0, 25.0, field=("object_height", 2.0))
        assert rms_wavefront(lens, field) < 1e-5

    @pytest.mark.parametrize("field", [(0, 0), (0, 1)], ids=["axis", "off_axis"])
    def test_image_in_a_medium(self, field, set_test_backend):
        lens = ideal_lens_system(image_distance=12.5 * 1.33, n_image=1.33)
        assert rms_wavefront(lens, field) < 1e-5

    @pytest.mark.parametrize("focal_length", [12.5, -12.5])
    def test_collimated_light_on_axis_in_air_is_unchanged(
        self, focal_length, set_test_backend
    ):
        """On axis in air the path is f - sqrt(r^2 + f^2), with the sign of f."""
        lens = ideal_lens_system(focal_length=focal_length)
        height = be.linspace(-2.0, 2.0, 9)
        zero = be.zeros_like(height)
        one = be.ones_like(height)
        rays = RealRays(
            height, 0.5 * height, zero, zero, zero, one, one, WAVELENGTH * one
        )
        lens.surfaces[2].interaction_model.interact_real_rays(rays)

        r2 = height**2 + (0.5 * height) ** 2
        root = be.copysign(be.sqrt(r2 + focal_length**2), be.array(focal_length))
        assert_allclose(rays.opd, focal_length - root, rtol=0, atol=1e-13)

    @pytest.mark.parametrize("field", [(0, 0), (0, 1)], ids=["axis", "off_axis"])
    @pytest.mark.parametrize("rx", [math.pi / 2, -math.pi / 2])
    def test_finite_object_after_a_fold(self, rx, field, set_test_backend):
        """The vergence keeps its sign after a mirror, for both lens mounts."""
        lens = Optic()
        lens.surfaces.add(index=0, x=0.0, y=0.0, z=-20.0)
        lens.surfaces.add(
            index=1, x=0.0, y=0.0, z=0.0, rx=math.pi / 4, material="mirror"
        )
        lens.surfaces.add(
            index=2,
            surface_type="paraxial",
            f=12.5,
            is_stop=True,
            x=0.0,
            y=5.0,
            z=0.0,
            rx=rx,
        )
        lens.surfaces.add(index=3, x=0.0, y=30.0, z=0.0, rx=rx)
        lens.set_aperture(aperture_type="EPD", value=4.0)
        lens.fields.set_type(field_type="object_height")
        lens.fields.add(y=0)
        lens.fields.add(y=1)
        lens.wavelengths.add(value=WAVELENGTH, is_primary=True)

        model = lens.surfaces[2].interaction_model
        assert_allclose(model._incident_vergence(WAVELENGTH), 1 / 25.0)
        assert rms_wavefront(lens, field) < 1e-5

    def test_vergence_matches_the_paraxial_trace(self, set_test_backend):
        lens = singlet_and_ideal_lens()
        y, u = lens.paraxial.trace_generic(0.0, 0.01, -60.0, WAVELENGTH)
        vergence = lens.surfaces[3].interaction_model._incident_vergence(WAVELENGTH)
        assert_allclose(vergence, u[2] / y[3])

    def test_each_ray_is_independent(self, set_test_backend):
        """Tracing a ray alone or in a bundle of two colors gives one path."""
        lens = singlet_and_ideal_lens()
        height = be.array([0.1, 0.4, 0.8, -0.6])
        wavelengths = be.array([0.5, 0.85, 0.5, 0.85])
        zero, one = be.zeros_like(height), be.ones_like(height)
        slope = be.sin(height / 60.0), be.cos(height / 60.0)

        def trace(pick):
            rays = RealRays(
                zero[pick],
                zero[pick],
                zero[pick] - 60.0,
                zero[pick],
                slope[0][pick],
                slope[1][pick],
                one[pick],
                wavelengths[pick],
            )
            return be.to_numpy(lens.surfaces.trace(rays).opd)

        together = trace(slice(None))
        alone = [trace(slice(k, k + 1))[0] for k in range(4)]
        assert_allclose(together, alone, rtol=0, atol=1e-12)

    def test_lens_at_an_intermediate_image(self, set_test_backend):
        """The vergence is infinite at a field lens, and the path stays finite."""
        lens = Optic()
        lens.surfaces.add(index=0, thickness=be.inf)
        lens.surfaces.add(
            index=1, surface_type="paraxial", f=20.0, thickness=20.0, is_stop=True
        )
        lens.surfaces.add(index=2, surface_type="paraxial", f=10.0, thickness=20.0)
        lens.surfaces.add(index=3, surface_type="paraxial", f=10.0, thickness=20.0)
        lens.surfaces.add(index=4)
        lens.set_aperture(aperture_type="EPD", value=4.0)
        lens.fields.set_type(field_type="angle")
        lens.fields.add(y=0)
        lens.fields.add(y=3)
        lens.wavelengths.add(value=WAVELENGTH, is_primary=True)
        assert rms_wavefront(lens, (0, 0)) < 1e-5
        assert rms_wavefront(lens, (0, 1)) < 1e-5

    @pytest.mark.parametrize("steps", [[0, 1, 2, 3], [1, 2, 3]])
    def test_sequence_with_a_finite_object(self, steps, set_test_backend):
        """A sequence sees the object of its base optic, also if it omits it."""
        lens = ideal_lens_system(25.0, 25.0, field=("object_height", 2.0))
        sequence = lens.add_sequence("imaging", steps)
        model = sequence.surfaces[-2].interaction_model
        assert_allclose(model._incident_vergence(WAVELENGTH), 1 / 25.0)

        rays = lens.trace(0.0, 1.0, WAVELENGTH, 6, "hexapolar")
        sequenced = sequence.trace(0.0, 1.0, WAVELENGTH, 6, "hexapolar")
        assert_allclose(sequenced.opd, rays.opd, rtol=0, atol=1e-12)

    def test_second_pass_of_a_sequence(self, set_test_backend):
        """The second pass sees the lens, then the mirror, before it."""
        lens = Optic()
        lens.surfaces.add(index=0, thickness=be.inf)
        lens.surfaces.add(
            index=1, surface_type="paraxial", f=25.0, thickness=10.0, is_stop=True
        )
        lens.surfaces.add(index=2)
        lens.set_aperture(aperture_type="EPD", value=4.0)
        lens.fields.set_type(field_type="angle")
        lens.fields.add(y=0)
        lens.wavelengths.add(value=WAVELENGTH, is_primary=True)
        sequence = lens.add_sequence("double_pass", [0, 1, (2, "reflect"), 1])

        model = sequence.surfaces[-1].interaction_model
        # The focus is 25 mm from the lens, and the light has travelled 20 mm.
        assert_allclose(model._incident_vergence(WAVELENGTH), -1 / 5.0)

    def test_surfaces_without_an_object(self, set_test_backend):
        """The first surface of a bare chain acts on collimated light."""
        air = IdealMaterial(1.0)
        first = Surface(
            None,
            air,
            Plane(CoordinateSystem()),
            interaction_model=ThinLensInteractionModel(None, 20.0, False),
        )
        second = Surface(
            first,
            air,
            Plane(CoordinateSystem(z=5.0)),
            interaction_model=ThinLensInteractionModel(None, 30.0, False),
        )
        vergence = second.interaction_model._incident_vergence(WAVELENGTH)
        assert_allclose(vergence, -1 / 15.0)


@pytest.mark.parametrize("turn", [{}, {"rx": math.pi}, {"ry": math.pi}])
@pytest.mark.parametrize("reflective", [False, True])
@pytest.mark.parametrize("folds", [0, 1, 2])
def test_incident_vergence_after_a_phase_surface(
    set_test_backend, folds, reflective, turn
):
    """The vergence at an ideal lens behind a phase surface must be that of real
    rays, for each direction of travel and orientation of the phase surface."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    z, direction = 0.0, 1
    for k in range(folds):
        lens.surfaces.add(index=1 + k, z=z, material="mirror")
        direction = -direction
        z += 30.0 * direction
    # A phase profile that focuses a collimated beam at 200 mm.
    profile = RadialPhaseProfile([-math.pi / (WAVELENGTH * 1e-3 * 200.0)])
    k = folds + 1
    lens.surfaces.add(
        index=k,
        z=z,
        phase_profile=profile,
        is_stop=True,
        material="mirror" if reflective else "air",
        **turn,
    )
    direction = -direction if reflective else direction
    lens.surfaces.add(
        index=k + 1, z=z + 20.0 * direction, surface_type="paraxial", f=50.0
    )
    lens.surfaces.add(index=k + 2, z=z + 70.0 * direction)
    lens.set_aperture(aperture_type="EPD", value=1.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(value=WAVELENGTH, is_primary=True)

    y = 0.01
    rays = RealRays(0.0, y, -10.0, 0.0, 0.0, 1.0, 1.0, WAVELENGTH)
    for surface in lens.surfaces[1 : k + 1]:
        surface.trace(rays)
    # Slope per distance travelled, over the height at the lens 20 mm further.
    slope = rays.M / be.abs(rays.N)
    expected = slope / (rays.y + 20.0 * slope)

    model = lens.surfaces[k + 1].interaction_model
    assert_allclose(model._incident_vergence(WAVELENGTH), expected, rtol=1e-6)
