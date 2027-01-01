from __future__ import annotations

import warnings
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

import optiland.backend as be
from optiland.aperture import BaseSystemAperture
from optiland.apodization import GaussianApodization
from optiland.fields import FieldGroup, ParaxialImageHeightField
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.rays import create_polarization
from optiland.samples.microscopes import Microscope20x
from optiland.samples.objectives import CookeTriplet, HeliarLens
from optiland.surfaces import SurfaceGroup
from optiland.surfaces.factories.material_factory import MaterialFactory
from optiland.wavelength import WavelengthGroup
from tests.utils import assert_allclose


def singlet_infinite_object():
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        thickness=7,
        radius=43.7354,
        is_stop=True,
        material="N-SF11",
    )
    lens.surfaces.add(index=2, radius=-46.2795, thickness=50)
    lens.surfaces.add(index=3)

    lens.set_aperture(aperture_type="EPD", value=25)

    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)

    lens.wavelengths.add(value=0.5, is_primary=True)

    return lens


def singlet_finite_object():
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=50)
    lens.surfaces.add(
        index=1,
        thickness=7,
        radius=43.7354,
        is_stop=True,
        material="N-SF11",
    )
    lens.surfaces.add(index=2, radius=-46.2795, thickness=50)
    lens.surfaces.add(index=3)

    lens.set_aperture(aperture_type="EPD", value=25)

    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)

    lens.wavelengths.add(value=0.5, is_primary=True)

    return lens


def _thickness_pickup_lens(source=1, target=3, scale=2.0):
    """Six-surface lens with a pickup (gaps 1..4 are 4, 5, 7, 20 before it)."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, radius=50.0, thickness=4.0, is_stop=True)
    lens.surfaces.add(index=2, radius=-80.0, thickness=5.0)
    lens.surfaces.add(index=3, radius=60.0, thickness=7.0)
    lens.surfaces.add(index=4, radius=-120.0, thickness=20.0)
    lens.surfaces.add(index=5)
    lens.pickups.add(
        source_surface_idx=source,
        attr_type="thickness",
        target_surface_idx=target,
        scale=scale,
    )
    lens.updater.update()
    return lens


def _gap(lens, index):
    return float(be.to_numpy(lens.surfaces.get_thickness(index))[0])


def _gaps(lens):
    return [_gap(lens, i) for i in range(1, 5)]


class TestOptic:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.optic = Optic()

    def test_initialization(self, set_test_backend):
        assert self.optic.aperture is None
        assert self.optic.fields.field_definition is None
        assert isinstance(self.optic.surfaces, SurfaceGroup)
        assert isinstance(self.optic.fields, FieldGroup)
        assert isinstance(self.optic.wavelengths, WavelengthGroup)
        assert self.optic.polarization == "ignore"
        assert not self.optic.obj_space_telecentric

    def test_add_surface(self, set_test_backend):
        self.optic.surfaces.add(
            index=0,
            surface_type="standard",
            material="SF11",
            thickness=5,
        )
        assert len(self.optic.surfaces) == 1

    def test_add_field(self, set_test_backend):
        self.optic.fields.add(10.0, 5.0)
        assert len(self.optic.fields.fields) == 1
        assert self.optic.fields.fields[0].y == 10.0
        assert self.optic.fields.fields[0].x == 5.0

    def test_add_wavelength(self, set_test_backend):
        self.optic.wavelengths.add(0.55, is_primary=True)
        assert len(self.optic.wavelengths.wavelengths) == 1
        assert self.optic.wavelengths.wavelengths[0].value == 0.55
        assert self.optic.wavelengths.wavelengths[0].is_primary

    def test_set_aperture(self, set_test_backend):
        self.optic.set_aperture("EPD", 5.0)
        assert isinstance(self.optic.aperture, BaseSystemAperture)
        assert self.optic.aperture.ap_type == "EPD"
        assert self.optic.aperture.value == 5.0

    def test_set_field_type(self, set_test_backend):
        self.optic.fields.set_type("paraxial_image_height")
        assert isinstance(self.optic.fields.field_definition, ParaxialImageHeightField)

    def test_set_comment(self, set_test_backend):
        self.optic.surfaces.add(
            index=0,
            surface_type="standard",
            material="SF11",
            thickness=5,
            comment="Object surface",
        )
        self.optic.surfaces.add(
            index=1,
            surface_type="standard",
            material="SF11",
            thickness=5,
            comment="First surface",
        )

        assert self.optic.surfaces[0].comment == "Object surface"
        assert self.optic.surfaces[1].comment == "First surface"

    def test_set_radius(self, set_test_backend):
        self.optic.surfaces.add(
            index=0,
            surface_type="standard",
            material="SF11",
            thickness=5,
        )
        self.optic.updater.set_radius(10.0, 0)
        assert self.optic.surfaces[0].geometry.radius == 10.0

    def test_set_conic(self, set_test_backend):
        self.optic.surfaces.add(
            index=0,
            surface_type="standard",
            material="SF11",
            thickness=5,
        )
        self.optic.updater.set_conic(-1.0, 0)
        assert self.optic.surfaces[0].geometry.k == -1.0

    def test_set_thickness(self, set_test_backend):
        self.optic.surfaces.add(
            index=0,
            surface_type="standard",
            material="air",
            thickness=5,
        )
        self.optic.surfaces.add(
            index=1,
            surface_type="standard",
            material="SF11",
            thickness=5,
        )
        self.optic.surfaces.add(
            index=2,
            surface_type="standard",
            material="air",
            thickness=10,
        )
        self.optic.updater.set_thickness(10.0, 1)
        assert self.optic.surfaces.get_thickness(1) == 10.0

    def test_set_index(self, set_test_backend):
        self.optic.surfaces.add(
            index=0,
            surface_type="standard",
            material="air",
            thickness=5,
        )
        self.optic.surfaces.add(
            index=1,
            surface_type="standard",
            material="air",
            thickness=5,
        )
        self.optic.surfaces.add(
            index=2,
            surface_type="standard",
            material="air",
            thickness=10,
        )
        self.optic.updater.set_index(1.5, 1)
        assert self.optic.surfaces[1].material_post.n(1) == 1.5

    def test_set_material(self, set_test_backend):
        self.optic.surfaces.add(
            index=0,
            surface_type="standard",
            material="air",
            thickness=5,
        )
        self.optic.surfaces.add(
            index=1,
            surface_type="standard",
            material="air",
            thickness=5,
        )
        self.optic.surfaces.add(
            index=2,
            surface_type="standard",
            material="air",
            thickness=10,
        )
        surface_number = 1
        material_post = MaterialFactory._configure_post_material("N-BK7")
        self.optic.updater.set_material(material_post, surface_number)
        surface = self.optic.surfaces[surface_number]
        assert surface.material_post == material_post

    def test_set_asphere_coeff(self, set_test_backend):
        self.optic.surfaces.add(
            index=0,
            surface_type="even_asphere",
            material="air",
            thickness=5,
            coefficients=[0.0, 0.0, 0.0],
        )
        self.optic.updater.set_asphere_coeff(0.1, 0, 2)
        assert self.optic.surfaces[0].geometry.coefficients[2] == 0.1

    def test_set_polarization(self, set_test_backend):
        self.optic.updater.set_polarization("ignore")
        assert self.optic.polarization == "ignore"

    def test_optic_default_apodization(self, set_test_backend):
        assert self.optic.apodization is None

    def test_optic_set_apodization(self, set_test_backend):
        gaussian_apod = GaussianApodization(sigma=0.5)
        self.optic.updater.set_apodization(gaussian_apod)
        assert self.optic.apodization == gaussian_apod, "Apodization not set correctly"

        # Test setting with a non-Apodization type
        with pytest.raises(ValueError):
            self.optic.updater.set_apodization("not_an_apodization_object")

    def test_set_invalid_polarization(self, set_test_backend):
        with pytest.raises(ValueError):
            self.optic.updater.set_polarization("invalid")

    def test_set_pickup(self, set_test_backend):
        self.optic.surfaces.add(
            index=0,
            surface_type="standard",
            material="air",
            thickness=5,
        )
        self.optic.surfaces.add(
            index=1,
            surface_type="standard",
            material="air",
            thickness=5,
        )
        self.optic.pickups.add(0, "radius", 1, scale=2, offset=1)
        assert len(self.optic.pickups) == 1

    def test_clear_pickups(self, set_test_backend):
        self.optic.surfaces.add(
            index=0,
            surface_type="standard",
            material="air",
            thickness=5,
        )
        self.optic.surfaces.add(
            index=1,
            surface_type="standard",
            material="air",
            thickness=5,
        )
        self.optic.pickups.add(0, "radius", 1, scale=2, offset=1)
        self.optic.pickups.clear()
        assert len(self.optic.pickups) == 0

    def test_set_solve(self, set_test_backend):
        optic = HeliarLens()
        optic.solves.add("marginal_ray_height", 6, height=10)
        assert len(optic.solves) == 1

    def test_clear_solves(self, set_test_backend):
        optic = HeliarLens()
        optic.solves.add("marginal_ray_height", 6, height=10)
        optic.solves.clear()
        assert len(optic.solves) == 0

    def test_scale_system(self, set_test_backend):
        self.optic.surfaces.add(
            index=0,
            surface_type="standard",
            material="air",
            radius=10,
            thickness=5,
        )
        self.optic.set_aperture("EPD", 5.0)
        self.optic.updater.scale_system(2)
        assert self.optic.surfaces[0].geometry.radius == 2 * 10.0
        assert self.optic.aperture.value == 2 * 5.0

    def test_reset(self, set_test_backend):
        self.optic.surfaces.add(
            index=0,
            surface_type="standard",
            material="air",
            radius=10,
            thickness=5,
        )
        self.optic.reset()
        assert self.optic.aperture is None
        assert self.optic.fields.field_definition is None
        assert len(self.optic.surfaces) == 0
        assert len(self.optic.fields.fields) == 0
        assert len(self.optic.wavelengths.wavelengths) == 0
        assert len(self.optic.pickups) == 0
        assert len(self.optic.solves) == 0

    def test_n(self, set_test_backend):
        self.optic.surfaces.add(
            index=0,
            surface_type="standard",
            material="air",
            radius=10,
            thickness=5,
        )
        self.optic.wavelengths.add(0.55, is_primary=True)
        n_values = self.optic.surfaces.n(self.optic.primary_wavelength)
        assert len(n_values) == 1

    def test_update_paraxial(self, set_test_backend):
        lens = HeliarLens()
        lens.updater.update_paraxial()
        # This test is just to ensure the method runs without error

    def test_update(self, set_test_backend):
        lens = HeliarLens()
        lens.updater.update()
        # This test is just to ensure the method runs without error

    def test_image_solve(self, set_test_backend):
        lens = HeliarLens()
        lens.updater.image_solve()
        # This test is just to ensure the method runs without error

    @pytest.mark.parametrize("image_index", [1.5, 1.0])
    def test_image_solve_focuses_in_last_gap(self, set_test_backend, image_index):
        """The solve zeroes the marginal height even if the image material
        differs from the medium of the last gap."""
        lens = Optic()
        lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
        lens.surfaces.add(
            index=1, surface_type="paraxial", f=50.0, thickness=20.0, is_stop=True
        )
        lens.surfaces.add(
            index=2, radius=be.inf, thickness=30.0, material=IdealMaterial(n=1.5)
        )
        lens.surfaces.add(index=3, material=IdealMaterial(n=image_index))
        lens.set_aperture("EPD", 2.5)
        lens.fields.set_type("angle")
        lens.fields.add(y=0)
        lens.wavelengths.add(0.55, is_primary=True)

        lens.updater.image_solve()

        ya, _ = lens.paraxial.marginal_ray()
        assert_allclose(ya[-1, 0], 0.0, atol=1e-10)
        # Focus in air would be 50 mm behind the lens; the plate starts at
        # z = 20, so the remaining 30 mm of air become 45 mm in n = 1.5.
        assert_allclose(lens.surfaces[-1].geometry.cs.z, 65.0)
        assert_allclose(lens.surfaces[-2].thickness, 45.0)

    def test_trace(self, set_test_backend):
        lens = HeliarLens()
        rays = lens.trace(0.0, 0.0, 0.55)
        assert rays is not None

    def test_trace_generic(self, set_test_backend):
        lens = HeliarLens()
        rays = lens.trace_generic(0.0, 0.0, 0.0, 0.0, 0.55)
        assert rays is not None

    def test_trace_respects_grad_mode(self, set_test_backend):
        """Tracing runs free of autograd bookkeeping when gradients are
        globally disabled, and stays fully differentiable when enabled."""
        if be.get_backend() != "torch":
            pytest.skip("torch-only behavior")
        import torch

        # the test fixture enables grad mode; exercise the disabled branch
        was_enabled = be.grad_mode.requires_grad
        be.grad_mode.disable()
        try:
            rays = HeliarLens().trace(0.0, 0.0, 0.55, num_rays=16)
            assert not rays.x.requires_grad
        finally:
            if was_enabled:
                be.grad_mode.enable()

        with be.grad_mode.temporary_enable():
            lens = HeliarLens()
            geometry = lens.surfaces.surfaces[1].geometry
            radius = torch.tensor(
                float(be.to_numpy(geometry.radius)),
                dtype=getattr(torch, f"float{be.get_precision()}"),
                requires_grad=True,
            )
            geometry.radius = radius
            traced = lens.trace(0.0, 0.0, 0.55, num_rays=16)
            loss = (traced.x**2 + traced.y**2).sum()
            loss.backward()
        assert radius.grad is not None
        assert bool(torch.isfinite(radius.grad))

    def test_trace_without_recording(self, set_test_backend):
        """record=False returns identical rays but stores no per-surface
        snapshots, halving peak memory for large traces."""
        recorded = HeliarLens().trace(0.0, 0.0, 0.55, num_rays=32)

        lens = HeliarLens()
        rays = lens.trace(0.0, 0.0, 0.55, num_rays=32, record=False)

        assert_allclose(be.to_numpy(rays.x), be.to_numpy(recorded.x))
        assert_allclose(be.to_numpy(rays.i), be.to_numpy(recorded.i))
        for surface in lens.surfaces.surfaces:
            assert be.size(surface.x) == 0
            assert be.size(surface.intensity) == 0

    def test_trace_invalid_field(self, set_test_backend):
        lens = HeliarLens()
        with pytest.raises(ValueError):
            lens.trace(0.0, 2.0, 0.55)

    def test_trace_generic_invalid_field(self, set_test_backend):
        lens = HeliarLens()
        with pytest.raises(ValueError):
            lens.trace_generic(0.0, 0.0, 0.0, 2.0, 0.55)

    def test_trace_generic_invalid_pupil(self, set_test_backend):
        lens = HeliarLens()
        with pytest.raises(ValueError):
            lens.trace_generic(0.0, 5.0, 0.0, 0.0, 0.55)

    def test_trace_polarized(self, set_test_backend):
        lens = HeliarLens()
        state = create_polarization("unpolarized")
        lens.updater.set_polarization(state)
        rays = lens.trace(0.0, 0.0, 0.55)
        assert rays is not None

    def test_object_property(self, set_test_backend):
        assert self.optic.object_surface is None

    def test_image_surface_property(self, set_test_backend):
        self.optic.surfaces.add(
            index=0,
            surface_type="standard",
            material="air",
            radius=10,
            thickness=5,
        )
        assert self.optic.image_surface is self.optic.surfaces[0]

    def test_total_track_property(self, set_test_backend):
        lens = HeliarLens()
        assert lens.total_track == 12.1357

    def test_total_track_error(self, set_test_backend):
        lens = HeliarLens()
        # manually remove all but first surface
        for k in range(len(lens.surfaces) - 1, 0, -1):
            lens.surfaces.remove(k)
        with pytest.raises(ValueError):
            _ = lens.total_track

    def test_total_track_non_monotonic_positions(self, set_test_backend):
        """total_track is the span of the positions, not last minus first."""
        lens = Optic()
        lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
        lens.surfaces.add(index=1, radius=be.inf, thickness=10.0, is_stop=True)
        lens.surfaces.add(index=2, radius=be.inf, thickness=-15.0)
        lens.surfaces.add(index=3)
        # positions of surfaces 1..3: 0, 10, -5
        assert_allclose(lens.total_track, 15.0)

    def test_polarization_state_property(self, set_test_backend):
        lens = HeliarLens()
        assert lens.polarization_state is None

        state = create_polarization("unpolarized")
        lens.updater.set_polarization(state)
        assert lens.polarization_state == state

    def test_polarization_state_error(self, set_test_backend):
        lens = HeliarLens()
        lens.polarization = "invalid"
        with pytest.raises(ValueError):
            _ = lens.polarization_state

    def test_to_dict(self, set_test_backend):
        lens = HeliarLens()
        lens.updater.set_apodization(GaussianApodization(sigma=0.5))
        lens_dict = lens.to_dict()
        assert isinstance(lens_dict, dict)
        assert "apodization" in lens_dict
        assert lens_dict["apodization"]["type"] == "GaussianApodization"
        assert lens_dict["apodization"]["sigma"] == 0.5

    def test_from_dict(self, set_test_backend):
        lens = HeliarLens()
        lens.updater.set_apodization(GaussianApodization(sigma=0.5))
        basic_dict = lens.to_dict()

        new_optic = Optic.from_dict(basic_dict)
        assert isinstance(new_optic, Optic)
        assert isinstance(new_optic.apodization, GaussianApodization)

        basic_dict.pop("apodization", None)
        new_optic = Optic.from_dict(basic_dict)
        assert new_optic.apodization is None

    def test_invalid_field_type(self, set_test_backend):
        with pytest.raises(ValueError):
            self.optic.fields.set_type("invalid")

    def test_no_stop(self, set_test_backend):
        for surface in self.optic.surfaces:
            surface.is_stop = False
        with pytest.raises(ValueError):
            _ = self.optic.surfaces.stop_index

    def test_add_infinite_object(self):  # do not test for torch backend
        lens1 = singlet_infinite_object()
        lens2 = singlet_infinite_object()
        lens_combined = lens1 + lens2
        assert lens_combined.surfaces.num_surfaces == 6

        # test that a ray trace through the combined lens works
        rays = lens_combined.trace(
            Hx=0, Hy=0, distribution="random", num_rays=42, wavelength=0.5
        )
        assert rays is not None

    def test_add_finite_object(self):  # do not test for torch backend
        lens1 = singlet_finite_object()
        lens2 = singlet_finite_object()
        lens_combined = lens1 + lens2
        assert lens_combined.surfaces.num_surfaces == 6

        # test that a ray trace through the combined lens works
        rays = lens_combined.trace(
            Hx=0, Hy=0, distribution="random", num_rays=42, wavelength=0.5
        )
        assert rays is not None

    def test_invalid_coordinate_system(self, set_test_backend):
        with pytest.raises(ValueError):
            self.optic.surfaces.add(index=0, radius=be.inf, z=-100)
            self.optic.surfaces.add(
                index=1, radius=be.inf, z=0, dx=15
            )  # cannot use dx or dy with abs. z

    def test_flip_optic(self, set_test_backend):
        lens = HeliarLens()
        lens.surfaces.set_fresnel_coatings()
        radii_orig = be.copy(lens.surfaces.radii)
        radii_orig = radii_orig[~be.isinf(radii_orig)]  # ignore inf
        n_orig = be.copy(lens.surfaces.n(0.55))
        lens.updater.flip()
        radii_flipped = be.copy(lens.surfaces.radii)
        radii_flipped = radii_flipped[~be.isinf(radii_flipped)]  # ignore inf
        n_flipped = be.copy(lens.surfaces.n(0.55))
        assert_allclose(radii_orig, -be.flip(radii_flipped))
        assert_allclose(n_orig[:-1], be.flip(n_flipped[:-1]))

    @pytest.mark.parametrize(
        "n_obj, n_img",
        [(1.0, 1.5), (1.33, 1.0), (1.33, 1.5)],
    )
    def test_flip_preserves_immersed_media(self, set_test_backend, n_obj, n_img):
        lens = Optic()
        lens.surfaces.add(index=0, thickness=be.inf, material=IdealMaterial(n_obj))
        lens.surfaces.add(
            index=1, radius=50, thickness=5, material="N-BK7", is_stop=True
        )
        lens.surfaces.add(
            index=2, radius=-50, thickness=45, material=IdealMaterial(n_img)
        )
        lens.surfaces.add(index=3)
        lens.set_aperture("EPD", 10)
        lens.fields.set_type("angle")
        lens.fields.add(y=0)
        lens.wavelengths.add(0.55, is_primary=True)

        n_orig = be.copy(lens.surfaces.n(0.55))
        f2_orig = lens.paraxial.f2()

        lens.updater.flip()
        n_flipped = be.copy(lens.surfaces.n(0.55))
        assert_allclose(n_flipped[:-1], be.flip(n_orig[:-1]))
        assert_allclose(n_flipped[-1], n_orig[-1])

        lens.updater.flip()
        assert_allclose(lens.surfaces.n(0.55), n_orig)
        assert_allclose(lens.paraxial.f2(), f2_orig)

    def test_flip_microscope20x_preserves_image_medium(self, set_test_backend):
        lens = Microscope20x()
        wl = lens.primary_wavelength
        n_orig = be.copy(lens.surfaces.n(wl))
        f2_orig = lens.paraxial.f2()

        lens.updater.flip()
        assert_allclose(lens.surfaces.n(wl)[:-1], be.flip(n_orig[:-1]))

        lens.updater.flip()
        assert_allclose(lens.surfaces.n(wl), n_orig)
        assert_allclose(lens.paraxial.f2(), f2_orig)

    def test_invalid_flip(self, set_test_backend):
        lens = Optic()
        with pytest.raises(ValueError):
            lens.updater.flip()

    def test_flip_solves_pickups(self, set_test_backend):
        lens = Optic()

        lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
        lens.surfaces.add(
            index=1, radius=100, thickness=4, material="SK16", is_stop=True
        )
        lens.surfaces.add(index=2, radius=-1000, thickness=20)
        lens.surfaces.add(index=3)
        lens.set_aperture(aperture_type="EPD", value=10.0)
        lens.fields.set_type(field_type="angle")
        lens.fields.add(y=0)
        lens.wavelengths.add(value=0.5876, is_primary=True)

        lens.solves.add("quick_focus")
        lens.pickups.add(
            source_surface_idx=1,
            attr_type="radius",
            target_surface_idx=2,
            scale=-1,
            offset=0,
        )
        lens.updater.update()
        lens.updater.flip()
        assert lens.pickups.pickups[0].source_surface_idx == 2
        assert lens.pickups.pickups[0].target_surface_idx == 1

    def test_flip_thickness_pickup_shapes(self, set_test_backend):
        lens = _thickness_pickup_lens()
        lens.updater.flip()
        for surf in lens.surfaces:
            assert be.to_numpy(surf.thickness).ndim == 0
            assert be.to_numpy(surf.geometry.cs.z).ndim == 0

    def test_thickness_pickup_keeps_gradient(self, set_test_backend):
        if be.get_backend() != "torch":
            pytest.skip("torch-only behavior")
        import torch

        lens = _thickness_pickup_lens()
        g1 = torch.tensor(
            4.0, dtype=getattr(torch, f"float{be.get_precision()}"), requires_grad=True
        )
        lens.updater.set_thickness(g1, 1)
        lens.pickups.apply()
        lens.surfaces[3].thickness.backward()
        assert_allclose(g1.grad, 2.0)

    def test_flip_thickness_pickup(self, set_test_backend):
        lens = _thickness_pickup_lens()
        assert_allclose(_gaps(lens), [4.0, 5.0, 8.0, 20.0])
        lens.updater.flip()
        gaps = _gaps(lens)
        assert_allclose(gaps, [8.0, 5.0, 4.0, 20.0])
        assert_allclose(gaps[0], 2.0 * gaps[2])

    @pytest.mark.parametrize(
        "source, target, new_source, new_target",
        [(1, 3, 3, 1), (4, 1, 4, 3), (1, 4, 3, 4), (2, 0, 2, 0)],
    )
    def test_flip_thickness_pickup_indices(
        self, set_test_backend, source, target, new_source, new_target
    ):
        lens = _thickness_pickup_lens(source=source, target=target)
        lens.updater.flip()
        pickup = lens.pickups.pickups[0]
        assert pickup.source_surface_idx == new_source
        assert pickup.target_surface_idx == new_target
        assert_allclose(_gap(lens, new_target), 2.0 * _gap(lens, new_source))

    def test_flip_thickness_pickup_twice(self, set_test_backend):
        lens = _thickness_pickup_lens()
        lens.updater.flip()
        lens.updater.flip()
        pickup = lens.pickups.pickups[0]
        assert (pickup.source_surface_idx, pickup.target_surface_idx) == (1, 3)
        assert_allclose(_gaps(lens), [4.0, 5.0, 8.0, 20.0])

    def test_flip_mixed_pickups(self, set_test_backend):
        lens = _thickness_pickup_lens()
        lens.pickups.add(
            source_surface_idx=1, attr_type="radius", target_surface_idx=3, scale=1.0
        )
        lens.updater.update()
        lens.updater.flip()
        thickness_pickup, radius_pickup = lens.pickups.pickups
        assert (
            thickness_pickup.source_surface_idx,
            thickness_pickup.target_surface_idx,
        ) == (3, 1)
        assert (radius_pickup.source_surface_idx, radius_pickup.target_surface_idx) == (
            4,
            2,
        )

    def test_remove_surface(self, set_test_backend):
        lens = singlet_infinite_object()

        num_surfaces_before = len(lens.surfaces)
        lens.surfaces.remove(index=2)
        assert len(lens.surfaces) == num_surfaces_before - 1

    @patch("optiland.visualization.SurfaceSagViewer")
    def test_plot_surface_sag(self, mock_viewer, set_test_backend):
        lens = singlet_infinite_object()

        lens.plot_surface_sag(
            surface_index=1, y_cross_section=2.0, x_cross_section=-2.0
        )
        mock_viewer.assert_called_once_with(lens)
        viewer_instance = mock_viewer.return_value
        viewer_instance.view.assert_called_once_with(
            surface_index=1,
            y_cross_section=2.0,
            x_cross_section=-2.0,
            fig_to_plot_on=None,
            max_extent=None,
            num_points_grid=50,
            buffer_factor=1.1,
        )


def test_flip_updates_thickness_attribute(set_test_backend):
    """
    Verify that Optic.flip() correctly updates the thickness attribute
    of each surface to maintain consistency with z-positions.

    From bug reported in issue #362
    """
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf, material="Air")
    lens.surfaces.add(index=1, material="N-BK7", thickness=7.0)
    lens.surfaces.add(index=2, material="SF5", thickness=2.5)
    lens.surfaces.add(index=3, material="Air", thickness=70.0)
    lens.surfaces.add(index=4, material="Air")

    lens.updater.flip()

    flipped_surfaces = lens.surfaces

    # Expected thicknesses after flip (reversed order)
    expected_thicknesses = [be.inf, 2.5, 7.0, 70.0, 0.0]

    # Assertions
    assert flipped_surfaces[0].thickness == expected_thicknesses[0]
    assert flipped_surfaces[1].thickness == expected_thicknesses[1]
    assert flipped_surfaces[2].thickness == expected_thicknesses[2]
    assert flipped_surfaces[3].thickness == expected_thicknesses[3]
    assert flipped_surfaces[4].thickness == expected_thicknesses[4]

    # Also verify relationship between thickness and z-position
    thicknesses = be.diff(
        be.array([surf.geometry.cs.z for surf in flipped_surfaces]),
        append=be.array([79.5]),
    )
    assert_allclose(thicknesses, expected_thicknesses)


def test_deepcopy_after_paraxial_update(set_test_backend):
    """On torch the paraxial semi-apertures carry autograd history (#1251)."""
    lens = CookeTriplet()
    lens.updater.update_paraxial()
    radius = float(be.to_numpy(lens.surfaces[1].geometry.radius))

    copied = deepcopy(lens)

    for original, copied_surface in zip(lens.surfaces, copied.surfaces, strict=True):
        assert_allclose(copied_surface.semi_aperture, original.semi_aperture)
    copied.set_radius(2 * radius, 1)
    assert_allclose(lens.surfaces[1].geometry.radius, radius)


def test_deepcopy_with_a_thickness_pickup(set_test_backend):
    lens = _thickness_pickup_lens()

    copied = deepcopy(lens)

    assert_allclose(_gaps(copied), _gaps(lens))


def test_deepcopy_after_a_trace(set_test_backend):
    lens = CookeTriplet()
    lens.trace(Hx=0, Hy=1, wavelength=0.55, num_rays=8, distribution="hexapolar")

    copied = deepcopy(lens)

    assert_allclose(copied.surfaces[-1].y, lens.surfaces[-1].y)


def test_deepcopy_detaches_only_the_copy(set_test_backend):
    if be.get_backend() != "torch":
        pytest.skip("torch-only behavior")
    lens = CookeTriplet()
    lens.updater.update_paraxial()

    copied = deepcopy(lens)

    assert lens.surfaces[1].semi_aperture.grad_fn is not None
    assert copied.surfaces[1].semi_aperture.grad_fn is None
    radius = copied.surfaces[1].geometry.radius
    assert radius.is_leaf
    assert radius.requires_grad


def _torch_leaf(value):
    """A leaf tensor that requires grad, in the precision of the active backend."""
    import torch

    dtype = getattr(torch, f"float{be.get_precision()}")
    return torch.tensor(value, dtype=dtype, requires_grad=True)


def _lens_with_tracked_radius():
    """CookeTriplet whose first radius is 1 / c, with c a leaf tensor (torch only).

    Returns the lens and c. The paraxial update also leaves semi-apertures
    with autograd history on the torch backend.
    """
    lens = CookeTriplet()
    c = _torch_leaf(1 / 22.0)
    lens.updater.set_radius(1.0 / c, 1)
    lens.updater.update_paraxial()
    return lens, c


def _warnings_about_the_copy(record):
    """The recorded warnings that may come from the copy code.

    PyTorch can emit unrelated warnings once per process (for example about
    converting a tensor that requires grad to a scalar), so those are left out.
    """
    return [
        w
        for w in record
        if "torch" not in Path(w.filename).parts
        and "requires_grad=True to a scalar" not in str(w.message)
    ]


def test_deepcopy_surface_after_paraxial_update(set_test_backend):
    """A direct copy of a surface works when its tensors have history (#1302)."""
    lens = CookeTriplet()
    lens.updater.update_paraxial()
    surface = lens.surfaces[1]
    radius = float(be.to_numpy(surface.geometry.radius))

    copied = deepcopy(surface)

    assert copied is not surface
    assert_allclose(copied.semi_aperture, surface.semi_aperture)
    assert_allclose(copied.geometry.radius, radius)
    copied.geometry.radius = be.array(2 * radius)
    assert_allclose(surface.geometry.radius, radius)


def test_deepcopy_surface_group_after_paraxial_update(set_test_backend):
    """A direct copy of a surface group works when its tensors have history."""
    lens = CookeTriplet()
    lens.updater.update_paraxial()

    copied = deepcopy(lens.surfaces)

    assert copied is not lens.surfaces
    assert len(copied) == len(lens.surfaces)
    for index, (original, new) in enumerate(zip(lens.surfaces, copied, strict=True)):
        assert new is not original
        assert new.geometry is not original.geometry
        assert new.interaction_model.parent_surface is new
        if index > 0:
            assert new.previous_surface is copied[index - 1]
        if original.semi_aperture is not None:
            assert_allclose(new.semi_aperture, original.semi_aperture)
        assert_allclose(new.geometry.radius, original.geometry.radius)
        assert_allclose(new.thickness, original.thickness)


def test_deepcopy_surface_detaches_a_tracked_radius(set_test_backend):
    if be.get_backend() != "torch":
        pytest.skip("torch-only behavior")
    lens, c = _lens_with_tracked_radius()
    original_radius = lens.surfaces[1].geometry.radius
    assert original_radius.grad_fn is not None

    copied = deepcopy(lens.surfaces[1])

    radius = copied.geometry.radius
    assert_allclose(radius, original_radius)
    assert radius.grad_fn is None
    assert not radius.requires_grad
    assert copied.semi_aperture.grad_fn is None
    # The original keeps its graph: a loss built from it still reaches c.
    loss = original_radius**2
    loss.backward()
    assert_allclose(c.grad, -2 / c.detach() ** 3)


def test_deepcopy_surface_group_detaches_a_tracked_radius(set_test_backend):
    if be.get_backend() != "torch":
        pytest.skip("torch-only behavior")
    lens, c = _lens_with_tracked_radius()
    original_radius = lens.surfaces[1].geometry.radius

    copied = deepcopy(lens.surfaces)

    radius = copied[1].geometry.radius
    assert_allclose(radius, original_radius)
    assert radius.grad_fn is None
    assert not radius.requires_grad
    assert copied[1].semi_aperture.grad_fn is None
    loss = original_radius**2
    loss.backward()
    assert_allclose(c.grad, -2 / c.detach() ** 3)


def test_deepcopy_surface_keeps_a_leaf_radius_as_a_leaf(set_test_backend):
    """A leaf tensor is copied as a new leaf that still requires grad."""
    if be.get_backend() != "torch":
        pytest.skip("torch-only behavior")
    lens = CookeTriplet()
    radius = _torch_leaf(30.0)
    lens.updater.set_radius(radius, 2)
    lens.updater.update_paraxial()
    assert lens.surfaces[1].semi_aperture.grad_fn is not None

    for copied in (deepcopy(lens.surfaces[2]), deepcopy(lens.surfaces)[2]):
        new_radius = copied.geometry.radius
        assert_allclose(new_radius, radius)
        assert new_radius.is_leaf
        assert new_radius.requires_grad
        assert new_radius.data_ptr() != radius.data_ptr()


def test_deepcopy_surface_group_keeps_a_shared_tensor_shared(set_test_backend):
    """One tensor with history that is used twice is one tensor in the copy.

    The copy of a surface group follows the copy of the whole optic.
    """
    if be.get_backend() != "torch":
        pytest.skip("torch-only behavior")
    lens = CookeTriplet()
    shared = 2.0 * _torch_leaf(3.0)
    lens.surfaces[1].semi_aperture = shared
    lens.surfaces[2].semi_aperture = shared

    from_group = deepcopy(lens.surfaces)
    from_optic = deepcopy(lens).surfaces

    for copied in (from_group, from_optic):
        assert copied[1].semi_aperture is copied[2].semi_aperture
        assert copied[1].semi_aperture is not shared
        assert copied[1].semi_aperture.grad_fn is None
        assert_allclose(copied[1].semi_aperture, shared)


def test_deepcopy_with_autograd_history_emits_no_warning(set_test_backend):
    lens = CookeTriplet()
    lens.updater.update_paraxial()

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        deepcopy(lens)
        deepcopy(lens.surfaces)
        deepcopy(lens.surfaces[1])

    assert _warnings_about_the_copy(record) == []


def test_add_optic_with_autograd_history_on_the_right(set_test_backend):
    """``lens + other`` copies the surfaces of ``other`` one by one."""
    lens = CookeTriplet()
    other = CookeTriplet()
    other.updater.update_paraxial()

    combined = lens + other

    assert len(combined.surfaces) == len(lens.surfaces) + len(other.surfaces) - 2
    assert_allclose(
        combined.surfaces[len(lens.surfaces) - 1].geometry.radius,
        other.surfaces[1].geometry.radius,
    )


def _mangin_mirror(index):
    """A mirror behind glass: the light passes the glass before and after it."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1, radius=-100, thickness=5, material=IdealMaterial(index), is_stop=True
    )
    lens.surfaces.add(index=2, radius=-150, thickness=-5, material="mirror")
    lens.surfaces.add(index=3, radius=-100, thickness=-60)
    lens.surfaces.add(index=4)
    lens.set_aperture("EPD", 20)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


@pytest.mark.parametrize("reloaded", [False, True])
@pytest.mark.parametrize("setter", ["set_material", "set_index"])
def test_new_glass_in_front_of_a_mirror_is_also_behind_it(
    set_test_backend, setter, reloaded
):
    lens = _mangin_mirror(1.5)
    if reloaded:
        lens = Optic.from_dict(lens.to_dict())
    value = IdealMaterial(1.8) if setter == "set_material" else 1.8
    getattr(lens.updater, setter)(value, 1)

    built = _mangin_mirror(1.8)
    assert_allclose(lens.surfaces.n(0.55), [1.0, 1.8, 1.8, 1.0, 1.0])
    # refraction, reflection and refraction, by hand (reduced angles, y = 1)
    y, nu = 1.0, 0.0
    nu -= y * (1.8 - 1.0) / -100
    y += nu * 5 / 1.8
    nu -= y * (-1.8 - 1.8) / -150
    y += nu * -5 / -1.8
    nu -= y * (-1.0 + 1.8) / -100
    focal_length = -1.0 / nu
    assert_allclose(be.abs(lens.paraxial.f2()), abs(focal_length))
    ray = lens.trace_generic(0, 0, 0, 1, 0.55)
    assert_allclose(ray.y, built.trace_generic(0, 0, 0, 1, 0.55).y)


def test_new_glass_reaches_every_mirror_in_a_row_but_no_refracting_surface(
    set_test_backend,
):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, thickness=20, material=IdealMaterial(1.5), is_stop=True)
    lens.surfaces.add(index=2, thickness=-15, material="mirror")
    lens.surfaces.add(index=3, thickness=20, material="mirror")
    lens.surfaces.add(index=4, thickness=5, material=IdealMaterial(1.6))
    lens.surfaces.add(index=5, thickness=-5, material="mirror")
    lens.surfaces.add(index=6)
    lens.updater.set_material(IdealMaterial(1.8), 1)
    assert_allclose(lens.surfaces.n(0.55), [1.0, 1.8, 1.8, 1.8, 1.6, 1.6, 1.0])
