from __future__ import annotations

import warnings

import numpy as np
import pytest

import optiland.backend as be
from optiland import optic
from optiland.environment import optic_at_temperature
from optiland.geometries import (
    BiconicGeometry,
    EvenAsphere,
    ForbesQ2dGeometry,
    ForbesQNormalSlopeGeometry,
    NurbsGeometry,
    Plane,
    PlaneGrating,
    StandardGeometry,
    StandardGratingGeometry,
)
from optiland.interactions.abbe_lens_interaction_model import (
    AbbeLensInteractionModel,
)
from optiland.interactions.refractive_reflective_model import RefractiveReflectiveModel
from optiland.materials import IdealMaterial
from optiland.paraxial_path import UnsupportedParaxialGeometryError
from optiland.phase import (
    BasePhaseProfile,
    ConstantPhaseProfile,
    GridPhaseProfile,
    HeightProfile,
    LinearGratingPhaseProfile,
    RadialPhaseProfile,
    WavelengthDependentPhaseProfile,
)
from optiland.rays import ParaxialRays
from optiland.samples.objectives import CookeTriplet
from optiland.solves import ChiefRayHeightThicknessSolve

from .utils import assert_allclose


def test_scale_standard():
    lens = optic.Optic()
    lens.surfaces.add(index=0, radius=10, thickness=5, material="Air")
    lens.surfaces.add(index=1)  # Add a second surface so first one is not "last"
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, StandardGeometry)
    assert surface.geometry.radius == 20
    assert surface.thickness == 10


def test_scale_even_asphere():
    lens = optic.Optic()
    # C1 (r^4) -> index 0. C2 (r^6) -> index 1.
    coeffs = [1e-3, 1e-5]
    lens.surfaces.add(
        index=0,
        radius=10,
        thickness=2,
        surface_type="even_asphere",
        coefficients=coeffs,
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, EvenAsphere)
    assert surface.geometry.radius == 20

    s = 2.0
    expected_c0 = coeffs[0] * s ** (1 - 2 * (0 + 1))
    expected_c1 = coeffs[1] * s ** (1 - 2 * (1 + 1))

    assert np.isclose(surface.geometry.coefficients[0], expected_c0)
    assert np.isclose(surface.geometry.coefficients[1], expected_c1)


def test_scale_odd_asphere():
    lens = optic.Optic()
    # odd asphere: z = ... + sum(Ci * r^(i+1))
    # i=0 -> r^1.
    coeffs = [1e-2, 1e-4]
    lens.surfaces.add(
        index=0, radius=10, surface_type="odd_asphere", coefficients=coeffs
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    s = 2.0
    expected_c0 = coeffs[0] * s ** (1 - (0 + 1))
    expected_c1 = coeffs[1] * s ** (1 - (1 + 1))

    assert np.isclose(surface.geometry.coefficients[0], expected_c0)
    assert np.isclose(surface.geometry.coefficients[1], expected_c1)


def test_scale_polynomial():
    lens = optic.Optic()
    # Cij * x^i * y^j
    # i=1, j=1 -> xy. s^(1-(1+1)) = s^-1.
    coeffs = [[0, 0], [0, 1e-3]]  # C11
    lens.surfaces.add(
        index=0, radius=10, surface_type="polynomial", coefficients=coeffs
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    s = 2.0
    # coeffs[1][1] is x^1 y^1
    expected = 1e-3 * s ** (1 - (1 + 1))
    assert np.isclose(surface.geometry.coefficients[1][1], expected)


def test_scale_chebyshev():
    lens = optic.Optic()
    coeffs = [[0, 0], [0, 1e-3]]
    lens.surfaces.add(
        index=0,
        radius=10,
        surface_type="chebyshev",
        coefficients=coeffs,
        norm_x=1.0,
        norm_y=1.0,
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    s = 2.0

    assert surface.geometry.norm_x == 2.0
    assert surface.geometry.norm_y == 2.0
    # Chebyshev coeffs scale linearly with s if norms are scaled
    assert surface.geometry.coefficients[1][1] == 1e-3 * s


def test_scale_zernike():
    lens = optic.Optic()
    coeffs = [0, 1e-3, 1e-4]
    lens.surfaces.add(
        index=0, radius=10, surface_type="zernike", coefficients=coeffs, norm_radius=1.0
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    s = 2.0

    assert surface.geometry.norm_radius == 2.0
    assert np.allclose(surface.geometry.coefficients, np.array(coeffs) * s)


def test_scale_biconic():
    lens = optic.Optic()
    lens.surfaces.add(
        index=0, radius_x=10, surface_type="biconic", radius_y=10, conic_x=0, conic_y=0
    )  # using defaults
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, BiconicGeometry)
    assert surface.geometry.Rx == 20
    assert surface.geometry.Ry == 20


def test_scale_toroidal():
    lens = optic.Optic()
    coeffs = [1e-3]
    lens.surfaces.add(
        index=0,
        radius_x=10,
        surface_type="toroidal",
        radius_y=5,
        toroidal_coeffs_poly_y=coeffs,
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    s = 2.0

    assert surface.geometry.R_rot == 20
    assert surface.geometry.R_yz == 10

    # Coeffs scaling: y^(2(i+1)). i=0 -> y^2.
    # s^(1 - 2) = s^-1.
    expected = coeffs[0] * s ** (1 - 2 * (1))
    assert np.isclose(surface.geometry.coeffs_poly_y[0], expected)


def test_scale_plane():
    lens = optic.Optic()
    lens.surfaces.add(index=0, radius=np.inf, thickness=5)
    lens.surfaces.add(index=1)
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, Plane)
    assert np.isinf(surface.geometry.radius)
    assert surface.thickness == 10


def test_scale_plane_grating():
    lens = optic.Optic()
    # PlaneGrating
    lens.surfaces.add(
        index=0,
        radius=np.inf,
        surface_type="grating",
        grating_order=1,
        grating_period=1.0,
        groove_orientation_angle=0.0,
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, PlaneGrating)
    assert surface.geometry.grating_period == 2.0


def test_scale_standard_grating():
    lens = optic.Optic()
    lens.surfaces.add(
        index=0,
        radius=10,
        surface_type="grating",
        grating_order=1,
        grating_period=1.0,
        groove_orientation_angle=0.0,
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, StandardGratingGeometry)
    assert surface.geometry.radius == 20
    assert surface.geometry.grating_period == 2.0


def test_scale_forbes_qbfs():
    lens = optic.Optic()
    # ForbesQbfs
    # terms: {m: val}
    terms = {0: 1e-3, 1: 1e-4}
    # Save original values before scaling (terms dict may be mutated)
    original_terms = {k: v for k, v in terms.items()}
    lens.surfaces.add(
        index=0,
        radius=10,
        surface_type="forbes_qbfs",
        norm_radius=1.0,
        radial_terms=terms,
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, ForbesQNormalSlopeGeometry)
    assert surface.geometry.radius == 20
    assert surface.geometry.norm_radius == 2.0

    # Coefficients scale by s (linear with sag)
    s = 2.0
    assert np.allclose(surface.geometry.radial_terms[0], original_terms[0] * s)
    assert np.allclose(surface.geometry.radial_terms[1], original_terms[1] * s)


def test_scale_forbes_q2d():
    lens = optic.Optic()
    # ForbesQ2d
    # terms: {('a', m, n): val}
    terms = {("a", 0, 0): 1e-3}
    # Save original values before scaling (terms dict may be mutated)
    original_terms = {k: v for k, v in terms.items()}
    lens.surfaces.add(
        index=0,
        radius=10,
        surface_type="forbes_q2d",
        norm_radius=1.0,
        freeform_coeffs=terms,
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, ForbesQ2dGeometry)
    assert surface.geometry.radius == 20
    assert surface.geometry.norm_radius == 2.0

    s = 2.0
    assert np.allclose(
        surface.geometry.freeform_coeffs[("a", 0, 0)], original_terms[("a", 0, 0)] * s
    )


def test_scale_nurbs():
    lens = optic.Optic()
    # Nurbs
    # Simple nurbs with control points.
    # P shape (ndim, n+1, m+1)
    P = np.zeros((3, 5, 5))
    P[0, :, :] = 1.0  # x=1
    P[1, :, :] = 2.0  # y=2
    P[2, :, :] = 3.0  # z=3

    lens.surfaces.add(
        index=0,
        radius=np.inf,
        surface_type="nurbs",
        control_points=P,
        nurbs_norm_x=1.0,
        nurbs_norm_y=1.0,
        nurbs_x_center=0.5,
        nurbs_y_center=0.5,
    )
    lens.updater.scale_system(2.0)

    surface = lens.surfaces[0]
    assert isinstance(surface.geometry, NurbsGeometry)

    s = 2.0
    expected_P = P * s
    assert np.allclose(surface.geometry.P, expected_P)
    assert surface.geometry.nurbs_norm_x == 1.0 * s
    assert surface.geometry.nurbs_norm_y == 1.0 * s
    assert surface.geometry.x_center == 0.5 * s
    assert surface.geometry.y_center == 0.5 * s


def _lengths(lens):
    """Return the radii and gaps of the inner surfaces of a lens."""
    last = len(lens.surfaces) - 1
    radii = [lens.surfaces.radii[i] for i in range(1, last)]
    gaps = [lens.surfaces.get_thickness(i)[0] for i in range(1, last)]
    return be.to_numpy(be.stack(radii)), be.to_numpy(be.stack(gaps))


def _assert_update_changes_nothing(lens):
    radii, gaps = _lengths(lens)
    lens.updater.update()
    new_radii, new_gaps = _lengths(lens)
    assert_allclose(new_radii, radii)
    assert_allclose(new_gaps, gaps)


@pytest.mark.parametrize("attr_type, offset", [("radius", 5.0), ("thickness", 1.5)])
def test_scale_pickup_offset(set_test_backend, attr_type, offset):
    lens = CookeTriplet()
    lens.pickups.add(1, attr_type, 3, scale=0.5, offset=offset)

    lens.updater.scale_system(2.0)

    pickup = lens.pickups.pickups[0]
    assert_allclose(pickup.offset, 2 * offset)
    assert pickup.scale == 0.5
    _assert_update_changes_nothing(lens)


@pytest.mark.parametrize("solve_type", ["marginal_ray_height", "chief_ray_height"])
def test_scale_height_solve(set_test_backend, solve_type):
    lens = CookeTriplet()
    lens.solves.add(solve_type, 7, height=0.5)

    lens.updater.scale_system(2.0)

    assert_allclose(lens.solves.solves[0].height, 1.0)
    _assert_update_changes_nothing(lens)


@pytest.mark.parametrize(
    "solve_type, height",
    [("chief_ray_height", 0.5), ("marginal_ray_height", 1.0)],
)
def test_scale_height_solve_with_object_height_field(
    set_test_backend, solve_type, height
):
    lens = CookeTriplet()
    lens.updater.set_thickness(200.0, 0)
    lens.fields.fields.clear()
    lens.fields.set_type("object_height")
    lens.fields.add(y=0)
    lens.fields.add(y=5)
    lens.solves.add(solve_type, 7, height=0.5)

    lens.updater.scale_system(2.0)

    assert_allclose(lens.solves.solves[0].height, height)
    _assert_update_changes_nothing(lens)


def test_scale_keeps_angle_solve_and_conic_pickup(set_test_backend):
    lens = CookeTriplet()
    lens.solves.add("marginal_ray_angle", 6, angle=-0.1)
    lens.pickups.add(1, "conic", 3, scale=2.0, offset=-0.5)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        lens.updater.scale_system(2.0)

    assert lens.solves.solves[0].angle == -0.1
    assert lens.pickups.pickups[0].offset == -0.5
    assert lens.pickups.pickups[0].scale == 2.0
    _assert_update_changes_nothing(lens)


def test_scale_keeps_offset_of_pickup_from_other_optic(set_test_backend):
    lens = CookeTriplet()
    lens.pickups.add(1, "radius", 3, offset=5.0, source_optic=CookeTriplet())

    lens.updater.scale_system(2.0)

    assert lens.pickups.pickups[0].offset == 5.0


def test_scale_warns_once_for_path_pickup_offsets(set_test_backend):
    lens = CookeTriplet()
    path = "surfaces.surfaces[i].geometry.radius"
    offset = be.array([5.0])
    lens.pickups.add(1, path, 3, scale=0.5, offset=offset)
    lens.pickups.add(2, path, 4, offset=1.0)

    with pytest.warns(UserWarning, match="unit is unknown") as record:
        lens.updater.scale_system(2.0)

    assert len(record) == 1
    message = str(record[0].message)
    assert f"{path!r} from surface 1 to surface 3" in message
    assert f"{path!r} from surface 2 to surface 4" in message
    assert lens.pickups.pickups[0].offset is offset
    assert_allclose(offset, 5.0)


def test_scale_path_pickup_without_offset_is_silent(set_test_backend):
    lens = CookeTriplet()
    lens.pickups.add(1, "surfaces.surfaces[i].geometry.radius", 3, scale=0.5)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        lens.updater.scale_system(2.0)


def test_scale_rejected_folded_system_keeps_links(set_test_backend):
    lens = optic.Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, radius=50.0, thickness=5.0, is_stop=True)
    lens.surfaces.add(index=2, material="mirror", rx=np.pi / 4, thickness=5.0)
    lens.surfaces.add(index=3)
    lens.pickups.add(1, "radius", 2, offset=5.0)
    # appended directly: adding a height solve would itself reject the fold
    solve = ChiefRayHeightThicknessSolve(lens, 3, 0.5)
    lens.solves.solves.append(solve)

    with pytest.raises(UnsupportedParaxialGeometryError):
        lens.updater.scale_system(2.0)

    assert lens.pickups.pickups[0].offset == 5.0
    assert solve.height == 0.5


def _singlet(object_distance=be.inf, field_type="angle", **front):
    """Return a lens with one powered element and a stop on its front."""
    lens = optic.Optic()
    lens.surfaces.add(index=0, thickness=object_distance)
    if "surface_type" in front:
        lens.surfaces.add(index=1, thickness=100.0, is_stop=True, **front)
        lens.surfaces.add(index=2)
    else:
        lens.surfaces.add(
            index=1,
            radius=60.0,
            thickness=6.0,
            material="N-BK7",
            is_stop=True,
            **front,
        )
        lens.surfaces.add(index=2, radius=-60.0, thickness=55.0)
        lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10.0)
    lens.fields.set_type(field_type)
    lens.fields.add(y=0)
    lens.fields.add(y=5)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _abbe_lens():
    lens = _singlet(surface_type="paraxial", f=100.0)
    surface = lens.surfaces[1]
    surface.interaction_model = AbbeLensInteractionModel(surface, 100.0)
    return lens


def _decentered_lens():
    lens = _singlet(dx=0.5, dy=1.0, rx=0.02, ry=-0.01)
    lens.surfaces[-1].geometry.cs.y = 0.3
    return lens


def _decentered_object():
    lens = _singlet(object_distance=200.0, field_type="object_height")
    lens.surfaces[0].geometry.cs.x = 0.4
    lens.surfaces[0].geometry.cs.y = -0.7
    return lens


def _trace(lens, field_scale=1.0):
    """Trace one skew real ray and return its data on the image surface."""
    if field_scale != 1.0:
        for field in lens.fields.fields:
            field.y = field.y * field_scale
    rays = lens.trace_generic(Hx=0.0, Hy=1.0, Px=0.3, Py=0.6, wavelength=0.55)
    return [
        be.to_numpy(getattr(rays, name))
        for name in ("x", "y", "z", "opd", "L", "M", "N")
    ]


@pytest.mark.parametrize(
    "build",
    [
        lambda: _singlet(surface_type="paraxial", f=100.0),
        _abbe_lens,
        _decentered_lens,
        _decentered_object,
    ],
    ids=["paraxial", "abbe", "decentered_tilted", "decentered_object"],
)
def test_scale_traces_a_similar_system(set_test_backend, build):
    factor = 2.5
    lens = build()
    before = _trace(lens)
    ya, ua = lens.paraxial.marginal_ray()
    ya, ua = be.to_numpy(ya), be.to_numpy(ua)

    lens.updater.scale_system(factor)

    # Object heights are field values, which the caller scales.
    object_height = lens.fields.field_definition.__class__.__name__ != "AngleField"
    after = _trace(lens, factor if object_height else 1.0)
    for old, new in zip(before[:4], after[:4], strict=True):
        assert_allclose(new, old * factor)
    for old, new in zip(before[4:], after[4:], strict=True):
        assert_allclose(new, old)
    new_ya, new_ua = lens.paraxial.marginal_ray()
    assert_allclose(new_ya, ya * factor)
    assert_allclose(new_ua, ua)


def test_scale_user_semi_aperture_once(set_test_backend):
    lens = _singlet()
    lens.surfaces[1].set_semi_aperture(7.0)

    lens.updater.scale_system(2.0)

    assert_allclose(lens.surfaces[1].semi_aperture, 14.0)
    assert not lens.surfaces[1].semi_aperture_is_derived
    lens.updater.update_paraxial()
    assert_allclose(lens.surfaces[1].semi_aperture, 14.0)


def test_scale_derived_semi_aperture_stays_derived(set_test_backend):
    lens = _singlet()
    lens.updater.update_paraxial()

    lens.updater.scale_system(2.0)

    surface = lens.surfaces[2]
    assert surface.semi_aperture_is_derived
    scaled = be.to_numpy(surface.semi_aperture)
    lens.updater.update_paraxial()
    assert_allclose(surface.semi_aperture, scaled)


def test_scale_third_party_interaction_model_is_kept(set_test_backend):
    class NoLengthModel(RefractiveReflectiveModel):
        interaction_type = "no_length_test"

    lens = _singlet()
    surface = lens.surfaces[1]
    surface.interaction_model = NoLengthModel(surface, is_reflective=False)

    lens.updater.scale_system(2.0)

    assert_allclose(surface.geometry.radius, 120.0)


def test_scale_keeps_gradients(set_test_backend):
    if be.get_backend() != "torch":
        pytest.skip("Gradients need the torch backend")
    import torch

    lens = _singlet(surface_type="paraxial", f=100.0)
    focal_length = torch.tensor(100.0, dtype=torch.float64, requires_grad=True)
    decenter = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    lens.surfaces[1].interaction_model.f = focal_length
    lens.surfaces[1].geometry.cs.y = decenter

    lens.updater.scale_system(2.0)
    height = lens.trace_generic(Hx=0.0, Hy=1.0, Px=0.0, Py=0.6, wavelength=0.55).y
    height.sum().backward()

    for value in (focal_length, decenter):
        assert torch.isfinite(value.grad)
        assert value.grad != 0


SCALE = 2.5


def _surface_lens(*surfaces):
    """Return a lens of the given surfaces between a far object and an image."""
    lens = optic.Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    for index, surface in enumerate(surfaces, start=1):
        lens.surfaces.add(index=index, is_stop=index == 1, **surface)
    lens.surfaces.add(index=len(surfaces) + 1)
    lens.set_aperture(aperture_type="EPD", value=4.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=5)
    lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


def _skew_ray(lens):
    rays = lens.trace_generic(Hx=0.6, Hy=0.8, Px=0.3, Py=-0.7, wavelength=0.55)
    return [be.copy(v) for v in (rays.L, rays.M, rays.N)], [
        be.copy(v) for v in (rays.x, rays.y, rays.z, rays.opd)
    ]


def _assert_scaled_ray(lens):
    """Assert that scaling keeps the directions and scales every length."""
    directions, lengths = _skew_ray(lens)
    lens.updater.scale_system(SCALE)
    new_directions, new_lengths = _skew_ray(lens)
    for value, new_value in zip(directions, new_directions, strict=True):
        assert_allclose(new_value, value)
    for value, new_value in zip(lengths, new_lengths, strict=True):
        assert_allclose(new_value, SCALE * value)


@pytest.mark.parametrize("radius", [np.inf, -60.0])
@pytest.mark.parametrize("material, thickness", [("air", 20.0), ("mirror", -20.0)])
def test_scale_keeps_grating_angles(set_test_backend, radius, material, thickness):
    lens = _surface_lens(
        dict(
            surface_type="grating",
            radius=radius,
            material=material,
            thickness=thickness,
            grating_order=1,
            grating_period=4.0,
            groove_orientation_angle=0.3,
        )
    )
    _assert_scaled_ray(lens)
    assert_allclose(lens.surfaces[1].geometry.grating_period, 4.0)


def _grid(bowl):
    x = be.linspace(-6.0, 6.0, 25)
    y = be.linspace(-7.0, 7.0, 29)
    xx, yy = x[None, :], y[:, None]
    return x, y, bowl * (xx**2 + 2 * yy**2 + xx)


def _radial():
    return RadialPhaseProfile([-40.0, 0.2])


PROFILES = {
    "radial": _radial,
    "grid": lambda: GridPhaseProfile(*_grid(30.0)),
    "height": lambda: HeightProfile(*_grid(1e-3)),
    "linear": lambda: LinearGratingPhaseProfile(period=0.01, angle=0.4),
    "constant": lambda: ConstantPhaseProfile(3000.0),
    "wavelength_dependent": lambda: WavelengthDependentPhaseProfile({0.55: _radial()}),
}


@pytest.mark.parametrize("name", PROFILES)
def test_scale_keeps_phase_profile_angles(set_test_backend, name):
    lens = _surface_lens(
        dict(
            phase_profile=PROFILES[name](),
            material=IdealMaterial(1.5),
            thickness=20.0,
        )
    )
    _assert_scaled_ray(lens)


def test_scale_shared_phase_profile(set_test_backend):
    profile = _radial()
    surface = dict(phase_profile=profile, thickness=20.0)
    lens = _surface_lens(surface, surface)

    _assert_scaled_ray(lens)

    assert profile.coefficients == [-40.0, 0.2]
    for index in (1, 2):
        scaled = lens.surfaces[index].interaction_model.phase_profile
        assert_allclose(scaled.coefficients[0], -40.0 / SCALE)
        assert scaled.parent_surface is lens.surfaces[index]


def test_scale_keeps_paraxial_angles(set_test_backend):
    lens = _surface_lens(
        dict(phase_profile=_radial(), thickness=20.0),
        dict(
            surface_type="grating",
            radius=np.inf,
            thickness=20.0,
            grating_order=1,
            grating_period=4.0,
            groove_orientation_angle=0.0,
        ),
    )
    def trace(height):
        # Surface by surface: the first-order tracer of ``lens.paraxial`` skips
        # phase profiles and gratings.
        rays = ParaxialRays(height, 0.0, -10.0, 0.55)
        lens.surfaces.trace(rays)
        return be.copy(lens.surfaces.y), be.copy(lens.surfaces.u)

    y, u = trace(2.0)
    lens.updater.scale_system(SCALE)
    new_y, new_u = trace(2.0 * SCALE)

    assert_allclose(new_u[1:], u[1:])
    assert_allclose(new_y[1:], SCALE * y[1:])


def test_scale_warns_for_profile_without_scale(set_test_backend):
    class UnscaledProfile(ConstantPhaseProfile):
        scale = BasePhaseProfile.scale

    lens = _surface_lens(dict(phase_profile=UnscaledProfile(3.0), thickness=20.0))

    with pytest.warns(UserWarning, match="UnscaledProfile has no scale method"):
        lens.updater.scale_system(SCALE)

    assert lens.surfaces[1].interaction_model.phase_profile.phase == 3.0


def test_thermal_expansion_stretches_grating_period(set_test_backend):
    lens = _surface_lens(
        dict(
            surface_type="grating",
            radius=np.inf,
            thickness=20.0,
            grating_order=1,
            grating_period=4.0,
            groove_orientation_angle=0.0,
        )
    )
    hot = optic_at_temperature(lens, 120.0, mount_cte=2e-5, surface_cte={1: 1e-5})

    assert_allclose(hot.surfaces[1].geometry.grating_period, 4.0 * (1 + 1e-3))
