from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import PlaneGrating, StandardGratingGeometry
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.rays import ParaxialRays, RealRays

from .utils import assert_allclose


@pytest.fixture
def flat_transmission_grating():
    """flat transmission grating with 3 fields and 1 wavelength"""
    lens = Optic()

    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(index=1, radius=be.inf, thickness=10)
    lens.surfaces.add(index=2, radius=be.inf, thickness=5, material="N-BK7")
    lens.surfaces.add(
        index=3,
        radius=be.inf,
        thickness=30,
        surface_type="grating",
        grating_order=-1,
        grating_period=5.0,
        groove_orientation_angle=0.0,
        is_stop=True,
    )
    lens.surfaces.add(index=4)

    # add aperture
    lens.set_aperture(aperture_type="EPD", value=15)

    # add field
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.fields.add(y=10)
    lens.fields.add(y=0, x=10)

    # add wavelength
    lens.wavelengths.add(value=0.587, is_primary=True)

    lens.updater.update_paraxial()

    return lens


@pytest.fixture
def curved_transmission_grating():
    """curved transmission grating with 3 fields and 1 wavelength"""
    lens = Optic()

    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(index=1, radius=be.inf, thickness=10)
    lens.surfaces.add(index=2, radius=be.inf, thickness=5, material="N-BK7")
    lens.surfaces.add(
        index=3,
        radius=50.0,
        thickness=30,
        conic=1.0,
        surface_type="grating",
        grating_order=-1,
        grating_period=5.0,
        groove_orientation_angle=0.0,
        is_stop=True,
    )
    lens.surfaces.add(index=4)

    # add aperture
    lens.set_aperture(aperture_type="EPD", value=15)

    # add field
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.fields.add(y=10)
    lens.fields.add(y=0, x=10)

    # add wavelength
    lens.wavelengths.add(value=0.587, is_primary=True)

    lens.updater.update_paraxial()

    return lens


@pytest.fixture
def curved_reflective_grating():
    """curved reflective grating with 3 fields and 1 wavelength"""
    lens = Optic()

    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        radius=70,
        thickness=-30,
        material="mirror",
        surface_type="grating",
        is_stop=True,
        grating_period=5.0,
        grating_order=1,
        groove_orientation_angle=0.0,
    )
    lens.surfaces.add(index=2)

    # add aperture
    lens.set_aperture(aperture_type="EPD", value=15)

    # add field
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.fields.add(y=10)
    lens.fields.add(y=0, x=10)

    # add wavelength
    lens.wavelengths.add(value=0.587, is_primary=True)

    lens.updater.update_paraxial()

    return lens


def test_flat_grating_transmission(set_test_backend, flat_transmission_grating):
    lens = flat_transmission_grating
    wv = 0.587
    Px = 0.0
    Py = 0.0
    Hx = 0.0
    Hy = 0.0
    # axial ray central field
    ray = lens.trace_generic(Hx=Hx, Hy=Hy, Px=Px, Py=Py, wavelength=wv)
    assert_allclose([ray.L[0], ray.M[0], ray.N[0]], [0.0, -0.1174, 0.9930847094])
    # marginal ray central field
    Px = 0.0
    Py = 1.0
    Hx = 0.0
    Hy = 0.0
    ray = lens.trace_generic(Hx=Hx, Hy=Hy, Px=Px, Py=Py, wavelength=wv)
    assert_allclose([ray.L[0], ray.M[0], ray.N[0]], [0.0, -0.1174, 0.9930847094])
    # generic ray
    Px = -0.15
    Py = 0.7
    Hx = 0.2
    Hy = 0.8
    ray = lens.trace_generic(Hx=Hx, Hy=Hy, Px=Px, Py=Py, wavelength=wv)
    assert_allclose(
        [ray.L[0], ray.M[0], ray.N[0]], [0.0345602649, 0.0216899611, 0.9991672201]
    )


def test_curved_grating_transmission(set_test_backend, curved_transmission_grating):
    lens = curved_transmission_grating
    wv = 0.587
    Px = 0.0
    Py = 0.0
    Hx = 0.0
    Hy = 0.0
    # axial ray central field
    ray = lens.trace_generic(Hx=Hx, Hy=Hy, Px=Px, Py=Py, wavelength=wv)
    assert_allclose([ray.L[0], ray.M[0], ray.N[0]], [0.0, -0.1174, 0.9930847094])
    # marginal ray central field
    Px = 0.0
    Py = 1.0
    Hx = 0.0
    Hy = 0.0
    ray = lens.trace_generic(Hx=Hx, Hy=Hy, Px=Px, Py=Py, wavelength=wv)
    assert_allclose([ray.L[0], ray.M[0], ray.N[0]], [0.0, -0.0379603895, 0.9992792447])
    # generic ray
    Px = -0.15
    Py = 0.7
    Hx = 0.2
    Hy = 0.8
    ray = lens.trace_generic(Hx=Hx, Hy=Hy, Px=Px, Py=Py, wavelength=wv)
    assert_allclose(
        [ray.L[0], ray.M[0], ray.N[0]], [0.0229384233, 0.0764682608, 0.9968081229]
    )


def test_curved_grating_reflection(set_test_backend, curved_reflective_grating):
    lens = curved_reflective_grating
    wv = 0.587
    # generic ray
    Px = -0.15
    Py = 0.7
    Hx = 0.2
    Hy = 0.8
    ray = lens.trace_generic(Hx=Hx, Hy=Hy, Px=Px, Py=Py, wavelength=wv)
    assert_allclose(
        [ray.L[0], ray.M[0], ray.N[0]], [0.0040370331, 0.4006582284, -0.9162186892]
    )


def test_paraxial_flat_grating_transmission(
    set_test_backend, flat_transmission_grating
):
    lens = flat_transmission_grating
    wv = 0.587
    Hy = 0.0
    Py = 0.0
    lens.paraxial.trace(Hy=Hy, Py=Py, wavelength=wv)
    u = lens.surfaces.u[-1].item()
    y = lens.surfaces.y[-1].item()
    assert_allclose([u, y], [-0.1174, -3.522])
    Hy = 0.0
    Py = 1.0
    lens.paraxial.trace(Hy=Hy, Py=Py, wavelength=wv)
    u = lens.surfaces.u[-1].item()
    y = lens.surfaces.y[-1].item()
    assert_allclose([u, y], [-0.1174, 3.978])
    Hy = 0.8
    Py = 0.8
    lens.paraxial.trace(Hy=Hy, Py=Py, wavelength=wv)
    u = lens.surfaces.u[-1].item()
    y = lens.surfaces.y[-1].item()
    assert_allclose([u, y], [0.02314083, 6.69422504])


@pytest.mark.parametrize("order", [0, 1, -1])
def test_flat_reflective_grating_conical_direction(set_test_backend, order):
    lam, period = 0.55, 4.0
    l_in, m_in = 0.1, 0.05
    n_in = (1.0 - l_in**2 - m_in**2) ** 0.5

    def trace_direction(surface_kwargs):
        optic = Optic()
        optic.surfaces.add(index=0, z=-1000.0)
        optic.surfaces.add(
            index=1, z=0.0, material="mirror", is_stop=True, **surface_kwargs
        )
        optic.surfaces.add(index=2, z=-50.0)
        rays = RealRays([0.0], [0.0], [-10.0], [l_in], [m_in], [n_in], [1.0], [lam])
        optic.surfaces.trace(rays)
        s = optic.surfaces
        return [s.L[1][0], s.M[1][0], s.N[1][0]]

    grating_dir = trace_direction(
        {
            "surface_type": "grating",
            "grating_order": order,
            "grating_period": period,
            "groove_orientation_angle": 0.0,
        }
    )
    if order == 0:
        assert_allclose(grating_dir, trace_direction({}))
    else:
        assert float(grating_dir[0]) * l_in > 0


def test_flat_reflective_grating_direction(set_test_backend):
    lam, period = 0.55, 4.0
    m_in = 0.05
    n_in = (1.0 - m_in**2) ** 0.5

    def trace_direction(surface_kwargs):
        optic = Optic()
        optic.surfaces.add(index=0, z=-1000.0)
        optic.surfaces.add(
            index=1, z=0.0, material="mirror", is_stop=True, **surface_kwargs
        )
        optic.surfaces.add(index=2, z=-50.0)
        rays = RealRays([0.0], [0.0], [-10.0], [0.0], [m_in], [n_in], [1.0], [lam])
        optic.surfaces.trace(rays)
        s = optic.surfaces
        return [s.L[1][0], s.M[1][0], s.N[1][0]]

    mirror_dir = trace_direction({})
    grating_m0 = trace_direction(
        {
            "surface_type": "grating",
            "grating_order": 0,
            "grating_period": period,
            "groove_orientation_angle": 0.0,
        }
    )
    assert_allclose(grating_m0, mirror_dir)

    for order in (1, -1):
        grating_dir = trace_direction(
            {
                "surface_type": "grating",
                "grating_order": order,
                "grating_period": period,
                "groove_orientation_angle": 0.0,
            }
        )
        expected_m = m_in + order * lam / period
        expected_n = -((1.0 - expected_m**2) ** 0.5)
        assert_allclose(grating_dir, [0.0, expected_m, expected_n])


def _immersed_mirror_slope(n, radius, y, u, order=None):
    """Paraxial slope after a mirror in index n, ruled if an order is given."""
    grating = {}
    if order is not None:
        grating = {
            "surface_type": "grating",
            "grating_order": order,
            "grating_period": 5.0,
            "groove_orientation_angle": 0.0,
        }
    optic = Optic()
    optic.surfaces.add(index=0, z=-10.0, material=IdealMaterial(n=n))
    optic.surfaces.add(
        index=1, z=0.0, radius=radius, material="mirror", is_stop=True, **grating
    )
    optic.surfaces.add(index=2, z=-50.0)
    rays = ParaxialRays(be.array([y]), be.array([u]), be.array([0.0]), 0.6)
    optic.surfaces[1].interaction_model.interact_paraxial_rays(rays)
    return rays.u


@pytest.mark.parametrize("n", [1.0, 1.5])
@pytest.mark.parametrize("radius", [be.inf, -100.0])
def test_paraxial_reflective_grating_order_zero_is_a_mirror(
    set_test_backend, radius, n
):
    grating = _immersed_mirror_slope(n, radius, y=2.0, u=0.05, order=0)
    mirror = _immersed_mirror_slope(n, radius, y=2.0, u=0.05)
    assert_allclose(grating, mirror, atol=1e-12)


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("radius", [be.inf, -100.0])
def test_paraxial_reflective_grating_shift_scales_with_index(
    set_test_backend, radius, order
):
    """The slope added by the grating is |m| * w / (d * n)."""

    def shift(n):
        grating = _immersed_mirror_slope(n, radius, y=2.0, u=0.05, order=order)
        return grating - _immersed_mirror_slope(n, radius, y=2.0, u=0.05)

    assert_allclose(be.abs(shift(1.0)), be.array([0.6 / 5.0]), atol=1e-12)
    assert_allclose(shift(1.5), shift(1.0) / 1.5, atol=1e-12)


def _grating_opd_optic(order, groove_angle, material="mirror", radius=be.inf):
    """Three-surface optic whose surface 1 is the grating under test."""
    optic = Optic()
    optic.surfaces.add(index=0, z=-1000.0)
    if material:
        optic.surfaces.add(
            index=1,
            z=0.0,
            radius=radius,
            material=material,
            is_stop=True,
            surface_type="grating",
            grating_order=order,
            grating_period=4.0,
            groove_orientation_angle=groove_angle,
        )
    else:
        optic.surfaces.add(
            index=1,
            z=0.0,
            radius=radius,
            is_stop=True,
            surface_type="grating",
            grating_order=order,
            grating_period=4.0,
            groove_orientation_angle=groove_angle,
        )
    optic.surfaces.add(index=2, z=-50.0 if material else 50.0)
    return optic


def _trace_grating(optic, l_in, m_in, lam, x0=0.0, y0=0.0):
    n_in = (1.0 - l_in**2 - m_in**2) ** 0.5
    rays = RealRays([x0], [y0], [-10.0], [l_in], [m_in], [n_in], [1.0], [lam])
    optic.surfaces.trace(rays)
    return optic.surfaces


@pytest.mark.parametrize("order", [1, -1])
def test_flat_reflective_grating_opd(set_test_backend, order):
    """The grating adds m * lambda * y_local / d to the optical path."""
    lam, period = 0.55, 4.0
    m_in = 0.05

    base = _trace_grating(_grating_opd_optic(0, 0.0), 0.0, m_in, lam)
    grat = _trace_grating(_grating_opd_optic(order, 0.0), 0.0, m_in, lam)

    y_hit = base.y[1][0]
    expected = order * (lam / period) * y_hit
    assert_allclose(grat.opd[1][0] - base.opd[1][0], expected)


@pytest.mark.parametrize("order", [1, -1])
def test_flat_transmission_grating_opd(set_test_backend, order):
    """The same grating phase term applies to transmission gratings."""
    lam, period = 0.55, 4.0
    m_in = 0.05

    base = _trace_grating(_grating_opd_optic(0, 0.0, material=None), 0.0, m_in, lam)
    grat = _trace_grating(_grating_opd_optic(order, 0.0, material=None), 0.0, m_in, lam)

    y_hit = base.y[1][0]
    expected = order * (lam / period) * y_hit
    assert_allclose(grat.opd[1][0] - base.opd[1][0], expected)


@pytest.mark.parametrize("order", [1, -1])
def test_tilted_groove_grating_opd(set_test_backend, order):
    """Rotated grooves: the phase is m * lambda / d * (-x sin(a) + y cos(a))."""
    lam, period = 0.55, 4.0
    l_in, m_in = 0.08, 0.05
    groove_angle = be.pi / 6.0

    base = _trace_grating(
        _grating_opd_optic(0, groove_angle, "mirror"), l_in, m_in, lam
    )
    grat = _trace_grating(
        _grating_opd_optic(order, groove_angle, "mirror"), l_in, m_in, lam
    )

    x_hit, y_hit = base.x[1][0], base.y[1][0]
    expected = (
        order
        * (lam / period)
        * (-x_hit * be.sin(groove_angle) + y_hit * be.cos(groove_angle))
    )
    assert_allclose(grat.opd[1][0] - base.opd[1][0], expected)


@pytest.mark.parametrize("order", [1, -1])
def test_curved_reflective_grating_opd(set_test_backend, order):
    """Curved gratings: the phase uses the uncorrected period d and the
    in-plane groove-normal direction, i.e. m * lambda / d * y for vertical
    grooves (not m * lambda / pp * (r . f), which mixes in the sag)."""
    lam, period = 0.55, 4.0
    m_in = 0.05
    radius = 100.0

    base = _trace_grating(
        _grating_opd_optic(0, 0.0, "mirror", radius=radius), 0.0, m_in, lam, y0=5.0
    )
    grat = _trace_grating(
        _grating_opd_optic(order, 0.0, "mirror", radius=radius), 0.0, m_in, lam, y0=5.0
    )

    y_hit = base.y[1][0]
    expected = order * (lam / period) * y_hit
    assert_allclose(grat.opd[1][0] - base.opd[1][0], expected)


@pytest.mark.parametrize("order", [1, -1])
def test_curved_tilted_groove_grating_opd(set_test_backend, order):
    """Curved grating with rotated grooves: the phase is
    m * lambda / d * (-x sin(a) + y cos(a)) in the local frame."""
    lam, period = 0.55, 4.0
    l_in, m_in = 0.08, 0.05
    groove_angle = be.pi / 6.0
    radius = 100.0

    base = _trace_grating(
        _grating_opd_optic(0, groove_angle, "mirror", radius=radius),
        l_in,
        m_in,
        lam,
        x0=3.0,
        y0=5.0,
    )
    grat = _trace_grating(
        _grating_opd_optic(order, groove_angle, "mirror", radius=radius),
        l_in,
        m_in,
        lam,
        x0=3.0,
        y0=5.0,
    )

    x_hit, y_hit = base.x[1][0], base.y[1][0]
    expected = (
        order
        * (lam / period)
        * (-x_hit * be.sin(groove_angle) + y_hit * be.cos(groove_angle))
    )
    assert_allclose(grat.opd[1][0] - base.opd[1][0], expected)


@pytest.mark.parametrize("material", ["mirror", IdealMaterial(n=1.5)])
@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("groove_angle", [0.0, 0.5, 1.2, 2.2])
@pytest.mark.parametrize("radius", [be.inf, 100.0, -60.0])
def test_grating_direction_is_the_slope_of_the_optical_path(
    set_test_backend, radius, groove_angle, order, material
):
    """Along the surface, the optical path of a collimated beam must change at the
    rate n * (direction . step) for neighbouring rays (Malus-Dupin)."""
    lam, step = 0.55, 1e-3
    l_in, m_in = 0.08, 0.05
    n_in = (1.0 - l_in**2 - m_in**2) ** 0.5
    n_out = 1.0 if material == "mirror" else 1.5

    for x0, y0 in [(3.0, 5.0), (-7.0, 4.0), (0.0, 9.0)]:
        # The center ray, then a pair along x and a pair along y.
        x = be.array([x0, x0 + step, x0 - step, x0, x0])
        y = be.array([y0, y0, y0, y0 + step, y0 - step])
        ones = be.ones_like(x)
        rays = RealRays(
            x, y, -10 * ones, l_in * ones, m_in * ones, n_in * ones, ones, lam * ones
        )
        optic = _grating_opd_optic(order, groove_angle, material, radius=radius)
        optic.surfaces.trace(rays)
        s = optic.surfaces
        # Optical path measured from an incident plane wavefront.
        path = s.opd[1] + l_in * x + m_in * y

        for i, j in [(1, 2), (3, 4)]:
            dx, dy, dz = (c[1][i] - c[1][j] for c in (s.x, s.y, s.z))
            slope = s.L[1][0] * dx + s.M[1][0] * dy + s.N[1][0] * dz
            assert_allclose(
                (path[i] - path[j]) / step, n_out * slope / step, rtol=0, atol=1e-8
            )

@pytest.mark.parametrize("folds", [0, 1, 2])
@pytest.mark.parametrize("material", ["mirror", IdealMaterial(n=1.5)])
@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("groove_angle", [0.0, 1.0, be.pi / 2, 2.0, be.pi])
@pytest.mark.parametrize("radius", [be.inf, 100.0, -60.0])
def test_paraxial_grating_slope_is_the_limit_of_the_real_ray(
    set_test_backend, radius, groove_angle, order, material, folds
):
    """The paraxial slope must be M / N of a real ray at the vertex, also when
    mirrors before the grating (folds) reverse the direction of travel."""
    optic = Optic()
    optic.surfaces.add(index=0, z=-10.0)
    z, direction = 0.0, 1
    for k in range(folds):
        optic.surfaces.add(index=1 + k, z=z, material="mirror")
        direction = -direction
        z += 20.0 * direction
    grating = folds + 1
    optic.surfaces.add(
        index=grating,
        z=z,
        radius=radius,
        material=material,
        is_stop=True,
        surface_type="grating",
        grating_order=order,
        grating_period=2000.0,
        groove_orientation_angle=groove_angle,
    )
    direction = -direction if material == "mirror" else direction
    optic.surfaces.add(index=grating + 1, z=z + 20.0 * direction)

    optic.surfaces.trace(RealRays(0.0, 0.0, -10.0, 0.0, 0.0, 1.0, 1.0, 0.6))
    real = optic.surfaces.M[grating] / optic.surfaces.N[grating]
    optic.surfaces.trace(ParaxialRays(0.0, 0.0, -10.0, 0.6))
    # The slope is 3e-4 at most, so its cubic term is far below the tolerance.
    assert_allclose(optic.surfaces.u[grating], real, rtol=0, atol=1e-10)


@pytest.mark.parametrize("groove_angle", [0.0, 0.7, be.pi / 2, 2.0, be.pi, 4.0, -2.5])
@pytest.mark.parametrize("radius", [be.inf, 100.0, -60.0])
def test_vertex_grating_component_y_matches_the_grating_vector(
    set_test_backend, radius, groove_angle
):
    args = (CoordinateSystem(), 1, 4.0, groove_angle)
    geometries = [StandardGratingGeometry(args[0], radius, *args[1:])]
    if radius == be.inf:
        geometries.append(PlaneGrating(*args))
    vertex = RealRays(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.6)
    for geometry in geometries:
        fy = geometry.grating_vector(vertex)[1]
        component = geometry.vertex_grating_component_y() * be.ones_like(fy)
        assert_allclose(component, fy, rtol=0, atol=1e-14)


def test_set_radius_of_flat_grating_preserves_grating(set_test_backend):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        radius=be.inf,
        thickness=5,
        material="N-BK7",
        surface_type="grating",
        grating_order=1,
        grating_period=10.0,
        groove_orientation_angle=0.2,
        is_stop=True,
    )
    lens.surfaces.add(index=2, radius=-50, thickness=45)
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=10)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.fields.add(y=5)
    lens.wavelengths.add(value=0.55, is_primary=True)

    assert isinstance(lens.surfaces[1].geometry, PlaneGrating)

    lens.updater.set_radius(100.0, 1)

    geometry = lens.surfaces[1].geometry
    assert isinstance(geometry, StandardGratingGeometry)
    assert_allclose(geometry.radius, 100.0)
    assert_allclose(geometry.grating_order, 1)
    assert_allclose(geometry.grating_period, 10.0)
    assert_allclose(geometry.groove_orientation_angle, 0.2)

    ray = lens.trace_generic(Hx=0.0, Hy=0.0, Px=0.0, Py=0.0, wavelength=0.55)
    assert be.all(be.isfinite(ray.L))
    assert be.all(be.isfinite(ray.M))
    assert be.all(be.isfinite(ray.N))
