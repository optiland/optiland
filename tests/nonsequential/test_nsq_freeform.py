"""Freeform faces in NSQ (C3b): adapter, SurfaceConfig.geometry, IR kinds, convert.

The adapter is checked against an independent brute-force root search (sample
the ray, find the first sign change of ``sag(x, y) - z``, bisect) on shipped
sequential geometries, in both travel directions and for grazing rays.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import (
    BiconicGeometry,
    BSplineSagGeometry,
    ChebyshevPolynomialGeometry,
    EvenAsphere,
    ForbesQ2dGeometry,
    ForbesQNormalSlopeGeometry,
    ForbesSurfaceConfig,
    GridSagGeometry,
    OddAsphere,
    PolynomialGeometry,
    SagErrorGeometry,
    StandardGeometry,
    ToroidalGeometry,
    ZernikePolynomialGeometry,
)
from optiland.nonsequential import (
    CollimatedSourceConfig,
    IrradianceDetectorConfig,
    LensConfig,
    MirrorConfig,
    NSQScene,
    SequentialGeometryAdapter,
    Spectrum,
    SurfaceConfig,
)
from optiland.nonsequential.components.geometry.analytic.conic import ConicGeometry
from optiland.nonsequential.convert import (
    ConversionError,
    _check_geometry,
    sequential_to_nonsequential,
)
from optiland.nonsequential.ir import (
    IR_SCHEMA_VERSION,
    REFERENCE_ONLY_KINDS,
    lower,
    scene_ir_from_dict,
    scene_ir_to_dict,
)
from tests.utils import assert_allclose

APERTURE = 8.0
GREEN = 0.55


# ---------------------------------------------------------------------------
# Shipped example geometries
# ---------------------------------------------------------------------------


def _bspline(amplitude: float = 0.05, seed: int = 3) -> BSplineSagGeometry:
    rng = np.random.default_rng(seed)
    coeffs = amplitude * rng.standard_normal((8, 8))
    return BSplineSagGeometry(
        CoordinateSystem(),
        radius=40.0,
        domain=(-10.0, 10.0, -10.0, 10.0),
        coefficients=coeffs,
        conic=-0.3,
        aperture_radius=APERTURE,
    )


def _zernike() -> ZernikePolynomialGeometry:
    coeffs = np.zeros(15)
    coeffs[[4, 5, 7, 8, 9]] = [4e-3, 3e-3, 2e-3, -1e-3, 1.5e-3]
    return ZernikePolynomialGeometry(
        CoordinateSystem(),
        radius=-60.0,
        conic=0.0,
        coefficients=be.array(coeffs),
        zernike_type="fringe",
        norm_radius=10.0,
    )


def _polynomial() -> PolynomialGeometry:
    coeffs = np.zeros((4, 4))
    coeffs[2, 0], coeffs[0, 2], coeffs[1, 2], coeffs[3, 0] = 4e-3, -3e-3, 5e-5, -2e-5
    return PolynomialGeometry(
        CoordinateSystem(), radius=80.0, conic=0.0, coefficients=coeffs
    )


def _chebyshev() -> ChebyshevPolynomialGeometry:
    coeffs = np.zeros((4, 4))
    coeffs[2, 0], coeffs[1, 1], coeffs[0, 3] = 2e-2, -1.5e-2, 8e-3
    return ChebyshevPolynomialGeometry(
        CoordinateSystem(),
        radius=100.0,
        conic=0.0,
        coefficients=coeffs,
        norm_x=10.0,
        norm_y=10.0,
    )


def _grid_sag() -> GridSagGeometry:
    axis = np.linspace(-10.0, 10.0, 41)
    gx, gy = np.meshgrid(axis, axis)
    sag = 0.01 * np.sin(gx / 4.0) + 0.008 * gy**2 / 20.0
    return GridSagGeometry(CoordinateSystem(), axis, axis, sag)


def _even_asphere() -> EvenAsphere:
    return EvenAsphere(
        CoordinateSystem(),
        radius=50.0,
        conic=-0.5,
        coefficients=[0.0, 1e-4, -1e-6],
    )


def _odd_asphere() -> OddAsphere:
    return OddAsphere(
        CoordinateSystem(),
        radius=50.0,
        conic=-0.5,
        coefficients=[1e-3, 1e-4, -1e-6],
    )


def _forbes_qbfs() -> ForbesQNormalSlopeGeometry:
    return ForbesQNormalSlopeGeometry(
        CoordinateSystem(),
        ForbesSurfaceConfig(
            radius=60.0,
            conic=0.0,
            norm_radius=10.0,
            terms={0: 0.01, 1: -0.005},
        ),
    )


def _forbes_q2d() -> ForbesQ2dGeometry:
    return ForbesQ2dGeometry(
        CoordinateSystem(),
        ForbesSurfaceConfig(
            radius=60.0,
            conic=0.0,
            norm_radius=10.0,
            terms={("cos", 0, 1): 0.01, ("cos", 2, 0): 0.005},
        ),
    )


def _biconic() -> BiconicGeometry:
    return BiconicGeometry(
        CoordinateSystem(),
        radius_x=50.0,
        radius_y=70.0,
        conic_x=-0.3,
        conic_y=0.2,
    )


def _toroidal() -> ToroidalGeometry:
    return ToroidalGeometry(
        CoordinateSystem(),
        radius_x=50.0,
        radius_y=70.0,
        conic=-0.2,
    )


def _sag_error() -> SagErrorGeometry:
    return SagErrorGeometry(
        StandardGeometry(CoordinateSystem(), radius=60.0, conic=0.0),
        coefficients=[0, 0, 0, 0, 0, 2e-3],
        norm_radius=10.0,
    )


GEOMETRIES = {
    "bspline": _bspline,
    "zernike": _zernike,
    "polynomial": _polynomial,
    "chebyshev": _chebyshev,
    "grid_sag": _grid_sag,
    "even_asphere": _even_asphere,
    "odd_asphere": _odd_asphere,
    "forbes_qbfs": _forbes_qbfs,
    "forbes_q2d": _forbes_q2d,
    "biconic": _biconic,
    "toroidal": _toroidal,
    "sag_error": _sag_error,
}


# ---------------------------------------------------------------------------
# Brute-force reference
# ---------------------------------------------------------------------------


def _sag_np(geom, x, y):
    return np.asarray(be.to_numpy(geom.sag(be.array(x), be.array(y))), dtype=float)


def _brute_force(geom, origins, directions, tmax=40.0, n_steps=1500):
    """First root of ``sag(x, y) - z`` inside the aperture along each ray.

    Returns ``(t, hit)``. Sample points outside the aperture are skipped
    (their ``F`` is NaN), so only crossings between consecutive in-aperture
    samples are found, then refined by bisection.
    """
    n = origins.shape[0]
    ts = np.linspace(1e-6, tmax, n_steps)
    x = origins[None, :, 0] + ts[:, None] * directions[None, :, 0]
    y = origins[None, :, 1] + ts[:, None] * directions[None, :, 1]
    z = origins[None, :, 2] + ts[:, None] * directions[None, :, 2]
    inside = x**2 + y**2 <= APERTURE**2
    f = np.full(x.shape, np.nan)
    f[inside] = _sag_np(geom, x[inside], y[inside]) - z[inside]
    crossing = np.isfinite(f[:-1]) & np.isfinite(f[1:]) & (f[:-1] * f[1:] <= 0)
    hit = crossing.any(axis=0)
    first = np.argmax(crossing, axis=0)
    idx = np.arange(n)
    lo = ts[first].copy()
    hi = ts[first + 1].copy()
    f_lo = f[first, idx]
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        xm = origins[:, 0] + mid * directions[:, 0]
        ym = origins[:, 1] + mid * directions[:, 1]
        zm = origins[:, 2] + mid * directions[:, 2]
        ok = hit & (xm**2 + ym**2 <= APERTURE**2)
        fm = np.zeros(n)
        fm[ok] = _sag_np(geom, xm[ok], ym[ok]) - zm[ok]
        same = np.sign(fm) == np.sign(f_lo)
        lo = np.where(same, mid, lo)
        hi = np.where(same, hi, mid)
    return np.where(hit, 0.5 * (lo + hi), np.inf), hit


def _fd_normal(geom, p, h=1e-5):
    """Unit normal toward +z from central differences of the sag."""
    sx = (_sag_np(geom, p[:, 0] + h, p[:, 1]) - _sag_np(geom, p[:, 0] - h, p[:, 1])) / (
        2 * h
    )
    sy = (_sag_np(geom, p[:, 0], p[:, 1] + h) - _sag_np(geom, p[:, 0], p[:, 1] - h)) / (
        2 * h
    )
    n = np.stack([-sx, -sy, np.ones_like(sx)], axis=1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def _rays(n=160, grazing=False, reverse=False, seed=0):
    rng = np.random.default_rng(seed)
    r = 7.0 * np.sqrt(rng.uniform(size=n))
    phi = rng.uniform(0, 2 * np.pi, n)
    origins = np.stack([r * np.cos(phi), r * np.sin(phi), np.full(n, -3.0)], axis=1)
    half = np.radians(75.0 if grazing else 35.0)
    theta = half * np.sqrt(rng.uniform(size=n))
    psi = rng.uniform(0, 2 * np.pi, n)
    d = np.stack(
        [np.sin(theta) * np.cos(psi), np.sin(theta) * np.sin(psi), np.cos(theta)], 1
    )
    if reverse:
        origins[:, 2] *= -1.0
        d *= -1.0
    return origins, d


# ---------------------------------------------------------------------------
# Adapter vs brute force
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(GEOMETRIES))
@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
@pytest.mark.parametrize("grazing", [False, True], ids=["axial", "grazing"])
def test_adapter_matches_brute_force(set_test_backend, name, reverse, grazing):
    geom = GEOMETRIES[name]()
    adapter = SequentialGeometryAdapter(geom, APERTURE)
    origins, directions = _rays(grazing=grazing, reverse=reverse)

    t, normals, hit, n_geom = adapter.ray_intersect(
        be.array(origins), be.array(directions), eps=1e-9
    )
    t, hit = be.to_numpy(t), np.asarray(be.to_numpy(hit), dtype=bool)
    n_geom, normals = be.to_numpy(n_geom), be.to_numpy(normals)

    t_ref, hit_ref = _brute_force(geom, origins, directions)

    assert hit_ref.sum() > 20, "scene must exercise the adapter"
    assert np.array_equal(hit, hit_ref)
    assert_allclose(t[hit], t_ref[hit], rtol=1e-9, atol=1e-9)
    assert np.all(np.isinf(t[~hit]))

    points = origins[hit] + t[hit][:, None] * directions[hit]
    ref_n = _fd_normal(geom, points)
    assert_allclose(n_geom[hit], ref_n, rtol=0.0, atol=1e-7)
    # ``normals`` faces the incoming ray, ``n_geom`` stays on the +z side.
    assert np.all(n_geom[hit][:, 2] > 0)
    assert np.all(np.sum(normals[hit] * directions[hit], axis=1) <= 0)


def test_adapter_agrees_with_conic_when_geometry_is_a_conic(set_test_backend):
    from optiland.geometries import StandardGeometry

    adapter = SequentialGeometryAdapter(
        StandardGeometry(CoordinateSystem(), 30.0, -0.5), APERTURE
    )
    conic = ConicGeometry(30.0, -0.5, APERTURE)
    for reverse in (False, True):
        o, d = _rays(reverse=reverse, grazing=True)
        a = adapter.ray_intersect(be.array(o), be.array(d), eps=1e-9)
        c = conic.ray_intersect(be.array(o), be.array(d), eps=1e-9)
        assert np.array_equal(be.to_numpy(a[2]), be.to_numpy(c[2]))
        h = np.asarray(be.to_numpy(c[2]), dtype=bool)
        assert_allclose(be.to_numpy(a[0])[h], be.to_numpy(c[0])[h], rtol=1e-12, atol=0)
        assert_allclose(be.to_numpy(a[3])[h], be.to_numpy(c[3])[h], rtol=0, atol=1e-12)


@pytest.mark.parametrize("radius", [10.0, -10.0])
@pytest.mark.parametrize("start", [-50.0, 50.0])
def test_adapter_normal_does_not_depend_on_the_ray_origin(
    set_test_backend, radius, start
):
    """The normal of a sphere points along its radius, wherever the ray starts.

    A start on the far side of the centre has a z past the widest point of the
    sphere, but the hit does not.
    """
    from optiland.geometries import StandardGeometry

    geometry = StandardGeometry(CoordinateSystem(), radius=radius, conic=0.0)
    adapter = SequentialGeometryAdapter(geometry, 4.0)
    x, y = np.array([2.0, -1.0, 0.0]), np.array([1.0, 3.0, 0.0])
    origins = np.stack([x, y, np.full(3, start)], axis=1)
    directions = np.tile([0.0, 0.0, -np.sign(start)], (3, 1))
    _, _, hit, n_geom = adapter.ray_intersect(be.array(origins), be.array(directions))
    assert np.all(be.to_numpy(hit))
    n_z = np.sqrt(radius**2 - x**2 - y**2) / abs(radius)
    expected = np.stack([-x / radius, -y / radius, n_z], axis=1)
    assert_allclose(n_geom, expected, rtol=0, atol=1e-12)


def test_self_intersection_threshold(set_test_backend):
    """A ray leaving the face does not re-accept it, in either direction."""
    adapter = SequentialGeometryAdapter(_bspline(), APERTURE)
    o, d = _rays(n=40, reverse=False)
    t, _, hit, _ = adapter.ray_intersect(be.array(o), be.array(d), eps=1e-9)
    hit = np.asarray(be.to_numpy(hit), dtype=bool)
    on_face = o[hit] + be.to_numpy(t)[hit][:, None] * d[hit]
    for sign in (1.0, -1.0):
        eps = np.full(on_face.shape[0], 1e-6)
        _, _, again, _ = adapter.ray_intersect(
            be.array(on_face), be.array(sign * d[hit]), eps=be.array(eps)
        )
        # Re-entering from the surface point: only the far branch may hit,
        # never t ~ 0.
        t2 = be.to_numpy(
            adapter.ray_intersect(
                be.array(on_face), be.array(sign * d[hit]), eps=be.array(eps)
            )[0]
        )
        assert np.all(t2[np.isfinite(t2)] > 1e-6)
        assert np.asarray(be.to_numpy(again)).dtype == bool


def test_misses_outside_aperture_and_domain(set_test_backend):
    adapter = SequentialGeometryAdapter(_bspline(), APERTURE)
    o = np.array([[9.0, 0.0, -2.0], [0.0, 0.0, -2.0], [100.0, 100.0, -2.0]])
    d = np.array([[0.0, 0.0, 1.0]] * 3)
    t, _, hit, _ = adapter.ray_intersect(be.array(o), be.array(d), eps=1e-9)
    assert list(np.asarray(be.to_numpy(hit), dtype=bool)) == [False, True, False]
    assert np.isinf(be.to_numpy(t)[0]) and np.isinf(be.to_numpy(t)[2])


def test_adapter_rejects_non_geometry_and_missing_aperture():
    with pytest.raises(TypeError, match="not a sequential geometry"):
        SequentialGeometryAdapter(object(), 5.0)
    with pytest.raises(ValueError, match="aperture_radius"):
        SequentialGeometryAdapter(_zernike())


def test_adapter_uses_geometry_aperture_by_default():
    assert SequentialGeometryAdapter(_bspline()).aperture_radius == APERTURE


def test_bounding_box_contains_the_surface():
    adapter = SequentialGeometryAdapter(_bspline(), APERTURE)
    box = adapter.bounding_box((np.zeros(3), np.eye(3)))
    sag = _sag_np(
        adapter.geometry,
        *(a.ravel() for a in np.meshgrid(*[np.linspace(-5, 5, 21)] * 2)),
    )
    assert box.zmin <= sag.min() and box.zmax >= sag.max()
    assert box.xmax == pytest.approx(APERTURE)


def test_intersection_is_differentiable_on_torch():
    be.set_backend("torch")
    be.set_precision("float64")
    be.grad_mode.enable()
    try:
        rng = np.random.default_rng(1)
        coeffs = be.array(0.05 * rng.standard_normal((8, 8)))
        coeffs.requires_grad_(True)
        geom = BSplineSagGeometry(
            CoordinateSystem(),
            radius=40.0,
            domain=(-10.0, 10.0, -10.0, 10.0),
            coefficients=coeffs,
            aperture_radius=APERTURE,
        )
        adapter = SequentialGeometryAdapter(geom, APERTURE)
        o, d = _rays(n=64)
        t, _, hit, _ = adapter.ray_intersect(be.array(o), be.array(d), eps=1e-9)
        assert bool(hit.any())
        t[hit].sum().backward()
        assert coeffs.grad is not None
        assert bool(be.all(be.isfinite(coeffs.grad)))
        assert float(be.sum(be.abs(coeffs.grad))) > 0.0
    finally:
        be.set_backend("numpy")


# ---------------------------------------------------------------------------
# SurfaceConfig.geometry and the lens
# ---------------------------------------------------------------------------


def _lens_scene(back_geometry=None, front_geometry=None, num_pixels=32):
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-5.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(GREEN), total_flux=1.0, aperture_radius=4.0
        ),
    )
    scene.add_lens(
        "L",
        CoordinateSystem(z=0.0),
        LensConfig(
            r1=50.0,
            r2=-50.0,
            thickness=5.0,
            material="N-BK7",
            front_aperture_radius=6.0,
            front=SurfaceConfig(geometry=front_geometry) if front_geometry else None,
            back=SurfaceConfig(geometry=back_geometry) if back_geometry else None,
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=60.0),
        IrradianceDetectorConfig(
            width=20.0, height=20.0, num_pixels_x=num_pixels, num_pixels_y=num_pixels
        ),
    )
    return scene


def _flat_spline(radius, conic=0.0, amplitude=0.0, seed=0):
    """A B-spline face on a base conic; ``amplitude`` 0 is the plain conic."""
    rng = np.random.default_rng(seed)
    return BSplineSagGeometry(
        CoordinateSystem(),
        radius=radius,
        domain=(-8.0, 8.0, -8.0, 8.0),
        coefficients=amplitude * rng.standard_normal((6, 6)),
        conic=conic,
        aperture_radius=6.0,
    )


def test_surface_config_geometry_defaults_to_none():
    assert SurfaceConfig().geometry is None
    scene = _lens_scene()
    front = scene.surfaces[0]
    assert isinstance(front.geometry, ConicGeometry)


def test_surface_config_geometry_replaces_the_conic(set_test_backend):
    scene = _lens_scene(back_geometry=_flat_spline(-50.0))
    names = {s.name: s for s in scene.surfaces}
    assert isinstance(names["L.back"].geometry, SequentialGeometryAdapter)
    assert isinstance(names["L.front"].geometry, ConicGeometry)
    # Edge stays frustum-based.
    assert type(names["L.edge"].geometry).__name__ == "CylindricalFrustumGeometry"
    assert names["L.back"].geometry.aperture_radius == pytest.approx(6.0)


def test_zero_departure_spline_lens_equals_conic_lens(set_test_backend):
    """A B-spline with no departure is the base conic: same trace, same seed."""
    ref = _lens_scene().trace(num_rays=4000, seed=7)
    new = _lens_scene(back_geometry=_flat_spline(-50.0)).trace(num_rays=4000, seed=7)
    assert new.flux_conservation_error == pytest.approx(0.0, abs=1e-10)
    assert new.total_flux_detected == pytest.approx(ref.total_flux_detected, rel=1e-9)
    assert_allclose(
        new.detectors["D"].irradiance, ref.detectors["D"].irradiance, rtol=1e-8, atol=0
    )


def test_freeform_lens_traces_and_closes_the_ledger(set_test_backend):
    scene = _lens_scene(
        back_geometry=_flat_spline(-50.0, amplitude=0.01, seed=1),
        front_geometry=_flat_spline(50.0, amplitude=0.01, seed=2),
    )
    result = scene.trace(num_rays=4000, seed=5)
    assert result.total_flux_detected > 0.5
    assert result.flux_conservation_error == pytest.approx(0.0, abs=1e-10)


def test_freeform_mirror_traces(set_test_backend):
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-20.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(GREEN), total_flux=1.0, aperture_radius=3.0
        ),
    )
    scene.add_mirror(
        "M",
        CoordinateSystem(z=0.0),
        MirrorConfig(
            radius=-100.0,
            reflectance=0.9,
            aperture_radius=APERTURE,
            surface=SurfaceConfig(
                geometry=_flat_spline(-100.0, amplitude=0.005, seed=4)
            ),
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=-40.0),
        IrradianceDetectorConfig(
            width=40.0, height=40.0, num_pixels_x=8, num_pixels_y=8
        ),
    )
    result = scene.trace(num_rays=2000, seed=2)
    assert result.total_flux_detected == pytest.approx(0.9, abs=1e-6)
    assert result.flux_conservation_error == pytest.approx(0.0, abs=1e-10)


def test_non_conic_component_geometry_is_rejected_as_a_face():
    from optiland.nonsequential.components.geometry.analytic.sphere import (
        SphereGeometry,
    )

    with pytest.raises(TypeError, match="cannot be a lens face"):
        _lens_scene(back_geometry=SphereGeometry(10.0, 5.0))


# ---------------------------------------------------------------------------
# IR
# ---------------------------------------------------------------------------


def test_bspline_face_lowers_to_bspline_sag():
    geom = _bspline()
    scene = _lens_scene(back_geometry=geom)
    ir = lower(scene)
    assert ir.schema_version == IR_SCHEMA_VERSION == 6
    prim = {p.name: p for p in ir.primitives}["L.back"]
    assert prim.kind == "bspline_sag"
    assert set(prim.params) == {
        "radius",
        "conic",
        "domain",
        "coefficients",
        "aperture_radius",
    }
    assert prim.params["domain"] == [-10.0, 10.0, -10.0, 10.0]
    assert np.asarray(prim.params["coefficients"]).shape == (8, 8)
    assert prim.params["aperture_radius"] == pytest.approx(6.0)
    assert prim.kind not in REFERENCE_ONLY_KINDS

    back = scene_ir_from_dict(scene_ir_to_dict(ir))
    rt = {p.name: p for p in back.primitives}["L.back"]
    assert rt.kind == "bspline_sag"
    assert_allclose(
        np.asarray(rt.params["coefficients"]),
        np.asarray(prim.params["coefficients"]),
        atol=0,
    )
    assert rt.params["domain"] == prim.params["domain"]


def test_other_freeforms_lower_to_sag_newton():
    scene = _lens_scene(back_geometry=_zernike())
    ir = lower(scene)
    prim = {p.name: p for p in ir.primitives}["L.back"]
    assert prim.kind == "sag_newton"
    assert "sag_newton" in REFERENCE_ONLY_KINDS
    assert isinstance(prim.params["reference"], SequentialGeometryAdapter)
    # Opaque: no JSON form.
    with pytest.raises(TypeError, match="Cannot serialize"):
        scene_ir_to_dict(ir)


def test_reference_engines_trace_a_sag_newton_scene(set_test_backend):
    result = _lens_scene(back_geometry=_polynomial()).trace(num_rays=2000, seed=1)
    assert result.total_flux_detected > 0.5
    assert result.flux_conservation_error == pytest.approx(0.0, abs=1e-10)


# ---------------------------------------------------------------------------
# convert.py
# ---------------------------------------------------------------------------


def _zernike_singlet():
    from optiland.optic import Optic

    optic = Optic()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        optic.add_surface(index=0, thickness=float("inf"))
        optic.add_surface(
            index=1, radius=50.0, thickness=5.0, material="N-BK7", is_stop=True
        )
        optic.add_surface(
            index=2,
            radius=-50.0,
            thickness=45.0,
            surface_type="zernike",
            coefficients=[0, 0, 0, 0, 0, 2e-3, 0, 0, 0, 0, 1e-3],
            norm_radius=5.0,
            zernike_type="fringe",
        )
        optic.add_surface(index=3)
        optic.set_aperture(aperture_type="EPD", value=10.0)
        optic.set_field_type(field_type="angle")
        optic.add_field(y=0.0)
        optic.add_wavelength(value=GREEN, is_primary=True)
    return optic


def _irradiance_rms(det) -> float:
    irr = np.asarray(det.irradiance, dtype=float)
    x = np.asarray(det.x_coords, dtype=float)
    y = np.asarray(det.y_coords, dtype=float)
    xx, yy = np.meshgrid(x, y)
    w = irr / irr.sum()
    return float(np.sqrt(np.sum(w * (xx**2 + yy**2))))


def test_convert_zernike_surface_traces_and_matches_sequential():
    be.set_backend("numpy")
    optic = _zernike_singlet()
    optic.trace(Hx=0, Hy=0, wavelength=GREEN, num_rays=64, distribution="hexapolar")
    sx = np.asarray(be.to_numpy(optic.surfaces.x[-1])).ravel()
    sy = np.asarray(be.to_numpy(optic.surfaces.y[-1])).ravel()
    rms_seq = float(np.sqrt(np.mean(sx**2 + sy**2)))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        scene = sequential_to_nonsequential(
            optic, detector_width=4.0, detector_pixels=(81, 81)
        )
    assert scene.conversion_report.freeform_surfaces == ["L1.back"]
    assert "Freeform" in scene.conversion_report.summary()
    back = {s.name: s for s in scene.surfaces}["L1.back"]
    assert isinstance(back.geometry, SequentialGeometryAdapter)
    assert type(back.geometry.geometry).__name__ == "ZernikePolynomialGeometry"

    result = scene.trace(num_rays=40_000, seed=1, max_depth=8)
    assert result.flux_conservation_error == pytest.approx(0.0, abs=1e-10)
    det = result.detectors["D1"]
    assert det.total_flux > 0.9
    rms_nsq = _irradiance_rms(det)
    # Pupil sampling differs (hexapolar vs uniform) and ghosts add a little
    # halo; the engines still agree on the spot size to a few percent.
    assert rms_nsq == pytest.approx(rms_seq, rel=0.05)


@pytest.mark.parametrize(
    "factory",
    [
        _bspline,
        _polynomial,
        _chebyshev,
        _grid_sag,
        _even_asphere,
        _odd_asphere,
        _forbes_qbfs,
        _forbes_q2d,
        _biconic,
        _toroidal,
        _sag_error,
    ],
    ids=lambda f: f.__name__,
)
def test_convert_other_freeforms_do_not_raise(factory):
    be.set_backend("numpy")
    optic = _zernike_singlet()
    geom = factory()
    geom.cs = optic.surfaces[2].geometry.cs
    optic.surfaces[2].geometry = geom
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        scene = sequential_to_nonsequential(optic)
    assert scene.conversion_report.freeform_surfaces == ["L1.back"]
    back = {s.name: s for s in scene.surfaces}["L1.back"]
    assert isinstance(back.geometry, SequentialGeometryAdapter)
    assert back.geometry.geometry is geom


def test_convert_even_asphere_surface_traces_and_matches_sequential():
    from optiland.optic import Optic

    be.set_backend("numpy")
    optic = Optic()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        optic.add_surface(index=0, thickness=float("inf"))
        optic.add_surface(
            index=1, radius=50.0, thickness=5.0, material="N-BK7", is_stop=True
        )
        optic.add_surface(
            index=2,
            radius=-50.0,
            thickness=45.0,
            surface_type="even_asphere",
            conic=-0.5,
            coefficients=[0.0, 2e-4, -1e-6],
        )
        optic.add_surface(index=3)
        optic.set_aperture(aperture_type="EPD", value=10.0)
        optic.set_field_type(field_type="angle")
        optic.add_field(y=0.0)
        optic.add_wavelength(value=GREEN, is_primary=True)

    optic.trace(Hx=0, Hy=0, wavelength=GREEN, num_rays=64, distribution="hexapolar")
    sx = np.asarray(be.to_numpy(optic.surfaces.x[-1])).ravel()
    sy = np.asarray(be.to_numpy(optic.surfaces.y[-1])).ravel()
    rms_seq = float(np.sqrt(np.mean(sx**2 + sy**2)))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        scene = sequential_to_nonsequential(
            optic, detector_width=6.0, detector_pixels=(81, 81)
        )
    assert scene.conversion_report.freeform_surfaces == ["L1.back"]
    back = {s.name: s for s in scene.surfaces}["L1.back"]
    assert isinstance(back.geometry, SequentialGeometryAdapter)
    assert isinstance(back.geometry.geometry, EvenAsphere)

    result = scene.trace(num_rays=40_000, seed=1, max_depth=8)
    assert result.flux_conservation_error == pytest.approx(0.0, abs=1e-10)
    det = result.detectors["D1"]
    assert det.total_flux > 0.9
    rms_nsq = _irradiance_rms(det)
    assert rms_nsq == pytest.approx(rms_seq, rel=0.05)


def test_differentiable_asphere_and_nested_geometries_build_and_trace_on_torch():
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    be.set_precision("float64")
    be.grad_mode.enable()
    try:
        ea_coeffs = torch.tensor(
            [0.0, 1e-4, -1e-6], dtype=torch.float64, requires_grad=True
        )
        geoms = [
            EvenAsphere(
                CoordinateSystem(),
                radius=-50.0,
                conic=-0.5,
                coefficients=ea_coeffs,
            ),
            OddAsphere(
                CoordinateSystem(),
                radius=-50.0,
                conic=-0.5,
                coefficients=torch.tensor(
                    [1e-3, 1e-4, -1e-6], dtype=torch.float64, requires_grad=True
                ),
            ),
            ForbesQNormalSlopeGeometry(
                CoordinateSystem(),
                ForbesSurfaceConfig(
                    radius=-50.0,
                    conic=0.0,
                    norm_radius=10.0,
                    terms={
                        0: torch.tensor(
                            0.01, dtype=torch.float64, requires_grad=True
                        )
                    },
                ),
            ),
            ForbesQ2dGeometry(
                CoordinateSystem(),
                ForbesSurfaceConfig(
                    radius=-50.0,
                    conic=0.0,
                    norm_radius=10.0,
                    terms={
                        ("cos", 0, 1): torch.tensor(
                            0.01, dtype=torch.float64, requires_grad=True
                        )
                    },
                ),
            ),
            ZernikePolynomialGeometry(
                CoordinateSystem(),
                radius=-50.0,
                conic=0.0,
                coefficients=torch.tensor(
                    [0.0, 0.0, 0.0, 0.0, 0.0, 2e-3],
                    dtype=torch.float64,
                    requires_grad=True,
                ),
                norm_radius=10.0,
            ),
            SagErrorGeometry(
                StandardGeometry(CoordinateSystem(), radius=-50.0, conic=0.0),
                coefficients=torch.tensor(
                    [0.0, 0.0, 0.0, 0.0, 0.0, 2e-3],
                    dtype=torch.float64,
                    requires_grad=True,
                ),
                norm_radius=10.0,
            ),
        ]
        for geom in geoms:
            scene = _lens_scene(back_geometry=geom, num_pixels=8)
            result = scene.trace(num_rays=128, seed=1)
            assert result.flux_conservation_error == pytest.approx(0.0, abs=1e-10)
            assert result.total_flux_detected > 0.5

        adapter = SequentialGeometryAdapter(geoms[0], APERTURE)
        o, d = _rays(n=32)
        t, _, hit, _ = adapter.ray_intersect(be.array(o), be.array(d), eps=1e-9)
        assert bool(hit.any())
        t[hit].sum().backward()
        assert ea_coeffs.grad is not None
        assert bool(be.all(be.isfinite(ea_coeffs.grad)))
        assert float(be.sum(be.abs(ea_coeffs.grad))) > 0.0
    finally:
        be.set_backend("numpy")


def test_gratings_and_coordinate_breaks_still_raise():
    from unittest.mock import MagicMock

    for name in (
        "CoordinateBreak",
        "PlaneGrating",
        "StandardGratingGeometry",
        "NurbsGeometry",
    ):
        surf = MagicMock()
        surf.geometry = MagicMock()
        type(surf.geometry).__name__ = name
        with pytest.raises(ConversionError, match=name):
            _check_geometry(surf, index=1)
