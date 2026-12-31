from __future__ import annotations

import dataclasses
import math
from unittest.mock import patch

import numpy as np
import pytest

import optiland.backend as be
from optiland.analysis import Distortion
from optiland.coordinate_system import CoordinateSystem
from optiland.distribution import create_distribution
from optiland.materials.ideal import IdealMaterial
from optiland.optic import Optic
from optiland.physical_apertures.radial import RadialAperture
from optiland.rays import RealRays
from optiland.rays.ray_aiming._calibration import BatchCalibration
from optiland.rays.ray_aiming._stop_solver import StopSolver
from optiland.rays.ray_aiming.initialization import (
    ParaxialReferenceStrategy,
    RealReferenceStrategy,
)
from optiland.rays.ray_aiming.iterative import IterativeRayAimer
from optiland.rays.ray_aiming.paraxial import ParaxialRayAimer
from optiland.rays.ray_aiming.robust import RobustRayAimer
from optiland.samples.objectives import (
    CookeTriplet,
    ProjectionLens120FOV,
    ProjectionLens160FOV,
    ReverseTelephoto,
    WideAngle100FOV,
    WideAngle170FOV,
)
from optiland.samples.simple import Edmund_49_847, SingletStopSurf2

from .utils import assert_allclose, assert_bits_equal


def test_iterative_aimer_infinite(set_test_backend):
    """Test IterativeRayAimer on an infinite conjugate system."""
    optic = ReverseTelephoto()
    aimer = IterativeRayAimer(optic, tol=1e-8)

    Hx, Hy = 0.0, 1.0
    Px, Py = 0.0, 1.0
    wavelength = 0.55

    x, y, z, L, M, N = aimer.aim_rays((Hx, Hy), wavelength, (Px, Py))

    stop_idx = optic.surfaces.stop_index

    from optiland.rays import RealRays

    rays = RealRays(x, y, z, L, M, N, intensity=1.0, wavelength=wavelength)
    for i in range(1, stop_idx + 1):
        optic.surfaces[i].trace(rays)

    stop_surf = optic.surfaces[stop_idx]
    assert not be.any(be.isnan(x))


def test_robust_aimer_infinite(set_test_backend):
    """Test RobustRayAimer on an infinite conjugate system."""
    optic = ReverseTelephoto()
    aimer = RobustRayAimer(optic, tol=1e-8)

    Hx, Hy = 0.0, 1.0
    Px, Py = 0.0, 1.0
    wavelength = 0.55

    x, y, z, L, M, N = aimer.aim_rays((Hx, Hy), wavelength, (Px, Py))
    assert not be.any(be.isnan(x))


def test_aimer_consistency(set_test_backend):
    """Ensure Iterative and Robust aimers yield similar results for easy rays."""
    optic = ReverseTelephoto()
    iter_aimer = IterativeRayAimer(optic, tol=1e-10)
    robust_aimer = RobustRayAimer(optic, tol=1e-10)

    Hx, Hy = 0.0, 0.5
    Px, Py = 0.0, 0.5
    wavelength = 0.55

    res_iter = iter_aimer.aim_rays((Hx, Hy), wavelength, (Px, Py))
    res_robust = robust_aimer.aim_rays((Hx, Hy), wavelength, (Px, Py))

    for r_i, r_r in zip(res_iter, res_robust, strict=False):
        assert be.allclose(r_i, r_r, atol=1e-6)


def test_large_batch(set_test_backend):
    """Test aiming with a large batch of rays."""
    optic = ReverseTelephoto()
    aimer = IterativeRayAimer(optic)

    n = 100
    Hx = np.zeros(n)
    Hy = np.linspace(0, 1, n)
    Px = np.linspace(-1, 1, n)
    Py = np.zeros(n)
    wavelength = 0.55

    x, y, z, L, M, N = aimer.aim_rays((Hx, Hy), wavelength, (Px, Py))

    assert len(x) == n
    assert not be.any(be.isnan(x))


def test_robust_aimer_initialization(set_test_backend):
    """Test the initialization of the RobustRayAimer."""
    optic = ReverseTelephoto()
    aimer = RobustRayAimer(optic, max_iter=30, tol=1e-7, scale_fields=False)

    assert aimer.optic == optic
    assert aimer._iterative.max_iter == 30
    assert aimer._iterative.tol == 1e-7
    assert aimer.scale_fields is False
    assert aimer.last_report is None


def test_integration_via_optic(set_test_backend):
    """Test setting the ray aimer via the Optic class."""
    optic = ReverseTelephoto()

    optic.ray_tracer.set_aiming("iterative", max_iter=25, tol=1e-5)
    ray_gen = optic.ray_tracer.ray_generator
    optic.trace(0, 0, 0.55, num_rays=1)

    aimer = ray_gen.aimer
    assert isinstance(aimer, IterativeRayAimer)
    assert aimer.max_iter == 25
    assert aimer.tol == 1e-5

    optic.ray_tracer.set_aiming("robust", max_iter=15, tol=1e-6, scale_fields=True)
    optic.trace(0, 0, 0.55, num_rays=1)

    aimer = ray_gen.aimer
    assert isinstance(aimer, RobustRayAimer)
    assert aimer._iterative.max_iter == 15
    assert aimer._iterative.tol == 1e-6
    assert aimer.scale_fields is True


def test_robust_caching_regression(set_test_backend):
    """Regression test for cached RobustRayAimer accepting initial_guess."""
    optic = ReverseTelephoto()
    optic.ray_tracer.set_aiming("robust", cache=True)

    # 1. First trace (populates cache)
    optic.trace(0, 0, 0.55, num_rays=1)

    # 2. Perturb system to force reuse of result as initial_guess
    # Modify a radius slightly. We can just set a new value directly.
    # This ensures the system hash changes.
    optic.updater.set_radius(100.0, 1)

    # 3. Second trace (should call robust aimer with initial_guess)
    optic.trace(0, 0, 0.55, num_rays=1)


def test_robust_aimer_infinite_object_near_90_degree_field(set_test_backend):
    """Regression test: verify RobustRayAimer aims correctly near a 90 deg
    field at infinity.

    See bug fix where IterativeRayAimer inherited bad L,M,N from
    initial_guess. The field sits just off the pole: an exact 90 degree
    component angle is now rejected before its tangent is evaluated
    (SINGULAR_ANGLE_TANGENT), so the direction-inheritance regression is
    pinned at the closest supported geometry instead.
    """
    optic = Optic()
    # Construct a minimal wide-angle setup reproducing the infinite +
    # near-90-deg scenario. We use a simplified version of the user's lens
    # to avoid clutter, but ensure it has an infinite object and a large
    # field.

    optic.surfaces.add(index=0, radius=float("inf"), thickness=float("inf"))
    # A dummy surface to aim at
    optic.surfaces.add(
        index=1, radius=100.0, thickness=10.0, material="air", is_stop=True
    )
    optic.surfaces.add(index=2)

    optic.set_aperture("EPD", 1.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=89.9)
    optic.wavelengths.add(0.55, is_primary=True)

    optic.ray_tracer.set_aiming("robust")

    from optiland.rays.ray_generator import RayGenerator

    rg = RayGenerator(optic)

    # Generate rays for the near-90-degree field (Hy=1.0): rays come from
    # +Y relative to Z, so the direction vector should be approx (0, 1, 0)
    # and N (the z direction cosine) near 0.
    rays = rg.generate_rays(Hx=0, Hy=1, Px=0, Py=0, wavelength=0.55)

    # Check N is close to 0 (allow small tolerance due to numerical precision/mapping)
    # Using the fixed code, we saw N ~ 0.02 which is small enough compared to N ~ 1.
    assert abs(rays.N[0]) < 0.1
    assert rays.M[0] > 0.9  # Should be largely in Y direction


def test_exact_90_degree_field_rejected_before_tangent(set_test_backend):
    """An exact 90 degree component angle raises the dedicated singularity
    diagnostic instead of silently evaluating tan(90 deg)."""
    from optiland.paraxial_path import UnsupportedParaxialGeometryError

    optic = Optic()
    optic.surfaces.add(index=0, radius=float("inf"), thickness=float("inf"))
    optic.surfaces.add(
        index=1, radius=100.0, thickness=10.0, material="air", is_stop=True
    )
    optic.surfaces.add(index=2)
    optic.set_aperture("EPD", 1.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=90)
    optic.wavelengths.add(0.55, is_primary=True)
    optic.ray_tracer.set_aiming("robust")

    from optiland.rays.ray_generator import RayGenerator

    rg = RayGenerator(optic)
    with pytest.raises(
        UnsupportedParaxialGeometryError, match="SINGULAR_ANGLE_TANGENT"
    ):
        rg.generate_rays(Hx=0, Hy=1, Px=0, Py=0, wavelength=0.55)


def test_instantiate_wide_angle_lenses(set_test_backend):
    """This tests only if we can instantiate wide angle lenses with error"""
    assert WideAngle100FOV() is not None
    assert ProjectionLens120FOV() is not None
    assert ProjectionLens160FOV() is not None
    assert WideAngle170FOV() is not None


# ---------------------------------------------------------------------------
# Regression tests for issue #613: ray aiming must be invariant under a rigid
# translation of every surface along z.

def _shift_optic(optic: Optic, dz: float) -> None:
    """Translate every finite-z surface of *optic* along z by *dz*.

    Reassigns rather than using ``+=`` so torch's autograd doesn't reject the
    update on leaf tensors that require grad.
    """
    for surf in optic.surfaces.surfaces:
        z = float(be.to_numpy(surf.geometry.cs.z))
        if math.isfinite(z):
            surf.geometry.cs.z = surf.geometry.cs.z + dz


def _issue_613_reproducer() -> Optic:
    """The exact optic from issue #613: finite-conjugate object-height fields
    with a float-by-stop-size aperture and flat air-to-air surfaces, so a
    paraxially aimed ray reaches the stop without refraction."""
    system = Optic()
    system.surfaces.add(index=0, thickness=10, comment="start")
    system.surfaces.add(index=1, thickness=10, comment="flat")
    system.surfaces.add(index=2, thickness=10, comment="aperture")
    system.surfaces.add(index=3, thickness=0, comment="end")
    system.wavelengths.add(value=0.55)
    system.surfaces[2].is_stop = True
    system.fields.set_type(field_type="object_height")
    system.fields.add(y=0)
    system.fields.add(y=3)
    system.set_aperture(aperture_type="float_by_stop_size", value=4.0)
    return system


def _issue_636_reproducer() -> Optic:
    """Build the infinite-object angle-field system from issue #636."""
    system = Optic()
    system.surfaces.add(index=0, thickness=np.inf, comment="start")
    system.surfaces.add(index=1, thickness=10, comment="flat")
    system.surfaces.add(index=2, thickness=10, comment="aperture")
    system.surfaces.add(index=3, thickness=0, comment="end")
    system.wavelengths.add(value=0.55)
    system.surfaces[2].is_stop = True
    system.fields.set_type(field_type="angle")
    system.fields.add(y=0)
    system.fields.add(y=10)
    system.set_aperture(aperture_type="float_by_stop_size", value=4.0)
    return system


def _trace_aimed_chief_ray_to_stop(optic: Optic, Hy: float) -> float:
    """Aim a paraxial chief ray for field ``(0, Hy)``, trace it through every
    surface up to the stop, and return its y in the stop's local frame."""
    wavelength = optic.primary_wavelength
    aimer = ParaxialRayAimer(optic)
    x0, y0, z0, L, M, N = aimer.aim_rays(
        (be.array([0.0]), be.array([Hy])),
        be.array([wavelength]),
        (be.array([0.0]), be.array([0.0])),
    )
    rays = RealRays(
        x=be.copy(x0), y=be.copy(y0), z=be.copy(z0),
        L=be.copy(L), M=be.copy(M), N=be.copy(N),
        intensity=be.array([1.0]),
        wavelength=be.array([wavelength]),
    )
    stop_index = optic.surfaces.stop_index
    for i in range(1, stop_index + 1):
        optic.surfaces[i].trace(rays)
    optic.surfaces[stop_index].geometry.cs.localize(rays)
    return float(be.to_numpy(rays.y)[0])


@pytest.mark.parametrize(
    "build",
    [CookeTriplet, ReverseTelephoto, SingletStopSurf2, _issue_613_reproducer],
    ids=["CookeTriplet", "ReverseTelephoto", "SingletStopSurf2", "issue613"],
)
@pytest.mark.parametrize("dz", [25.0, -15.0])
def test_epl_is_invariant_under_translation(set_test_backend, build, dz):
    """``EPL()`` returns a value relative to the first physical surface, so it
    must be unchanged by a rigid translation of every surface along z.

    This guards the *convention*. The authoritative regression test for the
    end-to-end bug in issue #613 is
    ``test_paraxial_chief_ray_invariant_under_translation`` below — a future
    contributor mis-routing the relative value into a global-coordinate
    expression will be caught there, not here.
    """
    epl_ref = float(build().paraxial.EPL())
    shifted = build()
    _shift_optic(shifted, dz)
    assert_allclose(float(shifted.paraxial.EPL()), epl_ref)


@pytest.mark.parametrize(
    "build",
    [CookeTriplet, ReverseTelephoto, SingletStopSurf2, _issue_613_reproducer],
    ids=["CookeTriplet", "ReverseTelephoto", "SingletStopSurf2", "issue613"],
)
@pytest.mark.parametrize("dz", [25.0, -15.0])
def test_entrance_pupil_global_z_shifts_by_translation(set_test_backend, build, dz):
    """``entrance_pupil_z()`` returns a global z and must shift by exactly
    ``dz`` under rigid translation. This is the helper internal consumers
    use; if it ever stops tracking translation, issue #613 returns."""
    z_ref = float(build().paraxial.entrance_pupil_z())
    shifted = build()
    _shift_optic(shifted, dz)
    assert_allclose(float(shifted.paraxial.entrance_pupil_z()), z_ref + dz)


def test_epl_is_zero_when_stop_is_surface_1_with_shifted_optic(set_test_backend):
    """When the stop coincides with surface 1, the entrance pupil sits *on*
    surface 1, so its location in surface 1's local frame is 0 — independent
    of where surface 1 is in global z. This test shifts the whole optic so
    ``positions[1, 0] != 0``; the previous code returned ``positions[1, 0]``
    from the ``stop_index == 1`` branch, which silently mixed conventions
    and only happened to agree with the docstring when surface 1 was at the
    origin."""
    optic = Edmund_49_847()
    _shift_optic(optic, dz=25.0)
    assert optic.surfaces.stop_index == 1
    pos1 = float(be.to_numpy(optic.surfaces.positions[1, 0]))
    assert_allclose(pos1, 25.0)
    assert_allclose(float(optic.paraxial.EPL()), 0.0)
    assert_allclose(float(optic.paraxial.entrance_pupil_z()), 25.0)


@pytest.mark.parametrize(
    "build",
    [CookeTriplet, ReverseTelephoto, SingletStopSurf2, _issue_613_reproducer],
    ids=["CookeTriplet", "ReverseTelephoto", "SingletStopSurf2", "issue613"],
)
@pytest.mark.parametrize("dz", [25.0, -15.0])
def test_epd_invariant_under_translation(set_test_backend, build, dz):
    """``EPD()`` is a length, unchanged by rigid translation."""
    # EPD may be a scalar or a size-one backend array.
    epd_ref = be.to_numpy(build().paraxial.EPD()).item()
    shifted = build()
    _shift_optic(shifted, dz)
    assert_allclose(be.to_numpy(shifted.paraxial.EPD()).item(), epd_ref)


@pytest.mark.parametrize(
    "build",
    [CookeTriplet, ReverseTelephoto, SingletStopSurf2],
    ids=["CookeTriplet", "ReverseTelephoto", "SingletStopSurf2"],
)
@pytest.mark.parametrize("dz", [25.0, -15.0])
def test_paraxial_chief_ray_invariant_under_translation(set_test_backend, build, dz):
    """Chief-ray heights and slopes at every surface are translation-invariant.
    The aimer consumes these via ``Paraxial.chief_ray``."""
    y_ref, u_ref = build().paraxial.chief_ray()
    shifted = build()
    _shift_optic(shifted, dz)
    y_shifted, u_shifted = shifted.paraxial.chief_ray()
    assert_allclose(y_shifted, y_ref)
    assert_allclose(u_shifted, u_ref)


@pytest.mark.parametrize(
    "build",
    [CookeTriplet, ReverseTelephoto, SingletStopSurf2],
    ids=["CookeTriplet", "ReverseTelephoto", "SingletStopSurf2"],
)
@pytest.mark.parametrize("dz", [25.0, -15.0])
def test_paraxial_marginal_ray_invariant_under_translation(
    set_test_backend, build, dz
):
    """Marginal-ray heights and slopes at every surface are translation-invariant."""
    y_ref, u_ref = build().paraxial.marginal_ray()
    shifted = build()
    _shift_optic(shifted, dz)
    y_shifted, u_shifted = shifted.paraxial.marginal_ray()
    assert_allclose(y_shifted, y_ref)
    assert_allclose(u_shifted, u_ref)


@pytest.mark.parametrize("dz", [0.0, 30.0, -30.0, 1000.0])
@pytest.mark.parametrize("Hy", [0.0, 0.5, 1.0])
def test_paraxial_aimer_hits_stop_center_after_translation(set_test_backend, dz, Hy):
    """Issue #613 verbatim: paraxially aimed chief rays must intersect the
    stop center regardless of where the system sits along z."""
    optic = _issue_613_reproducer()
    if dz:
        _shift_optic(optic, dz)
    assert_allclose(_trace_aimed_chief_ray_to_stop(optic, Hy), 0.0, atol=1e-9)


@pytest.mark.parametrize("dz", [0.0, 50.0, -25.0])
def test_paraxial_aimer_infinite_object_chief_ray_matches_reference(
    set_test_backend, dz
):
    """For an infinite-conjugate system (AngleField), where the aimed chief
    ray actually lands at the stop must not depend on axial translation."""
    optic_ref = CookeTriplet()
    shifted = CookeTriplet()
    if dz:
        _shift_optic(shifted, dz)
    for Hy in (0.0, 0.5, 1.0):
        y_ref = _trace_aimed_chief_ray_to_stop(optic_ref, Hy)
        y_shifted = _trace_aimed_chief_ray_to_stop(shifted, Hy)
        assert_allclose(y_shifted, y_ref, atol=1e-9)


@pytest.mark.parametrize("dz", [100.0, -100.0])
def test_infinite_object_ray_path_invariant_under_translation(
    set_test_backend, dz
):
    """Issue #636: plotted ray paths must follow a rigid system translation."""
    optic_ref = _issue_636_reproducer()
    optic_ref.trace(0.0, 1.0, 0.55, 3, "line_y")

    shifted = _issue_636_reproducer()
    _shift_optic(shifted, dz)
    shifted.trace(0.0, 1.0, 0.55, 3, "line_y")

    assert_allclose(shifted.surfaces.y, optic_ref.surfaces.y)
    assert_allclose(shifted.surfaces.z - dz, optic_ref.surfaces.z)


@pytest.mark.parametrize("dz", [30.0, -10.0, 1000.0])
def test_float_by_stop_epd_invariant_under_translation(set_test_backend, dz):
    """``FloatByStopAperture.compute_epd`` returned a negative number after
    ``move_z`` in #613 because EPL and obj_z were in different coordinate
    systems. After the fix the computed EPD must match the reference and stay
    positive."""
    optic_ref = _issue_613_reproducer()
    # Extract exactly one element without NumPy's deprecated array-to-float cast.
    epd_ref = be.to_numpy(optic_ref.aperture.compute_epd(optic_ref.paraxial)).item()
    shifted = _issue_613_reproducer()
    _shift_optic(shifted, dz)
    epd_shifted = be.to_numpy(shifted.aperture.compute_epd(shifted.paraxial)).item()
    assert_allclose(epd_shifted, epd_ref)
    assert epd_shifted > 0


@pytest.mark.parametrize("AimerCls", [IterativeRayAimer, RobustRayAimer])
@pytest.mark.parametrize("dz", [0.0, 40.0])
def test_real_aimer_converges_after_translation(set_test_backend, AimerCls, dz):
    """Iterative/Robust aimers seed from the paraxial aimer, so a broken EPL
    used to feed a poor initial guess. Both must still converge to non-NaN
    rays after the system is translated."""
    optic = ReverseTelephoto()
    if dz:
        _shift_optic(optic, dz)
    aimer = AimerCls(optic, tol=1e-8)
    x, y, z, _, _, _ = aimer.aim_rays(
        (0.0, 1.0), optic.primary_wavelength, (0.0, 1.0)
    )
    assert not be.any(be.isnan(x))
    assert not be.any(be.isnan(y))
    assert not be.any(be.isnan(z))


# ---------------------------------------------------------------------------
# Tests for the chief-ray calibrated RobustRayAimer.

from optiland.distribution import create_distribution  # noqa: E402
from optiland.rays.ray_aiming.initialization import (  # noqa: E402
    get_stop_radius_strategy,
)
from optiland.rays.ray_aiming.parameterization import (  # noqa: E402
    LaunchParameterization,
)
from optiland.rays.ray_aiming.pupil_map import PupilMap, PupilMapCache  # noqa: E402
from optiland.samples.lithography import UVProjectionLens  # noqa: E402

_WIDE_ANGLE_SAMPLES = [
    CookeTriplet,
    WideAngle100FOV,
    ProjectionLens120FOV,
    ProjectionLens160FOV,
    WideAngle170FOV,
]


def test_pupil_map_seed_affine_arithmetic(set_test_backend):
    """Unit test for the affine fit itself: (xi, eta) = A @ [Px, Py] offsets
    applied around the chief launch in the local transverse basis, with the
    non-solved DOF (the direction, for infinite conjugates) held fixed at
    their chief-ray values. For a +z entry the basis is global (+x, +y), so
    the offsets read directly as x/y displacements."""
    param = LaunchParameterization(
        is_infinite=True, u=(1.0, 0.0, 0.0), v=(0.0, 1.0, 0.0)
    )
    pmap = PupilMap(
        base=(1.0, 2.0, 10.0, 0.0, 0.0, 1.0),
        A=((0.5, 0.1), (0.2, 0.3)),
        param=param,
    )
    x, y, z, L, M, N = pmap.seed(be.array([0.0, 1.0]), be.array([0.0, -1.0]))
    assert_allclose(x, [1.0, 1.4])
    assert_allclose(y, [2.0, 1.9])
    assert_allclose(z, [10.0, 10.0])
    assert_allclose(L, [0.0, 0.0])
    assert_allclose(M, [0.0, 0.0])
    assert_allclose(N, [1.0, 1.0])


def test_robust_aimer_chief_ray_matches_field_angle_per_field():
    """Regression test: for an infinite-conjugate (angle field) system, the
    chief-ray direction cosines are fixed purely by the field angle (no
    refraction occurs before the first surface), so they must equal
    sin/cos of each field's *own* raw angle -- not collapse toward the
    on-axis (or any other field's) direction. This is the bug class where
    a field-marching warm start reused another field's fixed launch
    components (direction, for infinite conjugates) instead of recomputing
    them for the actual target field."""
    # NumPy only: the robust aimer's torch path on this lens is covered by
    # test_robust_aimer_converges_cold_all_fields[backend=torch-WideAngle170FOV],
    # and this check is backend-independent logic that costs ~10 s on torch.
    optic = WideAngle170FOV()
    aimer = RobustRayAimer(optic)
    zero = be.array([0.0])

    raw_degrees = [f.y for f in optic.fields.fields]
    coords = optic.fields.get_field_coords()
    assert raw_degrees == [0.0, 60.0, 85.0]

    seen_M = []
    for (Hx, Hy), deg in zip(coords, raw_degrees, strict=False):
        # Fresh aimer per field: no cross-field warm start available, so
        # this also exercises the cold chief-ray marching fallback.
        aimer_fresh = RobustRayAimer(WideAngle170FOV())
        _, _, _, L, M, N = aimer_fresh.aim_rays(
            (Hx, Hy), optic.primary_wavelength, (zero, zero)
        )
        M, N = M[0], N[0]
        assert_allclose(M, math.sin(math.radians(deg)), atol=1e-6)
        assert_allclose(N, math.cos(math.radians(deg)), atol=1e-6)
        seen_M.append(M)

    # The three fields must be genuinely distinct, not all collapsed to
    # the same (e.g. on-axis) direction.
    assert len({round(m, 3) for m in seen_M}) == 3


def test_robust_aimer_multi_field_batch_matches_per_field_reference(
    set_test_backend,
):
    """Regression test: aiming several distinct fields in a single batched
    call (as ``optic.trace(Hx_array, Hy_array, ...)`` does when plotting
    every field at once) must give the same result as aiming each field
    individually. This reproduces the exact call pattern used by system
    plotting, where a bug in cross-field warm-start reuse previously
    caused every field to be aimed as if on-axis."""
    optic_multi = CookeTriplet()
    optic_multi.ray_tracer.set_aiming("robust")
    coords = optic_multi.fields.get_field_coords()

    Hx = be.array([c[0] for c in coords])
    Hy = be.array([c[1] for c in coords])
    rays = optic_multi.trace(
        Hx, Hy, optic_multi.primary_wavelength, num_rays=3, distribution="hexapolar"
    )
    n_fields = len(coords)
    per_field = len(be.to_numpy(rays.y)) // n_fields

    for i, (Hxi, Hyi) in enumerate(coords):
        optic_ref = CookeTriplet()
        optic_ref.ray_tracer.set_aiming("robust")
        rays_ref = optic_ref.trace(
            Hxi, Hyi, optic_ref.primary_wavelength, num_rays=3,
            distribution="hexapolar",
        )
        batch_slice = slice(i * per_field, (i + 1) * per_field)
        assert_allclose(
            be.to_numpy(rays.y)[batch_slice],
            be.to_numpy(rays_ref.y),
            atol=1e-6,
        )

    # Distinct (non-axial) fields must not produce identical image heights.
    ys = [be.to_numpy(rays.y)[i * per_field] for i in range(n_fields)]
    assert len({round(float(v), 3) for v in ys}) == n_fields


@pytest.mark.parametrize(
    "build", _WIDE_ANGLE_SAMPLES, ids=[c.__name__ for c in _WIDE_ANGLE_SAMPLES]
)
def test_robust_aimer_converges_cold_all_fields(set_test_backend, build):
    """G1/G4: every target system, including WideAngle170FOV (+-85 deg),
    converges cold across all its fields with a full hexapolar pupil -- no
    NaN blow-up and no exception, even though each system gets a brand-new
    aimer instance with an empty warm-start cache."""
    optic = build()
    optic.ray_tracer.set_aiming("robust")
    for Hx, Hy in optic.fields.get_field_coords():
        rays = optic.trace(
            Hx, Hy, optic.primary_wavelength, num_rays=15, distribution="hexapolar"
        )
        valid = ~be.to_numpy(be.isnan(rays.x))
        assert valid.any(), f"all rays vignetted for field ({Hx}, {Hy})"


def test_robust_aimer_isolated_extreme_field_converges_cold():
    """G1: the same cold-convergence guarantee holds even when the extreme
    field is aimed in complete isolation -- i.e. with no smaller field ever
    solved first to warm-start the cache via field marching."""
    # NumPy only: the robust aimer's torch path on this lens is covered by
    # test_robust_aimer_converges_cold_all_fields[backend=torch-WideAngle170FOV],
    # and this check is backend-independent logic that costs ~10 s on torch.
    optic = WideAngle170FOV()
    aimer = RobustRayAimer(optic)
    dist = create_distribution("hexapolar")
    dist.generate_points(15)
    Hx, Hy = optic.fields.get_field_coords()[-1]

    x, y, z, L, M, N = aimer.aim_rays(
        (Hx, Hy), optic.primary_wavelength, (dist.x, dist.y)
    )
    valid = ~be.to_numpy(be.isnan(x))
    assert valid.any()


def test_robust_aimer_direction_cosines_unit_norm():
    """G3: L^2 + M^2 + N^2 == 1 for every non-vignetted aimed ray."""
    # NumPy only: the robust aimer's torch path on this lens is covered by
    # test_robust_aimer_converges_cold_all_fields[backend=torch-WideAngle170FOV],
    # and this check is backend-independent logic that costs ~10 s on torch.
    optic = WideAngle170FOV()
    aimer = RobustRayAimer(optic)
    dist = create_distribution("hexapolar")
    dist.generate_points(10)

    for Hx, Hy in optic.fields.get_field_coords():
        x, y, z, L, M, N = aimer.aim_rays(
            (Hx, Hy), optic.primary_wavelength, (dist.x, dist.y)
        )
        valid = ~be.to_numpy(be.isnan(L))
        assert valid.any()
        norm = (
            be.to_numpy(L)[valid] ** 2
            + be.to_numpy(M)[valid] ** 2
            + be.to_numpy(N)[valid] ** 2
        )
        assert_allclose(norm, np.ones_like(norm), atol=1e-10)


def test_robust_aimer_hits_target_to_tolerance(set_test_backend):
    """G4: converged rays hit their (Px, Py) target on the stop to `tol`."""
    optic = CookeTriplet()
    tol = 1e-9
    aimer = RobustRayAimer(optic, tol=tol)
    Px = be.array([0.0, 0.5, -0.5, 1.0, -1.0])
    Py = be.array([0.0, 0.5, -0.5, 0.0, 0.0])
    Hx, Hy = 0.0, 0.7

    x, y, z, L, M, N = aimer.aim_rays((Hx, Hy), optic.primary_wavelength, (Px, Py))

    stop_idx = optic.surfaces.stop_index
    is_inf = getattr(optic.object_surface, "is_infinite", False)
    rays = RealRays(
        be.copy(x), be.copy(y), be.copy(z), be.copy(L), be.copy(M), be.copy(N),
        intensity=be.ones_like(x), wavelength=optic.primary_wavelength,
    )
    start = 1 if is_inf else 0
    for i in range(start, stop_idx + 1):
        optic.surfaces[i].trace(rays)
    optic.surfaces[stop_idx].geometry.cs.localize(rays)

    r_stop = get_stop_radius_strategy(optic, "robust").calculate_stop_radius()
    assert_allclose(rays.x, Px * r_stop, atol=1e-6)
    assert_allclose(rays.y, Py * r_stop, atol=1e-6)


def test_robust_aimer_partial_vignetting_does_not_raise(set_test_backend):
    """D6: a batch mixing reachable and physically unreachable pupil targets
    must not raise -- the unreachable rays come back as NaN, the rest are
    solved normally."""
    optic = CookeTriplet()
    aimer = RobustRayAimer(optic)
    Px = be.array([0.0, 0.5, -0.5, 8.0, 1.0])
    Py = be.array([0.0, 0.5, -0.5, 8.0, 0.0])

    x, y, z, L, M, N = aimer.aim_rays((0.0, 0.5), optic.primary_wavelength, (Px, Py))

    nan_mask = be.to_numpy(be.isnan(x))
    assert nan_mask[3]
    assert not nan_mask[[0, 1, 2, 4]].any()


def test_robust_aimer_raises_when_every_ray_fails(set_test_backend):
    """D6: a batch where every ray targets a physically unreachable pupil
    point (a misconfiguration, not ordinary vignetting) must raise."""
    optic = CookeTriplet()
    aimer = RobustRayAimer(optic)
    Px = be.array([5.0, 6.0, 7.0])
    Py = be.array([5.0, 6.0, 7.0])

    with pytest.raises(ValueError):
        aimer.aim_rays((0.0, 0.5), optic.primary_wavelength, (Px, Py))


def test_robust_aimer_warm_start_after_perturbation(set_test_backend):
    """G6: after the first (cold) call, a small system perturbation must
    recalibrate the chief ray from the earlier one, in very few steps."""
    optic = CookeTriplet()
    aimer = RobustRayAimer(optic)
    call = ((0.0, 0.7), optic.primary_wavelength, (be.array([0.0]), be.array([0.0])))
    aimer.aim_rays(*call)
    optic.updater.set_radius(optic.surfaces.radii[1] * 1.001, 1)

    steps = []
    newton = StopSolver.newton

    def counted(self, *args):
        end = newton(self, *args)
        steps.append(int(end.steps.max()))
        return end

    with patch.object(StopSolver, "newton", counted):
        aimer.aim_rays(*call)
        warm = steps[0]  # The chief rays are solved first.
        steps.clear()
        RobustRayAimer(optic).aim_rays(*call)
    assert aimer.last_report.field_reports[0].chief_seed_strategy == "warm_map"
    assert warm <= steps[0]
    assert warm <= 3


def test_robust_aimer_reuses_pupil_map_across_pupil_distributions(set_test_backend):
    """D3: the same field/wavelength with two different pupil distributions
    (and no intervening system change) must reuse the stored pupil map rather
    than recalibrating."""
    optic = CookeTriplet()
    aimer = RobustRayAimer(optic)
    call = (0.0, 0.7), optic.primary_wavelength

    aimer.aim_rays(*call, (be.array([0.0]), be.array([0.0])))
    assert aimer.last_report.field_reports[0].calibration_used

    with patch.object(BatchCalibration, "run", side_effect=AssertionError):
        aimer.aim_rays(*call, (be.array([0.3, -0.3]), be.array([0.2, -0.2])))
    assert aimer.last_report.field_reports[0].used_cached_map
    assert len(aimer._engine._store) == 1


def _robust_cooke_triplet():
    """CookeTriplet with a tight robust aimer, so that two solves of the same
    field agree to about 1e-13 mm."""
    optic = CookeTriplet()
    optic.ray_tracer.set_aiming("robust", max_iter=50, tol=1e-10)
    return optic


def _chief_height_y(optic, Hy):
    """y of the chief ray (Hx = 0, Px = Py = 0) at the image surface."""
    rays = optic.ray_tracer.trace_generic(0.0, Hy, 0.0, 0.0, 0.55)
    return float(be.to_numpy(rays.y)[0])


def test_pupil_map_cache_fresh_only_for_the_stored_field(set_test_backend):
    """A map stored for one field is not fresh for another field in the same
    6-decimal bin, but it is still returned as a warm-start seed."""
    optic = CookeTriplet()
    cache = PupilMapCache()
    wl = optic.primary_wavelength
    Hx, Hy = 0.0, 0.5
    near_Hy = Hy + 1e-7  # same bin: round(near_Hy, 6) == round(Hy, 6)
    assert round(near_Hy, 6) == round(Hy, 6)

    param = LaunchParameterization.for_optic(optic, True)
    pmap = PupilMap((0.0, 0.0, -1.0, 0.0, 0.0, 1.0), ((1.0, 0.0), (0.0, 1.0)), param)
    cache.sync(optic)
    cache.put(Hx, Hy, wl, pmap)

    assert cache.get_fresh(Hx, near_Hy, wl) is None
    assert cache.get_stale(Hx, near_Hy, wl) is pmap
    assert cache.get_fresh(Hx, Hy, wl) is pmap

    # Same field, wavelength in the same bin: the field is what is compared,
    # so the map is still fresh.
    near_wl = wl + 1e-7
    assert round(near_wl, 6) == round(wl, 6)
    assert cache.get_fresh(Hx, Hy, near_wl) is pmap


def test_stored_pupil_map_is_fresh_only_for_its_own_field(set_test_backend):
    """The aimer calibrates a field again unless it is exactly the stored one."""
    optic = CookeTriplet()
    aimer = RobustRayAimer(optic)
    wl, chief = optic.primary_wavelength, (be.array([0.0]), be.array([0.0]))
    fresh = []
    for Hy, wavelength in ((0.5, wl), (0.5 + 1e-7, wl), (0.5, wl), (0.5, wl + 1e-7)):
        aimer.aim_rays((0.0, Hy), wavelength, chief)
        fresh.append(aimer.last_report.field_reports[0].used_cached_map)
    assert fresh == [False, False, True, False]


def test_robust_aimer_nearby_fields_get_their_own_rays(set_test_backend):
    """Fields in the same 6-decimal rounding bin are traced for their own
    field, in a later call and inside one call, and match a fresh lens."""
    Hy, near_Hy = 0.5, 0.5 + 1e-7
    assert round(near_Hy, 6) == round(Hy, 6)

    y_fresh = _chief_height_y(_robust_cooke_triplet(), near_Hy)

    # Later call on the same lens.
    optic = _robust_cooke_triplet()
    y_first = _chief_height_y(optic, Hy)
    y_later = _chief_height_y(optic, near_Hy)
    assert abs(y_later - y_first) > 1e-7
    assert_allclose(y_later, y_fresh, rtol=1e-9, atol=1e-9)

    # Both fields inside one call.
    rays = _robust_cooke_triplet().ray_tracer.trace_generic(
        be.zeros(2), be.array([Hy, near_Hy]), be.zeros(2), be.zeros(2), 0.55
    )
    y_pair = be.to_numpy(rays.y)
    assert abs(y_pair[1] - y_pair[0]) > 1e-7
    assert_allclose(y_pair[1], y_fresh, rtol=1e-9, atol=1e-9)


def test_robust_aimer_returning_to_the_first_field_repeats_its_result(
    set_test_backend,
):
    """After a field of the same rounding bin replaced the cached map, tracing
    the first field again recalibrates it and gives the first result."""
    optic = _robust_cooke_triplet()
    y_first = _chief_height_y(optic, 0.5)
    _chief_height_y(optic, 0.5 + 1e-7)
    assert_allclose(_chief_height_y(optic, 0.5), y_first, rtol=1e-9, atol=1e-9)


def test_distortion_robust_aiming_is_finite_and_matches_iterative(
    set_test_backend,
):
    """Distortion fits its model at fields (0, 0), (0, 1e-10) and (1e-10, 0),
    which share one rounding bin; with robust aiming it must stay finite and,
    at a tight tolerance, agree with iterative aiming."""
    robust = Distortion(_robust_cooke_triplet(), wavelengths="primary", num_points=8)
    values = be.to_numpy(robust.data[0])
    assert values.shape == (8,)
    assert np.all(np.isfinite(values))

    optic = CookeTriplet()
    optic.ray_tracer.set_aiming("iterative", max_iter=50, tol=1e-10)
    iterative = Distortion(optic, wavelengths="primary", num_points=8)
    assert_allclose(values, be.to_numpy(iterative.data[0]), rtol=1e-7, atol=1e-8)


def _with_stop_shift(lens, stop_dy):
    optic = lens()
    optic.surfaces[optic.surfaces.stop_index].geometry.cs.y = stop_dy
    return optic


@pytest.mark.parametrize(
    "stop_dy, Hy", [(0.0, 1e-8), (0.0, 1e-7), (0.05, 1e-8)]
)
def test_robust_aimer_near_axis_chief_moves_by_the_exact_amount(
    set_test_backend, stop_dy, Hy
):
    """After the axis field, a field very close to it has a chief ray that
    moves by a tiny amount. At the default tolerance the aimer must still get
    that amount right, also with a decentered stop."""
    optic = _with_stop_shift(CookeTriplet, stop_dy)
    optic.ray_tracer.set_aiming("robust")
    y0 = _chief_height_y(optic, 0.0)
    shift = _chief_height_y(optic, Hy) - y0

    reference = _with_stop_shift(CookeTriplet, stop_dy)
    reference.ray_tracer.set_aiming("iterative", max_iter=50, tol=1e-12)
    ref_shift = _chief_height_y(reference, Hy) - _chief_height_y(reference, 0.0)
    assert_allclose(shift, ref_shift, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize(
    "lens, stop_dy",
    [(CookeTriplet, 0.0), (CookeTriplet, 0.05), (ReverseTelephoto, 0.01)],
)
def test_distortion_robust_default_tolerance_matches_tight_tolerance(
    set_test_backend, lens, stop_dy
):
    """Distortion fits its plate scale on a field of 1e-10, so a stop miss
    just below the default tolerance must not reach the result."""
    default = _with_stop_shift(lens, stop_dy)
    default.ray_tracer.set_aiming("robust")
    tight = _with_stop_shift(lens, stop_dy)
    tight.ray_tracer.set_aiming("robust", max_iter=50, tol=1e-10)
    values = be.to_numpy(
        Distortion(default, wavelengths="primary", num_points=4).data[0]
    )
    reference = be.to_numpy(
        Distortion(tight, wavelengths="primary", num_points=4).data[0]
    )
    assert_allclose(values, reference, rtol=0.0, atol=1e-3)


@pytest.mark.parametrize(
    "build",
    [ReverseTelephoto, _issue_613_reproducer, UVProjectionLens],
    ids=["infinite", "finite", "telecentric"],
)
def test_robust_aimer_all_conjugates(set_test_backend, build):
    """D5: the aimer solves launch position for infinite conjugates, launch
    direction for finite conjugates, and stays consistent for a telecentric
    object space (which keeps the paraxial seed path, but is still
    Newton-polished the same as any other finite conjugate)."""
    optic = build()
    # The "float by stop size" aperture on the finite-conjugate fixture only
    # populates surface.semi_aperture (needed by the robust stop-radius
    # strategy) after a paraxial update.
    optic.updater.update_paraxial()
    aimer = RobustRayAimer(optic)
    _, Hy = optic.fields.get_field_coords()[1]
    x, y, z, L, M, N = aimer.aim_rays(
        (0.0, Hy), optic.primary_wavelength, (0.0, 0.5)
    )
    assert not be.any(be.isnan(x))
    assert not be.any(be.isnan(L))


def test_robust_aimer_autograd_matches_finite_difference(set_test_backend):
    """G7: gradients flow through the polish. A finite-difference check on
    a simple ray-based quantity (stop-surface ray height) must match the
    backend gradient; this only makes sense on the torch backend."""
    if be.get_backend() != "torch":
        pytest.skip("Autograd check only applies to the torch backend.")

    import torch

    def build(radius_value):
        optic = CookeTriplet()
        optic.ray_tracer.set_aiming("robust")
        r = be.array(radius_value)
        r.requires_grad_(True)
        optic.surfaces[1].geometry.radius = r
        return optic, r

    optic, r = build(22.0)
    be.grad_mode.enable()
    rays = optic.trace(0.0, 1.0, optic.primary_wavelength, num_rays=5,
                        distribution="line_y")
    loss = rays.y.sum()
    loss.backward()
    grad_autograd = r.grad.item()
    be.grad_mode.disable()

    eps = 1e-4
    optic_p, _ = build(22.0 + eps)
    loss_p = float(
        optic_p.trace(0.0, 1.0, optic_p.primary_wavelength, num_rays=5,
                       distribution="line_y").y.sum()
    )
    optic_m, _ = build(22.0 - eps)
    loss_m = float(
        optic_m.trace(0.0, 1.0, optic_m.primary_wavelength, num_rays=5,
                       distribution="line_y").y.sum()
    )
    grad_fd = (loss_p - loss_m) / (2 * eps)

    assert abs(grad_autograd - grad_fd) / abs(grad_fd) < 1e-2


# ---------------------------------------------------------------------------
# Issue #654: ray aiming with non-trivial stop geometry (tilted / decentered /
# back-surface stops). All three of these systems drove the Newton/Broyden
# aiming core to NaN before the fix.
# ---------------------------------------------------------------------------


def _issue_654_tilted_mirror(tilt_rx=0.0):
    """Single parabolic mirror used directly as the stop (issue #654, bug 4).

    The surface after the stop is at focus, so the pre-fix off-by-one paraxial
    Jacobian collapsed to exactly zero and the Newton step blew up to NaN.
    """
    mirror = Optic()
    mirror.surfaces.add(index=0, thickness=np.inf)
    mirror.surfaces.add(
        index=1,
        radius=-100,
        thickness=-50,
        conic=-1,
        material="mirror",
        is_stop=True,
    )
    mirror.surfaces.add(index=2)
    mirror.wavelengths.add(value=0.55, is_primary=True)
    mirror.set_aperture(aperture_type="EPD", value=20)
    mirror.fields.set_type(field_type="angle")
    mirror.fields.add(x=0, y=0)
    mirror.fields.add(x=5, y=5)
    if tilt_rx:
        mirror.surfaces[1].geometry.cs = CoordinateSystem(rx=tilt_rx)
    return mirror


def _issue_654_back_surface_stop():
    """Infinite-conjugate singlet whose stop is the last lens surface, sitting
    just before focus (issue #654, bug 2)."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(
        index=1, radius=50.0, thickness=5.0, material=IdealMaterial(n=1.5)
    )
    optic.surfaces.add(
        index=2, radius=-50.0, thickness=48.0, is_stop=True, aperture=10.0
    )
    optic.surfaces.add(index=3)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=2)
    optic.set_aperture("EPD", 20.0)
    optic.wavelengths.add(0.55)
    return optic


def _issue_654_tilted_finite_stop(tilt_deg=120.0):
    """Finite-conjugate system with a strongly tilted stop (issue #654, bug 1).

    A large tilt flips the stop's local y-axis relative to the launch DOF, so
    the pre-fix paraxial diagonal Jacobian had the wrong *sign* on M and the
    Broyden step diverged to NaN for the off-axis (diagonal) pupil rays.
    """
    optic = Optic()
    optic.surfaces.add(index=0, thickness=60.0)
    optic.surfaces.add(
        index=1, radius=40.0, thickness=8.0, material=IdealMaterial(n=1.5)
    )
    optic.surfaces.add(index=2, radius=-40.0, thickness=20.0)
    optic.surfaces.add(index=3, thickness=30.0, is_stop=True, aperture=8.0)
    optic.surfaces.add(index=4)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=3)
    optic.set_aperture("EPD", 16.0)
    optic.wavelengths.add(0.55)
    optic.surfaces[3].geometry.cs.rx = np.deg2rad(tilt_deg)
    return optic


def _issue_654_decentered_stop(decenter_y=5.0):
    """Infinite-conjugate system whose stop is a small decentered lens
    (issue #654 follow-up).

    The entrance pupil is the image of the stop, so decentering the stop
    decenters the pupil too. The EPD is scaled so the paraxial marginal ray
    exactly fills the stop's physical radius, as in the reported system.
    """
    glass = IdealMaterial(n=1.5168)
    # Explicit RadialAperture: a scalar `aperture=` is a *diameter*, and these
    # radii must match the reported system exactly.
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(index=1, thickness=0.0)
    optic.surfaces.add(
        index=2,
        radius=61.0,
        thickness=4.67,
        material=glass,
        aperture=RadialAperture(r_max=12.7),
    )
    optic.surfaces.add(
        index=3, radius=-61.0, thickness=5.33, aperture=RadialAperture(r_max=12.7)
    )
    optic.surfaces.add(
        index=4,
        radius=5.0,
        thickness=1.0,
        material=glass,
        is_stop=True,
        aperture=RadialAperture(r_max=1.0),
    )
    optic.surfaces.add(
        index=5, radius=-5.0, thickness=4.2, aperture=RadialAperture(r_max=1.0)
    )
    optic.surfaces.add(index=6)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=5)
    optic.wavelengths.add(0.52, is_primary=True)
    optic.set_aperture("EPD", 2.0)

    # Shift the stop doublet off axis, then rescale the EPD so the paraxial
    # marginal ray lands exactly on the stop's r_max = 1.0 edge.
    optic.surfaces[4].geometry.cs.y = decenter_y
    optic.surfaces[5].geometry.cs.y = decenter_y
    y_marginal, _ = optic.paraxial.marginal_ray()
    r_par = float(be.to_numpy(y_marginal[4]).ravel()[0])
    optic.set_aperture("EPD", 2.0 / r_par)
    return optic


def _disk_pupil(n=5):
    """Return the (Px, Py) of an ``n x n`` grid clipped to the unit disk."""
    t = np.linspace(-1, 1, n)
    Px, Py = np.meshgrid(t, t)
    keep = (Px**2 + Py**2) <= 1.0 + 1e-9
    return Px[keep].ravel(), Py[keep].ravel()


@pytest.mark.parametrize(
    "build", [CookeTriplet, _issue_654_tilted_mirror], ids=["CookeTriplet", "mirror"]
)
def test_paraxial_jacobian_matches_finite_difference_issue654(set_test_backend, build):
    """The paraxial-Jacobian seed for the aiming solver must match a finite
    difference of the real launch->stop response.

    A prior off-by-one in the ``skip=1`` (infinite-conjugate) branch read the
    surface *after* the stop; that collapses to ~0 whenever the following
    surface sits near a focus, giving a near-zero Jacobian and a Newton step
    that overshoots to NaN (issue #654, bugs 2 & 4). Even on an ordinary Cooke
    triplet the pre-fix value was wrong by ~10%.
    """
    optic = build()
    stop_idx = optic.surfaces.stop_index
    is_inf = getattr(optic.object_surface, "is_infinite", False)
    wl = float(optic.wavelengths.primary_wavelength.value)
    aimer = IterativeRayAimer(optic)

    j = float(
        be.to_numpy(aimer._get_paraxial_jacobian(wl, stop_idx, is_inf)).ravel()[0]
    )

    seed = aimer._paraxial_aimer.aim_rays(
        (be.array([0.0]), be.array([0.0])),
        be.array([wl]),
        (be.array([0.0]), be.array([0.0])),
    )
    x, y, z, L, M, N = (be.as_array_1d(v) for v in seed)
    wl_a = be.array([wl])
    h = 1e-5

    def stop_x(xx, ll):
        rays = aimer._trace_subset(xx, y, z, ll, M, N, wl_a, stop_idx, is_inf)
        lx, _ = aimer._get_local_stop_coords(rays, stop_idx)
        return float(be.to_numpy(lx).ravel()[0])

    if is_inf:
        j_fd = (stop_x(x + h, L) - stop_x(x, L)) / h
    else:
        j_fd = (stop_x(x, L + h) - stop_x(x, L)) / h

    assert_allclose(j, j_fd, atol=1e-3, rtol=1e-2)


def test_tilted_mirror_stop_aims_without_nan_issue654(set_test_backend):
    """A slightly tilted mirror-stop must aim without producing NaN, and the
    marginal ray must reach the aperture edge (issue #654, bug 4)."""
    mirror = _issue_654_tilted_mirror(tilt_rx=np.pi / 64)
    mirror.ray_tracer.set_aiming("robust")

    Hx = be.array([0.0, 1.0, 0.0, 1.0])
    Hy = be.array([0.0, 0.0, 0.0, 0.0])
    Px = be.array([0.0, 0.0, 1.0, 1.0])
    Py = be.array([0.0, 0.0, 0.0, 0.0])
    mirror.trace_generic(Hx, Hy, Px, Py, 0.55)

    s = mirror.surfaces[1]
    assert not be.any(be.isnan(s.x))
    assert not be.any(be.isnan(s.y))
    # marginal rays (Px = 1) land at ~ EPD/2 = 10 mm in x
    x = be.to_numpy(s.x).ravel()
    assert abs(abs(float(x[2])) - 10.0) < 0.1


def test_back_surface_stop_fills_pupil_issue654(set_test_backend):
    """With the stop on the last surface (near a focus), every pupil ray must
    aim to the stop -- not just the chief ray (issue #654, bug 2)."""
    optic = _issue_654_back_surface_stop()
    optic.ray_tracer.set_aiming("robust")
    stop_idx = optic.surfaces.stop_index
    Px, Py = _disk_pupil(5)
    zeros = be.zeros(len(Px))

    optic.trace_generic(zeros, zeros, be.array(Px), be.array(Py), 0.55)

    sx = be.to_numpy(optic.surfaces[stop_idx].x).ravel()
    sy = be.to_numpy(optic.surfaces[stop_idx].y).ravel()
    assert not np.any(np.isnan(sx))
    assert not np.any(np.isnan(sy))


def test_tilted_finite_stop_converges_all_pupil_rays_issue654(set_test_backend):
    """A finite-conjugate system with a strongly tilted stop must converge for
    every pupil ray, including the diagonal corners whose local-frame sign flip
    defeated the diagonal paraxial Jacobian (issue #654, bug 1)."""
    optic = _issue_654_tilted_finite_stop(tilt_deg=120.0)
    optic.ray_tracer.set_aiming("robust")
    stop_idx = optic.surfaces.stop_index
    Px, Py = _disk_pupil(5)
    zeros = be.zeros(len(Px))

    optic.trace_generic(zeros, zeros, be.array(Px), be.array(Py), 0.55)

    sx = be.to_numpy(optic.surfaces[stop_idx].x).ravel()
    assert not np.any(np.isnan(sx))


def test_decentered_stop_radius_matches_paraxial_issue654(set_test_backend):
    """The real-ray stop radius must be measured from the *decentered* entrance
    pupil (issue #654 follow-up).

    Probing from the on-axis pupil edge instead measured the distance from the
    stop centre to a ray that never went near the pupil: ~4 mm against a true
    radius of ~1 mm.
    """
    optic = _issue_654_decentered_stop(decenter_y=5.0)

    real_r = RealReferenceStrategy(optic).calculate_stop_radius()
    paraxial_r = ParaxialReferenceStrategy(optic).calculate_stop_radius()

    # The paraxial marginal ray fills the stop edge by construction, so the
    # real-ray radius may differ only by pupil aberration (a few percent).
    assert_allclose(real_r, paraxial_r, atol=0.05)


def test_decentered_stop_fills_pupil_issue654(set_test_backend):
    """Every pupil ray of a decentered stop must aim inside the stop's clear
    aperture and reach the image unvignetted (issue #654 follow-up).

    With the stop radius mis-measured, the aimer targeted a radius several
    times too large: the outer rays missed the stop surface entirely (NaN) and
    the rest were vignetted by its physical aperture, leaving only the chief
    ray.
    """
    optic = _issue_654_decentered_stop(decenter_y=5.0)
    optic.ray_tracer.set_aiming("robust")
    stop_idx = optic.surfaces.stop_index
    Px, Py = _disk_pupil(5)
    zeros = be.zeros(len(Px))

    rays = optic.trace_generic(zeros, zeros, be.array(Px), be.array(Py), 0.52)

    # Rays land on the stop, within its r_max = 1.0 clear aperture, measured
    # in the stop's own (decentered) frame.
    local = RealRays(
        be.copy(optic.surfaces[stop_idx].x),
        be.copy(optic.surfaces[stop_idx].y),
        be.copy(optic.surfaces[stop_idx].z),
        be.zeros(len(Px)),
        be.zeros(len(Px)),
        be.ones(len(Px)),
        intensity=be.ones(len(Px)),
        wavelength=be.full(len(Px), 0.52),
    )
    optic.surfaces[stop_idx].geometry.cs.localize(local)
    r_local = np.hypot(be.to_numpy(local.x).ravel(), be.to_numpy(local.y).ravel())
    assert not np.any(np.isnan(r_local))
    assert np.all(r_local <= 1.0 + 1e-9)

    # The pupil is actually filled, not collapsed onto the chief ray, and no
    # ray is vignetted away.
    assert r_local.max() > 0.9
    assert not np.any(np.isnan(be.to_numpy(rays.y).ravel()))
    assert np.all(be.to_numpy(rays.i).ravel() > 0.0)


def _singlet_behind_flat_stop() -> Optic:
    """A flat stop in air, then a singlet (infinite object)."""
    optic = Optic()
    surfaces = [
        (be.inf, be.inf, "air"),
        (be.inf, 2.0, "air"),
        (50.0, 4.0, "N-BK7"),
        (-50.0, 45.0, "air"),
        (be.inf, 0.0, "air"),
    ]
    for i, (radius, thickness, material) in enumerate(surfaces):
        optic.surfaces.add(
            index=i,
            radius=radius,
            thickness=thickness,
            material=material,
            is_stop=(i == 1),
        )
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=5)
    optic.wavelengths.add(value=0.55, is_primary=True)
    return optic


def _cooke_thickness_before_stop(p):
    optic = CookeTriplet()
    optic.updater.set_thickness(optic.surfaces[1].thickness + p, 1)
    return optic


def _cooke_index_before_stop(p):
    optic = CookeTriplet()
    glass = IdealMaterial(n=1.6)
    glass.index = 1.6 + be.atleast_1d(p)
    optic.surfaces[1].material_post = glass
    return optic


def _cooke_stop_diameter(p):
    optic = CookeTriplet()
    optic.set_aperture("float_by_stop_size", 7.0 + p)
    return optic


def _singlet_stop_decenter(p):
    optic = _singlet_behind_flat_stop()
    optic.surfaces[1].geometry.cs.y = p
    return optic


@pytest.mark.parametrize("aiming", ["iterative", "robust"])
@pytest.mark.parametrize(
    "build",
    [
        _cooke_thickness_before_stop,
        _cooke_index_before_stop,
        _cooke_stop_diameter,
        _singlet_stop_decenter,
    ],
)
def test_aimed_ray_gradient_matches_finite_difference(set_test_backend, build, aiming):
    """The gradient must follow the stop radius (the aiming target), and a
    decenter of the stop of exactly zero, where the first guess is accepted.
    Asking for it must not move the rays."""
    if be.get_backend() != "torch":
        pytest.skip("Autograd check only applies to the torch backend.")
    import torch

    # A wavelength tensor of length 1 is reused by all traces of the aiming.
    wavelength = torch.tensor([0.55], dtype=torch.float64)

    def trace_y(p):
        optic = build(p)
        optic.ray_tracer.set_aiming(aiming, tol=1e-12, max_iter=50)
        rays = optic.trace(0.0, 1.0, wavelength, num_rays=6, distribution="hexapolar")
        return rays.y

    p = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    y = trace_y(p)
    (autograd,) = torch.autograd.grad(y.mean(), p)
    h = 1e-4
    with torch.no_grad():
        fd = (trace_y(p + h).mean() - trace_y(p - h).mean()) / (2 * h)
        assert_bits_equal(y, trace_y(p))
    assert_allclose(autograd, fd, rtol=1e-4)


def _lens_with_unreachable_rim_rays() -> Optic:
    """Made-up lens: at 20 deg, some rays at the top of the pupil rim cannot
    reach their place on the stop."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(
        index=1, radius=8.0, thickness=2.0, material=IdealMaterial(n=1.65)
    )
    optic.surfaces.add(index=2, radius=4.0, thickness=0.35)
    optic.surfaces.add(index=3, radius=np.inf, thickness=3.0, is_stop=True)
    optic.surfaces.add(
        index=4, radius=-6.0, thickness=2.0, material=IdealMaterial(n=1.5)
    )
    optic.surfaces.add(index=5, radius=np.inf, thickness=4.0)
    optic.surfaces.add(index=6)
    optic.set_aperture("EPD", 4.2)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=20.0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def test_iterative_report_names_the_rays_that_did_not_converge(set_test_backend):
    """After the aimer raises, the report says which rays did not converge."""
    optic = _lens_with_unreachable_rim_rays()
    optic.ray_tracer.set_aiming("iterative")
    generator = optic.ray_tracer.ray_generator
    pupil = create_distribution("hexapolar")
    pupil.generate_points(6)
    Px, Py = be.to_numpy(pupil.x), be.to_numpy(pupil.y)

    with pytest.raises(ValueError, match="failed to converge"):
        generator.generate_rays(0.0, 1.0, Px, Py, 0.55)
    report = generator.aimer.last_report

    mask = report.converged_mask
    assert isinstance(mask, np.ndarray)
    assert mask.dtype == bool
    assert mask.shape == (report.num_rays,)
    assert int(mask.sum()) == report.num_converged < report.num_rays
    # The mask is left out of the comparison of reports.
    assert dataclasses.replace(report, converged_mask=None) == report

    # The rays marked True converge together, without the others ...
    generator.generate_rays(0.0, 1.0, Px[mask], Py[mask], 0.55)
    assert generator.aimer.last_report.converged
    # ... and each ray marked False fails also when it is aimed alone.
    for i in np.flatnonzero(~mask):
        with pytest.raises(ValueError, match="failed to converge"):
            generator.generate_rays(0.0, 1.0, Px[i : i + 1], Py[i : i + 1], 0.55)


def _finite_object_lens(object_distance=300.0, decenter=0.0, field_type="angle"):
    """Two singlets around a flat stop, the object at a finite distance."""
    optic = Optic()
    surfaces = [
        (be.inf, object_distance, "air"),
        (40.0, 4.0, "N-BK7"),
        (-200.0, 3.0, "air"),
        (be.inf, 3.0, "air"),
        (-50.0, 2.0, "N-SF11"),
        (-120.0, 40.0, "air"),
        (be.inf, 0.0, "air"),
    ]
    for i, (radius, thickness, material) in enumerate(surfaces):
        optic.surfaces.add(
            index=i,
            radius=radius,
            thickness=thickness,
            material=material,
            is_stop=(i == 3),
        )
    optic.set_aperture("EPD", 8.0)
    optic.fields.set_type(field_type)
    optic.fields.add(y=0)
    optic.fields.add(y=4 if field_type == "angle" else 20)
    optic.wavelengths.add(value=0.5876, is_primary=True)
    optic.updater.set_thickness(object_distance, 0)
    optic.surfaces[1].geometry.cs.y = decenter
    return optic


def _rms_opd(optic):
    from optiland.wavefront import Wavefront

    field = (0.0, 0.7)
    data = Wavefront(optic, fields=[field], wavelengths=[0.5876], num_rays=6)
    opd = data.get_data(field, 0.5876).opd
    return be.sqrt(be.mean((opd - be.mean(opd)) ** 2))


def _central_difference_check(build, metric, aiming, p0, h):
    import torch

    def value(p):
        optic = build(p)
        if aiming != "paraxial":
            optic.ray_tracer.set_aiming(aiming, tol=1e-12, max_iter=50)
        return metric(optic)

    p = torch.tensor(p0, dtype=torch.float64, requires_grad=True)
    (autograd,) = torch.autograd.grad(value(p), p)
    with torch.no_grad():
        fd = (value(p + h) - value(p - h)) / (2 * h)
    assert_allclose(autograd, fd, rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("aiming", ["paraxial", "iterative", "robust"])
@pytest.mark.parametrize("field_type", ["angle", "object_height"])
def test_finite_object_distance_gradient(set_test_backend, aiming, field_type):
    """The object point and the pupil-center launch must keep the object
    distance in the graph."""
    if be.get_backend() != "torch":
        pytest.skip("Autograd check only applies to the torch backend.")

    def build(p):
        return _finite_object_lens(object_distance=p, field_type=field_type)

    def mean_y(optic):
        rays = optic.trace(0.0, 1.0, 0.5876, num_rays=6, distribution="hexapolar")
        return be.mean(rays.y)

    _central_difference_check(build, mean_y, aiming, 300.0, 0.05)
    _central_difference_check(build, _rms_opd, aiming, 300.0, 0.05)


@pytest.mark.parametrize("aiming", ["paraxial", "iterative", "robust"])
@pytest.mark.parametrize("field_type", ["angle", "object_height"])
def test_finite_object_opd_gradient_first_surface_decenter_zero(
    set_test_backend, aiming, field_type
):
    """At a decenter of exactly zero the vertex chord from the object to the
    first surface must not pass its derivative to the exit pupil, and the
    paraxial launch must follow the decenter."""
    if be.get_backend() != "torch":
        pytest.skip("Autograd check only applies to the torch backend.")

    def build(p):
        return _finite_object_lens(decenter=p, field_type=field_type)

    _central_difference_check(build, _rms_opd, aiming, 0.0, 1e-3)


def _infinite_object_lens(first=0.0, second=0.0, field_type="angle", axis="y"):
    """The lens of `_finite_object_lens` for an object at infinity.

    ``first`` and ``second`` decenter the surfaces of the first element.
    """
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(index=1, radius=40.0, thickness=4.0, material="N-BK7")
    optic.surfaces.add(index=2, radius=-200.0, thickness=3.0)
    optic.surfaces.add(index=3, thickness=3.0, is_stop=True)
    optic.surfaces.add(index=4, radius=-50.0, thickness=2.0, material="N-SF11")
    optic.surfaces.add(index=5, radius=-120.0, thickness=40.0)
    optic.surfaces.add(index=6)
    optic.set_aperture("EPD", 8.0)
    optic.fields.set_type(field_type)
    optic.fields.add(y=0)
    optic.fields.add(y=4)
    optic.wavelengths.add(value=0.5876, is_primary=True)
    setattr(optic.surfaces[1].geometry.cs, axis, first)
    setattr(optic.surfaces[2].geometry.cs, axis, second)
    return optic


@pytest.mark.parametrize("aiming", ["paraxial", "iterative", "robust"])
@pytest.mark.parametrize("element", [False, True])
@pytest.mark.parametrize("decenter", [0.0, 0.01])
def test_infinite_object_gradient_first_surface_decenter(
    set_test_backend, aiming, element, decenter
):
    """The beam follows the first vertex, also in the gradient at zero decenter."""
    if be.get_backend() != "torch":
        pytest.skip("Autograd check only applies to the torch backend.")

    def build(p):
        return _infinite_object_lens(p, p if element else 0.0)

    def mean_y(optic):
        rays = optic.trace(0.3, 0.7, 0.5876, num_rays=6, distribution="hexapolar")
        return be.mean(rays.y)

    _central_difference_check(build, mean_y, aiming, decenter, 1e-3)
    _central_difference_check(build, _rms_opd, aiming, decenter, 1e-3)


@pytest.mark.parametrize("field_type", ["angle", "paraxial_image_height"])
@pytest.mark.parametrize("axis", ["x", "y"])
def test_infinite_object_gradient_first_surface_decenter_by_field_type(
    set_test_backend, field_type, axis
):
    if be.get_backend() != "torch":
        pytest.skip("Autograd check only applies to the torch backend.")

    def build(p):
        return _infinite_object_lens(p, field_type=field_type, axis=axis)

    def height_on_second_surface(optic):
        optic.trace_generic(0.3, 0.7, 0.3, 0.5, 0.5876)
        return be.sum(getattr(optic.surfaces, axis)[2])

    _central_difference_check(build, height_on_second_surface, "paraxial", 0.0, 1e-3)


@pytest.mark.parametrize("axis", ["x", "y"])
def test_axial_chief_ray_moves_with_the_first_vertex(set_test_backend, axis):
    """It meets the decentered vertex at normal incidence and is not deviated."""
    if be.get_backend() != "torch":
        pytest.skip("Autograd check only applies to the torch backend.")
    import torch

    decenter = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    optic = _infinite_object_lens(decenter, axis=axis)
    optic.trace_generic(0.0, 0.0, 0.0, 0.0, 0.5876)
    height = getattr(optic.surfaces, axis)[2, 0]
    (gradient,) = torch.autograd.grad(height, decenter)
    assert_allclose(gradient, 1.0)
