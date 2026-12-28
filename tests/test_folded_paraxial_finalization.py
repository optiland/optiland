"""Finalization tests for the folded-paraxial merge gates (PR #729).

Covers the merge-hardening workstreams that close the remaining integration
defects:

- the ray-transfer-matrix API shares the validated, orientation-aware scalar
  sequence with the explicit paraxial tracer (matrix and trace can never
  disagree on the same prescription);
- physically equivalent centered surfaces authored with the local axis
  reversed are normalized to the same effective scalar power on straight
  paths, not only folded ones;
- z-bound geometry mutations reject folded/off-axis prescriptions before
  touching any state (preflight atomicity).

Every folded assertion compares against an exact unfolding reference (the
classic z-authored retro/trombone chain) or an equivalent-authoring pair,
never a hard-coded number.
"""

from __future__ import annotations

import math
import warnings

import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.paraxial_path import (
    ParaxialDomainWarning,
    UnsupportedParaxialGeometryError,
)
from optiland.rays import RealRays
from optiland.wavefront import OPD

from .test_folded_paraxial import _finish, folded, retro, straight
from .test_folded_paraxial_hardening import (
    fold60,
    folded_powered_lens,
    folded_powered_mirror,
    folded_tilted_lens,
    oblique_powered_mirror,
    periscope_out_of_plane,
    trombone_lens,
    trombone_mirror,
)
from .utils import assert_allclose

# Float64 acceptance for scalar trace/matrix equivalence (spec section 14).
RTOL = 1e-10
ATOL = 1e-10


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def straight_reversed_lens():
    """The ``straight`` singlet with surface 1 authored on a reversed axis.

    Physically identical glass: the front face is the same sphere, described
    in a local frame rotated by pi about x, so the authored radius flips
    sign. The scalar model must normalize it to the canonical effective
    power.
    """
    optic = Optic(name="straight-reversed")
    optic.surfaces.add(index=0, x=0.0, y=0.0, z=-be.inf, radius=be.inf)
    optic.surfaces.add(
        index=1,
        x=0.0,
        y=0.0,
        z=0.0,
        rx=math.pi,
        radius=-25.84,
        material="N-BK7",
        is_stop=True,
    )
    optic.surfaces.add(index=2, x=0.0, y=0.0, z=4.0, radius=be.inf)
    optic.surfaces.add(index=3, x=0.0, y=0.0, z=50.0)
    return _finish(optic)


def straight_canonical_mirror():
    """Concave f=40 mirror at normal incidence on a straight retro chain."""
    optic = Optic(name="straight-mirror-canonical")
    optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    optic.surfaces.add(index=1, radius=be.inf, is_stop=True, thickness=24.0)
    optic.surfaces.add(index=2, radius=-80.0, material="mirror", thickness=-40.0)
    optic.surfaces.add(index=3)
    return _finish(optic)


def straight_reversed_mirror():
    """The same retro chain with the powered mirror on a reversed local axis."""
    optic = Optic(name="straight-mirror-reversed")
    optic.surfaces.add(index=0, x=0.0, y=0.0, z=-be.inf, radius=be.inf)
    optic.surfaces.add(index=1, x=0.0, y=0.0, z=0.0, radius=be.inf, is_stop=True)
    optic.surfaces.add(
        index=2,
        x=0.0,
        y=0.0,
        z=24.0,
        rx=math.pi,
        radius=80.0,
        material="mirror",
    )
    optic.surfaces.add(index=3, x=0.0, y=0.0, z=-16.0, rx=math.pi)
    return _finish(optic)


def straight_paraxial_lens(authoring="canonical", f0=60.0):
    """Ideal thin-lens singlet, canonically or reversed-axis authored.

    The reversed authoring describes the same physical element in a local
    frame rotated by pi about x. A thin lens has no front or back, so the
    authored focal length keeps its sign, unlike a geometric radius.
    """
    optic = Optic(name=f"straight-paraxial-{authoring}")
    optic.surfaces.add(index=0, x=0.0, y=0.0, z=-be.inf, radius=be.inf)
    if authoring == "canonical":
        optic.surfaces.add(
            index=1,
            x=0.0,
            y=0.0,
            z=0.0,
            surface_type="paraxial",
            f=f0,
            is_stop=True,
        )
    else:
        optic.surfaces.add(
            index=1,
            x=0.0,
            y=0.0,
            z=0.0,
            rx=math.pi,
            surface_type="paraxial",
            f=f0,
            is_stop=True,
        )
    optic.surfaces.add(index=2, x=0.0, y=0.0, z=f0)
    return _finish(optic)


def trombone_paraxial_lens(f0=40.0):
    """Classic z-authored retro chain with an ideal lens on the return leg.

    A converging thin lens is authored with a positive focal length on every
    leg, whichever way the beam travels.
    """
    optic = Optic(name="trombone-paraxial")
    optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    optic.surfaces.add(index=1, radius=be.inf, is_stop=True, thickness=24.0)
    optic.surfaces.add(index=2, radius=be.inf, material="mirror", thickness=-20.0)
    optic.surfaces.add(index=3, surface_type="paraxial", f=f0, thickness=-30.0)
    optic.surfaces.add(index=4)
    return _finish(optic)


def folded_paraxial_lens(authoring, f0=40.0):
    """90-degree fold into +y with an ideal thin lens on the folded arm."""
    optic = Optic(name=f"folded-paraxial-{authoring}")
    optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    optic.surfaces.add(index=1, radius=be.inf, is_stop=True)
    optic.surfaces.add(index=2, x=0.0, y=0.0, z=24.0, rx=math.pi / 4, material="mirror")
    if authoring == "along":
        # Local +z along the incoming +y beam.
        optic.surfaces.add(
            index=3,
            x=0.0,
            y=20.0,
            z=24.0,
            rx=-math.pi / 2,
            surface_type="paraxial",
            f=f0,
        )
    else:
        # Local +z against the beam: a thin lens has no front or back, so the
        # same element keeps its focal length.
        optic.surfaces.add(
            index=3,
            x=0.0,
            y=20.0,
            z=24.0,
            rx=math.pi / 2,
            surface_type="paraxial",
            f=f0,
        )
    optic.surfaces.add(index=4, x=0.0, y=50.0, z=24.0, rx=math.pi / 2)
    return _finish(optic)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def basis_ray_matrix(optic, start, end, wavelength=None):
    """Reference ABCD matrix from two explicit basis-ray traces.

    Launches (y=1, u=0) and (y=0, u=1) immediately before surface ``start``
    and reads the state immediately after surface ``end`` -- the same
    boundary convention ``ray_transfer_matrix`` documents.
    """
    if wavelength is None:
        wavelength = optic.primary_wavelength
    path = optic.surfaces.build_paraxial_path()
    pos = be.ravel(path.axial_positions)
    z0 = pos[start]
    ya, ua = optic.paraxial.trace_generic(
        1.0, 0.0, z0, wavelength, skip=start, path=path
    )
    yb, ub = optic.paraxial.trace_generic(
        0.0, 1.0, z0, wavelength, skip=start, path=path
    )
    i = end - start

    def scalar(value):
        return float(be.to_numpy(value).reshape(-1)[0])

    return (
        (scalar(ya[i]), scalar(yb[i])),
        (scalar(ua[i]), scalar(ub[i])),
    )


def matrix_to_rows(matrix):
    m = be.to_numpy(matrix)
    return ((float(m[0, 0]), float(m[0, 1])), (float(m[1, 0]), float(m[1, 1])))


def assert_matrix_close(actual, reference, rtol=RTOL, atol=ATOL):
    for row_a, row_r in zip(actual, reference, strict=True):
        for a, r in zip(row_a, row_r, strict=True):
            assert_allclose(a, r, rtol=rtol, atol=atol)


def trace_probe_rays(optic, offsets=(0.0, 1.0, 2.5)):
    """Real marginal-ish rays through the system; returns final states."""
    n = len(offsets)
    rays = RealRays(
        x=be.zeros(n),
        y=be.array(list(offsets)),
        z=be.full((n,), -10.0),
        L=be.zeros(n),
        M=be.zeros(n),
        N=be.ones(n),
        intensity=be.ones(n),
        wavelength=be.ones(n) * 0.55,
    )
    optic.surfaces.trace(rays)
    return tuple(
        be.to_numpy(component).copy()
        for component in (rays.x, rays.y, rays.z, rays.L, rays.M, rays.N)
    )


# ---------------------------------------------------------------------------
# Workstream A: matrix and explicit trace share one scalar sequence
# ---------------------------------------------------------------------------


class TestMatrixTraceUnification:
    @pytest.mark.parametrize(
        "builder", [straight, retro, folded, fold60, periscope_out_of_plane]
    )
    def test_full_system_matrix_matches_basis_rays(self, set_test_backend, builder):
        optic = builder()
        last = optic.surfaces.num_surfaces - 1
        matrix = matrix_to_rows(optic.paraxial.ray_transfer_matrix(1, last))
        reference = basis_ray_matrix(optic, 1, last)
        assert_matrix_close(matrix, reference)

    @pytest.mark.parametrize("builder", [trombone_lens, folded_powered_lens])
    def test_interior_range_matrix_matches_basis_rays(self, set_test_backend, builder):
        optic = builder("along") if builder is folded_powered_lens else builder()
        matrix = matrix_to_rows(optic.paraxial.ray_transfer_matrix(2, 4))
        reference = basis_ray_matrix(optic, 2, 4)
        assert_matrix_close(matrix, reference)

    @pytest.mark.parametrize("builder", [straight, folded])
    def test_matrix_composition(self, set_test_backend, builder):
        """M(a, c) == M(b+1, c) @ T(b -> b+1) @ M(a, b).

        With inclusive surface ranges, composing two sub-ranges requires the
        propagation between surface b and surface b+1 to be inserted
        explicitly -- that is the boundary convention the matrix documents
        (no propagation before the first or after the last surface of a
        range).
        """
        optic = builder()
        wl = optic.primary_wavelength
        last = optic.surfaces.num_surfaces - 1
        a, b, c = 1, 2, last
        path = optic.surfaces.build_paraxial_path()
        pos = be.ravel(path.axial_positions)

        m_ab = optic.paraxial.ray_transfer_matrix(a, b, wl, path=path)
        m_bc = optic.paraxial.ray_transfer_matrix(b + 1, c, wl, path=path)
        t = pos[b + 1] - pos[b]
        transfer = be.stack(
            [
                be.stack([be.array(1.0), t]),
                be.stack([be.array(0.0), be.array(1.0)]),
            ]
        )
        composed = be.matmul(m_bc, be.matmul(transfer, m_ab))
        full = optic.paraxial.ray_transfer_matrix(a, c, wl, path=path)
        assert_matrix_close(matrix_to_rows(composed), matrix_to_rows(full))

    @pytest.mark.parametrize("builder", [straight, folded, retro])
    def test_whole_system_matrix_gives_f2(self, set_test_backend, builder):
        optic = builder()
        last = optic.surfaces.num_surfaces - 1
        matrix = optic.paraxial.ray_transfer_matrix(1, last)
        efl = -1.0 / float(be.to_numpy(matrix[1, 0]))
        assert_allclose(efl, optic.paraxial.f2(), rtol=RTOL, atol=ATOL)

    @pytest.mark.parametrize("builder", [straight, folded])
    def test_f2_range_matches_basis_rays(self, set_test_backend, builder):
        optic = builder()
        last = optic.surfaces.num_surfaces - 1
        reference = basis_ray_matrix(optic, 1, last)
        efl_ref = -1.0 / reference[1][0]
        assert_allclose(optic.paraxial.f2_range(1, last), efl_ref, rtol=RTOL, atol=ATOL)


class TestOddParityAuthorings:
    """Matrix equality for equivalent local-axis authorings on folded arms."""

    @pytest.mark.parametrize("authoring", ["along", "against"])
    def test_powered_mirror_matrix_matches_trombone(self, set_test_backend, authoring):
        optic = folded_powered_mirror(authoring)
        reference = trombone_mirror()
        last = optic.surfaces.num_surfaces - 1
        matrix = matrix_to_rows(optic.paraxial.ray_transfer_matrix(1, last))
        ref = matrix_to_rows(reference.paraxial.ray_transfer_matrix(1, last))
        assert_matrix_close(matrix, ref)

    @pytest.mark.parametrize("authoring", ["along", "against"])
    def test_powered_lens_matrix_matches_trombone(self, set_test_backend, authoring):
        optic = folded_powered_lens(authoring)
        reference = trombone_lens()
        last = optic.surfaces.num_surfaces - 1
        matrix = matrix_to_rows(optic.paraxial.ray_transfer_matrix(1, last))
        ref = matrix_to_rows(reference.paraxial.ray_transfer_matrix(1, last))
        assert_matrix_close(matrix, ref)

    @pytest.mark.parametrize("authoring", ["along", "against"])
    def test_paraxial_thin_lens_matrix_matches_trombone(
        self, set_test_backend, authoring
    ):
        optic = folded_paraxial_lens(authoring)
        reference = trombone_paraxial_lens()
        last = optic.surfaces.num_surfaces - 1
        matrix = matrix_to_rows(optic.paraxial.ray_transfer_matrix(1, last))
        ref = matrix_to_rows(reference.paraxial.ray_transfer_matrix(1, last))
        assert_matrix_close(matrix, ref)

    def test_paraxial_thin_lens_trace_matches_between_authorings(
        self, set_test_backend
    ):
        along = folded_paraxial_lens("along")
        against = folded_paraxial_lens("against")
        ya, ua = along.paraxial.marginal_ray()
        yb, ub = against.paraxial.marginal_ray()
        assert_allclose(ya, yb, rtol=RTOL, atol=ATOL)
        assert_allclose(ua, ub, rtol=RTOL, atol=ATOL)
        assert_allclose(along.paraxial.f2(), against.paraxial.f2(), rtol=RTOL)


def thin_lens_after_optional_mirror(mirror, rx, f, reflective):
    """Thin lens 30 mm from the stop, on a +z leg or behind a flat mirror."""
    optic = Optic(name="thin-lens-orientation")
    side = -1.0 if mirror else 1.0
    optic.surfaces.add(index=0, radius=be.inf, z=-be.inf)
    stop = {"material": "mirror"} if mirror else {}
    optic.surfaces.add(index=1, radius=be.inf, z=0.0, is_stop=True, **stop)
    lens = {"material": "mirror"} if reflective else {"material": IdealMaterial(1.5)}
    optic.surfaces.add(
        index=2, z=side * 30.0, rx=rx, surface_type="paraxial", f=f, **lens
    )
    optic.surfaces.add(index=3, z=side * (10.0 if reflective else 50.0))
    return _finish(optic)


class TestThinLensMatchesRealRay:
    """First-order results agree with a real ray for every lens orientation."""

    @pytest.mark.parametrize("reflective", [False, True])
    @pytest.mark.parametrize("mirror", [False, True])
    @pytest.mark.parametrize("rx", [0.0, math.pi])
    @pytest.mark.parametrize("f", [20.0, -20.0])
    def test_trace_matrix_and_real_ray_agree(
        self, set_test_backend, reflective, mirror, rx, f
    ):
        optic = thin_lens_after_optional_mirror(mirror, rx, f, reflective)
        height = 1e-3
        _, y, _, _, M, N = trace_probe_rays(optic, offsets=(height,))
        real = (y[0] / height, M[0] / N[0] / height)

        heights, slopes = optic.paraxial.trace_generic(1.0, 0.0, -10.0, 0.55)
        assert_allclose(heights[-1, 0], real[0], rtol=1e-6, atol=1e-6)
        assert_allclose(slopes[-1, 0], real[1], rtol=1e-6, atol=1e-6)

        matrix = matrix_to_rows(optic.paraxial.ray_transfer_matrix(1, 3))
        assert_allclose(matrix[0][0], real[0], rtol=1e-6, atol=1e-6)
        assert_allclose(matrix[1][0], real[1], rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize("mirror", [False, True])
    @pytest.mark.parametrize("rx", [0.0, math.pi])
    def test_reverse_trace_inverts_forward_trace(self, set_test_backend, mirror, rx):
        """A ray sent back from the image retraces the forward ray."""
        optic = thin_lens_after_optional_mirror(mirror, rx, 20.0, False)
        heights, slopes = optic.paraxial.trace_generic(1.0, 0.02, 0.0, 0.55)
        back_y, back_u = optic.paraxial.trace_generic(
            heights[-1, 0], -slopes[-1, 0], 0.0, 0.55, reverse=True
        )
        assert_allclose(back_y[2, 0], heights[1, 0], rtol=RTOL, atol=ATOL)
        assert_allclose(back_u[2, 0], -0.02, rtol=RTOL, atol=ATOL)


class TestMatrixDomainValidation:
    def test_oblique_powered_mirror_matrix_warns(self, set_test_backend):
        optic = oblique_powered_mirror()
        with pytest.warns(ParaxialDomainWarning, match="OBLIQUE_POWERED_MIRROR"):
            optic.paraxial.ray_transfer_matrix(1, optic.surfaces.num_surfaces - 1)

    def test_tilted_powered_refractive_matrix_raises(self, set_test_backend):
        optic = folded_tilted_lens()
        with pytest.raises(UnsupportedParaxialGeometryError):
            optic.paraxial.ray_transfer_matrix(1, optic.surfaces.num_surfaces - 1)

    def test_f2_range_warns_for_approximate_geometry(self, set_test_backend):
        optic = oblique_powered_mirror()
        with pytest.warns(ParaxialDomainWarning, match="OBLIQUE_POWERED_MIRROR"):
            optic.paraxial.f2_range(1, optic.surfaces.num_surfaces - 1)

    def test_straight_tilted_lens_matrix_warns_advisory(self, set_test_backend):
        optic = Optic(name="straight-tilted-advisory")
        optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
        optic.surfaces.add(
            index=1,
            radius=25.84,
            thickness=4.0,
            material="N-BK7",
            is_stop=True,
            rx=0.05,
        )
        optic.surfaces.add(index=2, radius=be.inf, thickness=46.0)
        optic.surfaces.add(index=3)
        optic = _finish(optic)
        with pytest.warns(ParaxialDomainWarning):
            optic.paraxial.ray_transfer_matrix(1, 3)


# ---------------------------------------------------------------------------
# Workstream B: straight-path authoring independence
# ---------------------------------------------------------------------------


class TestStraightReversedAxisAuthoring:
    @pytest.mark.parametrize(
        "canonical_builder,reversed_builder",
        [
            (straight, straight_reversed_lens),
            (straight_canonical_mirror, straight_reversed_mirror),
            (straight_paraxial_lens, lambda: straight_paraxial_lens("reversed")),
        ],
        ids=["refractive", "mirror", "paraxial"],
    )
    def test_scalar_trace_matrix_and_pupils_match(
        self, set_test_backend, canonical_builder, reversed_builder
    ):
        canonical = canonical_builder()
        reversed_ = reversed_builder()
        last = canonical.surfaces.num_surfaces - 1

        # Scalar trace equivalence.
        assert_allclose(
            reversed_.paraxial.f2(), canonical.paraxial.f2(), rtol=RTOL, atol=ATOL
        )
        assert_allclose(
            reversed_.paraxial.f1(), canonical.paraxial.f1(), rtol=RTOL, atol=ATOL
        )
        # Pupil equivalence.
        assert_allclose(
            reversed_.paraxial.EPL(), canonical.paraxial.EPL(), rtol=RTOL, atol=ATOL
        )
        assert_allclose(
            reversed_.paraxial.XPL(), canonical.paraxial.XPL(), rtol=RTOL, atol=ATOL
        )
        # Matrix equivalence.
        assert_matrix_close(
            matrix_to_rows(reversed_.paraxial.ray_transfer_matrix(1, last)),
            matrix_to_rows(canonical.paraxial.ray_transfer_matrix(1, last)),
        )

    def test_real_rays_equivalent_refractive(self, set_test_backend):
        reference = trace_probe_rays(straight())
        probe = trace_probe_rays(straight_reversed_lens())
        for ref, got in zip(reference, probe, strict=True):
            assert_allclose(got, ref, rtol=1e-9, atol=1e-9)

    def test_real_rays_equivalent_mirror(self, set_test_backend):
        reference = trace_probe_rays(straight_canonical_mirror())
        probe = trace_probe_rays(straight_reversed_mirror())
        for ref, got in zip(reference, probe, strict=True):
            assert_allclose(got, ref, rtol=1e-9, atol=1e-9)

    def test_authored_geometry_and_serialization_unchanged(self, set_test_backend):
        optic = straight_reversed_lens()
        before = optic.surfaces.to_dict()
        # Run every first-order computation that applies orientation signs.
        optic.paraxial.f2()
        optic.paraxial.ray_transfer_matrix(1, 3)
        optic.paraxial.marginal_ray()
        after = optic.surfaces.to_dict()
        assert before == after
        assert_allclose(optic.surfaces[1].geometry.radius, -25.84)

    def test_canonical_values_bit_for_bit(self, set_test_backend):
        """The canonical +z authoring must not change at all: every
        orientation sign is +1 and the sign application is skipped."""
        optic = straight()
        path = optic.surfaces.build_paraxial_path()
        assert all(s == 1.0 for s in path.effective_orientation_signs())
        radii = optic.surfaces.radii
        sequence = optic.paraxial._ray_tracer.prepare_scalar_sequence(
            optic.primary_wavelength, path=path
        )
        assert be.to_numpy(sequence.radii).tolist() == (be.to_numpy(radii).tolist())

    def test_straight_oblique_surface_keeps_historical_raw_power(
        self, set_test_backend
    ):
        """A genuinely oblique powered surface on a straight system keeps
        the historical raw value (sign +1) -- never a heuristic sign."""
        optic = Optic(name="straight-tilted-keeps-raw")
        optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
        optic.surfaces.add(
            index=1,
            radius=25.84,
            thickness=4.0,
            material="N-BK7",
            is_stop=True,
            rx=0.3,
        )
        optic.surfaces.add(index=2, radius=be.inf, thickness=46.0)
        optic.surfaces.add(index=3)
        optic = _finish(optic)
        path = optic.surfaces.build_paraxial_path()
        signs = path.effective_orientation_signs()
        assert signs[1] == 1.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ParaxialDomainWarning)
            f2_tilted = float(be.to_numpy(optic.paraxial.f2()))
        f2_straight = float(be.to_numpy(straight().paraxial.f2()))
        # Historical behavior: the tilt is ignored, values unchanged.
        assert_allclose(f2_tilted, f2_straight, rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# Workstream C: preflight-atomic z-bound geometry mutations
# ---------------------------------------------------------------------------


def _system_snapshot(optic):
    """Full geometric fingerprint used for exact no-change assertions."""
    per_surface = []
    for surf in optic.surfaces:
        cs = surf.geometry.cs
        thickness = surf.thickness
        if hasattr(thickness, "item"):
            thickness = thickness.item()
        radius = getattr(surf.geometry, "radius", None)
        radius = None if radius is None else float(be.to_numpy(be.array(radius)))
        aperture = None if surf.aperture is None else surf.aperture.to_dict()
        per_surface.append(
            (
                float(be.to_numpy(be.array(cs.x))),
                float(be.to_numpy(be.array(cs.y))),
                float(be.to_numpy(be.array(cs.z))),
                float(thickness),
                radius,
                aperture,
            )
        )
    system_aperture = optic.aperture.to_dict() if optic.aperture else None
    return per_surface, system_aperture, optic.surfaces.to_dict()


def folded_relative_chain():
    """Folded system authored with relative coordinates (thickness + tilt).

    Relative-coordinate mode is what routes insertions/removals through
    ``_update_coordinate_systems``, so this is the chain those guards must
    protect.
    """
    optic = Optic(name="folded-relative")
    optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    optic.surfaces.add(
        index=1, radius=25.84, thickness=4.0, material="N-BK7", is_stop=True
    )
    optic.surfaces.add(index=2, radius=be.inf, thickness=20.0)
    optic.surfaces.add(index=3, thickness=13.0, rx=math.pi / 4, material="mirror")
    optic.surfaces.add(index=4, thickness=0.0)
    return _finish(optic)


class TestPreflightAtomicMutations:
    def test_scale_system_rejects_before_any_mutation(self, set_test_backend):
        optic = folded()
        before = _system_snapshot(optic)
        with pytest.raises(UnsupportedParaxialGeometryError):
            optic.scale_system(2.0)
        assert _system_snapshot(optic) == before

    def test_surface_group_flip_rejects_before_any_mutation(self, set_test_backend):
        optic = folded()
        before = _system_snapshot(optic)
        with pytest.raises(UnsupportedParaxialGeometryError):
            optic.surfaces.flip()
        assert _system_snapshot(optic) == before

    def test_optic_updater_flip_rejects_before_any_mutation(self, set_test_backend):
        optic = folded()
        before = _system_snapshot(optic)
        with pytest.raises(UnsupportedParaxialGeometryError):
            optic.flip()
        assert _system_snapshot(optic) == before

    def test_composition_rejects_folded_left_operand(self, set_test_backend):
        left = folded()
        right = straight()
        right_before = _system_snapshot(right)
        with pytest.raises(UnsupportedParaxialGeometryError):
            left.surfaces + right.surfaces
        assert _system_snapshot(right) == right_before

    def test_composition_rejects_folded_right_operand(self, set_test_backend):
        left = straight()
        right = folded()
        left_before = _system_snapshot(left)
        right_before = _system_snapshot(right)
        with pytest.raises(UnsupportedParaxialGeometryError):
            left.surfaces + right.surfaces
        assert _system_snapshot(left) == left_before
        assert _system_snapshot(right) == right_before

    def test_composition_of_straight_groups_still_works(self, set_test_backend):
        combined = straight().surfaces + straight().surfaces
        assert combined.num_surfaces > 0

    def test_insertion_into_folded_relative_chain_rejects(self, set_test_backend):
        optic = folded_relative_chain()
        before = _system_snapshot(optic)
        n_before = optic.surfaces.num_surfaces
        with pytest.raises(UnsupportedParaxialGeometryError):
            optic.surfaces.add(index=2, radius=100.0, thickness=1.0)
        assert optic.surfaces.num_surfaces == n_before
        assert _system_snapshot(optic) == before

    def test_removal_from_folded_relative_chain_rejects(self, set_test_backend):
        optic = folded_relative_chain()
        before = _system_snapshot(optic)
        n_before = optic.surfaces.num_surfaces
        with pytest.raises(UnsupportedParaxialGeometryError):
            optic.surfaces.remove(2)
        assert optic.surfaces.num_surfaces == n_before
        assert _system_snapshot(optic) == before

    def test_relative_construction_of_straight_chain_unaffected(self, set_test_backend):
        """Ordinary relative-coordinate insertion/removal keeps working."""
        optic = straight()
        optic.surfaces.add(index=2, radius=-100.0, thickness=2.0)
        assert optic.surfaces.num_surfaces == 5
        optic.surfaces.remove(2)
        assert optic.surfaces.num_surfaces == 4

    def test_update_coordinate_systems_rejects_folded_chain(self, set_test_backend):
        optic = folded_relative_chain()
        before = _system_snapshot(optic)
        with pytest.raises(UnsupportedParaxialGeometryError):
            optic.surfaces._update_coordinate_systems(start_index=1)
        assert _system_snapshot(optic) == before

    def test_set_thickness_rebuild_rejects_folded_chain(self, set_test_backend):
        """Thickness updates route through the guarded set_thickness."""
        optic = folded_relative_chain()
        before = _system_snapshot(optic)
        with pytest.raises(UnsupportedParaxialGeometryError):
            optic.updater.set_thickness(10.0, 2)
        assert _system_snapshot(optic) == before

    def test_quick_focus_distance_guards_before_tracing(self, set_test_backend):
        from optiland.solves.quick_focus import QuickFocusSolve

        optic = folded()
        calls = []
        original_trace = optic.trace
        optic.trace = lambda *args, **kwargs: (
            calls.append(1),
            original_trace(*args, **kwargs),
        )[1]
        solve = QuickFocusSolve(optic)
        with pytest.raises(UnsupportedParaxialGeometryError):
            solve.optimal_focus_distance()
        assert calls == []

    def test_multiconfig_thickness_update_is_atomic(self, set_test_backend):
        from optiland.multiconfig import MultiConfiguration

        base = straight()
        mc = MultiConfiguration(base)
        mc.add_configuration()
        # Replace configuration 1 with a folded system so a thickness
        # update on [0, 1] must reject; configuration 0 must stay exactly
        # unchanged (no partial group update).
        mc.configurations[1] = folded()
        before = _system_snapshot(mc.configurations[0])
        with pytest.raises(UnsupportedParaxialGeometryError):
            mc.set_thickness(surface_index=1, value=9.0, configurations=[0, 1])
        assert _system_snapshot(mc.configurations[0]) == before

    def test_multiconfig_straight_thickness_update_still_works(self, set_test_backend):
        from optiland.multiconfig import MultiConfiguration

        base = straight()
        mc = MultiConfiguration(base)
        mc.add_configuration()
        mc.set_thickness(surface_index=1, value=5.0, configurations=[0, 1])
        for optic in mc.configurations:
            thickness = optic.surfaces[1].thickness
            if hasattr(thickness, "item"):
                thickness = thickness.item()
            assert_allclose(float(thickness), 5.0)


# ---------------------------------------------------------------------------
# Backend parity and gradients through the matrix path
# ---------------------------------------------------------------------------


class TestMatrixBackendParity:
    @pytest.mark.parametrize("authoring", ["along", "against"])
    def test_matrix_matches_reference_on_all_backends(
        self, set_test_backend, authoring
    ):
        """Parametrized over numpy/torch: the folded matrix equals the
        trombone reference on every backend, which pins backend parity."""
        optic = folded_powered_lens(authoring)
        reference = trombone_lens()
        last = optic.surfaces.num_surfaces - 1
        assert_matrix_close(
            matrix_to_rows(optic.paraxial.ray_transfer_matrix(1, last)),
            matrix_to_rows(reference.paraxial.ray_transfer_matrix(1, last)),
        )

    def test_gradient_through_folded_radius_in_matrix(self, set_test_backend):
        """d(f2_range)/d(radius) through the folded matrix path is finite
        and matches a central finite difference."""
        if be.get_backend() != "torch":
            pytest.skip("Autodiff test requires the torch backend.")
        be.grad_mode.enable()

        optic = folded_powered_lens("against")
        radius = optic.surfaces[3].geometry.radius
        radius.requires_grad_(True)
        last = optic.surfaces.num_surfaces - 1
        efl = optic.paraxial.f2_range(1, last)
        efl.backward()
        grad = float(be.to_numpy(radius.grad))
        assert math.isfinite(grad)
        assert grad != 0.0

        h = 1e-4
        efl_vals = []
        for delta in (+h, -h):
            probe = folded_powered_lens("against")
            probe.surfaces[3].geometry.radius = be.array(-25.84 + delta)
            efl_vals.append(float(be.to_numpy(probe.paraxial.f2_range(1, last))))
        grad_fd = (efl_vals[0] - efl_vals[1]) / (2 * h)
        assert_allclose(grad, grad_fd, rtol=1e-5)


# ---------------------------------------------------------------------------
# Workstream E: exact tangent-angle singularities are rejected
# ---------------------------------------------------------------------------


class TestTangentSingularityRejection:
    @pytest.mark.parametrize("angle", [90.0, -90.0, 270.0, -270.0])
    def test_exact_odd_multiple_of_90_raises(self, set_test_backend, angle):
        optic = straight()
        optic.fields.add(x=0.0, y=angle)
        Hx, Hy = optic.fields.get_field_coords()[-1]
        with pytest.raises(
            UnsupportedParaxialGeometryError, match="SINGULAR_ANGLE_TANGENT"
        ):
            optic.trace(
                Hx=Hx, Hy=Hy, wavelength=0.55, num_rays=3, distribution="line_y"
            )

    def test_just_inside_tolerance_raises(self, set_test_backend):
        from optiland.paraxial_path import (
            require_nonsingular_tangent_angles,
            tangent_singularity_tolerance_deg,
        )

        tol = tangent_singularity_tolerance_deg()
        for pole in (90.0, -90.0, 270.0):
            with pytest.raises(
                UnsupportedParaxialGeometryError, match="SINGULAR_ANGLE_TANGENT"
            ):
                require_nonsingular_tangent_angles(pole - 0.5 * tol)

    def test_just_outside_tolerance_stays_finite(self, set_test_backend):
        from optiland.paraxial_path import (
            require_nonsingular_tangent_angles,
            tangent_singularity_tolerance_deg,
        )

        tol = tangent_singularity_tolerance_deg()
        for angle in (90.0 - 3.0 * tol, 90.0 + 3.0 * tol, 270.0 - 3.0 * tol):
            require_nonsingular_tangent_angles(angle)  # must not raise
            value = float(be.to_numpy(be.tan(be.radians(be.array(angle)))))
            assert math.isfinite(value)

    @pytest.mark.parametrize("angle", [89.0, 91.0, 95.0, 105.0])
    def test_nonsingular_one_dimensional_wide_fields_still_trace(
        self, set_test_backend, angle
    ):
        """The supported 1-D wide-angle domain must remain supported."""
        optic = straight()
        optic.fields.add(x=0.0, y=angle)
        rays = optic.trace(
            Hx=0, Hy=1, wavelength=0.55, num_rays=3, distribution="line_y"
        )
        assert rays is not None

    def test_two_dimensional_ambiguity_still_raises(self, set_test_backend):
        """(100, 100) stays rejected with the ambiguity code, not the
        singularity code."""
        optic = straight()
        optic.fields.add(x=100.0, y=100.0)
        Hx, Hy = optic.fields.get_field_coords()[-1]
        with pytest.raises(
            UnsupportedParaxialGeometryError, match="AMBIGUOUS_WIDE_ANGLE_FIELD"
        ):
            optic.trace(
                Hx=Hx, Hy=Hy, wavelength=0.55, num_rays=3, distribution="line_y"
            )

    def test_mixed_sign_two_dimensional_field_unchanged(self, set_test_backend):
        """A 2-D field inside the documented domain keeps tracing."""
        optic = straight()
        optic.fields.add(x=30.0, y=-40.0)
        Hx, Hy = optic.fields.get_field_coords()[-1]
        rays = optic.trace(
            Hx=Hx, Hy=Hy, wavelength=0.55, num_rays=3, distribution="line_y"
        )
        assert rays is not None

    def test_paraxial_object_position_is_guarded(self, set_test_backend):
        optic = straight()
        optic.fields.add(x=0.0, y=90.0)
        with pytest.raises(
            UnsupportedParaxialGeometryError, match="SINGULAR_ANGLE_TANGENT"
        ):
            optic.paraxial.trace(Hy=1.0, Py=0.0, wavelength=0.55)

    def test_chief_ray_scaling_is_guarded(self, set_test_backend):
        optic = straight()
        optic.fields.add(x=0.0, y=90.0)
        with pytest.raises(
            UnsupportedParaxialGeometryError, match="SINGULAR_ANGLE_TANGENT"
        ):
            optic.paraxial.chief_ray()

    @pytest.mark.parametrize("strategy", ["chief_ray", "centroid", "best_fit"])
    @pytest.mark.parametrize("axis", ["x", "y"])
    @pytest.mark.parametrize("angle", [90.0, -90.0, 270.0, -270.0])
    def test_wavefront_analysis_rejects_singular_angles(
        self, set_test_backend: None, strategy: str, axis: str, angle: float
    ) -> None:
        """Public wavefront analysis rejects singular angular fields."""
        optic = straight()
        optic.fields.add(
            x=angle if axis == "x" else 0.0,
            y=angle if axis == "y" else 0.0,
        )
        field = optic.fields.get_field_coords()[-1]

        with pytest.raises(
            UnsupportedParaxialGeometryError, match="SINGULAR_ANGLE_TANGENT"
        ):
            OPD(
                optic,
                field,
                0.55,
                num_rays=3,
                distribution="line_y",
                strategy=strategy,
            )

    @pytest.mark.parametrize("backend", be.list_available_backends())
    def test_boundary_scales_with_backend_precision(self, backend):
        """The rejection width is derived from the active precision: a
        near-pole angle inside the float32 width but far outside the
        float64 width must raise only in float32."""
        from .nr_implicit_test_utils import backend_state

        probe = 90.0 - 0.005

        with backend_state(backend, "float64"):
            from optiland.paraxial_path import (
                require_nonsingular_tangent_angles,
                tangent_singularity_tolerance_deg,
            )

            tol64 = tangent_singularity_tolerance_deg()
            require_nonsingular_tangent_angles(probe)  # must not raise

        with backend_state(backend, "float32"):
            tol32 = tangent_singularity_tolerance_deg()
            assert tol32 > tol64
            with pytest.raises(
                UnsupportedParaxialGeometryError, match="SINGULAR_ANGLE_TANGENT"
            ):
                require_nonsingular_tangent_angles(probe)
