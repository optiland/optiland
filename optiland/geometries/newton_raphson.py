"""Newton Raphson Geometry

The Newton Raphson geometry represents a surface utilizing the Newton-Raphson
method for ray tracing. This is an abstract base class that should be inherited
by any geometry that uses the Newton-Raphson method for ray tracing.

When the PyTorch backend is active with gradient tracking enabled, and a
derivative of the distance can be requested, the
``distance`` method uses a DiffOptics-style one-step implicit correction
to compute correct first-order gradients through the converged intersection
point without unrolling the Newton-Raphson iterations through the autograd
graph.

The two-stage structure used here -- a graph-free primal Newton solve
followed by a single differentiable correction -- was contributed to Optiland
by Kushagra Kartik (https://github.com/Kushagra1480) in PR #550, addressing
the memory growth reported in issue #335.

See ``docs/developers_guide/implicit_differentiation.rst`` for the derivation,
the first-order-only contract, and the assumptions under which the derivative
is exact.

Kramer Harrison, 2024
"""

from __future__ import annotations

import contextlib
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, NamedTuple

import optiland.backend as be
from optiland import _trace_probe
from optiland.backend._torch import loaded_torch
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries._derivatives import requires_grad_in, reverse_mode_only
from optiland.geometries.standard import StandardGeometry
from optiland.utils import machine_eps

# Conservative multiplier applied to the machine epsilon when building the
# scale-aware floor for the Newton denominator ``dF/dt``. Large enough to stay
# clear of round-off in the residual, small enough that a genuinely
# well-conditioned intersection is never regularized.
_DENOM_EPS_MULTIPLIER = 32.0

# Multiplier for the round-off floor under the user-supplied convergence
# tolerance. See :func:`_effective_tolerance`.
_CONV_EPS_MULTIPLIER = 8.0

# The ray fields that the distance depends on.
_RAY_FIELDS = ("x", "y", "z", "L", "M", "N")

# The loop counts its active rays at these steps. If at most the part
# _ACTIVE_ONLY_FRACTION of at least _ACTIVE_ONLY_MIN_RAYS rays is active, it
# goes on with the active rays only (see _iterate_active_rays): a few rays
# that converge slowly, or not at all, then do not hold the whole bundle.
# Most rays converge in 3 to 5 steps. A ray that is still active after 8
# steps has usually stalled (on a strong asphere at 20 deg, 12 % of the rays
# never converge), so many steps are left, and the selection of the active
# rays pays. At step 4, the last rays of an ordinary bundle often need only
# one or two more steps, and the selection costs more than it saves. Only on
# the CPU, see _active_only_pays.
_ACTIVE_CHECKS = frozenset({8, 16, 32, 64})
_ACTIVE_ONLY_FRACTION = 0.25
_ACTIVE_ONLY_MIN_RAYS = 64

# The ``final`` of a solve with terms whose last evaluation did not cover all
# rays, because the loop went on with the active rays only or some rays started
# again. _classify_final_roots evaluates the terms again at the roots.
_TERMS_AT_THE_ROOTS = "terms at the roots"


class _RaySubset(NamedTuple):
    """The ray fields of the active rays (see ``_iterate_active_rays``)."""

    x: Any
    y: Any
    z: Any
    L: Any
    M: Any
    N: Any


def _active_only_pays(done):
    """Return True if a loop can go on with its active rays only.

    This pays for at least ``_ACTIVE_ONLY_MIN_RAYS`` rays, and on the CPU. On
    a GPU, the time of a step comes mostly from the launches of its kernels,
    which cost about the same for fewer rays, so the selection of the rays
    would cost more than it saves. The loop calls this only at the steps of
    ``_ACTIVE_CHECKS``, so an ordinary call never pays for it.

    Args:
        done: The mask of the rays that take no more steps.

    Returns:
        bool: True on the CPU for enough rays.
    """
    device = getattr(done, "device", None)
    return (
        getattr(device, "type", "cpu") == "cpu"
        and be.size(done) >= _ACTIVE_ONLY_MIN_RAYS
    )


_EXIT_CONTINUE = 0
_EXIT_STOP = 1
_EXIT_ACTIVE_ONLY = 2


def _loop_exit_action(i, done):
    """Decide how a Newton loop goes on at step ``i``.

    At the steps of ``_ACTIVE_CHECKS`` one count of the active rays takes the
    place of the test of all rays, so the check reads no more values from a
    device.

    Args:
        i: The index of the step.
        done: The mask of the rays that take no more steps.

    Returns:
        int: ``_EXIT_STOP`` if no ray is active, ``_EXIT_ACTIVE_ONLY`` if the
        loop should go on with its active rays only, else ``_EXIT_CONTINUE``.
    """
    if i in _ACTIVE_CHECKS and _active_only_pays(done):
        n = be.size(done)
        active = n - int(be.sum(done))
        if active == 0:
            return _EXIT_STOP
        if active <= _ACTIVE_ONLY_FRACTION * n:
            return _EXIT_ACTIVE_ONLY
        return _EXIT_CONTINUE
    return _EXIT_STOP if be.all(done) else _EXIT_CONTINUE


def _put(values, mask, part):
    """Return ``values`` with the entries of ``mask`` replaced by ``part``.

    The result is a new array, so autograd records the operation.
    """
    if be.get_backend() == "torch":
        return values.masked_scatter(mask, part)
    result = values.copy()
    result[mask] = part
    return result


def _nz_threshold(nz):
    """Dtype-aware validity threshold for the surface-normal z component.

    The sag slopes are reconstructed from the normalized normal as
    ``s_x = -n_x / n_z``; when ``|n_z|`` approaches round-off the surface is
    not a numerically valid single-valued height function ``z = s(x, y)`` at
    that point, and the reconstruction (and therefore the implicit derivative)
    is meaningless. Uses the same conservative multiplier as the ``dF/dt``
    threshold. For float64 this lands near the historical ``1e-14``; for
    float32 it is orders of magnitude larger, which is the point -- a fixed
    ``1e-14`` is below float32 round-off and never triggers.
    """
    return _DENOM_EPS_MULTIPLIER * machine_eps(nz)


# -- utility functions --
def _sign_preserving_floor(value, eps=None):
    """Clamp values to a minimum absolute magnitude while preserving sign.

    Preserving the sign matters: replacing a small *negative* denominator with
    a positive constant reverses the Newton step direction.

    When ``eps`` is None, a dtype-aware floor is derived from the machine
    epsilon of ``value``. This is a numerical safeguard for the graph-free
    primal iteration only; the implicit correction rejects rays for which the
    floor would have engaged (see :meth:`_classify_final_roots`).
    """
    if eps is None:
        eps = _DENOM_EPS_MULTIPLIER * machine_eps(value)
    return be.where(
        be.abs(value) > eps,
        value,
        be.where(value >= 0, eps, -eps),
    )


def _denominator_threshold(value, scale=None, multiplier=_DENOM_EPS_MULTIPLIER):
    """Dtype- and scale-aware singularity threshold for ``dF/dt``.

    Implements ``tau = C * eps_dtype * max(1, scale)`` where ``scale`` is the
    local magnitude ``|s_x L| + |s_y M| + |N|``. For float64 this lands near
    the historical ``1e-14``; for float32 it is ~9 orders of magnitude larger,
    which is the point -- a fixed ``1e-14`` is below float32 round-off and so
    never triggers.
    """
    tau = multiplier * machine_eps(value)
    if scale is None:
        return tau
    return tau * be.maximum(scale, be.ones_like(scale))


def _regularize_signed(value, scale=None):
    """Floor ``value`` away from zero, sign-preserving and dtype-aware.

    Returns ``(regularized_value, near_singular_mask)``. The mask flags entries
    where the true sensitivity is singular (a tangent/grazing intersection) and
    the returned derivative is therefore a *regularization*, not the exact
    physics.
    """
    tau = _denominator_threshold(value, scale)
    near_singular = be.abs(value) <= tau
    floored = be.where(
        near_singular,
        be.where(value >= 0, tau * be.ones_like(value), -tau * be.ones_like(value)),
        value,
    )
    return floored, near_singular


def _effective_tolerance(tol, t):
    """Raise ``tol`` to the round-off floor of the working dtype.

    A residual can only ever be driven down to about ``eps * |t|``. The
    default ``tol=1e-10`` is comfortably reachable in float64 but sits *below*
    float32 round-off, so in float32 every ray would be classified
    non-converged -- suppressing its implicit gradient and emitting a warning
    on every call -- despite the root being as good as that dtype allows.

    In float64 the user-supplied tolerance dominates, so behavior there is
    unchanged.
    """
    scale = float(be.to_numpy(be.max(be.abs(t))))
    floor = _CONV_EPS_MULTIPLIER * machine_eps(t) * max(1.0, scale)
    if floor > float(tol):
        # The tolerance now depends on the largest |t| of the call, so a part
        # of a bundle can get another tolerance than the whole bundle.
        _trace_probe.require_whole_bundle("Newton-Raphson tolerance floor")
    return max(float(tol), floor)


@dataclass
class _DistanceSolveResult:
    """Outcome of the graph-free primal Newton-Raphson distance solve.

    Attributes:
        t: Propagation distance to the intersection. NaN for a ray that
            missed the surface or did not converge within ``max_iter``.
        residual: Surface residual ``F(t) = sag(x, y) - z`` of the last
            iterate.
        converged: Per-ray boolean mask: ``|F(t)| < tol``.
        iterations: Number of Newton updates actually performed.
        final: ``(x, y, terms)`` of the evaluation that gave ``residual``,
            if the geometry gives its sag with ``_sag_and_terms``, or
            ``_TERMS_AT_THE_ROOTS`` if that evaluation did not cover all
            rays. Else None. ``_classify_final_roots`` takes the slopes at
            the root from these values.
        reached: Per-ray boolean mask ``|F(t)| < tol`` of the last iterate.
            A ray without it did not converge within ``max_iter``. None if
            not given: then ``converged`` stands for it.
    """

    t: Any
    residual: Any
    converged: Any
    iterations: int
    final: Any = None
    reached: Any = None


@dataclass
class _RootClassification:
    """Regularity classification of every ray at the final primal root.

    ``regular`` rays satisfy the full implicit-function-theorem contract:
    converged, all quantities finite, ``|n_z|`` above the dtype-aware
    threshold and ``|dF/dt|`` above the dtype- and scale-aware threshold.
    Only these rays receive the exact first-order implicit derivative.

    The rejection masks are mutually exclusive diagnostic categories, in
    priority order: ``nonfinite`` (any non-finite quantity at the root),
    ``nonconverged`` (finite but did not meet the tolerance), ``nz_singular``
    (converged but the surface is not a valid local height function),
    ``near_singular`` (converged but tangent/grazing, ``|dF/dt|`` below
    threshold).

    Attributes:
        regular: Per-ray mask of rays eligible for implicit differentiation.
        df_dt: Detached, unclipped ``dF/dt`` at the final root.
        nonfinite: Rejection mask -- non-finite state at the root.
        nonconverged: Rejection mask -- residual above tolerance.
        nz_singular: Rejection mask -- ``|n_z|`` below dtype threshold.
        near_singular: Rejection mask -- ``|dF/dt|`` below threshold.
    """

    regular: Any
    df_dt: Any
    nonfinite: Any
    nonconverged: Any
    nz_singular: Any
    near_singular: Any


def _all_finite(*values):
    """Elementwise AND of ``isfinite`` over several same-shaped arrays."""
    finite = be.isfinite(values[0])
    for value in values[1:]:
        finite = be.logical_and(finite, be.isfinite(value))
    return finite


def _residual_dt_from_slopes(fx, fy, rays):
    """``dF/dt = s_x L + s_y M - N`` from the sag slopes, its scale, and validity.

    The same values as :meth:`NewtonRaphsonGeometry._surface_residual_dt`,
    but the slopes ``s_x, s_y`` enter directly, without the roundtrip
    through the unit normal. The normal has
    ``n_z = -1 / sqrt(1 + s_x**2 + s_y**2)``, so the test ``|n_z| > tau``
    becomes ``1 + s_x**2 + s_y**2 < 1 / tau**2``. The test is False for a
    slope that is not finite.

    Returns:
        tuple: ``(df_dt, scale, nz_regular)``, as ``_surface_residual_dt``.
    """
    fx_l = fx * rays.L
    fy_m = fy * rays.M
    df_dt = fx_l + fy_m - rays.N
    scale = be.abs(fx_l) + be.abs(fy_m) + be.abs(rays.N)
    tau_nz = _nz_threshold(df_dt)
    nz_regular = 1 + fx**2 + fy**2 < 1 / tau_nz**2
    return df_dt, scale, nz_regular


# The methods that the sag and slope terms of a class must repeat.
_TERM_METHODS = ("sag", "_surface_normal", "_slopes_from_terms")

# For each class: the methods that _class_shares_terms decided on, and its
# decision. If one of these methods of the class changes (a mock, a plugin
# that patches a class), the entry no longer matches, and the next call
# decides again.
_SHARED_TERMS: dict[type, tuple] = {}

# The decision of _class_shares_terms for a class that overrides _has_terms:
# each instance decides. The value is true, but it is not True.
_ASK_INSTANCE = "ask the instance"


def _class_shares_terms(cls) -> bool | str:
    """Return True if the sag and the slopes of ``cls`` come from its terms.

    The class that defines ``_sag_and_terms`` must also define or inherit
    the methods in ``_TERM_METHODS``. A subclass that overrides ``sag`` or
    ``_surface_normal``, but not ``_sag_and_terms``, has another surface
    (``OddAsphere`` is a subclass of ``EvenAsphere``).

    Returns:
        bool or str: False or True, or ``_ASK_INSTANCE`` if the class
        overrides ``_has_terms``.
    """
    mro = cls.__mro__

    def definer(name):
        return next(i for i, base in enumerate(mro) if name in vars(base))

    owner = definer("_sag_and_terms")
    if mro[owner] is NewtonRaphsonGeometry:
        return False
    # A class that overrides only _sag_and_terms has no slopes from terms.
    if mro[definer("_slopes_from_terms")] is NewtonRaphsonGeometry:
        return False
    if not all(definer(name) >= owner for name in _TERM_METHODS):
        return False
    if mro[definer("_has_terms")] is not NewtonRaphsonGeometry:
        return _ASK_INSTANCE
    return True


def _shares_terms(geometry) -> bool:
    """Return True if the loop takes the sag and the slopes from the terms.

    The class must share its terms (:func:`_class_shares_terms`), and the
    instance must not have its own ``sag`` or ``_surface_normal`` (a mock).
    If the class overrides ``_has_terms``, the instance must also have
    terms. Else the loop calls ``sag`` and ``_surface_normal``. The decision
    for a class is computed once, so the check costs little in each call.
    """
    cls = type(geometry)
    if cls._sag_and_terms is _BASE_SAG_AND_TERMS:
        # Most geometries have no terms: one attribute lookup decides.
        return False
    methods = (cls._sag_and_terms, cls.sag, cls._surface_normal, cls._slopes_from_terms)
    entry = _SHARED_TERMS.get(cls)
    if entry is None or entry[0] != methods:
        entry = (methods, _class_shares_terms(cls))
        _SHARED_TERMS[cls] = entry
    decision = entry[1]
    if not decision:
        return False
    instance = vars(geometry)
    if "sag" in instance or "_surface_normal" in instance:
        return False
    # Both loops give the same surface, so a stale _has_terms only changes
    # the speed. That is why the entry does not check its identity.
    return decision is True or geometry._has_terms()


class NewtonRaphsonGeometry(StandardGeometry, ABC):
    """Represents a geometry that uses the Newton-Raphson method for ray tracing.

    Args:
        coordinate_system (CoordinateSystem): The coordinate system of the geometry.
        radius (float): The radius of curvature of the base sphere.
        conic (float, optional): The conic constant of the base sphere.
            Defaults to 0.0.
        tol (float, optional): Tolerance for Newton-Raphson iteration.
            Defaults to 1e-10.
        max_iter (int, optional): Maximum iterations for Newton-Raphson.
            Defaults to 100.

    """

    def __init__(self, coordinate_system, radius, conic=0.0, tol=1e-10, max_iter=100):
        super().__init__(coordinate_system, radius, conic)
        self.tol = tol
        self.max_iter = max_iter

    def __str__(self):
        return "Newton Raphson"  # pragma: no cover

    def flip(self):
        """Flip the geometry.

        Changes the sign of the radius of curvature.
        The conic constant remains unchanged.
        """
        self.radius = -self.radius

    @abstractmethod
    def sag(self, x=0, y=0):
        """Calculate the surface sag of the geometry.

        Args:
            x (float or be.ndarray, optional): The x-coordinate(s). Defaults to 0.
            y (float or be.ndarray, optional): The y-coordinate(s). Defaults to 0.

        Returns:
            float or be.ndarray: The surface sag of the geometry at the given
            coordinates.

        """
        # pragma: no cover

    @abstractmethod
    def _surface_normal(self, x, y):
        """Calculate the surface normal of the geometry at the given x and y
        position.

        Args:
            x (be.ndarray): The x-coordinate(s) at which to calculate the normal.
            y (be.ndarray): The y-coordinate(s) at which to calculate the normal.

        Returns:
            tuple[be.ndarray, be.ndarray, be.ndarray]: The surface normal
            components (nx, ny, nz).

        """
        # pragma: no cover

    @staticmethod
    def _normal_from_slopes(dfdx, dfdy):
        """Return the unit surface normal from the slopes of the sag.

        Args:
            dfdx (be.ndarray): The slope of the sag along x.
            dfdy (be.ndarray): The slope of the sag along y.

        Returns:
            tuple[be.ndarray, be.ndarray, be.ndarray]: The surface normal
            components (nx, ny, nz).

        """
        mag = be.sqrt(dfdx**2 + dfdy**2 + 1)
        return dfdx / mag, dfdy / mag, -1 / mag

    def _sag_and_terms(self, x, y):
        """Return the sag at (x, y) and the terms that its slopes share with it.

        The Newton-Raphson loop evaluates the sag at each iterate, and the
        slopes at the same point while a ray is not converged. A geometry
        that overrides this method and :meth:`_slopes_from_terms` computes
        the shared work once per iterate, for example r**2 and the conic
        root of an even asphere. The sag must have the bits of ``sag(x, y)``.

        The base class has no terms: the loop then calls ``sag`` and
        ``_surface_normal``.

        Args:
            x (be.ndarray): The x-coordinate(s).
            y (be.ndarray): The y-coordinate(s).

        Returns:
            tuple: The sag at (x, y), and the terms for ``_slopes_from_terms``.
        """
        return self.sag(x, y), None

    def _slopes_from_terms(self, x, y, terms):
        """Return the sag slopes at (x, y) from the terms of ``_sag_and_terms``.

        Override this method together with :meth:`_sag_and_terms`. The slopes
        are the values that ``_surface_normal`` normalizes.

        Args:
            x (be.ndarray): The x-coordinate(s).
            y (be.ndarray): The y-coordinate(s).
            terms: The terms that ``_sag_and_terms`` returned for (x, y).

        Returns:
            tuple[be.ndarray, be.ndarray]: d(sag)/dx and d(sag)/dy.
        """
        raise NotImplementedError

    def _has_terms(self):
        """Return False if this instance has no terms that the loop can share.

        The loop then calls ``sag`` and ``_surface_normal``, as for a
        geometry without :meth:`_sag_and_terms`. Override this method if
        some instances of a class have no terms, for example a polynomial
        without coefficients: then the shared loop has nothing to share, and
        its fixed cost makes it slower. The loop asks only the instances of
        a class that overrides this method, so other classes pay nothing.

        Returns:
            bool: True.
        """
        return True

    def surface_normal(self, rays):
        """Calculates the surface normal of the geometry at the given rays.

        Args:
            rays (RealRays): The rays, positioned at the surface, for which to
                calculate the surface normal.

        Returns:
            tuple[be.ndarray, be.ndarray, be.ndarray]: The surface normal
            components (nx, ny, nz).

        """
        return self._surface_normal(rays.x, rays.y)

    # ------------------------------------------------------------------
    # Primal Newton-Raphson solve (no autograd graph)
    # ------------------------------------------------------------------

    def _surface_residual(self, t, rays):
        """Residual ``F(t) = sag(x0 + tL, y0 + tM) - (z0 + tN)``.

        The intersection distance ``t*`` is the root ``F(t*) = 0``.
        """
        x_int = rays.x + t * rays.L
        y_int = rays.y + t * rays.M
        z_int = rays.z + t * rays.N
        return self.sag(x_int, y_int) - z_int

    def _surface_residual_dt(self, t, rays):
        """Derivative ``dF/dt = s_x L + s_y M - N``, its scale, and validity.

        The sag slopes ``s_x, s_y`` are recovered from the surface normal.
        The returned scale ``|s_x L| + |s_y M| + |N|`` is used to build a
        scale-aware singularity threshold (see :func:`_denominator_threshold`).

        Returns:
            tuple: ``(df_dt, scale, nz_regular)``. The ``nz_regular`` mask
            flags rays for which ``|n_z|`` is safely above the dtype-aware
            threshold, i.e. the surface is a numerically valid local height
            function there. The primal solver may still take a floored step
            for irregular rays; the implicit correction must reject them.
        """
        x_int = rays.x + t * rays.L
        y_int = rays.y + t * rays.M

        nx, ny, nz = self._surface_normal(x_int, y_int)
        tau_nz = _nz_threshold(nz)
        nz_regular = be.logical_and(be.isfinite(nz), be.abs(nz) > tau_nz)
        nz_safe = _sign_preserving_floor(nz, tau_nz)
        fx = -nx / nz_safe
        fy = -ny / nz_safe

        df_dt = fx * rays.L + fy * rays.M - rays.N
        scale = be.abs(fx * rays.L) + be.abs(fy * rays.M) + be.abs(rays.N)
        return df_dt, scale, nz_regular

    def _solve_distance_primal(self, rays, aperture=None):
        """Run the Newton-Raphson iteration to find the intersection distance.

        This is a pure numerical solve with **no** autograd graph.  It is
        used both by the differentiable path (inside torch.no_grad) and by
        the non-differentiable path.

        Convergence is tested *before* the surface normal is evaluated, so a
        batch whose residual is already acceptable never triggers a normal
        computation (which can be singular at a grazing/tangent point) purely
        to satisfy the loop structure.

        A geometry that overrides ``_sag_and_terms`` and
        ``_slopes_from_terms`` gets the loop of ``_iterate_with_terms``: the
        sag and the slopes at an iterate share their work. Other geometries
        get the loop with ``sag`` and ``_surface_normal``.

        Args:
            rays: An object with attributes x, y, z, L, M, N.
            aperture: The surface's physical aperture, forwarded to the base
                conic seed so the iteration starts in the basin of the
                physical root (see
                :meth:`StandardGeometry.distance`). Optional.

        Returns:
            _DistanceSolveResult: Distance, final residual, per-ray
            convergence mask and iteration count.
        """
        # The compiled trace plan repeats this solve for an EvenAsphere, with
        # _iterate_with_terms, _residual_dt_from_slopes, _regularize_signed
        # and _effective_tolerance (_newton in
        # optiland/backend/numpy_backend/_trace_kernel.py, and _floor_applies
        # in optiland/surfaces/_trace_plan.py). Change both.

        # Better initial guess via base conic intersection. The seed decides
        # which root's basin the iteration converges in, so it must already
        # be the physical branch.
        t = super().distance(rays, aperture=aperture)

        # A ray can miss the base conic and still cross the surface: a steep
        # ray near the rim of a strongly aspheric surface, where the
        # polynomial terms bend the surface away from its base sphere. Such
        # rays have no conic seed (NaN); they are seeded on the vertex
        # tangent plane instead. Rays with a conic seed are unaffected.
        no_seed = be.isnan(t)
        plane_seeded = bool(be.any(no_seed))
        if plane_seeded:
            N_safe = be.where(be.abs(rays.N) > 1e-14, rays.N, 1e-14)
            t = be.where(no_seed, -rays.z / N_safe, t)

        # A ray lost at an earlier surface has a NaN direction. Its plane
        # seed, or the seed of a flat base, is -z / 1e-14, about 1e14, and
        # _effective_tolerance would raise the tolerance of the whole bundle
        # to it. It gets a NaN seed instead, as a ray with a NaN position.
        t = be.where(be.isnan(rays.N), be.full_like(t, be.nan), t)

        tol = _effective_tolerance(self.tol, t)

        if _shares_terms(self):
            loop = self._iterate_with_terms
        else:
            loop = self._iterate_with_sag_and_normal
        # Beyond the rim of its base conic the sag of a surface is NaN, the
        # square root of a negative number. A ray that misses the surface gets
        # there. It is a normal result (the ray is lost), not a cause to warn.
        with be.errstate(invalid="ignore"):
            t, f_t, converged, iterations, final = loop(t, rays, tol)

        # A conic seed can be a crossing of the base conic where the surface
        # has no root, for example near the rim of the base sphere. The
        # iteration then leaves the domain of the sag and never converges.
        # Such a ray of an EvenAsphere starts once more on the vertex plane,
        # with the same tolerance. Rays that converged are not touched. Only
        # the class itself sets the flag, not a subclass: a Zernike surface,
        # for example, raises if a start point is outside its domain.
        retry = be.logical_not(
            be.logical_or(converged, be.logical_or(no_seed, be.isnan(rays.N)))
        )
        flag = vars(type(self)).get("_RETRY_ON_VERTEX_PLANE", False)
        if flag and bool(be.any(retry)):
            subset = _RaySubset(*(getattr(rays, name)[retry] for name in _RAY_FIELDS))
            N_safe = be.where(be.abs(subset.N) > 1e-14, subset.N, 1e-14)
            with be.errstate(invalid="ignore"):  # as above
                t_r, f_r, converged_r, steps, _ = loop(-subset.z / N_safe, subset, tol)
            t = _put(t, retry, t_r)
            f_t = _put(f_t, retry, f_r)
            converged = _put(converged, retry, converged_r)
            iterations += steps
            if final is not None:
                final = _TERMS_AT_THE_ROOTS

        # A ray that did not converge within max_iter is a ray failure, as a
        # ray that misses the base conic: its distance becomes NaN. Its last
        # iterate is not on the surface. A NaN residual never converges, so a
        # ray with a NaN residual is one of these rays. A converged root may
        # lie behind the ray (t < 0): in a sequential system a surface can
        # lie behind the plane the rays start from.
        dead = be.logical_not(converged)
        t = be.where(dead, be.full_like(t, be.nan), t)
        return _DistanceSolveResult(
            t=t,
            residual=f_t,
            converged=converged,
            iterations=iterations,
            final=final,
            reached=converged,
        )

    def _iterate_with_sag_and_normal(self, t, rays, tol, budget=None):
        """The Newton-Raphson loop of ``_solve_distance_primal``.

        Each iterate evaluates ``sag``; while a ray is not converged, the
        next step evaluates ``_surface_normal`` at the same point. A
        converged ray takes a zero step.

        Args:
            t: The seeds.
            rays: An object with attributes x, y, z, L, M, N.
            tol: The convergence tolerance.
            budget: The largest number of steps. Defaults to ``max_iter``.

        Returns:
            tuple: ``(t, residual, converged, iterations, None)``.
        """
        budget = self.max_iter if budget is None else budget
        iterations = 0
        f_t = self._surface_residual(t, rays)
        converged = be.abs(f_t) < tol

        for i in range(budget):
            # Convergence is checked before any normal evaluation. A NaN
            # residual never converges and a Newton step keeps it NaN, so a
            # batch whose only unconverged rays are NaN is finished too;
            # otherwise one dead ray would hold the whole batch to max_iter.
            done = be.logical_or(converged, be.isnan(f_t))
            action = _loop_exit_action(i, done)
            if action == _EXIT_STOP:
                break
            if action == _EXIT_ACTIVE_ONLY:
                return self._iterate_active_rays(
                    self._iterate_with_sag_and_normal,
                    (t, f_t, converged, done),
                    rays,
                    tol,
                    budget - i,
                    iterations,
                )

            # Only reached while at least one ray is still unconverged.
            df_dt, scale, _ = self._surface_residual_dt(t, rays)
            safe_df_dt, _ = _regularize_signed(df_dt, scale)

            # Freeze already-converged rays so a converged root is not
            # perturbed by further steps.
            step = be.where(converged, be.zeros_like(f_t), f_t / safe_df_dt)
            t = t - step
            iterations = i + 1

            f_t = self._surface_residual(t, rays)
            converged = be.abs(f_t) < tol

        return t, f_t, converged, iterations, None

    def _iterate_active_rays(self, loop, state, rays, tol, budget, iterations):
        """Continue a loop on the active rays only, and put their results back.

        The converged rays and the rays with a NaN residual take no more
        steps, so only the active rays go on. Each ray takes the steps that
        it takes in the loop over all rays: the operations are element-wise.
        The loop over the active rays evaluates their residual once more at
        their present iterate, with the same values. The terms of the last
        evaluation cover only these rays, so the result has none.

        Args:
            loop: The loop method that the call continues.
            state: ``(t, residual, converged, done)`` of the present iterate.
            rays: An object with attributes x, y, z, L, M, N.
            tol: The convergence tolerance.
            budget: The number of steps that are left.
            iterations: The number of steps that were taken.

        Returns:
            tuple: ``(t, residual, converged, iterations, final)``.
        """
        t, f_t, converged, done = state
        active = be.logical_not(done)
        subset = _RaySubset(*(getattr(rays, name)[active] for name in _RAY_FIELDS))
        t_a, f_a, converged_a, steps, _ = loop(t[active], subset, tol, budget)
        final = _TERMS_AT_THE_ROOTS if loop == self._iterate_with_terms else None
        return (
            _put(t, active, t_a),
            _put(f_t, active, f_a),
            _put(converged, active, converged_a),
            iterations + steps,
            final,
        )

    def _iterate_with_terms(self, t, rays, tol, budget=None):
        """The Newton-Raphson loop of ``_solve_distance_primal``, with terms.

        The steps of the loop with ``sag`` and ``_surface_normal``, with two
        differences. One evaluation of ``_sag_and_terms`` at each iterate
        gives the residual and the terms of the slopes, so the sag and the
        slopes share their work. The slopes enter ``dF/dt`` directly
        (:func:`_residual_dt_from_slopes`), without the roundtrip through
        the unit normal, so a step can differ from that loop in the last
        bits.

        Args:
            t: The seeds.
            rays: An object with attributes x, y, z, L, M, N.
            tol: The convergence tolerance.
            budget: The largest number of steps. Defaults to ``max_iter``.

        Returns:
            tuple: ``(t, residual, converged, iterations, final)``, with
            ``final = (x, y, terms)`` of the last evaluation, or
            ``_TERMS_AT_THE_ROOTS`` if the loop went on with the active rays
            only.
        """
        budget = self.max_iter if budget is None else budget
        x = rays.x + t * rays.L
        y = rays.y + t * rays.M
        sag, terms = self._sag_and_terms(x, y)
        f_t = sag - (rays.z + t * rays.N)
        converged = be.abs(f_t) < tol
        iterations = 0

        for i in range(budget):
            # The rules of the loop with sag and _surface_normal: convergence
            # is checked before the slopes are evaluated, and converged rays
            # take a zero step.
            done = be.logical_or(converged, be.isnan(f_t))
            action = _loop_exit_action(i, done)
            if action == _EXIT_STOP:
                break
            if action == _EXIT_ACTIVE_ONLY:
                return self._iterate_active_rays(
                    self._iterate_with_terms,
                    (t, f_t, converged, done),
                    rays,
                    tol,
                    budget - i,
                    iterations,
                )
            fx, fy = self._slopes_from_terms(x, y, terms)
            df_dt, scale, _ = _residual_dt_from_slopes(fx, fy, rays)
            safe_df_dt, _ = _regularize_signed(df_dt, scale)
            step = be.where(converged, be.zeros_like(f_t), f_t / safe_df_dt)
            t = t - step
            iterations = i + 1

            x = rays.x + t * rays.L
            y = rays.y + t * rays.M
            sag, terms = self._sag_and_terms(x, y)
            f_t = sag - (rays.z + t * rays.N)
            converged = be.abs(f_t) < tol

        return t, f_t, converged, iterations, (x, y, terms)

    def _classify_final_roots(self, result, rays):
        """Classify every ray at the *final* primal root (graph-free).

        Must be called with autograd disabled. Evaluates ``dF/dt`` at the
        final root -- never reusing a value from an earlier iteration -- and
        builds the regularity mask required for the implicit derivative to be
        the exact first-order physics:

        ``regular = converged AND finite(everything) AND |n_z| > tau_nz
        AND |dF/dt| > tau_dFdt``

        If the solve kept the terms of its last evaluation
        (``result.final``), the slopes at the root come from these terms.
        That evaluation is at the final root, so no sag or normal is
        evaluated again. Else ``_surface_residual_dt`` evaluates the normal
        at ``result.t``. A ray whose distance the solve set to NaN after the
        loop is non-finite in both cases, because ``t`` enters the finite
        test.

        Returns:
            _RootClassification: Detached masks and the detached, unclipped
            final-root ``dF/dt``.
        """
        t = result.t
        final = result.final
        if final is _TERMS_AT_THE_ROOTS:
            # The last evaluation did not cover all rays, so no terms are kept.
            # At the roots, x and y have the bits of the last evaluation of
            # each ray, so the terms have them too.
            x = rays.x + t * rays.L
            y = rays.y + t * rays.M
            final = (x, y, self._sag_and_terms(x, y)[1])
        if final is None:
            df_dt, scale, nz_regular = self._surface_residual_dt(t, rays)
        else:
            x, y, terms = final
            fx, fy = self._slopes_from_terms(x, y, terms)
            df_dt, scale, nz_regular = _residual_dt_from_slopes(fx, fy, rays)

        finite = _all_finite(
            t,
            result.residual,
            rays.x,
            rays.y,
            rays.z,
            rays.L,
            rays.M,
            rays.N,
            df_dt,
            scale,
        )

        tau = _denominator_threshold(df_dt, scale)
        denom_regular = be.abs(df_dt) > tau

        converged = result.converged
        regular = be.logical_and(
            be.logical_and(converged, finite),
            be.logical_and(nz_regular, denom_regular),
        )

        # Mutually exclusive diagnostic categories, in priority order.
        if result.reached is None:
            nonconverged = be.logical_and(finite, be.logical_not(converged))
        else:
            # A ray that did not reach the tolerance has the distance NaN, so
            # the check of t counts it as non-finite. Report it as
            # non-converged, with its last residual.
            nonconverged = be.logical_and(
                be.logical_not(result.reached), be.isfinite(result.residual)
            )
        nonfinite = be.logical_and(be.logical_not(finite), be.logical_not(nonconverged))
        conv_finite = be.logical_and(finite, converged)
        nz_singular = be.logical_and(conv_finite, be.logical_not(nz_regular))
        near_singular = be.logical_and(
            be.logical_and(conv_finite, nz_regular), be.logical_not(denom_regular)
        )

        return _RootClassification(
            regular=regular,
            df_dt=df_dt,
            nonfinite=nonfinite,
            nonconverged=nonconverged,
            nz_singular=nz_singular,
            near_singular=near_singular,
        )

    def _surface_residual_subset(self, t, rays, mask):
        """Grad-attached residual evaluated only for the rays in ``mask``.

        Restricting the evaluation to the regular subset matters: PyTorch can
        propagate ``NaN`` through the *backward* pass from an invalid branch
        even when that branch is later discarded by ``where``. Rejected rays
        are therefore never traced through a grad-attached residual at all.
        """
        x_int = rays.x[mask] + t[mask] * rays.L[mask]
        y_int = rays.y[mask] + t[mask] * rays.M[mask]
        z_int = rays.z[mask] + t[mask] * rays.N[mask]
        return self.sag(x_int, y_int) - z_int

    def _warn_rejected_rays(self, state, result):
        """Emit one grouped ``RuntimeWarning`` for all rejected rays.

        Reports the per-category counts, the iteration count and (where
        meaningful) the worst residual, without dumping arrays.
        """

        # One device-to-host copy for the four counts, not four: on a CUDA
        # device, each copy waits until the device has done all queued work.
        # Only the Torch path calls this method. torch.stack keeps the int64
        # counts exact; be.stack would cast them to the float precision.
        masks = (
            state.nonfinite,
            state.nonconverged,
            state.nz_singular,
            state.near_singular,
        )
        counts = loaded_torch().stack([mask.sum() for mask in masks]).tolist()
        n_nonfinite, n_nonconverged, n_nz, n_tangent = counts
        n_rejected = n_nonfinite + n_nonconverged + n_nz + n_tangent
        if n_rejected == 0:
            return

        parts = []
        if n_nonconverged:
            masked = be.where(state.nonconverged, be.abs(result.residual), 0.0)
            max_residual = float(be.to_numpy(be.max(masked)))
            parts.append(
                f"{n_nonconverged} non-converged "
                f"(max residual {max_residual:.3e} > tol {self.tol:.3e})"
            )
        if n_nonfinite:
            parts.append(f"{n_nonfinite} with non-finite state at the root")
        if n_tangent:
            parts.append(
                f"{n_tangent} tangent/grazing (|dF/dt| below the dtype- and "
                "scale-aware threshold)"
            )
        if n_nz:
            parts.append(
                f"{n_nz} with |n_z| below the dtype-aware threshold "
                "(surface not a valid local height function)"
            )

        n_total = int(be.size(result.t))
        warnings.warn(
            f"Newton-Raphson intersection rejected {n_rejected} of {n_total} "
            f"ray(s) from implicit differentiation after {result.iterations} "
            f"iteration(s): {'; '.join(parts)}. Rejected rays keep their "
            "detached primal forward value and contribute zero gradient.",
            RuntimeWarning,
            stacklevel=3,
        )

    def _invalidate_cached_derived_state_for_autograd(self) -> None:
        """Invalidate derived caches that must be rebuilt grad-attached.

        Default no-op. Subclasses that cache tensors derived from trainable
        parameters may override this to force a rebuild before the
        differentiable correction. Forbes geometries instead build their
        coefficient cache under an explicit ``torch.enable_grad()``, which
        keeps the cache differentiable regardless of the caller's grad
        context and avoids rebuilding it on every differentiable trace.
        """

    # ------------------------------------------------------------------
    # Public distance method with autograd dispatch
    # ------------------------------------------------------------------

    def _derivative_requested(self, rays) -> bool:
        """Return True if a derivative of the distance can be requested now.

        Torch records gradients by default, so ``torch.is_grad_enabled()``
        alone does not tell if a caller needs a derivative. The distance
        needs the differentiable path if a ray position or direction, or a
        parameter of the surface, requires grad, or if a ``torch.func``
        transform or a forward-mode level is active. Else the primal solve
        gives the result, as on NumPy.

        A tensor in the attributes of the geometry counts as a parameter,
        also in a list, a dict or an object (see ``requires_grad_in``). The
        coordinate system does not count: the rays are already in the local
        frame. If a parameter is not found, the primal solve still records
        its iterations, so the derivative comes from the unrolled loop.

        Args:
            rays (RealRays): The rays of the call.

        Returns:
            bool: True if the differentiable path must run.
        """
        if not reverse_mode_only():
            return True
        if any(getattr(rays, name).requires_grad for name in _RAY_FIELDS):
            return True
        return requires_grad_in(vars(self), skip=("cs",))

    def distance(self, rays, aperture=None):
        """
        Calculates the distance from the ray origin to the surface intersection
        using a robust Newton-Raphson method. This version uses the base conic
        intersection as a strong initial guess.

        **Differentiable mode (torch backend with grad enabled, and a
        derivative can be requested, see** :meth:`_derivative_requested`
        **):**

        The primal Newton-Raphson solve runs inside ``torch.no_grad()`` so
        that the iterative loop is never recorded in the autograd graph.  A
        one step implicit correction (in DiffOptics style) is then applied:

            t_implicit = t_detached - F(t_detached) / (dF/dt)_detached

        Since F is near zero at convergence, the forward value is unchanged,
        but the gradients are correct to first order via the implicit function
        theorem.

        Note:
            This implicit correction is intended for correct first-order
            gradients. Higher order derivatives (double backward and beyond)
            are not guaranteed to match the exact unrolled Newton system.

        **Non differentiable mode (numpy backend, torch without grad, or
        torch when no derivative can be requested):**

        Returns the converged t directly.

        Assumptions required for the implicit derivative to be exact:

        1. the primal solve converged to the intended physical root;
        2. that root stays on the same branch under small parameter changes;
        3. ``dF/dt`` is not zero or numerically singular (no tangent/grazing
           intersection);
        4. ``|n_z|`` is above the dtype-aware threshold, so the surface is a
           numerically valid local height function;
        5. ``sag()`` and ``_surface_normal()`` describe the same surface;
        6. only first derivatives are supported.

        Rays that fail any of (1)-(4) keep their **detached** primal forward
        value and are never evaluated through a grad-attached residual, so a
        failed or singular root never carries a confident-looking but invalid
        gradient and never contaminates the gradients of valid rays in the
        same batch. A grouped ``RuntimeWarning`` reports the rejections by
        category.

        Args:
            rays (RealRays): The rays used for calculating distance.
            aperture (BaseAperture, optional): The surface's physical
                aperture, forwarded to the base conic seed so the iteration
                starts in the basin of the physical root.

        Returns:
            be.ndarray: An array of propagation distances 't' from each ray's
            current position to its intersection point with the geometry.
        """
        torch = loaded_torch()
        use_torch_diff = (
            torch is not None
            and be.get_backend() == "torch"
            and torch.is_grad_enabled()
            and self._derivative_requested(rays)
        )

        # --- Phase A: graph-free primal solve and root classification ----
        ctx = torch.no_grad() if use_torch_diff else contextlib.nullcontext()

        with ctx:
            result = self._solve_distance_primal(rays, aperture=aperture)
            state = self._classify_final_roots(result, rays) if use_torch_diff else None

        if not use_torch_diff:
            return result.t

        # Give subclasses a chance to rebuild caches that must be attached to
        # the autograd graph before the differentiable correction runs.
        self._invalidate_cached_derived_state_for_autograd()

        # --- Phase B: grad-attached correction on the regular subset -----
        # DiffOptics-style one-step implicit correction,
        #
        #     t_valid = t_bar - F(t_bar, theta) / stopgrad(dF/dt),
        #
        # applied only to rays whose final root is regular. The forward value
        # is approximately unchanged (F ~ 0 at convergence) but the expression
        # carries the exact first-order gradient dt*/dtheta = -F_theta / F_t.
        # The implicit function theorem needs only the *value* of the inverse
        # Jacobian for a first derivative, so the denominator is detached --
        # and for regular rays it is used unclipped: regularity guarantees it
        # is safely above the singularity threshold.
        t_out = result.t.detach()
        regular = state.regular

        if bool(be.to_numpy(be.all(regular))):
            F = self._surface_residual(t_out, rays)
            t_out = t_out - F / state.df_dt
        elif bool(be.to_numpy(be.any(regular))):
            F_valid = self._surface_residual_subset(t_out, rays, regular)
            t_valid = t_out[regular] - F_valid / state.df_dt[regular]
            # Functional scatter: keeps t_out detached everywhere else while
            # gradients flow from the inserted values.
            t_out = t_out.masked_scatter(regular, t_valid)
        # If no ray is regular, the detached primal result is returned without
        # ever evaluating the differentiable residual.

        # --- Phase C: grouped failure reporting --------------------------
        self._warn_rejected_rays(state, result)
        return t_out

    def to_dict(self):
        """Converts the geometry to a dictionary.

        Returns:
            dict: The dictionary representation of the geometry.

        """
        geometry_dict = super().to_dict()
        geometry_dict.update({"tol": self.tol, "max_iter": self.max_iter})
        return geometry_dict

    @classmethod
    def from_dict(cls, data):  # pragma: no cover
        """Creates a geometry from a dictionary representation.

        Args:
            data (dict): The dictionary representation of the geometry.

        Returns:
            NewtonRaphsonGeometry: An instance of a subclass of
            NewtonRaphsonGeometry, created from the dictionary data.

        """
        required_keys = {"cs", "radius"}
        if not required_keys.issubset(data):
            missing = required_keys - data.keys()
            raise ValueError(f"Missing required keys: {missing}")

        cs = CoordinateSystem.from_dict(data["cs"])
        conic = data.get("conic", 0.0)
        tol = data.get("tol", 1e-10)
        max_iter = data.get("max_iter", 100)

        return cls(cs, data["radius"], conic, tol, max_iter)


# The method of the base class: a class whose _sag_and_terms is this
# function has no terms (see _shares_terms).
_BASE_SAG_AND_TERMS = NewtonRaphsonGeometry._sag_and_terms
