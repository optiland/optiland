"""
Tools for working with Q (Forbes) polynomials.

code adapted in its majority from the prysm package - (https://github.com/brandondube/prysm)
Manuel Fragata Mendes, 2025

Copyright notice:
Copyright (c) 2017 Brandon Dube
"""

from __future__ import annotations

from collections import defaultdict
from functools import cache

from scipy import special

import optiland.backend as be


def kronecker(i: int, j: int) -> int:
    """The Kronecker delta function."""
    return 1 if i == j else 0


def _is_zero(value) -> bool:
    """Return True if ``value == 0`` holds; False if it cannot be evaluated."""
    try:
        return bool(value == 0)
    except Exception:
        return False


def _trim_scalar(coef) -> list:
    """Wrap a scalar (or 0-d tensor) in a list, which is empty for a zero."""
    try:
        return [] if bool(coef == 0) else [coef]
    except Exception:
        return [coef]


def _trim_trailing_zeros(coefs):
    """Drop trailing exact-zero entries from a coefficient sequence.

    Only *trailing* exact-zero entries are removed;
    interior zeros are preserved. Returns an empty list when all entries
    are zero or the input is empty/``None``.

    Args:
        coefs: A sequence of scalar coefficients.

    Returns:
        list: A list of coefficients with trailing zeros removed.
    """
    if coefs is None:
        return []
    try:
        n = len(coefs)
    except TypeError:
        # Scalar (or 0-d tensor) — wrap in a single-element list, trimming
        # if it is zero.
        return _trim_scalar(coefs)
    while n > 0 and _is_zero(coefs[n - 1]):
        n -= 1
    if isinstance(coefs, list | tuple):
        return list(coefs[:n])
    # NumPy array or Torch tensor — keep entries by reference so that any
    # autograd graph attached to surviving entries is preserved.
    return [coefs[i] for i in range(n)]


@cache
def gamma_func(n: int, m: int) -> float:
    """Recursive gamma function for Q2D polynomials."""
    if n == 1 and m == 2:
        return 3 / 8
    if n == 1 and m > 2:
        mm1 = m - 1
        numerator = 2 * mm1 + 1
        denominator = 2 * (mm1 - 1)
        return (numerator / denominator) * gamma_func(1, mm1)

    nm1 = n - 1
    num = (nm1 + 1) * (2 * m + 2 * nm1 - 1)
    den = (m + nm1 - 2) * (2 * nm1 + 1)
    return (num / den) * gamma_func(nm1, m)


# -----------------------------------------------------------------------------
# Forbes slope-orthogonal (Q^bfs) polynomial basis functions
# -----------------------------------------------------------------------------
# NOTE: The "qbfs" suffix in function names below is a historical identifier
# from Forbes' 2007 paper, where these polynomials were called Q^bfs for
# "best-fit sphere." However, the modern formulation (Forbes 2011) uses these
# same polynomial basis functions with a general conic reference surface
# (conic constant k may be nonzero). The "qbfs" naming is retained here for
# code stability and to match the original literature, but users should NOT
# infer that a spherical reference is required or used.
# -----------------------------------------------------------------------------


@cache
def g_qbfs(n_minus_1: int) -> float:
    """Recurrence coefficient g for Q-BFS polynomials."""
    if n_minus_1 == 0:
        return -1 / 2
    n_minus_2 = n_minus_1 - 1
    return -(1 + g_qbfs(n_minus_2) * h_qbfs(n_minus_2)) / f_qbfs(n_minus_1)


@cache
def h_qbfs(n_minus_2: int) -> float:
    """Recurrence coefficient h for Q-BFS polynomials."""
    n = n_minus_2 + 2
    return -n * (n - 1) / (2 * f_qbfs(n_minus_2))


@cache
def f_qbfs(n: int) -> float:
    """Recurrence coefficient f for Q-BFS polynomials."""
    if n == 0:
        return 2.0
    if n == 1:
        return 19**0.5 / 2

    term1 = float(n * (n + 1) + 3)
    term2 = g_qbfs(n - 1) ** 2
    term3 = h_qbfs(n - 2) ** 2

    return (term1 - term2 - term3) ** 0.5


def change_basis_qbfs_to_pn(cs: list[float], _no_trim: bool = False) -> be.array:
    """
    Changes the basis of Q-BFS coefficients to orthonormal Pn coefficients.

    Trailing exact-zero entries are removed before basis conversion;
    they would not contribute to the polynomial sum, and keeping them
    drives the Clenshaw recurrence to needlessly high order.

    Args:
        cs: Q-BFS coefficient sequence.
        _no_trim: When True, ``cs`` is assumed already trimmed (trailing
            zeros removed). This avoids the ``bool(v == 0)`` element checks,
            which force a device-to-host synchronization on CUDA tensors.
    """
    if not _no_trim:
        cs = _trim_trailing_zeros(cs)
    m = len(cs) - 1
    if m < 0:
        return be.array(cs)

    bs_list = [0.0] * (m + 1)

    f_m = f_qbfs(m)
    if not isinstance(f_m, (int | float)):
        cs = be.stack(cs)

    bs_list[m] = cs[m] / f_m
    if m == 0:
        return be.array(bs_list) if be.get_backend() != "torch" else be.stack(bs_list)

    g = g_qbfs(m - 1)
    f = f_qbfs(m - 1)
    bs_list[m - 1] = (cs[m - 1] - g * bs_list[m]) / f

    for i in range(m - 2, -1, -1):
        g = g_qbfs(i)
        h = h_qbfs(i)
        f = f_qbfs(i)
        bs_list[i] = (cs[i] - g * bs_list[i + 1] - h * bs_list[i + 2]) / f

    return be.array(bs_list) if be.get_backend() != "torch" else be.stack(bs_list)


def _initialize_alphas_q(cs, x, alphas, j=0):
    """Initializes the alpha array for Clenshaw's algorithm."""
    if alphas is not None:
        return alphas
    n_modes = max(len(cs), 2)
    shape = (n_modes, *be.shape(x)) if hasattr(x, "shape") else (n_modes,)
    if j != 0:
        shape = (j + 1, *shape)
    zeros = be.zeros(shape)
    if be.get_backend() == "torch":
        zeros.requires_grad = False
    return zeros


def _clenshaw_qbfs_recurrence(bs, usq, alphas):
    """Backend-agnostic Clenshaw recurrence calculation for Q-BFS."""
    m = len(bs) - 1
    if m < 0:
        return alphas

    prefix = 2 - 4 * usq
    alphas[m] = bs[m]
    if m > 0:
        alphas[m - 1] = bs[m - 1] + prefix * alphas[m]
    for i in range(m - 2, -1, -1):
        alphas[i] = bs[i] + prefix * alphas[i + 1] - alphas[i + 2]
    return alphas


def _qbfs_pass(bs, usq, slope=False):
    """Return the Q-BFS sum S, and dS/d(u^2) with ``slope``, in one downward pass.

    The pass keeps only the last two terms of each recurrence. The terms of
    S have the operations of ``_clenshaw_qbfs_functional`` and of the table
    recurrence ``_clenshaw_qbfs_recurrence``, so S has their values. The
    slope recurrence is the derivative of the value recurrence with respect
    to u^2, as in ``clenshaw_qbfs_der`` with j = 1.

    Args:
        bs: At least one coefficient after ``change_basis_qbfs_to_pn``, as a
            sequence of scalars.
        usq: The squared normalized radius u^2.
        slope: Also return dS/d(u^2).

    Returns:
        S, or the tuple (S, dS/d(u^2)).
    """
    m = len(bs) - 1
    prefix = 2 - 4 * usq
    alpha = bs[m] + usq * 0  # alpha_m, broadcast to the shape of usq
    later = None  # alpha_{n+2}; None for a zero term
    d = d_later = None  # d alpha_{n+1}/d(u^2) and d alpha_{n+2}/d(u^2)
    for n in range(m - 1, -1, -1):
        if slope:
            # alpha_n = bs_n + (2 - 4 u^2) alpha_{n+1} - alpha_{n+2}, so
            # d alpha_n = (2 - 4 u^2) d alpha_{n+1} - d alpha_{n+2} - 4 alpha_{n+1}.
            if d is None:
                new_d = -4 * alpha
            elif d_later is None:
                new_d = prefix * d - 4 * alpha
            else:
                new_d = prefix * d - d_later - 4 * alpha
            d_later, d = d, new_d
        if later is None:
            new = bs[n] + prefix * alpha
        else:
            new = bs[n] + prefix * alpha - later
        later, alpha = alpha, new
    if m == 0:
        s = 2 * alpha
        # A constant sum: dS/d(u^2) is zero, with the shape of usq. Not
        # be.zeros_like, which can make a leaf that requires grad.
        return (s, usq * 0) if slope else s
    s = 2 * (alpha + later)
    if not slope:
        return s
    return s, 2 * d if d_later is None else 2 * (d + d_later)


def clenshaw_qbfs(
    cs: list[float],
    usq: be.array,
    alphas: be.array = None,
    _no_trim: bool = False,
    bs=None,
):
    """Computes the sum of Q-BFS polynomials using Clenshaw's algorithm.

    Trailing exact-zero coefficients are trimmed before evaluation unless
    ``_no_trim`` is set (the caller has already prepared a trimmed sequence).
    A caller that evaluates the same coefficients many times can give their
    change of basis ``bs`` (``change_basis_qbfs_to_pn`` of the trimmed
    ``cs``), so that it is not computed again in each call.
    """
    if not _no_trim:
        cs = _trim_trailing_zeros(cs)
    if bs is None:
        bs = change_basis_qbfs_to_pn(cs, _no_trim=True)
    m = len(bs) - 1
    if m < 0:
        return be.zeros_like(usq) if hasattr(usq, "shape") else 0.0
    if alphas is None:
        return _qbfs_pass(bs, usq)

    if be.get_backend() == "torch":
        s, _, _ = _clenshaw_qbfs_functional(bs, usq)
        alphas_res = _clenshaw_qbfs_recurrence(bs, usq, be.empty_like(alphas))
        alphas[...] = alphas_res
        return s

    alphas = _clenshaw_qbfs_recurrence(bs, usq, alphas)
    return 2 * (alphas[0] + alphas[1]) if m > 0 else 2 * alphas[0]


def _clenshaw_qbfs_functional(bs, usq):
    """Pure-functional Clenshaw that returns (S, alpha0, alpha1)."""
    m = len(bs) - 1
    if m < 0:
        zeros = be.zeros_like(usq)
        return zeros, zeros, zeros

    prefix = 2 - 4 * usq
    b_curr = bs[m] + usq * 0
    b_next = be.zeros_like(b_curr)

    for n in range(m - 1, -1, -1):
        b_new = bs[n] + prefix * b_curr - b_next
        b_next, b_curr = b_curr, b_new

    alpha0, alpha1 = b_curr, b_next
    s = 2 * (alpha0 + alpha1) if m > 0 else 2 * alpha0
    return s, alpha0, alpha1


def clenshaw_qbfs_der(cs, usq, j=1, alphas=None, _no_trim: bool = False):
    """Computes derivatives of Q-BFS polynomials using Clenshaw's method.

    Trailing exact-zero coefficients are trimmed before evaluation unless
    ``_no_trim`` is set. When the derivative order ``j`` exceeds the trimmed
    polynomial degree the higher-order alpha tables are returned as zero.
    """
    if not _no_trim:
        cs = _trim_trailing_zeros(cs)
    if be.get_backend() == "torch":
        return _clenshaw_qbfs_der_functional(cs, usq, j)

    m = len(cs) - 1
    alphas = _initialize_alphas_q(cs, usq, alphas, j=j)
    if m < 0:
        return alphas

    clenshaw_qbfs(cs, usq, alphas=alphas[0])

    prefix = 2 - 4 * usq
    for jj in range(1, j + 1):
        if m - jj < 0:
            continue
        alphas[jj][m - jj] = -4 * jj * alphas[jj - 1][m - jj + 1]
        if m - jj - 1 >= 0:
            alphas[jj][m - jj - 1] = (
                prefix * alphas[jj][m - jj] - 4 * jj * alphas[jj - 1][m - jj]
            )
        for n in range(m - jj - 2, -1, -1):
            alphas[jj][n] = (
                prefix * alphas[jj][n + 1]
                - alphas[jj][n + 2]
                - 4 * jj * alphas[jj - 1][n + 1]
            )
    return alphas


def _clenshaw_qbfs_der_functional(cs, usq, j=1):
    """Pure-functional Clenshaw for Q-BFS derivatives (PyTorch backend)."""
    m = len(cs) - 1
    if m < 0:
        shape = (
            (j + 1, len(cs), *be.shape(usq))
            if hasattr(usq, "shape")
            else (j + 1, len(cs))
        )
        return be.zeros(shape)

    bs = change_basis_qbfs_to_pn(cs, _no_trim=True)
    prefix = 2 - 4 * usq

    # functional implementation of the base case (j=0)
    alphas_j0_list = [be.zeros_like(usq) for _ in range(m + 1)]
    if m >= 0:
        #  first scalar coefficient is broadcast to the full
        # tensor size
        alphas_j0_list[m] = bs[m] + be.zeros_like(usq)
    if m >= 1:
        alphas_j0_list[m - 1] = bs[m - 1] + prefix * alphas_j0_list[m]
    for i in range(m - 2, -1, -1):
        alphas_j0_list[i] = (
            bs[i] + prefix * alphas_j0_list[i + 1] - alphas_j0_list[i + 2]
        )

    all_alphas_tensors = [be.stack(alphas_j0_list)]
    prev_alphas_j_list = alphas_j0_list

    for jj in range(1, j + 1):
        alphas_jj_list = [be.zeros_like(usq) for _ in range(m + 1)]
        if m - jj >= 0:
            alphas_jj_list[m - jj] = -4 * jj * prev_alphas_j_list[m - jj + 1]
        if m - jj - 1 >= 0:
            alphas_jj_list[m - jj - 1] = (
                prefix * alphas_jj_list[m - jj] - 4 * jj * prev_alphas_j_list[m - jj]
            )
        for n in range(m - jj - 2, -1, -1):
            alphas_jj_list[n] = (
                prefix * alphas_jj_list[n + 1]
                - alphas_jj_list[n + 2]
                - 4 * jj * prev_alphas_j_list[n + 1]
            )
        all_alphas_tensors.append(be.stack(alphas_jj_list))
        prev_alphas_j_list = alphas_jj_list

    return be.stack(all_alphas_tensors)


def compute_z_qbfs(
    coefs: list[float], usq: be.array, _no_trim: bool = False
) -> be.array:
    """Sag-only Q-BFS polynomial sum (no derivative table built).

    Equivalent to the first return value of :func:`compute_z_zprime_qbfs`
    but skips the j=1 Clenshaw pass entirely. Use this from ``sag()``
    code paths where the derivative is not needed.

    Args:
        coefs: Q-BFS coefficient sequence (trailing zeros are trimmed).
        usq: Squared normalized radius ``u**2``.
        _no_trim: When True, ``coefs`` is assumed already trimmed.

    Returns:
        be.array: The raw Q-BFS polynomial sum at each ``usq`` sample.
    """
    if not _no_trim:
        coefs = _trim_trailing_zeros(coefs)
    if len(coefs) == 0:
        return be.zeros_like(usq) if hasattr(usq, "shape") else be.array(0.0)
    return clenshaw_qbfs(coefs, usq, _no_trim=True)


def compute_z_zprime_qbfs(
    coefs: list[float],
    u: be.array,
    usq: be.array,
    _no_trim: bool = False,
    bs=None,
) -> tuple[be.array, be.array]:
    """Computes the raw Q-BFS polynomial sum and its derivative.

    Args:
        coefs: Q-BFS coefficient sequence.
        u: The normalized radius. If None, the derivative is taken with
            respect to u^2 instead of u, so the caller needs no u.
        usq: The squared normalized radius u^2.
        _no_trim: When True, ``coefs`` is assumed already trimmed.
        bs: The change of basis of the trimmed ``coefs``, if the caller has
            it (see ``clenshaw_qbfs``).

    Returns:
        tuple: The sum S and dS/du, or dS/d(u^2) if ``u`` is None.
    """
    if not _no_trim:
        coefs = _trim_trailing_zeros(coefs)
    if len(coefs) == 0:
        zeros = be.zeros_like(usq if u is None else u)
        return zeros, zeros
    if bs is None:
        bs = change_basis_qbfs_to_pn(coefs, _no_trim=True)
    s, ds_dusq = _qbfs_pass(bs, usq, slope=True)
    if u is None:
        return s, ds_dusq
    return s, ds_dusq * 2 * u


# q2d polynomials logic


@cache
def _g_q2d_raw(n: int, m: int) -> float:
    """Raw G coefficient for Q2D polynomials."""
    if n == 0:
        num = special.factorial2(2 * m - 1)
        den = 2 ** (m + 1) * special.factorial(m - 1)
        return num / den
    if n > 0 and m == 1:
        t1num = (2 * n**2 - 1) * (n**2 - 1)
        t1den = 8 * (4 * n**2 - 1)
        term1 = -t1num / t1den
        term2 = 1 / 24 * kronecker(n, 1)
        return term1 - term2

    nt1 = 2 * n * (m + n - 1) - m
    nt2 = (n + 1) * (2 * m + 2 * n - 1)
    num = nt1 * nt2
    dt1 = (m + 2 * n - 2) * (m + 2 * n - 1)
    dt2 = (m + 2 * n) * (2 * n + 1)
    den = dt1 * dt2
    term1 = -num / den
    return term1 * gamma_func(n, m)


@cache
def _f_q2d_raw(n: int, m: int) -> float:
    """Raw F coefficient for Q2D polynomials."""
    if n == 0 and m == 1:
        return 0.25
    if n == 0:
        num = m**2 * special.factorial2(2 * m - 3)
        den = 2 ** (m + 1) * special.factorial(m - 1)
        return num / den
    if n > 0 and m == 1:
        t1num = 4 * (n - 1) ** 2 * n**2 + 1
        t1den = 8 * (2 * n - 1) ** 2
        term1 = t1num / t1den
        term2 = 11 / 32 * kronecker(n, 1)
        return term1 + term2

    chi = m + n - 2
    nt1 = 2 * n * chi * (3 - 5 * m + 4 * n * chi)
    nt2 = m**2 * (3 - m + 4 * n * chi)
    num = nt1 + nt2
    dt1 = (m + 2 * n - 3) * (m + 2 * n - 2)
    dt2 = (m + 2 * n - 1) * (2 * n - 1)
    den = dt1 * dt2
    term1 = num / den
    return term1 * gamma_func(n, m)


@cache
def g_q2d(n: int, m: int) -> float:
    """Recurrence coefficient g for Q2D polynomials."""
    return _g_q2d_raw(n, m) / f_q2d(n, m)


@cache
def f_q2d(n: int, m: int) -> float:
    """Recurrence coefficient f for Q2D polynomials."""
    if n == 0:
        return _f_q2d_raw(n=0, m=m) ** 0.5

    return (_f_q2d_raw(n, m) - g_q2d(n - 1, m) ** 2) ** 0.5


def change_basis_q2d_to_pnm(
    cns: list[float], m: int, _no_trim: bool = False
) -> be.array:
    """
    Changes the basis of Q2D coefficients to orthonormal Pnm coefficients.
    """
    if not _no_trim:
        cns = _trim_trailing_zeros(cns)
    m = abs(m)
    n_max = len(cns) - 1
    if n_max < 0:
        return be.array(cns)

    ds_list = [be.array(0.0)] * (n_max + 1)
    ds_list[n_max] = cns[n_max] / f_q2d(n_max, m)

    for n in range(n_max - 1, -1, -1):
        ds_list[n] = (cns[n] - g_q2d(n, m) * ds_list[n + 1]) / f_q2d(n, m)

    return be.stack(ds_list)


_ABC_Q2D_SPECIAL_CASES = {
    (1, 0): (2, -1, 0),
    (1, 1): (-4 / 3, -8 / 3, -11 / 3),
    (1, 2): (9 / 5, -24 / 5, 0),
    (2, 0): (3, -2, 0),
    (3, 0): (5, -4, 0),
}


@cache
def abc_q2d(n: int, m: int) -> tuple[float, float, float]:
    """Recurrence coefficients A, B, C for Q2D Clenshaw algorithm."""
    d = (4 * n**2 - 1) * (m + n - 2) * (m + 2 * n - 3)
    if d == 0:
        d = 1e-99
    term1 = (2 * n - 1) * (m + 2 * n - 2)
    term2 = 4 * n * (m + n - 2) + (m - 3) * (2 * m - 1)
    a = (term1 * term2) / d
    num_b = -2 * (2 * n - 1) * (m + 2 * n - 3) * (m + 2 * n - 2) * (m + 2 * n - 1)
    b = num_b / d
    num_c = n * (2 * n - 3) * (m + 2 * n - 1) * (2 * m + 2 * n - 3)
    c = num_c / d
    return a, b, c


def abc_q2d_clenshaw(n: int, m: int) -> tuple[float, float, float]:
    """Provides A, B, C coefficients for Clenshaw, handling special cases."""
    return _ABC_Q2D_SPECIAL_CASES.get((m, n), abc_q2d(n, m))


def q2d_sum_from_alphas(alphas: be.array, m: int, num_coeffs: int) -> be.array:
    """
    Computes the final sum from the alpha coefficients returned by Clenshaw's
    method, applying the special summation rule for m=1.

    The m==1 correction reads ``alphas[3]``; the read is also guarded by
    the actual alpha-table length, so a caller passing a stale
    ``num_coeffs`` does not over-index.
    """
    s = 0.5 * alphas[0]
    # special case for m=1, as in Forbes' papers
    if m == 1 and num_coeffs - 1 > 2 and be.shape(alphas)[0] > 3:
        s -= 2 / 5 * alphas[3]
    return s


def _get_s_and_s_prime(alphas, m, num_coeffs):
    """Helper to compute S and S' from alpha derivatives for Q2D."""
    s = q2d_sum_from_alphas(alphas[0], m, num_coeffs)
    s_prime = q2d_sum_from_alphas(alphas[1], m, num_coeffs)
    return s, s_prime


def _m_gt0_families(ams, bms, _no_trim: bool):
    """Yield ``(m, a_coef, b_coef)`` of each m>0 order, with the families trimmed.

    Trailing zeros are trimmed independently per family so the m==1 special
    case in q2d_sum_from_alphas reads a correctly sized alpha table and does
    not over index when the user supplied vector ends in zeros. Skipped when
    the caller passes already-prepared families.

    Args:
        ams: Per-m cosine coefficient families (index ``i`` is m == i+1).
        bms: Per-m sine coefficient families, same layout as ``ams``.
        _no_trim: When True, the families are assumed already trimmed.

    Yields:
        tuple: The order m, and the cosine and sine families of that order.
    """
    for m_idx, (a_coef, b_coef) in enumerate(zip(ams, bms, strict=False)):
        if not _no_trim:
            a_coef = _trim_trailing_zeros(a_coef)
            b_coef = _trim_trailing_zeros(b_coef)
        yield m_idx + 1, a_coef, b_coef


def _family_s_and_s_prime(coef, m, usq):
    """Return S and dS/d(u^2) of one trimmed family; (0, 0) if it is empty."""
    if not coef:
        return 0, 0
    alphas = clenshaw_q2d_der(coef, m, usq, j=1, _no_trim=True)
    return _get_s_and_s_prime(alphas, m, len(coef))


def _m_gt0_polar_terms(m, u, t, usq, sums):
    """Return the m-th polar terms of the sum, of dP/du and of dP/dt.

    Args:
        m: The azimuthal order, m >= 1.
        u: The normalized radius.
        t: The azimuth in radians.
        usq: ``u**2``.
        sums: ``(s_a, s_b, s_prime_a, s_prime_b)``, the sums S and
            dS/d(u^2) of the cosine and of the sine family.

    Returns:
        tuple: The polynomial, radial and azimuthal terms.
    """
    s_a, s_b, s_prime_a, s_prime_b = sums
    um = u**m
    cost = be.cos(m * t)
    sint = be.sin(m * t)

    poly_term = um * (cost * s_a + sint * s_b)
    umm1 = u ** (m - 1)
    two_usq = 2 * usq

    aterm = cost * (two_usq * s_prime_a + m * s_a)
    bterm = sint * (two_usq * s_prime_b + m * s_b)
    dr_term = umm1 * (aterm + bterm)
    dt_term = m * um * (-s_a * sint + s_b * cost)
    return poly_term, dr_term, dt_term


def _compute_m_gt0_components(ams, bms, u, t, usq, _no_trim: bool = False):
    """Computes the sum and derivatives for all m>0 components.

    Per-m terms are accumulated incrementally rather than collected into
    lists and ``be.stack``-ed, which avoids allocating a ``(n_modes, *shape)``
    intermediate per accumulator (a measurable kernel-launch/allocation cost
    on CUDA). The running ``a + b`` adds are out-of-place, so the PyTorch
    autograd graph is preserved.
    """
    poly_sum = dr_sum = dt_sum = None

    for m, a_coef, b_coef in _m_gt0_families(ams, bms, _no_trim):
        s_a, s_prime_a = _family_s_and_s_prime(a_coef, m, usq)
        s_b, s_prime_b = _family_s_and_s_prime(b_coef, m, usq)
        poly_term, dr_term, dt_term = _m_gt0_polar_terms(
            m, u, t, usq, (s_a, s_b, s_prime_a, s_prime_b)
        )
        poly_sum = _add(poly_sum, poly_term)
        dr_sum = _add(dr_sum, dr_term)
        dt_sum = _add(dt_sum, dt_term)

    if poly_sum is None:
        zeros = be.zeros_like(u)
        return zeros, zeros, zeros
    return poly_sum, dr_sum, dt_sum


def _harmonic_powers(X, Y, m_max):
    """Compute Re/Im parts of (X + iY)**k for k = 0 .. m_max.

    Iteratively applies the complex-multiplication recurrence

        H_c[k+1] = X * H_c[k] - Y * H_s[k]
        H_s[k+1] = X * H_s[k] + Y * H_c[k]

    Backend-agnostic and singularity-free at the origin (no division
    by ``r``); autograd-safe (purely functional list construction).

    Args:
        X: Normalized x-coordinate (be.array).
        Y: Normalized y-coordinate (be.array).
        m_max: Highest azimuthal order needed (inclusive).

    Returns:
        tuple[list[be.array], list[be.array]]: ``(H_c, H_s)`` each of
            length ``m_max + 1``.
    """
    ones = be.ones_like(X) if hasattr(X, "shape") else be.array(1.0)
    zeros = be.zeros_like(X) if hasattr(X, "shape") else be.array(0.0)
    H_c = [ones]
    H_s = [zeros]
    for _ in range(m_max):
        c_prev, s_prev = H_c[-1], H_s[-1]
        H_c.append(X * c_prev - Y * s_prev)
        H_s.append(X * s_prev + Y * c_prev)
    return H_c, H_s


def _family_basis(coefs, m):
    """Return the change of basis of one trimmed family, as a list of scalars.

    Args:
        coefs: The trimmed coefficients of the family.
        m: The azimuthal order: 0 for the Q-BFS basis of the m = 0 terms.

    Returns:
        list: The coefficients of the Clenshaw sum, ``change_basis_qbfs_to_pn``
        for m = 0 and ``change_basis_q2d_to_pnm`` otherwise.
    """
    if m == 0:
        return list(change_basis_qbfs_to_pn(coefs, _no_trim=True))
    return list(change_basis_q2d_to_pnm(coefs, m, _no_trim=True))


def _q2d_m0_envelope(X, Y, usq, cm0, _no_trim: bool = False, slopes=True, bs=None):
    """Evaluate the m==0 envelope term and its Cartesian derivatives.

    Computes ``P_m0 = u**2 * (1 - u**2) * S_cm0(u**2)`` (the Qbfs-style
    radial envelope) with one pass of ``_qbfs_pass`` for S and dS/du**2,
    applying the chain rule from ``u**2`` back to ``X``/``Y``.

    Args:
        X: Normalized x-coordinate (be.array).
        Y: Normalized y-coordinate (be.array).
        usq: ``X**2 + Y**2``.
        cm0: The m = 0 coefficients.
        _no_trim: When True, ``cm0`` is assumed already trimmed.
        slopes: When False, return only ``P_m0``.
        bs: The change of basis of the trimmed ``cm0``, if the caller has it.

    Returns:
        tuple: ``(P_m0, dP_m0_dX, dP_m0_dY)``, or ``P_m0`` without ``slopes``.
    """
    if not _no_trim:
        cm0 = _trim_trailing_zeros(cm0)
    if not cm0:
        zeros = be.zeros_like(usq)
        return (zeros, zeros, zeros) if slopes else zeros
    if bs is None:
        bs = _family_basis(cm0, 0)
    env = usq * (1 - usq)
    if not slopes:
        return env * _qbfs_pass(bs, usq)
    s_cm0, dsdu2_cm0 = _qbfs_pass(bs, usq, slope=True)
    P_m0 = env * s_cm0
    # d/dX [ u^2(1-u^2) * S ] = 2X * [ (1 - 2u^2) S + u^2(1-u^2) dS/du^2 ]
    radial_chain = (1 - 2 * usq) * s_cm0 + env * dsdu2_cm0
    dP_m0_dX = 2 * X * radial_chain
    dP_m0_dY = 2 * Y * radial_chain

    return P_m0, dP_m0_dX, dP_m0_dY


def _add(total, term):
    """Return ``total + term``; None stands for a zero that was not computed."""
    if total is None:
        return term
    if term is None:
        return total
    return total + term


def _harmonic_derivatives(m, s, h, h_other, cosine):
    """Return the terms of dP/dX and dP/dY of one family of order m, or None.

    d/dX Re(X + iY)**m = m Re(X + iY)**(m-1), d/dY Re(X + iY)**m =
    -m Im(X + iY)**(m-1), d/dX Im(X + iY)**m = m Im(X + iY)**(m-1) and
    d/dY Im(X + iY)**m = m Re(X + iY)**(m-1).

    Args:
        m: The azimuthal order, m >= 1.
        s: The radial sum S of the family.
        h: The powers of the family: Re for a cosine, Im for a sine family.
        h_other: The powers of the other kind.
        cosine: True for a cosine family.

    Returns:
        tuple: The terms of dP/dX and of dP/dY. For m = 1 (powers of order 0
        are 1 and 0) one of them is None, as the family has no such term.
    """
    if m == 1:
        return (s, None) if cosine else (None, s)
    other = m * (h_other[m - 1] * s)
    return m * (h[m - 1] * s), -other if cosine else other


def _q2d_mth_term(X, Y, usq, m, a_coef, b_coef, H_c, H_s, slopes=True, bases=None):
    """Evaluate one m>=1 harmonic term and its Cartesian derivatives.

    Combines the per-m radial Clenshaw sums (``S_a``, ``S_b`` and their
    ``du**2`` derivatives) with the harmonic powers ``H_c[m]``/``H_s[m]``
    via the product/chain rule. An empty family adds nothing and is not
    evaluated.

    Args:
        X: Normalized x-coordinate (be.array).
        Y: Normalized y-coordinate (be.array).
        usq: ``X**2 + Y**2``.
        m: The azimuthal order, m >= 1.
        a_coef: The trimmed cosine coefficients of order m.
        b_coef: The trimmed sine coefficients of order m.
        H_c: The real parts of (X + iY)**k for k <= m (``_powers``).
        H_s: The imaginary parts of (X + iY)**k for k <= m.
        slopes: When False, return only ``P_term``.
        bases: The changes of basis of ``a_coef`` and ``b_coef`` (None for
            a family without them).

    Returns:
        tuple: ``(P_term, dPx_term, dPy_term)``, or ``P_term`` without
        ``slopes``.
    """
    P_term = dPx_term = dPy_term = radial = None
    cos_basis, sin_basis = bases or (None, None)
    for coef, basis, h, h_other, cosine in (
        (a_coef, cos_basis, H_c, H_s, True),
        (b_coef, sin_basis, H_s, H_c, False),
    ):
        if not coef:
            continue
        if basis is None:
            basis = _family_basis(coef, m)
        if not slopes:
            P_term = _add(P_term, h[m] * _q2d_pass(basis, m, usq))
            continue
        s, dsdu2 = _q2d_pass(basis, m, usq, slope=True)
        P_term = _add(P_term, h[m] * s)
        radial = _add(radial, h[m] * dsdu2)
        d_x, d_y = _harmonic_derivatives(m, s, h, h_other, cosine)
        dPx_term = _add(dPx_term, d_x)
        dPy_term = _add(dPy_term, d_y)
    if not slopes:
        return P_term
    # d/dX of a function of u**2 is 2X d/du**2.
    dPx_term = _add(dPx_term, 2 * X * radial)
    dPy_term = _add(dPy_term, 2 * Y * radial)
    return P_term, dPx_term, dPy_term


def _powers(X, Y, m_max):
    """Return the real and imaginary parts of (X + iY)**k for k <= m_max.

    The values of ``_harmonic_powers``, but the powers 0 and 1 are the
    numbers 1 and 0 and the arrays X and Y themselves, so that they cost
    no operations.

    Args:
        X: Normalized x-coordinate (be.array).
        Y: Normalized y-coordinate (be.array).
        m_max: Highest azimuthal order needed (inclusive), at least 1.

    Returns:
        tuple[list, list]: ``(H_c, H_s)``.
    """
    H_c, H_s = [1.0, X], [0.0, Y]
    for _ in range(1, m_max):
        c_prev, s_prev = H_c[-1], H_s[-1]
        H_c.append(X * c_prev - Y * s_prev)
        H_s.append(X * s_prev + Y * c_prev)
    return H_c, H_s


def _m_gt0_orders(ams, bms, m_max, _no_trim, bases):
    """Yield ``(m, a_coef, b_coef, family_bases)`` of each non-empty order m.

    Args:
        ams: Per-m cosine coefficient families (index ``i`` is m == i+1).
        bms: Per-m sine coefficient families, same layout as ``ams``.
        m_max: The number of orders, ``max(len(ams), len(bms))``.
        _no_trim: When True, the families are assumed already trimmed.
        bases: The changes of basis of the cosine and of the sine families
            (layout of ``ams`` and ``bms``), or None.

    Yields:
        tuple: The order m, its cosine and sine families, and their changes
        of basis (None for a family without one).
    """
    for m_idx in range(m_max):
        a_coef = ams[m_idx] if m_idx < len(ams) else []
        b_coef = bms[m_idx] if m_idx < len(bms) else []
        if not _no_trim:
            a_coef = _trim_trailing_zeros(a_coef)
            b_coef = _trim_trailing_zeros(b_coef)
        if not a_coef and not b_coef:
            continue
        family_bases = None
        if bases is not None:
            family_bases = tuple(
                group[m_idx] if m_idx < len(group) else None for group in bases
            )
        yield m_idx + 1, a_coef, b_coef, family_bases


def _q2d_mgt0_sum(X, Y, usq, ams, bms, _no_trim: bool = False, slopes=True, bases=None):
    """Sum the m>=1 harmonic terms and their Cartesian derivatives.

    Accumulates each m's contribution incrementally to avoid building
    three term lists and the corresponding ``be.stack``/``be.sum``
    intermediates (heavy allocation on CUDA float32 for dense freeforms).
    Out-of-place adds keep the autograd graph intact.

    Args:
        X: Normalized x-coordinate (be.array).
        Y: Normalized y-coordinate (be.array).
        usq: ``X**2 + Y**2``.
        ams: Per-m cosine coefficient families (index ``i`` is m == i+1).
        bms: Per-m sine coefficient families, same layout as ``ams``.
        _no_trim: When True, the families are assumed already trimmed.
        slopes: When False, return only ``P_mgt0``.
        bases: The changes of basis of the cosine and of the sine families,
            two lists with the layout of ``ams`` and ``bms``, if the caller
            has them.

    Returns:
        tuple: ``(P_mgt0, dPx_mgt0, dPy_mgt0)``, or ``P_mgt0`` without
        ``slopes``.
    """
    m_max = max(len(ams), len(bms))
    P_mgt0 = dPx_mgt0 = dPy_mgt0 = None
    if m_max:
        H_c, H_s = _powers(X, Y, m_max)
        for m, a_coef, b_coef, family_bases in _m_gt0_orders(
            ams, bms, m_max, _no_trim, bases
        ):
            terms = _q2d_mth_term(
                X, Y, usq, m, a_coef, b_coef, H_c, H_s, slopes, family_bases
            )
            if not slopes:
                terms = (terms, None, None)
            P_mgt0 = _add(P_mgt0, terms[0])
            dPx_mgt0 = _add(dPx_mgt0, terms[1])
            dPy_mgt0 = _add(dPy_mgt0, terms[2])

    if P_mgt0 is None:
        zeros = be.zeros_like(usq)
        return (zeros, zeros, zeros) if slopes else zeros
    if not slopes:
        return P_mgt0
    # Each family has a radial slope term, so the slopes are not None here.
    return P_mgt0, dPx_mgt0, dPy_mgt0


def _q2d_cartesian_eval(
    X, Y, cm0, ams, bms, _no_trim: bool = False, slopes=True, bases=None, usq=None
):
    """Evaluate the Q2D polynomial sum P(X, Y) and its Cartesian derivatives.

    P is the dimensionless polynomial part of the Forbes Q2D departure,

        P(X, Y) = u**2 * (1 - u**2) * S_cm0(u**2)
                + sum_{m>=1} [ Re((X + iY)**m) * S_a_m(u**2)
                             + Im((X + iY)**m) * S_b_m(u**2) ],

    with ``u**2 = X**2 + Y**2``. Derivatives are computed in normalized
    Cartesian coordinates via harmonic powers, so the result is regular
    at ``X = Y = 0`` (no polar ``1/r`` artifact). The caller is
    responsible for applying the conic-correction factor, the base-sag
    derivative, and the chain rule from ``X = x / R_n`` to physical
    coordinates.

    Args:
        X: Normalized x-coordinate (be.array).
        Y: Normalized y-coordinate (be.array).
        cm0: m=0 (Qbfs-style) coefficient sequence; trimmed internally.
        ams: Per-m cosine coefficient families (index ``i`` is m == i+1).
        bms: Per-m sine coefficient families, same layout as ``ams``.
        _no_trim: When True, the families are assumed already trimmed.
        slopes: When False, only P is computed and returned.
        bases: The changes of basis of the trimmed families, if the caller
            evaluates them many times: ``(bs_cm0, bases_cos, bases_sin)``,
            with the layout of ``cm0``, ``ams`` and ``bms`` and None for an
            empty family. Else each call computes them.
        usq: ``X**2 + Y**2``, if the caller has it.

    Returns:
        tuple: ``(P, dP_dX, dP_dY)`` as be.arrays, broadcast to
            ``X`` / ``Y`` shape; P alone without ``slopes``.
    """
    if usq is None:
        usq = X * X + Y * Y
    bs_cm0, bases_mgt0 = (None, None) if bases is None else (bases[0], bases[1:])

    m0 = _q2d_m0_envelope(X, Y, usq, cm0, _no_trim=_no_trim, slopes=slopes, bs=bs_cm0)

    m_max = max(len(ams), len(bms))
    if m_max == 0:
        return m0

    mgt0 = _q2d_mgt0_sum(
        X, Y, usq, ams, bms, _no_trim=_no_trim, slopes=slopes, bases=bases_mgt0
    )
    if not slopes:
        return m0 + mgt0
    return m0[0] + mgt0[0], m0[1] + mgt0[1], m0[2] + mgt0[2]


def _vertex_curvature(nms, coefs):
    """Return d2P/dY2 at the vertex of the Q2D polynomial sum P(X, Y).

    The terms of second order of P (see :func:`_q2d_cartesian_eval`) are
    u**2 S(0) of the m = 0 family and (X**2 - Y**2) S(0) of the m = 2 cosines.
    The conic correction factor of the sag is 1 at the vertex.

    Args:
        nms: The (n, m) order of each coefficient, with m < 0 for a sine.
        coefs: The coefficients.

    Returns:
        float or be.ndarray: The curvature in normalized coordinates.
    """
    cm0, ams, _ = q2d_nm_coeffs_to_ams_bms(nms, coefs)
    vertex = be.array([0.0])
    half = clenshaw_qbfs(cm0, vertex, _no_trim=True)[0] if cm0 else 0.0
    cos2 = ams[1] if len(ams) > 1 else []
    if cos2:
        alphas = clenshaw_q2d(cos2, 2, vertex, _no_trim=True)
        half = half - q2d_sum_from_alphas(alphas, 2, len(cos2))[0]
    return 2 * half


def _compute_m_gt0_sag_only(ams, bms, u, t, usq, _no_trim: bool = False):
    """Sag-only counterpart of :func:`_compute_m_gt0_components`.

    Skips the derivative Clenshaw pass and the radial / azimuthal
    derivative accumulators; only the m>0 polynomial sum is returned.
    Terms are accumulated incrementally (see
    :func:`_compute_m_gt0_components`).
    """
    poly_sum = None
    for m, a_coef, b_coef in _m_gt0_families(ams, bms, _no_trim):
        s_a, s_b = 0, 0
        if a_coef:
            alphas_a = clenshaw_q2d(a_coef, m, usq, _no_trim=True)
            s_a = q2d_sum_from_alphas(alphas_a, m, len(a_coef))
        if b_coef:
            alphas_b = clenshaw_q2d(b_coef, m, usq, _no_trim=True)
            s_b = q2d_sum_from_alphas(alphas_b, m, len(b_coef))

        um = u**m
        cost = be.cos(m * t)
        sint = be.sin(m * t)
        poly_term = um * (cost * s_a + sint * s_b)
        poly_sum = _add(poly_sum, poly_term)

    return poly_sum if poly_sum is not None else be.zeros_like(u)


def compute_z_q2d(cm0, ams, bms, u, t, _no_trim: bool = False):
    """Sag-only Q2D polynomial sum (no derivative table built).

    Returns the pair ``(poly_sum_m0, poly_sum_m_gt0)`` — the same first
    and third entries as :func:`compute_z_zprime_q2d` would return, but
    without the j=1 Clenshaw pass over each per-m family. Use this from
    ``sag()`` code paths where the derivative is not needed.

    Args:
        cm0: m==0 Qbfs-style coefficient sequence.
        ams: Per-m cosine coefficient families (index ``i`` is m == i+1).
        bms: Per-m sine coefficient families, same layout as ``ams``.
        u: Normalized radius.
        t: Azimuth in radians.

    Returns:
        tuple: ``(poly_sum_m0, poly_sum_m_gt0)``.
    """
    usq = u * u
    zeros = be.zeros_like(u)

    if not _no_trim:
        cm0 = _trim_trailing_zeros(cm0)
    poly_sum_m0 = zeros if not cm0 else compute_z_qbfs(cm0, usq, _no_trim=True)
    poly_sum_m_gt0 = _compute_m_gt0_sag_only(ams, bms, u, t, usq, _no_trim=_no_trim)
    return poly_sum_m0, poly_sum_m_gt0


def compute_z_zprime_q2d(cm0, ams, bms, u, t, _no_trim: bool = False):
    """Computes the polynomial sum components for a Q2D surface."""
    usq = u * u
    zeros = be.zeros_like(u)

    if not _no_trim:
        cm0 = _trim_trailing_zeros(cm0)
    poly_sum_m0, d_poly_sum_m0_du = zeros, zeros
    if cm0:
        poly_sum_m0, d_poly_sum_m0_du = compute_z_zprime_qbfs(
            cm0, u, usq, _no_trim=True
        )

    poly_sum_m_gt0, dr_m_gt0, dt_m_gt0 = _compute_m_gt0_components(
        ams, bms, u, t, usq, _no_trim=_no_trim
    )

    return poly_sum_m0, d_poly_sum_m0_du, poly_sum_m_gt0, dr_m_gt0, dt_m_gt0


def q2d_nm_coeffs_to_ams_bms(nms: list[tuple[int, int]], coefs: list[float]):
    """Converts a list of (n, m) indexed coefficients to grouped a_m and b_m lists."""
    cms = []
    ac = defaultdict(list)
    bc = defaultdict(list)

    for (n, m), c in zip(nms, coefs, strict=False):
        if m == 0:
            if n >= len(cms):
                cms.extend([0.0] * (n - len(cms) + 1))
            cms[n] = c
            continue

        target_dict = ac if m > 0 else bc
        m_abs = abs(m)
        if n >= len(target_dict[m_abs]):
            target_dict[m_abs].extend([0.0] * (n - len(target_dict[m_abs]) + 1))
        target_dict[m_abs][n] = c

    max_m = 0
    if ac:
        max_m = max(max_m, max(ac.keys()))
    if bc:
        max_m = max(max_m, max(bc.keys()))

    ams_ret = [ac.get(i, []) for i in range(1, max_m + 1)]
    bms_ret = [bc.get(i, []) for i in range(1, max_m + 1)]

    return cms, ams_ret, bms_ret


def _recurrence_term(head, factor, x, c, y):
    """Return ``head + factor * x - c * y``, without a term whose factor is None.

    Args:
        head: The first term.
        factor: The factor of ``x``.
        x: The first recurrence term, or None for a zero.
        c: The factor of ``y``.
        y: The second recurrence term, or None for a zero.

    Returns:
        The sum, in this order of operations.
    """
    total = head if x is None else head + factor * x
    return total if y is None else total - c * y


def _special_rule(value, third, apply: bool):
    """Return ``value - 2/5 * third`` if ``apply`` (the rule of m = 1), else value."""
    return value - 2 / 5 * third if apply else value


def _q2d_pass(ds, m, usq, slope=False):
    """Return the Q-2D sum S of order m, and dS/d(u^2) with ``slope``, in one pass.

    The pass keeps only the last two terms of each recurrence, and the terms
    of order 3 for the rule of m = 1 in ``q2d_sum_from_alphas``. The terms
    of S have the operations of ``_clenshaw_q2d_functional``. The slope
    recurrence is the derivative of the value recurrence with respect to
    u^2, as in ``clenshaw_q2d_der`` with j = 1.

    Args:
        ds: At least one coefficient after ``change_basis_q2d_to_pnm``, as a
            sequence of scalars.
        m: The azimuthal order, m >= 1.
        usq: The squared normalized radius u^2.
        slope: Also return dS/d(u^2).

    Returns:
        S, or the tuple (S, dS/d(u^2)).
    """
    n_max = len(ds) - 1
    alpha = ds[n_max] + usq * 0  # alpha_n_max, broadcast to the shape of usq
    later = None  # alpha_{n+2}; None for a zero term
    d = d_later = None  # d alpha_{n+1}/d(u^2) and d alpha_{n+2}/d(u^2)
    third = third_slope = None  # alpha_3 and d alpha_3/d(u^2)
    if n_max == 3:
        third = alpha
    for n in range(n_max - 1, -1, -1):
        a, b, _ = abc_q2d_clenshaw(n, m)
        factor = a + b * usq
        c = abc_q2d_clenshaw(n + 1, m)[2] if later is not None else None
        if slope:
            # alpha_n = ds_n + (a + b u^2) alpha_{n+1} - c alpha_{n+2}, so
            # d alpha_n = b alpha_{n+1} + (a + b u^2) d alpha_{n+1}
            #             - c d alpha_{n+2}.
            d_later, d = d, _recurrence_term(b * alpha, factor, d, c, d_later)
        later, alpha = alpha, _recurrence_term(ds[n], factor, alpha, c, later)
        if n == 3:
            third, third_slope = alpha, d
    # The sum of q2d_sum_from_alphas, with its rule for m = 1.
    special = m == 1 and n_max > 2
    s = _special_rule(0.5 * alpha, third, special)
    if not slope:
        return s
    if d is None:
        return s, usq * 0  # a constant sum, see _qbfs_pass
    special_slope = special and third_slope is not None
    return s, _special_rule(0.5 * d, third_slope, special_slope)


def clenshaw_q2d(cns, m, usq, alphas=None, _no_trim: bool = False):
    """Evaluates the Q2D Clenshaw alpha table for azimuthal order ``m``."""
    if not _no_trim:
        cns = _trim_trailing_zeros(cns)
    if be.get_backend() == "torch":
        ds = change_basis_q2d_to_pnm(cns, m, _no_trim=True)
        all_alphas_list = _clenshaw_q2d_functional(ds, m, usq)

        if not all_alphas_list:
            return _initialize_alphas_q(cns, usq, alphas)

        result_tensor = be.stack(all_alphas_list)
        if alphas is not None:
            alphas[...] = result_tensor
            return alphas
        return result_tensor

    ds = change_basis_q2d_to_pnm(cns, m, _no_trim=True)
    alphas = _initialize_alphas_q(ds, usq, alphas)
    n_max = len(ds) - 1
    if n_max < 0:
        return alphas

    alphas[n_max] = ds[n_max]
    if n_max > 0:
        a, b, _ = abc_q2d_clenshaw(n_max - 1, m)
        alphas[n_max - 1] = ds[n_max - 1] + (a + b * usq) * alphas[n_max]

    for n in range(n_max - 2, -1, -1):
        a, b, _ = abc_q2d_clenshaw(n, m)
        _, _, c = abc_q2d_clenshaw(n + 1, m)
        alphas[n] = ds[n] + (a + b * usq) * alphas[n + 1] - c * alphas[n + 2]
    return alphas


def _clenshaw_q2d_functional(ds, m, usq):
    """Pure-functional Clenshaw for Q2D polynomials."""
    n_max = len(ds) - 1
    if n_max < 0:
        return []

    all_alphas = [be.zeros_like(usq) for _ in range(n_max + 1)]
    if n_max >= 0:
        all_alphas[n_max] = ds[n_max] + usq * 0
    if n_max >= 1:
        a, b, _ = abc_q2d_clenshaw(n_max - 1, m)
        all_alphas[n_max - 1] = ds[n_max - 1] + (a + b * usq) * all_alphas[n_max]
    for n in range(n_max - 2, -1, -1):
        a, b, _ = abc_q2d_clenshaw(n, m)
        _, _, c = abc_q2d_clenshaw(n + 1, m)
        all_alphas[n] = (
            ds[n] + (a + b * usq) * all_alphas[n + 1] - c * all_alphas[n + 2]
        )
    return all_alphas


def clenshaw_q2d_der(cns, m, usq, j=1, alphas=None, _no_trim: bool = False):
    """Computes derivatives of Q-2D polynomials using Clenshaw's method."""
    if not _no_trim:
        cns = _trim_trailing_zeros(cns)
    if be.get_backend() == "torch":
        return _clenshaw_q2d_der_functional(cns, m, usq, j)

    n_max = len(cns) - 1
    alphas = _initialize_alphas_q(cns, usq, alphas, j=j)
    if n_max < 0:
        return alphas

    clenshaw_q2d(cns, m, usq, alphas[0])
    for jj in range(1, j + 1):
        if n_max - jj < 0:
            continue
        _, b, _ = abc_q2d_clenshaw(n_max - jj, m)
        alphas[jj][n_max - jj] = jj * b * alphas[jj - 1][n_max - jj + 1]
        for n in range(n_max - jj - 1, -1, -1):
            a, b, _ = abc_q2d_clenshaw(n, m)
            _, _, c = abc_q2d_clenshaw(n + 1, m)
            alphas[jj][n] = (
                jj * b * alphas[jj - 1][n + 1]
                + (a + b * usq) * alphas[jj][n + 1]
                - c * alphas[jj][n + 2]
            )
    return alphas


def _clenshaw_q2d_der_functional(cns, m, usq, j=1):
    """Pure-functional Clenshaw for Q-2D derivatives (PyTorch backend)."""
    n_max = len(cns) - 1
    if n_max < 0:
        shape = (
            (j + 1, len(cns), *be.shape(usq))
            if hasattr(usq, "shape")
            else (j + 1, len(cns))
        )
        return be.zeros(shape)

    ds = change_basis_q2d_to_pnm(cns, m, _no_trim=True)
    alphas_j0_list = _clenshaw_q2d_functional(ds, m, usq)
    all_alphas_tensors = [be.stack(alphas_j0_list)]
    prev_alphas_j_list = alphas_j0_list

    for jj in range(1, j + 1):
        alphas_jj_list = [be.zeros_like(usq) for _ in range(n_max + 1)]
        if n_max - jj >= 0:
            _, b, _ = abc_q2d_clenshaw(n_max - jj, m)
            alphas_jj_list[n_max - jj] = jj * b * prev_alphas_j_list[n_max - jj + 1]
            for n in range(n_max - jj - 1, -1, -1):
                a, b, _ = abc_q2d_clenshaw(n, m)
                _, _, c = abc_q2d_clenshaw(n + 1, m)
                alphas_jj_list[n] = (
                    jj * b * prev_alphas_j_list[n + 1]
                    + (a + b * usq) * alphas_jj_list[n + 1]
                    - c * alphas_jj_list[n + 2]
                )
        all_alphas_tensors.append(be.stack(alphas_jj_list))
        prev_alphas_j_list = alphas_jj_list
    return be.stack(all_alphas_tensors)
