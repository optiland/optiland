"""Thin film optics core functions.

This provides core functions for thin film optics calculations using the
transfer matrix method (TMM).

Corentin Nannini, 2025
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import optiland.backend as be

if TYPE_CHECKING:
    from optiland.materials import BaseMaterial
    from optiland.thin_film import ThinFilmStack

Array: TypeAlias = Any  # be.ndarray
PolSP = Literal["s", "p"]


def _complex_index(material: BaseMaterial, wavelength_um: float | Array) -> Array:
    if be.get_backend() == "torch" and hasattr(wavelength_um, "detach"):
        # Avoid material cache-key conversion that may require tensor->numpy bridge.
        n = material._calculate_n(wavelength_um)
        k = material._calculate_k(wavelength_um)
    else:
        n = material.n(wavelength_um)
        k = material.k(wavelength_um)
    n = be.atleast_1d(n)
    k = be.atleast_1d(k)
    return be.to_complex(n) + 1j * be.to_complex(k)


def _incident_index(material: BaseMaterial, wavelength_um: float | Array) -> Array:
    """Index of the incident medium, its absorption left out."""
    return be.to_complex(be.real(_complex_index(material, wavelength_um)))


def _snell_cos(n0, theta0, n):
    """Transmitted angle cosine with forward-branch selection.

    Calculation follows 'Thin-Film Optical Filters, Fifth Edition, Macleod,
    Hugh Angus CRC Press, Ch2.6.

    Args:
        n0 (complex): Incident medium complex refractive index.
        theta0 (float): Angle of incidence in radians.
        n (complex): Medium complex refractive index.

    Returns:
        complex: Transmitted angle cosine.
    """
    nr = n.real
    k = n.imag
    root = be.sqrt(nr**2 - k**2 - (n0 * be.sin(theta0)) ** 2 - 2j * nr * k)
    # In the n - ik convention a wave decays along +z when Im(root) <= 0. For an
    # evanescent wave in a lossless medium the radicand is a negative real
    # number, and the principal root +i|root| is the wave that grows.
    root = be.where(be.imag(root) > be.real(root), -root, root)
    return root / n


def _admittance(n: complex, cos_t: complex, pol: PolSP):
    """Admittance η = sqrt(ε/μ) * n * cos(θ) for s and p polarizations.

    Calculation follows 'Thin-Film Optical Filters, Fifth Edition, Macleod,
    Hugh Angus CRC Press, Ch2.6.

    Args:
        n (complex): Medium complex refractive index.
        cos_t (complex): Cosine of the angle of propagation in the medium.
        pol (PolSP): Polarization state ('s' or 'p').

    Returns:
        complex: Optical admittance.
    """
    sqrt_eps_mu = 0.002654418729832701370374020517935  # S
    eta_s = sqrt_eps_mu * n * cos_t

    if pol == "s":
        return eta_s
    elif pol == "p":
        eta_p = sqrt_eps_mu**2 * (n.real - 1j * n.imag) ** 2 / eta_s
        return eta_p
    else:
        raise ValueError("Invalid polarization state")


def _tmm_coh(stack: ThinFilmStack, wavelength_um, theta0_rad, pol: PolSP):
    """Compute the reflection and transmission coefficients for a thin film stack.

    Calculation is vectorized over wavelength and angle of incidence.
    Based on Abelès Matrix.

    Ref:
        - Chap 13. Polarized Light and Optical Systems, Russell
          A. Chipman, Wai-Sze Tiffany Lam, and Garam Young.
        - F. Abelès, Researches sur la propagation des ondes électromagnétiques
          sinusoïdales dans les milieus stratifies. Applications aux couches
          minces, Ann. Phys. Paris, 12ième Series 5 (1950): 596–640.
        - Chap 2. Thin-Film Optical Filters, Fifth Edition, Macleod, Hugh Angus
          CRC Press.

    Args:
        stack (ThinFilmStack): The thin film stack to compute.
        wavelength_um (float | Array): Wavelength(s) in microns.
        theta0_rad (float | Array): Angle(s) of incidence in radians.
        pol (PolSP): Polarization state ('s' or 'p').

    Returns:
        tuple[Array, Array, Array, Array, Array]: (r, t, R, T, A) where:
            r: Complex reflection coefficient.
            t: Complex transmission coefficient.
            R: Reflectance.
            T: Transmittance.
            A: Absorptance.
    """
    # the incident medium is taken as lossless (real n), as in JonesFresnel:
    # with its k, the angle of incidence would be complex, and beyond the
    # critical angle R < 1 at total internal reflection
    n0 = _incident_index(stack.incident_material, wavelength_um)
    ns = _complex_index(stack.substrate_material, wavelength_um)
    cos0 = _snell_cos(n0, theta0_rad, n0)
    coss = _snell_cos(n0, theta0_rad, ns)
    eta0 = _admittance(n0, cos0, pol)
    etas = _admittance(ns, coss, pol)

    # Id initial matrix
    A = be.to_complex(be.ones_like(eta0))
    B = be.to_complex(be.zeros_like(eta0))
    C = be.to_complex(be.zeros_like(eta0))
    D = be.to_complex(be.ones_like(eta0))

    for layer in stack.layers:
        n_l = layer.n_complex(wavelength_um)
        cos_l = _snell_cos(n0, theta0_rad, n_l)
        eta_l = _admittance(n_l, cos_l, pol)
        delta = layer.phase_thickness(wavelength_um, cos_l, n_l)
        c = be.cos(delta)
        s = be.sin(delta)
        i = 1j
        mA = c
        mB = i * (s / eta_l)
        mC = i * (eta_l * s)
        mD = c
        A, B, C, D = A * mA + B * mC, A * mB + B * mD, C * mA + D * mC, C * mB + D * mD

    denom = eta0 * (A + etas * B) + C + etas * D
    denom = be.where(be.abs(denom) == 0, 1e-30 + 0j, denom)

    # the admittances above follow Macleod's n - ik convention; conjugating
    # r and t alike returns both to Optiland's n + ik convention. The
    # conjugate is formed from the real and imaginary parts because torch's
    # conj is a lazy view that cannot be converted to NumPy.
    r = (eta0 * A + eta0 * etas * B - C - etas * D) / denom
    t = (2 * eta0) / denom
    r = be.real(r) - 1j * be.imag(r)
    t = be.real(t) - 1j * be.imag(t)

    R = (r * be.conj(r)).real
    T = (t * be.conj(t)).real * etas.real / eta0.real
    abso = 1 - R - T
    # Absorption can also be obtained with :
    # abso = (1 - R) * (1 - etas.real / ((A + etas * B) * (C + etas * D).conj()).real)
    return r, t, R, T, abso
