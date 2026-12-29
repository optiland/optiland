"""Third-Order Aberrations

Computes third-order (Seidel) wavefront aberration terms.

Kramer Harrison, 2026
"""

from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland._epoch import epoch_memo
from optiland.aberrations._ignored_terms import (
    is_even_asphere,
    is_ideal_lens,
    warn_ignored_terms,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland._types import BEArray
    from optiland.optic.context import OpticDataContext


def _quartic_coefficient(geometry: Any) -> float:
    """The r^4 coefficient of an even asphere's sag beyond that of the conic of the
    same constant K at its paraxial curvature (0 for other geometries).

    An r^2 term A2 moves the paraxial curvature from c to c' = c + 2 A2, so besides
    A4 the base conic gives (1 + K) (c^3 - c'^3) / 8.
    """
    if not is_even_asphere(geometry):
        return 0.0
    coefficients = geometry.coefficients
    quartic = coefficients[1] if len(coefficients) > 1 else 0.0
    base_curvature = 1 / geometry.radius
    paraxial_curvature = 1 / geometry.paraxial_radius
    return quartic + (1 + geometry.k) * (base_curvature**3 - paraxial_curvature**3) / 8


def _zero_for_ideal_lens(term: Callable) -> Callable:
    """Make a Seidel term 0 at an ideal lens (a ``paraxial`` surface).

    An ideal lens changes the tangent of a ray's angle in proportion to the ray's
    height, so it has no monochromatic aberrations. The terms are for a surface that
    refracts or reflects, and would treat it as a flat one that bends the chief ray.
    """

    # The name is the key of the stored terms (see _compute_over_surfaces).
    @wraps(term)
    def wrapper(self: ThirdOrderAberrations, k: int) -> BEArray:
        if is_ideal_lens(self._optic.surfaces[k]):
            return be.zeros_like(self._ya[k])
        return term(self, k)

    return wrapper


class ThirdOrderAberrations:
    """Third-order (Seidel) wavefront aberration coefficients.

    Args:
        optic: Any object satisfying the OpticDataContext Protocol.
    """

    def __init__(self, optic: OpticDataContext) -> None:
        self._optic = optic

    def third_order(self) -> tuple[BEArray, ...]:
        """Compute all third-order aberrations and first-order color terms.

        Returns:
            A tuple of arrays: TSC, SC, CC, TCC, TAC, AC, TPC, PC, DC,
            TAchC, LchC, TchC, S.
        """
        self._precalculations(check_shapes=True)
        TSC = self._compute_over_surfaces(self._TSC_term)
        CC = self._compute_over_surfaces(self._CC_term)
        TAC = self._compute_over_surfaces(self._TAC_term)
        TPC = self._compute_over_surfaces(self._TPC_term)
        DC = self._compute_over_surfaces(self._DC_term)
        TAchC = self._compute_over_surfaces(self._TAchC_term)
        TchC = self._compute_over_surfaces(self._TchC_term)

        SC = -TSC / self._ua[-1]
        AC = -TAC / self._ua[-1]
        PC = -TPC / self._ua[-1]
        LchC = -TAchC / self._ua[-1]

        S = self._sum_seidels(TSC, CC, TAC, TPC, DC)
        TCC = CC * 3

        return (
            TSC.flatten(),
            SC.flatten(),
            CC.flatten(),
            TCC.flatten(),
            TAC.flatten(),
            AC.flatten(),
            TPC.flatten(),
            PC.flatten(),
            DC.flatten(),
            TAchC.flatten(),
            LchC.flatten(),
            TchC.flatten(),
            S,
        )

    def TSC(self) -> BEArray:
        """Compute third-order transverse spherical aberration."""
        self._precalculations(check_shapes=True)
        return self._compute_over_surfaces(self._TSC_term).flatten()

    def SC(self) -> BEArray:
        """Compute third-order longitudinal spherical aberration."""
        self._precalculations(check_shapes=True)
        TSC = self._compute_over_surfaces(self._TSC_term)
        return (-TSC / self._ua[-1]).flatten()

    def CC(self) -> BEArray:
        """Compute third-order sagittal coma."""
        self._precalculations(check_shapes=True)
        return self._compute_over_surfaces(self._CC_term).flatten()

    def TCC(self) -> BEArray:
        """Compute third-order tangential coma."""
        return (self.CC() * 3).flatten()

    def TAC(self) -> BEArray:
        """Compute third-order transverse astigmatism."""
        self._precalculations(check_shapes=True)
        return self._compute_over_surfaces(self._TAC_term).flatten()

    def AC(self) -> BEArray:
        """Compute third-order longitudinal astigmatism."""
        self._precalculations(check_shapes=True)
        TAC = self._compute_over_surfaces(self._TAC_term)
        return (-TAC / self._ua[-1]).flatten()

    def TPC(self) -> BEArray:
        """Compute third-order transverse Petzval sum."""
        self._precalculations()
        return self._compute_over_surfaces(self._TPC_term).flatten()

    def PC(self) -> BEArray:
        """Compute third-order longitudinal Petzval sum."""
        self._precalculations()
        TPC = self._compute_over_surfaces(self._TPC_term)
        return (-TPC / self._ua[-1]).flatten()

    def DC(self) -> BEArray:
        """Compute third-order distortion."""
        self._precalculations(check_shapes=True)
        return self._compute_over_surfaces(self._DC_term).flatten()

    def _signed_refractive_indices(self, wavelength: float) -> BEArray:
        n_raw = self._optic.surfaces.n(wavelength)
        n_signed = []
        sign = 1.0
        for k, surf in enumerate(self._optic.surfaces):
            if getattr(surf.interaction_model, "is_reflective", False):
                sign = -sign
            n_signed.append(sign * be.abs(n_raw[k]))
        return be.array(n_signed)

    def _get_conic_term(self, k: int, p_ya: int, p_yb: int) -> float:
        dn = self._n[k] - self._n[k - 1]
        # To fourth order in r the sag of an even asphere is that of a conic of
        # constant K plus A4 r^4, and a conic is (1 + K) C^3 r^4 / 8: an r^4 term A4
        # therefore acts as a conic constant K + 8 A4 / C^3, in the same formula and
        # also where C is 0 (_A4 also carries the effect of an r^2 term).
        S_conic = (
            dn
            * (self._K[k] * (self._C[k] ** 3) + 8 * self._A4[k])
            * (self._ya[k] ** p_ya)
            * (self._yb[k] ** p_yb)
        )
        return S_conic / (2 * self._n[-1] * self._ua[-1])

    # Key on the term's name: each access to self._TSC_term creates a new
    # bound method, so the default key, the argument's id, never matches.
    @epoch_memo(key_fn=lambda term_func: term_func.__name__)
    def _compute_over_surfaces(self, term_func: Callable) -> BEArray:
        terms = [term_func(k) for k in range(1, self._N - 1)]
        return be.array(terms)

    def _dispersion_wavelengths(self) -> tuple[float, float]:
        """Return the (short, long) wavelengths used for the chromatic terms.

        The chromatic aberration coefficients differentiate the system between
        two wavelengths. Those have to be wavelengths the system is actually
        specified over: an infrared design differenced across the visible F and
        C lines produces a meaningless number, and for many infrared glasses
        there is no refractive index data at 0.4861 µm to evaluate in the first
        place.

        Uses the extremes of the system's own wavelength set, falling back to
        the primary wavelength when only one is defined — in which case the
        chromatic terms are identically zero, which is the correct answer for a
        monochromatic system.
        """
        values = [float(be.to_numpy(w.value)) for w in self._optic.wavelengths]
        if not values:  # pragma: no cover - an Optic always carries one
            primary = float(self._optic.primary_wavelength)
            return primary, primary
        return min(values), max(values)

    def _precalculations(self, check_shapes: bool = False) -> None:
        """Set the paraxial values that all third-order terms use.

        The values are attributes of this object. In an evaluation epoch they
        are computed once per numeric context. A later call writes the stored
        values back, because a call under another numeric context (for
        example Torch without gradients) can have replaced them.

        Args:
            check_shapes: Also warn about surface shapes that the monochromatic
                terms leave out. The Petzval and color terms depend on the
                paraxial values only, so they do not ask for it.
        """
        self.__dict__.update(self._precalculated())
        if check_shapes:
            warn_ignored_terms(self._optic, self._ya, self._yb)

    @epoch_memo()
    def _precalculated(self) -> dict[str, Any]:
        """Run the precalculations and return the values they set.

        Every attribute except ``_optic`` is a precalculated value. Exclude
        any new attribute that is not one.
        """
        self._compute_precalculations()
        return {k: v for k, v in vars(self).items() if k != "_optic"}

    def _compute_precalculations(self) -> None:
        self._inv: float = self._optic.paraxial.invariant()
        self._on_axis = be.isclose(self._inv, be.array(0.0))
        self._n = self._signed_refractive_indices(self._optic.primary_wavelength)
        short, long = self._dispersion_wavelengths()
        self._dn = self._signed_refractive_indices(
            short
        ) - self._signed_refractive_indices(long)

        self._N: int = self._optic.surfaces.num_surfaces
        self._C = 1 / self._optic.surfaces.paraxial_radii
        self._ya, self._ua = self._optic.paraxial.marginal_ray()
        self._yb, self._ub = self._optic.paraxial.chief_ray()
        self._hp = self._inv / (self._n[-1] * self._ua[-1])
        self._K = self._optic.surfaces.conic
        self._A4 = be.array(
            [
                _quartic_coefficient(getattr(surface, "geometry", None))
                for surface in self._optic.surfaces
            ]
        )

        i_list, ip_list, B_list, Bp_list = [], [], [], []
        for k in range(1, self._N - 1):
            i_val = (self._C[k] * self._ya[k] + self._ua[k - 1])[0]
            ip_val = (self._C[k] * self._yb[k] + self._ub[k - 1])[0]
            i_list.append(i_val)
            ip_list.append(ip_val)

            if self._on_axis:
                B_list.append(0)
                Bp_list.append(0)
            else:
                denom = 2 * self._n[k] * self._inv
                B_val = (
                    self._n[k - 1]
                    * (self._n[k] - self._n[k - 1])
                    * self._ya[k]
                    * (self._ua[k] + i_val)
                    / denom
                )[0]
                Bp_val = (
                    self._n[k - 1]
                    * (self._n[k] - self._n[k - 1])
                    * self._yb[k]
                    * (self._ub[k] + ip_val)
                    / denom
                )[0]
                B_list.append(B_val)
                Bp_list.append(Bp_val)

        self._i = be.array(i_list)
        self._ip = be.array(ip_list)
        self._B = be.array(B_list)
        self._Bp = be.array(Bp_list)

    def _TSC_on_axis_term(self, k: int) -> float:
        i_val = self._C[k] * self._ya[k] + self._ua[k - 1]
        term = (
            self._n[k - 1]
            * (self._n[k] - self._n[k - 1])
            * self._ya[k]
            * (self._ua[k] + i_val)
            * i_val**2
        )
        spherical = term / (2 * self._n[k] * self._n[-1] * self._ua[-1])
        return spherical + self._get_conic_term(k, p_ya=4, p_yb=0)

    @_zero_for_ideal_lens
    def _TSC_term(self, k: int) -> float:
        if self._on_axis:
            return self._TSC_on_axis_term(k)
        spherical = self._B[k - 1] * self._i[k - 1] ** 2 * self._hp
        return spherical + self._get_conic_term(k, p_ya=4, p_yb=0)

    @_zero_for_ideal_lens
    def _CC_term(self, k: int) -> float:
        spherical = self._B[k - 1] * self._i[k - 1] * self._ip[k - 1] * self._hp
        return spherical + self._get_conic_term(k, p_ya=3, p_yb=1)

    @_zero_for_ideal_lens
    def _TAC_term(self, k: int) -> float:
        spherical = self._B[k - 1] * self._ip[k - 1] ** 2 * self._hp
        return spherical + self._get_conic_term(k, p_ya=2, p_yb=2)

    @_zero_for_ideal_lens
    def _TPC_term(self, k: int) -> BEArray:
        return (
            (self._n[k] - self._n[k - 1])
            * self._C[k]
            * self._hp
            * self._inv
            / (2 * self._n[k] * self._n[k - 1])
        )

    @_zero_for_ideal_lens
    def _DC_term(self, k: int) -> BEArray:
        spherical = self._hp * (
            self._Bp[k - 1] * self._i[k - 1] * self._ip[k - 1]
            + 0.5 * (self._ub[k] ** 2 - self._ub[k - 1] ** 2)
        )
        return spherical + self._get_conic_term(k, p_ya=1, p_yb=3)

    def _chromatic_prefactor(self, k: int) -> BEArray:
        """Shared factor of the two chromatic terms at surface ``k``.

        Note the two different index bases in play. ``_ya`` is the full
        marginal-ray array returned by ``paraxial.marginal_ray()``, indexed by
        surface with ``_ya[0]`` at the object, so the height *at* surface ``k``
        is ``_ya[k]``. ``_i`` and ``_ip`` are lists built over
        ``range(1, N - 1)``, so the value for surface ``k`` is ``_i[k - 1]``.
        Mixing the two up costs a one-surface shift in the ray height.
        """
        return (
            -self._ya[k]
            / (self._n[-1] * self._ua[-1])
            * (self._dn[k - 1] - self._n[k - 1] / self._n[k] * self._dn[k])
        )

    def _TAchC_term(self, k: int) -> BEArray:
        return self._chromatic_prefactor(k) * self._i[k - 1]

    def _TchC_term(self, k: int) -> BEArray:
        return self._chromatic_prefactor(k) * self._ip[k - 1]

    def _seidels_per_surface(
        self,
        TSC: BEArray,
        CC: BEArray,
        TAC: BEArray,
        TPC: BEArray,
        DC: BEArray,
    ) -> BEArray:
        """Seidel coefficients SI through SV contributed by each surface.

        Returns:
            Array of shape (5, N - 2), one column per surface from the first
            surface after the object to the last surface before the image.
        """
        factor = self._n[-1] * self._ua[-1] * 2
        terms = be.stack([TSC, CC, TAC, TPC, DC])
        return be.reshape(-terms * factor, (5, -1))

    def _sum_seidels(
        self,
        TSC: BEArray,
        CC: BEArray,
        TAC: BEArray,
        TPC: BEArray,
        DC: BEArray,
    ) -> BEArray:
        per_surface = self._seidels_per_surface(TSC, CC, TAC, TPC, DC)
        return be.reshape(be.sum(per_surface, axis=1), (-1, 1))
