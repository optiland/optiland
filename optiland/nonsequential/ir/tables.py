"""Spectral and angular lookup tables for the scene IR.

A table-based backend (e.g. a compiled GPU kernel) cannot call a live
``NSQMaterial`` or coating object, so :func:`~optiland.nonsequential.ir.lower.lower`
samples refractive index, extinction coefficient and coating / mirror
reflectance onto plain arrays. Each table is checked at lowering time: the
linear interpolant must match the exact model at every grid midpoint within a
fixed tolerance (:data:`N_TOLERANCE`, :data:`K_TOLERANCE`,
:data:`R_TOLERANCE`), refining the grid by doubling until it does. A table
that cannot meet its tolerance within :data:`MAX_TABLE_POINTS` raises
:class:`TableRefinementError`, so a bad table can never trace silently.

The NumPy and Torch reference engines never read these tables: they keep exact
evaluation, which keeps material and coating gradients working in core Torch.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

N_TOLERANCE: float = 1e-6
"""Largest allowed ``|n_table - n_true|`` at a grid midpoint."""

K_TOLERANCE: float = 1e-10
"""Largest allowed ``|k_table - k_true|`` at a grid midpoint.

Tighter than :data:`N_TOLERANCE` because ``k`` enters Beer-Lambert
attenuation as ``exp(-4 pi k L / lambda)``: ``1e-10`` keeps the exponent error
below ``3e-4`` over a 100 mm path at 0.4 um.
"""

R_TOLERANCE: float = 1e-4
"""Largest allowed ``|R_table - R_true|`` (and ``T``) at a grid midpoint."""

START_TABLE_POINTS: int = 64
"""Wavelength samples a polychromatic table starts with before refinement."""

MAX_TABLE_POINTS: int = 4096
"""Most samples along any one table axis; refinement beyond it raises."""

TableKind = Literal["n", "k", "R"]


class TableRefinementError(ValueError):
    """A table could not meet its midpoint tolerance within the point cap."""


def _as_float_array(value: object) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class SpectralTable:
    """A quantity sampled on a wavelength grid, linearly interpolated.

    Attributes:
        wavelengths_um: Strictly increasing sample wavelengths [um], shape
            ``(n_wl,)``. One point means the scene is monochromatic and the
            table is exact.
        values: Sampled values, shape ``(n_wl,)``.
        kind: What ``values`` holds: ``"n"`` (refractive index), ``"k"``
            (extinction coefficient) or ``"R"`` (mirror reflectance).
    """

    wavelengths_um: np.ndarray
    values: np.ndarray
    kind: TableKind

    def __post_init__(self) -> None:
        wl = _as_float_array(self.wavelengths_um).reshape(-1)
        values = _as_float_array(self.values).reshape(-1)
        if wl.shape != values.shape or wl.size == 0:
            raise ValueError(
                "SpectralTable needs equal, non-empty wavelengths_um and values; "
                f"got shapes {wl.shape} and {values.shape}."
            )
        if wl.size > 1 and np.any(np.diff(wl) <= 0.0):
            raise ValueError("SpectralTable wavelengths_um must strictly increase.")
        object.__setattr__(self, "wavelengths_um", wl)
        object.__setattr__(self, "values", values)

    def evaluate(self, wavelength_um: np.ndarray | float) -> np.ndarray:
        """Linearly interpolate the table, clamping outside the grid.

        Args:
            wavelength_um: Wavelength(s) [um].

        Returns:
            Interpolated values, shaped like ``wavelength_um``.
        """
        wl = _as_float_array(wavelength_um)
        if self.wavelengths_um.size == 1:
            return np.full_like(wl, self.values[0])
        return np.interp(wl, self.wavelengths_um, self.values)


@dataclass(frozen=True, eq=False)
class AngularSpectralTable:
    """Reflectance and transmittance vs wavelength and angle of incidence.

    The angle axis is uniform in ``cos(AOI)`` from 0 (grazing) to 1 (normal).
    A table is specific to one incidence side of a surface, because ``R``
    and ``T`` depend on the medium the ray arrives from.

    Attributes:
        wavelengths_um: Strictly increasing sample wavelengths [um], shape
            ``(n_wl,)``.
        cos_aoi: Uniform grid of ``cos(AOI)`` from 0 to 1, shape ``(n_cos,)``
            with ``n_cos >= 2``.
        R: Reflectance, shape ``(n_wl, n_cos)``.
        T: Transmittance, shape ``(n_wl, n_cos)``. ``1 - R - T`` is absorbed.
    """

    wavelengths_um: np.ndarray
    cos_aoi: np.ndarray
    R: np.ndarray
    T: np.ndarray

    def __post_init__(self) -> None:
        wl = _as_float_array(self.wavelengths_um).reshape(-1)
        cos = _as_float_array(self.cos_aoi).reshape(-1)
        shape = (wl.size, cos.size)
        R = _as_float_array(self.R).reshape(shape)
        T = _as_float_array(self.T).reshape(shape)
        if wl.size == 0 or cos.size < 2:
            raise ValueError("AngularSpectralTable needs n_wl >= 1 and n_cos >= 2.")
        if wl.size > 1 and np.any(np.diff(wl) <= 0.0):
            raise ValueError(
                "AngularSpectralTable wavelengths_um must strictly increase."
            )
        if not np.allclose(cos, np.linspace(0.0, 1.0, cos.size), atol=1e-15):
            raise ValueError("AngularSpectralTable cos_aoi must be uniform on [0, 1].")
        object.__setattr__(self, "wavelengths_um", wl)
        object.__setattr__(self, "cos_aoi", cos)
        object.__setattr__(self, "R", R)
        object.__setattr__(self, "T", T)

    def evaluate(
        self, wavelength_um: np.ndarray | float, cos_aoi: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bilinearly interpolate ``R`` and ``T``, clamping outside the grid.

        Args:
            wavelength_um: Wavelength(s) [um].
            cos_aoi: ``cos(AOI)`` value(s), broadcastable against
                ``wavelength_um``.

        Returns:
            ``(R, T)`` with the broadcast shape of the inputs.
        """
        wl, cos = np.broadcast_arrays(
            _as_float_array(wavelength_um), _as_float_array(cos_aoi)
        )
        i0, i1, fw = _bracket(self.wavelengths_um, wl)
        j0, j1, fc = _bracket(self.cos_aoi, np.clip(cos, 0.0, 1.0))

        def bilinear(grid: np.ndarray) -> np.ndarray:
            lo = grid[i0, j0] * (1.0 - fc) + grid[i0, j1] * fc
            hi = grid[i1, j0] * (1.0 - fc) + grid[i1, j1] * fc
            return lo * (1.0 - fw) + hi * fw

        return bilinear(self.R), bilinear(self.T)


def _bracket(
    grid: np.ndarray, x: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lower/upper grid indices and the interpolation fraction for each ``x``."""
    if grid.size == 1:
        zeros = np.zeros(x.shape, dtype=np.int64)
        return zeros, zeros, np.zeros(x.shape)
    xc = np.clip(x, grid[0], grid[-1])
    i1 = np.clip(np.searchsorted(grid, xc, side="right"), 1, grid.size - 1)
    i0 = i1 - 1
    frac = (xc - grid[i0]) / (grid[i1] - grid[i0])
    return i0, i1, frac


def _grid(span: tuple[float, float], n: int) -> np.ndarray:
    lo, hi = span
    return np.array([lo]) if hi <= lo else np.linspace(lo, hi, n)


def build_spectral_table(
    fn: Callable[[np.ndarray], np.ndarray],
    span: tuple[float, float],
    kind: TableKind,
    tolerance: float,
    *,
    label: str,
) -> SpectralTable:
    """Sample ``fn`` over ``span``, doubling the grid until midpoints agree.

    Args:
        fn: Exact model, ``fn(wavelengths_um) -> values`` on NumPy arrays.
        span: ``(min, max)`` wavelength [um]. Equal ends give a one-point,
            exact table.
        kind: Table kind recorded on the result.
        tolerance: Largest allowed midpoint error.
        label: Name of what is being tabulated, for the error message.

    Returns:
        A table whose linear interpolant matches ``fn`` within ``tolerance``
        at every grid midpoint.

    Raises:
        TableRefinementError: If ``MAX_TABLE_POINTS`` samples are not enough.
            The message names the worst wavelength and its error.
    """
    if span[1] <= span[0]:
        wl = _grid(span, 1)
        return SpectralTable(wl, _as_float_array(fn(wl)).reshape(-1), kind)
    n = START_TABLE_POINTS
    while True:
        wl = _grid(span, n)
        values = _as_float_array(fn(wl)).reshape(-1)
        mid = 0.5 * (wl[:-1] + wl[1:])
        err = np.abs(0.5 * (values[:-1] + values[1:]) - _flat(fn, mid))
        worst = int(np.argmax(err))
        if err[worst] <= tolerance:
            return SpectralTable(wl, values, kind)
        if n >= MAX_TABLE_POINTS:
            raise TableRefinementError(
                f"Cannot tabulate {kind} of {label} over {span[0]:g}-{span[1]:g} um "
                f"within {tolerance:g} using {MAX_TABLE_POINTS} points: worst "
                f"midpoint error {err[worst]:.3g} at {mid[worst]:.6g} um."
            )
        n *= 2


def _flat(fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray) -> np.ndarray:
    return _as_float_array(fn(x)).reshape(-1)


def build_angular_table(
    fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    span: tuple[float, float],
    tolerance: float,
    *,
    label: str,
) -> AngularSpectralTable:
    """Sample ``fn(wl, cos) -> (R, T)``, doubling each axis until midpoints agree.

    The wavelength axis starts at :data:`START_TABLE_POINTS` (one point for a
    monochromatic span) and the ``cos(AOI)`` axis at 2. Each round checks the
    edge midpoints along both axes and the cell centres, then doubles every
    axis whose midpoints miss ``tolerance``.

    Args:
        fn: Exact model on NumPy arrays of equal shape.
        span: ``(min, max)`` wavelength [um].
        tolerance: Largest allowed midpoint error in ``R`` and ``T``.
        label: Name of what is being tabulated, for the error message.

    Returns:
        A table meeting ``tolerance`` at every checked midpoint.

    Raises:
        TableRefinementError: If an axis would exceed ``MAX_TABLE_POINTS``.
    """
    n_wl = 1 if span[1] <= span[0] else START_TABLE_POINTS
    n_cos = 2
    while True:
        wl = _grid(span, n_wl)
        cos = np.linspace(0.0, 1.0, n_cos)
        table = _sample_angular(fn, wl, cos)
        wl_err, cos_err, where = _angular_midpoint_errors(fn, table)
        if max(wl_err, cos_err) <= tolerance:
            return table
        grow_wl = wl_err > tolerance
        grow_cos = cos_err > tolerance
        if (grow_wl and n_wl >= MAX_TABLE_POINTS) or (
            grow_cos and n_cos >= MAX_TABLE_POINTS
        ):
            raise TableRefinementError(
                f"Cannot tabulate R/T of {label} within {tolerance:g} using "
                f"{MAX_TABLE_POINTS} points per axis: worst midpoint error "
                f"{max(wl_err, cos_err):.3g} at wavelength {where[0]:.6g} um, "
                f"cos(AOI) {where[1]:.4g}."
            )
        n_wl = n_wl * 2 if grow_wl else n_wl
        n_cos = n_cos * 2 if grow_cos else n_cos


def _sample_angular(
    fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    wl: np.ndarray,
    cos: np.ndarray,
) -> AngularSpectralTable:
    W, C = np.meshgrid(wl, cos, indexing="ij")
    R, T = fn(W, C)
    shape = W.shape
    R = np.broadcast_to(_as_float_array(R), shape)
    T = np.broadcast_to(_as_float_array(T), shape)
    return AngularSpectralTable(wl, cos, R, T)


def _angular_midpoint_errors(
    fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    table: AngularSpectralTable,
) -> tuple[float, float, tuple[float, float]]:
    """Worst midpoint error along the wavelength and cos axes, and where."""
    wl, cos = table.wavelengths_um, table.cos_aoi
    wl_mid = 0.5 * (wl[:-1] + wl[1:]) if wl.size > 1 else wl
    cos_mid = 0.5 * (cos[:-1] + cos[1:])
    probes = (
        (wl_mid, cos),  # wavelength midpoints on cos nodes
        (wl, cos_mid),  # cos midpoints on wavelength nodes
        (wl_mid, cos_mid),  # cell centres
    )
    errors = []
    for pw, pc in probes:
        W, C = np.meshgrid(pw, pc, indexing="ij")
        R_true, T_true = fn(W, C)
        R_tab, T_tab = table.evaluate(W, C)
        err = np.maximum(
            np.abs(R_tab - np.broadcast_to(_as_float_array(R_true), W.shape)),
            np.abs(T_tab - np.broadcast_to(_as_float_array(T_true), W.shape)),
        )
        k = int(np.argmax(err))
        errors.append((float(err.flat[k]), (float(W.flat[k]), float(C.flat[k]))))
    wl_err = max(errors[0][0], errors[2][0]) if wl.size > 1 else 0.0
    cos_err = max(errors[1][0], errors[2][0])
    where = max(errors, key=lambda e: e[0])[1]
    return wl_err, cos_err, where
