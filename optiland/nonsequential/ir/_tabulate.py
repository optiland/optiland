"""Sample live materials, coatings and mirrors onto IR tables.

Used by :func:`~optiland.nonsequential.ir.lower.lower`. Every exact value
comes from the same call the reference engines make (``NSQMaterial.n``/``k``,
``coating.reflectance``/``transmittance``, ``resolve_reflectance``), so a
table and the reference engine can only differ by interpolation error, which
:mod:`optiland.nonsequential.ir.tables` bounds at lowering time.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland.backend.utils import is_torch_tensor
from optiland.nonsequential.ir.tables import (
    K_TOLERANCE,
    N_TOLERANCE,
    R_TOLERANCE,
    AngularSpectralTable,
    SpectralTable,
    build_angular_table,
    build_spectral_table,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland.nonsequential.components.base import BaseComponent
    from optiland.nonsequential.materials.nsq_material import NSQMaterial
    from optiland.nonsequential.scene import NSQScene


def to_float64(value: object, shape: tuple[int, ...]) -> np.ndarray:
    """Detach a scalar or backend array to float64 NumPy, broadcast to ``shape``.

    Args:
        value: A Python scalar, NumPy array or (possibly grad-carrying) tensor.
        shape: Shape to broadcast to.

    Returns:
        A float64 array of ``shape``.
    """
    if is_torch_tensor(value):
        value = value.detach().cpu().numpy()
    return np.broadcast_to(np.asarray(value, dtype=np.float64), shape).copy()


def _wavelengths(wl: np.ndarray) -> object:
    """Wavelengths as a backend array that carries no gradient.

    Ray wavelengths in the reference engines are sampled, never
    differentiated; matching that keeps user callables that are not
    autograd-safe (e.g. ``np.sin`` on a tensor) working here too.
    """
    arr = be.array(wl)
    return arr.detach() if is_torch_tensor(arr) else arr


def emitter_span(scene: NSQScene) -> tuple[float, float] | None:
    """Wavelength span [um] covered by every emitter spectrum, or ``None``.

    Args:
        scene: The scene being lowered.

    Returns:
        ``(min, max)`` over all source spectra; ``None`` if there are no
        sources.
    """
    wavelengths = [
        np.asarray(s.spectrum.wavelengths, dtype=np.float64).reshape(-1)
        for s in scene.sources
    ]
    if not wavelengths:
        return None
    joined = np.concatenate(wavelengths)
    return float(joined.min()), float(joined.max())


def _material_fn(
    material: NSQMaterial | None, attr: str
) -> Callable[[np.ndarray], np.ndarray]:
    def fn(wl: np.ndarray) -> np.ndarray:
        if material is None:
            return np.full(wl.shape, 1.0 if attr == "n" else 0.0)
        return to_float64(getattr(material, attr)(_wavelengths(wl)), wl.shape)

    return fn


def medium_tables(
    material: NSQMaterial | None, span: tuple[float, float], label: str
) -> tuple[SpectralTable, SpectralTable]:
    """Tabulate ``n`` and ``k`` of a medium over ``span``.

    Args:
        material: The live medium (``None`` for vacuum).
        span: Wavelength span [um].
        label: Medium name for error messages.

    Returns:
        ``(n_table, k_table)``.
    """
    n_table = build_spectral_table(
        _material_fn(material, "n"), span, "n", N_TOLERANCE, label=label
    )
    k_table = build_spectral_table(
        _material_fn(material, "k"), span, "k", K_TOLERANCE, label=label
    )
    return n_table, k_table


def coating_tables(
    component: BaseComponent, span: tuple[float, float]
) -> tuple[AngularSpectralTable | None, AngularSpectralTable | None]:
    """Tabulate a refractive surface's coating for each incidence side.

    Args:
        component: A ``RefractiveComponent``.
        span: Wavelength span [um].

    Returns:
        ``(coating_front, coating_back)``; both ``None`` for a bare
        (Fresnel) interface.

    Raises:
        NotImplementedError: If the coating is polarized (NSQ rays carry no
            polarization state).
    """
    from optiland.nonsequential.components.coating_support import (  # noqa: PLC0415
        reject_polarized_coating,
    )

    coating = getattr(component, "coating", None)
    if coating is None:
        return None, None
    reject_polarized_coating(coating, surface_name=component.name)
    R = float(to_float64(coating.reflectance, ()))
    T = float(to_float64(coating.transmittance, ()))

    def fn(wl: np.ndarray, cos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.full(wl.shape, R), np.full(wl.shape, T)

    # The unpolarized coatings NSQ accepts have one R and one T regardless of
    # incidence side, so both sides share a table.
    table = build_angular_table(
        fn, span, R_TOLERANCE, label=f"coating on {component.name!r}"
    )
    return table, table


def mirror_reflectance(
    component: BaseComponent, span: tuple[float, float]
) -> float | SpectralTable:
    """Lower a mirror's reflectance to a constant or a spectral table.

    Args:
        component: A ``ReflectiveComponent``.
        span: Wavelength span [um].

    Returns:
        A float for a constant or coating reflectance; a
        :class:`SpectralTable` (``kind="R"``) for a callable.

    Raises:
        NotImplementedError: If the reflectance is a polarized coating.
    """
    from optiland.coatings import BaseCoating  # noqa: PLC0415
    from optiland.nonsequential.components.coating_support import (  # noqa: PLC0415
        reject_polarized_coating,
        resolve_reflectance,
    )

    reflectance = component.reflectance
    reject_polarized_coating(reflectance, surface_name=component.name)
    if isinstance(reflectance, BaseCoating):
        return float(to_float64(reflectance.reflectance, ()))
    if not callable(reflectance):
        return float(to_float64(reflectance, ()))

    def fn(wl: np.ndarray) -> np.ndarray:
        return to_float64(resolve_reflectance(reflectance, _wavelengths(wl)), wl.shape)

    return build_spectral_table(
        fn, span, "R", R_TOLERANCE, label=f"mirror {component.name!r}"
    )
