"""Free-space scalar-field propagation algorithms."""

from __future__ import annotations

import cmath
import math
from numbers import Complex, Real
from typing import TYPE_CHECKING, Literal

import optiland.backend as be
from optiland.backend.utils import is_torch_tensor
from optiland.physical_optics.field import ScalarField

if TYPE_CHECKING:
    from optiland._types import BEArrayT, ScalarOrArrayT

EvanescentPolicy = Literal["discard", "decay"]


def _phase_precision(values: BEArrayT, like: BEArrayT) -> BEArrayT:
    """Evaluate transfer phases precisely without moving tensors to the host."""
    if is_torch_tensor(like):
        if like.device.type == "mps":
            # MPS has no float64 support. The rationalized phase below still
            # avoids cancellation and a separate large carrier at every pixel.
            return values.to(device=like.device, dtype=like.real.dtype)
        return values.to(device=like.device).double()
    return values.astype("float64", copy=False)


def _frequency_axis(size: int, spacing: float, like: BEArrayT):
    indices = _phase_precision(be.arange_indices(size), like)
    positive_limit = (size - 1) // 2
    ordered_indices = be.where(indices <= positive_limit, indices, indices - size)
    return ordered_indices / (size * spacing)


def _direction_cosines(field: ScalarField[BEArrayT]):
    """Return transverse direction cosines of the field's FFT frequency grid.

    The cosines are taken in the field's medium, in FFT order and at transfer-phase
    precision. Returns ``(ux, uy, ux**2 + uy**2)``, each of shape ``field.shape``.
    """
    ny, nx = field.shape
    fx = _frequency_axis(nx, field.dx, field.data)
    fy = _frequency_axis(ny, field.dy, field.data)
    medium_wavelength = field.wavelength / field.refractive_index
    ux, uy = be.meshgrid(fx * medium_wavelength, fy * medium_wavelength)
    # Dimensionless squared wavevectors also avoid overflow from squaring a
    # dimensional optical wavenumber in very small spatial units.
    return ux, uy, ux * ux + uy * uy


def _validate_distance(distance: float | ScalarOrArrayT) -> None:
    if isinstance(distance, Real):
        if not math.isfinite(float(distance)):
            raise ValueError("distance must be finite.")
        return
    if isinstance(distance, Complex):
        raise TypeError("distance must be real.")

    if not isinstance(distance, be.ndarray):
        raise TypeError("distance must be a real scalar or scalar backend array.")
    backend = be.get_backend()
    if (backend == "torch") != is_torch_tensor(distance):
        raise TypeError(f"distance must belong to the active {backend!r} backend.")
    if distance.ndim != 0:
        raise TypeError("distance must be a real scalar or scalar backend array.")
    is_complex = (
        distance.is_complex()
        if is_torch_tensor(distance)
        else distance.dtype.kind == "c"
    )
    if is_complex:
        raise TypeError("distance must be real.")
    if not bool(be.all(be.isfinite(distance))):
        raise ValueError("distance must be finite.")


def angular_spectrum(
    field: ScalarField[BEArrayT],
    distance: float | ScalarOrArrayT,
    evanescent: EvanescentPolicy = "discard",
) -> ScalarField[BEArrayT]:
    """Propagate a scalar field with the angular spectrum method.

    The input and output use the same rectangular sampling grid. Consequently,
    the usual discrete-Fourier periodic-boundary assumption applies; callers
    should provide enough zero padding to prevent wraparound for expanding
    fields. :func:`~optiland.physical_optics.wraparound_diagnostic` bounds the
    wrapped power for a given field and distance.

    The longitudinal phase is evaluated as a uniform carrier plus the stable
    difference ``kz - k = -kt**2 / (kz + k)``. Transfer calculations use float64
    on NumPy and non-MPS Torch devices, then return to the field's dtype. This
    avoids spurious float32 diffraction halos without widening the field or its
    FFT. MPS uses the same formula in native precision; large relative phases
    and tensor-distance carrier phases remain limited by that precision. Tensor
    distances stay on the field's device and retain their autograd graph. A
    float32 distance's already-rounded physical value cannot be recovered by
    phase evaluation.

    Args:
        field: Input scalar field.
        distance: Signed propagation distance. It must use the same unit as the
            field spacing and wavelength. A backend scalar is accepted so that
            PyTorch can differentiate with respect to distance, including at
            zero for propagating components.
        evanescent: Handling of spatial frequencies above the propagating
            cutoff. ``"discard"`` removes them at every distance, including
            zero, so zero-distance propagation is an identity only for fields
            without evanescent content. ``"decay"`` attenuates them
            exponentially with ``abs(distance)`` and preserves the complete
            field at zero, up to FFT roundoff. With evanescent content, this
            absolute-value decay has no two-sided distance derivative at zero;
            PyTorch uses a zero subgradient for the absolute-value factor there.

    Returns:
        ScalarField: Propagated field on the original sampling grid.

    Raises:
        TypeError: If ``distance`` is not scalar.
        ValueError: If the distance or evanescent policy is invalid.
    """
    if not isinstance(field, ScalarField):
        raise TypeError("field must be a ScalarField.")
    field._ensure_active_backend()
    _validate_distance(distance)
    if evanescent not in ("discard", "decay"):
        raise ValueError("evanescent must be either 'discard' or 'decay'.")
    if not isinstance(distance, Real):
        distance = _phase_precision(distance, field.data)

    wavenumber = 2 * be.pi * field.refractive_index / field.wavelength
    _, _, transverse_squared = _direction_cosines(field)
    longitudinal_squared = 1.0 - transverse_squared
    propagating = longitudinal_squared >= 0
    longitudinal = be.sqrt(be.clip(longitudinal_squared, 0.0, be.inf))
    # Only propagating components need an oscillatory correction. Mask before
    # arithmetic so discarded/decaying components cannot produce huge phases.
    relative_kz = -be.where(propagating, transverse_squared, 0.0) / (longitudinal + 1.0)
    carrier_phase = (
        float(distance) * wavenumber
        if isinstance(distance, Real)
        else distance * wavenumber
    )
    carrier = (
        cmath.exp(1j * carrier_phase)
        if isinstance(distance, Real)
        else be.exp(1j * carrier_phase)
    )
    transfer = carrier * be.exp(1j * carrier_phase * relative_kz)
    # At the exact propagating cutoff kz=0, the transfer and its distance
    # derivative are exactly 1 and 0; do not cancel two large rounded phases.
    transfer = be.where(longitudinal == 0, 1.0, transfer)
    if evanescent == "discard":
        transfer = be.where(propagating, transfer, 0.0)
    else:
        decay_rate = be.sqrt(be.clip(-longitudinal_squared, 0.0, be.inf))
        # Evanescent components have no carrier phase in the existing ASM decay
        # policy: their transfer is real exp(-abs(z) * sqrt(kt**2 - k**2)).
        transfer = be.where(
            propagating, transfer, be.exp(-abs(carrier_phase) * decay_rate) + 0j
        )

    if is_torch_tensor(field.data):
        transfer = transfer.to(dtype=field.data.dtype)
    else:
        transfer = transfer.astype(field.data.dtype, copy=False)

    spectrum = be.fft.fft2(field.data)
    propagated_data = be.fft.ifft2(spectrum * transfer)
    return ScalarField(
        data=propagated_data,
        dx=field.dx,
        dy=field.dy,
        wavelength=field.wavelength,
        refractive_index=field.refractive_index,
    )


def _validate_transform_distance(distance: float) -> float:
    if not isinstance(distance, Real):
        raise TypeError(
            "distance must be a real Python scalar, because it sets the output "
            "grid spacing."
        )
    distance = float(distance)
    if not math.isfinite(distance):
        raise ValueError("distance must be finite.")
    if distance == 0:
        raise ValueError("distance must be nonzero.")
    return distance


def _complex_like(values: BEArrayT, like: BEArrayT) -> BEArrayT:
    if is_torch_tensor(like):
        return values.to(dtype=like.dtype)
    return values.astype(like.dtype, copy=False)


def _fresnel_axis_phases(
    size: int,
    spacing: float,
    output_spacing: float,
    wavenumber: float,
    distance: float,
    like: BEArrayT,
) -> tuple[BEArrayT, BEArrayT]:
    """Return the input and output phase factors of one axis.

    The quadratic terms are the Fresnel chirps. The linear terms move the
    origin of the zero-based DFT kernel to the grid center ``(size - 1) / 2``,
    so even and odd sizes need no FFT shift.
    """
    indices = _phase_precision(be.arange_indices(size), like)
    center = (size - 1) / 2
    input_coordinates = (indices - center) * spacing
    output_coordinates = (indices - center) * output_spacing
    shift = 2 * math.pi * math.copysign(1.0, distance) * center / size
    input_phase = (
        wavenumber * input_coordinates * input_coordinates / (2 * distance)
        + shift * indices
    )
    output_phase = wavenumber * output_coordinates * output_coordinates / (
        2 * distance
    ) + shift * (indices - center)
    return be.exp(1j * input_phase), be.exp(1j * output_phase)


def fresnel_transform(
    field: ScalarField[BEArrayT],
    distance: float,
) -> ScalarField[BEArrayT]:
    r"""Propagate a scalar field with a single-FFT Fresnel transform.

    Evaluates the Fresnel diffraction integral

    .. math::

        U_2(x_2, y_2) = \frac{e^{ikz}}{i \lambda_n z}
        e^{\frac{ik}{2z}(x_2^2 + y_2^2)}
        \iint U_1(x_1, y_1) e^{\frac{ik}{2z}(x_1^2 + y_1^2)}
        e^{-\frac{2\pi i}{\lambda_n z}(x_1 x_2 + y_1 y_2)} \, dx_1 \, dy_1

    with one FFT, where :math:`\lambda_n = \lambda / n` is the wavelength in
    the medium and :math:`k = 2\pi / \lambda_n`. Unlike
    :func:`angular_spectrum`, the output grid scales with distance: the
    returned field has the same number of samples and the spacings

    .. math::

        \Delta x_2 = \frac{\lambda_n |z|}{N_x \Delta x}, \qquad
        \Delta y_2 = \frac{\lambda_n |z|}{N_y \Delta y},

    available as its ``dx`` and ``dy``. Both grids are centered. A negative
    distance propagates backward and inverts the forward transform.

    Validity: the Fresnel integral is a paraxial approximation. It holds when
    the field's angular content is small, that is, for spatial frequencies
    with :math:`\lambda_n^2 (f_x^2 + f_y^2) \ll 1`, and when the
    fourth-order term of the distance expansion is negligible. The input
    chirp is sampled without aliasing when

    .. math::

        |z| \ge z_c = \frac{\max(N_x \Delta x^2, N_y \Delta y^2)}{\lambda_n},

    so this method suits focus and far-field planes. For :math:`|z| < z_c`,
    use :func:`angular_spectrum`, which is not paraxial. At
    :math:`|z| = N_x \Delta x^2 / \lambda_n = N_y \Delta y^2 / \lambda_n` both
    methods use the same grid. The output window,
    :math:`\lambda_n |z| / \Delta x` by :math:`\lambda_n |z| / \Delta y`, is
    periodic, so the propagated field must fit inside it.

    The result keeps the field's dtype and device. Gradients flow through the
    field data, not through the distance, which sets the output grid.

    Args:
        field: Input scalar field.
        distance: Signed, nonzero propagation distance as a real Python
            scalar, in the same unit as the field spacing and wavelength.

    Returns:
        ScalarField: Propagated field on the scaled output grid.

    Raises:
        TypeError: If ``field`` is not a ScalarField or ``distance`` is not a
            real Python scalar.
        ValueError: If ``distance`` is zero or not finite.
    """
    if not isinstance(field, ScalarField):
        raise TypeError("field must be a ScalarField.")
    field._ensure_active_backend()
    distance = _validate_transform_distance(distance)

    ny, nx = field.shape
    medium_wavelength = field.wavelength / field.refractive_index
    wavenumber = 2 * math.pi / medium_wavelength
    output_dx = medium_wavelength * abs(distance) / (nx * field.dx)
    output_dy = medium_wavelength * abs(distance) / (ny * field.dy)

    input_x, output_x = _fresnel_axis_phases(
        nx, field.dx, output_dx, wavenumber, distance, field.data
    )
    input_y, output_y = _fresnel_axis_phases(
        ny, field.dy, output_dy, wavenumber, distance, field.data
    )
    input_phase = _complex_like(input_y[:, None] * input_x[None, :], field.data)
    output_phase = _complex_like(output_y[:, None] * output_x[None, :], field.data)

    weighted = field.data * input_phase
    # The kernel exp(-2*pi*i*s*j*m/N) is a forward DFT for s = +1 and N times
    # an inverse DFT for s = -1.
    if distance > 0:
        spectrum = be.fft.fft2(weighted)
    else:
        spectrum = be.fft.ifft2(weighted) * (nx * ny)
    scale = (
        cmath.exp(1j * wavenumber * distance)
        * field.dx
        * field.dy
        / (1j * medium_wavelength * distance)
    )
    return ScalarField(
        data=scale * output_phase * spectrum,
        dx=output_dx,
        dy=output_dy,
        wavelength=field.wavelength,
        refractive_index=field.refractive_index,
    )
