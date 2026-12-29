"""Image-plane sampling of pupil-FFT diffraction calculations.

Shared by the FFT PSF and the FFT MTF so that both use the same calibration
between pupil samples and image-plane coordinates.

Kramer Harrison, 2026
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland.utils import _ray_validity

if TYPE_CHECKING:
    from optiland._types import BEArray
    from optiland.optic import Optic
    from optiland.rays import RealRays

# Pupil fractions tried, in order, when an edge-ray pair is not fully usable.
_REDUCED_PUPIL_FRACTIONS = (0.95, 0.9, 0.8, 0.7, 0.5)


def max_adjacent_opd_step(opd: BEArray, intensity: BEArray, num_rays: int) -> float:
    """Largest OPD change between neighboring samples of the pupil grid.

    Above half a wave the phase of the pupil function is aliased. Only pairs of
    horizontal or vertical neighbors count whose two rays are valid, with
    positive intensity and finite OPD. The result is detached from autograd.

    Args:
        opd (be.ndarray): OPD in waves of the samples inside the unit circle of
            the pupil grid, in row-major order.
        intensity (be.ndarray): Ray intensities of the same samples.
        num_rays (int): Number of grid samples across the pupil diameter.

    Returns:
        float: The largest step in waves, 0.0 if no pair is valid.
    """
    # Built like the grid of the pupil functions, so the same samples are inside.
    axis = be.linspace(-1, 1, num_rays)
    x, y = be.meshgrid(axis, axis)
    inside = be.to_numpy(x**2 + y**2 <= 1)

    opd = be.to_numpy(opd)
    valid = (be.to_numpy(intensity) > 0) & np.isfinite(opd)
    grid = np.full(inside.shape, np.nan)
    grid[inside] = np.where(valid, opd, np.nan)

    steps = np.abs(np.concatenate([np.diff(grid, axis=a).ravel() for a in (0, 1)]))
    return float(np.max(steps[np.isfinite(steps)], initial=0.0))


def pupil_frequency_steps(
    optic: Optic,
    field: tuple[float, float],
    wavelength: float,
    num_rays: int,
) -> tuple[BEArray, BEArray]:
    """Image-plane spatial frequency of one pupil sample, per pupil axis.

    In the pupil FFT, image-plane position is Fourier conjugate to
    ``n * (L, M) / wavelength``, where ``(L, M)`` are the ray direction
    cosines in image space. A pair of ray directions separated by ``du``
    therefore gives an image-plane spatial frequency
    ``n * du_parallel / wavelength``, with ``du_parallel`` the separation
    projected onto the image surface's tangent plane at the chief ray.

    The two opposite marginal-ray differences (pupil Y and pupil X) are
    projected onto that plane; one pupil sample spans ``1 / (num_rays - 1)``
    of each diameter. Pupil Y gives the tangential step and pupil X the
    sagittal step. This retains anamorphism and the local slope of a curved
    image, and assumes an approximately affine pupil-to-direction-cosine
    mapping, as the pupil FFT itself does.

    An edge-ray pair that is clipped or fails to trace is replaced, see
    `_usable_edge_differences`.

    The FFT MTF frequency axes are these steps directly. The FFT PSF pixel
    pitch along an axis is ``1 / (grid_size * step)`` along that axis.

    Args:
        optic (Optic): The optical system.
        field (tuple[float, float]): Normalized field coordinates (Hx, Hy).
        wavelength (float): The wavelength in micrometers.
        num_rays (int): The number of pupil samples across the diameter.

    Returns:
        tuple[BEArray, BEArray]: The tangential (pupil Y) and sagittal
        (pupil X) frequency steps, in cycles/mm.

    Raises:
        ValueError: If the chief ray is not finite, or if an axis has no usable
            edge pair.

    Warns:
        UserWarning: If an axis does not use an unclipped full-pupil pair.
    """
    projected, n_image = _projected_marginal_differences(optic, field, wavelength)
    bandwidths = be.sqrt(be.sum(projected**2, axis=-1))
    steps = n_image * bandwidths / ((num_rays - 1) * wavelength * 1e-3)
    return steps[0], steps[1]


def pupil_direction_matrix(
    optic: Optic,
    field: tuple[float, float],
    wavelength: float,
    warn: bool = False,
) -> BEArray:
    """Linear map from normalized pupil coordinates to image-space directions.

    Returns the 2x2 matrix ``A`` with ``n * (dL, dM) = A @ (Px, Py)``, where
    ``(dL, dM)`` is the change of a ray's direction cosines relative to the
    chief ray, projected onto the image surface's tangent plane at the chief
    ray and expressed along the image surface's local x and y axes, and ``n``
    is the image-space index. Each column is the secant over the full pupil
    diameter (half the difference between the marginal rays at +1 and -1),
    with its sign: the same affine approximation as `pupil_frequency_steps`,
    whose steps are the column norms of ``A`` divided by
    ``(num_rays - 1) / 2 * wavelength``.

    The scalar diffraction field at image-plane offset ``r = (x, y)`` from
    the chief ray is then ``sum_p g(p) exp(i k r . (A p))``, with
    ``k = 2 pi / wavelength``. For fields on the x or y axis of a rotationally
    symmetric system ``A`` is diagonal and the sum separates into one 1D
    transform per axis. For other fields the off-diagonal terms couple the
    axes.

    Args:
        optic (Optic): The optical system.
        field (tuple[float, float]): Normalized field coordinates (Hx, Hy).
        wavelength (float): The wavelength in micrometers.
        warn (bool): Whether to warn if an axis does not use an unclipped
            full-pupil pair. Defaults to False, for callers that also need
            `pupil_frequency_steps`, which gives the warnings.

    Returns:
        BEArray: The 2x2 matrix ``A``; rows are the image x and y directions,
        columns are pupil X and pupil Y.

    Raises:
        ValueError: If the chief ray is not finite, or if an axis has no usable
            edge pair.

    Warns:
        UserWarning: If ``warn`` is True and an axis does not use an unclipped
            full-pupil pair.
    """
    projected, n_image = _projected_marginal_differences(
        optic, field, wavelength, warn=warn
    )
    half_y = projected[0] / 2  # pupil Y column
    half_x = projected[1] / 2  # pupil X column
    return n_image * be.stack(
        [be.stack([half_x[0], half_y[0]]), be.stack([half_x[1], half_y[1]])]
    )


def image_field(
    pupil: BEArray, A: BEArray, wavelength: float, x: BEArray, y: BEArray
) -> BEArray:
    """Evaluate the scalar image field on a rectangular grid by matrix DFTs.

    In the Fraunhofer approximation the image field at offset
    ``r = (x, y)`` from the chief ray is
    ``G(r) = sum_p g(p) exp(i k r . (A p))``, where ``g`` is the pupil
    field at normalized pupil coordinates ``p = (Px, Py)``,
    ``k = 2 pi / wavelength`` and ``A`` maps ``p`` to the image-space
    direction cosines times the index (see `pupil_direction_matrix`).

    When ``A`` is diagonal (fields on the x or y axis of a rotationally
    symmetric system), the sum separates into the matrix triple-product
    ``G = L g R``. Otherwise the off-diagonal terms couple the axes, and
    the field is evaluated one image row at a time, which costs about
    ``len(y)`` times more. The separable form is used whenever the
    phase from the off-diagonal terms stays below 1e-6 rad over the grid.

    Args:
        pupil (BEArray): The complex pupil field on a square grid that spans
            -1 to 1; rows are pupil Y and columns pupil X.
        A (BEArray): The 2x2 matrix from `pupil_direction_matrix`.
        wavelength (float): The wavelength in micrometers.
        x (BEArray): The x offsets of the image columns from the chief ray,
            in mm.
        y (BEArray): The y offsets of the image rows, in mm.

    Returns:
        BEArray: The complex image field, shape ``(len(y), len(x))``.
    """
    k = 2 * be.pi / (wavelength * 1e-3)  # 1/mm
    pupil_coordinates = be.linspace(-1, 1, pupil.shape[0])

    # right[px, x] = exp(i k A_xx Px x),  left[y, py] = exp(i k A_yy Py y)
    right_kernel = be.to_complex(
        be.exp(1j * k * A[0, 0] * be.outer(pupil_coordinates, x))
    )

    r_max = max(float(be.to_numpy(be.max(be.abs(r)))) for r in (x, y))
    off_diagonal_phase = (
        k * r_max * float(be.to_numpy(be.abs(A[0, 1]) + be.abs(A[1, 0])))
    )
    if off_diagonal_phase < 1e-6:
        left_kernel = be.to_complex(
            be.exp(1j * k * A[1, 1] * be.outer(y, pupil_coordinates))
        )
        return be.matmul(left_kernel, be.matmul(pupil, right_kernel))

    # Coupled axes: for each image row y,
    # G[y, x] = sum_py exp(i k (A_xy x + A_yy y) Py)
    #           * sum_px g[py, px] exp(i k A_yx y Px) exp(i k A_xx Px x)
    rows = []
    for row_y in y:
        row_modulation = be.to_complex(
            be.exp(1j * k * A[1, 0] * row_y * pupil_coordinates)
        )
        partial = be.matmul(pupil * row_modulation[None, :], right_kernel)
        column_phase = be.to_complex(
            be.exp(1j * k * be.outer(pupil_coordinates, A[0, 1] * x + A[1, 1] * row_y))
        )
        rows.append(be.sum(column_phase * partial, axis=0)[None, :])
    return be.concatenate(rows, axis=0)


def _projected_marginal_differences(
    optic: Optic,
    field: tuple[float, float],
    wavelength: float,
    warn: bool = True,
) -> tuple[BEArray, BEArray]:
    """Marginal-ray direction differences on the image tangent plane.

    Args:
        optic (Optic): The optical system.
        field (tuple[float, float]): Normalized field coordinates (Hx, Hy).
        wavelength (float): The wavelength in micrometers.
        warn (bool): Whether to warn if an axis does not use an unclipped
            full-pupil pair. Defaults to True.

    Returns:
        tuple[BEArray, BEArray]: The differences ``d(+1) - d(-1)`` of the
        local direction-cosine vectors for pupil Y (row 0) and pupil X
        (row 1), projected onto the image surface's tangent plane at the chief
        ray (shape ``(2, 3)``), and the image-space refractive index.
    """
    rays = optic.trace_generic(
        *field,
        Px=be.array([0.0, 0.0, 0.0, 1.0, -1.0]),
        Py=be.array([0.0, 1.0, -1.0, 0.0, 0.0]),
        wavelength=wavelength,
    )
    geometry = optic.image_surface.geometry
    # trace_generic returns global coordinates; surface_normal expects local
    # coordinates. Localizing these fresh rays leaves the stored per-surface
    # trace snapshots in the global frame.
    geometry.cs.localize(rays)
    normal = be.stack(geometry.surface_normal(rays), axis=-1)[0]
    normal = normal / be.sqrt(be.sum(normal**2))
    differences = _usable_edge_differences(optic, field, wavelength, rays, warn)
    perpendicular = be.sum(differences * normal, axis=-1)
    projected = differences - perpendicular[:, None] * normal
    n_image = be.abs(optic.image_surface.material_post.n(wavelength))
    return projected, n_image


def _usable_edge_differences(
    optic: Optic,
    field: tuple[float, float],
    wavelength: float,
    rays: RealRays,
    warn: bool,
) -> BEArray:
    """Direction difference of each edge-ray pair, from usable rays.

    A pair with a clipped or non-finite ray is replaced by a retraced pair, see
    `_retrace_edge_pair`. If that fails, the clipped full-pupil pair is kept if
    it is finite. One axis never borrows the bandwidth of the other.

    Args:
        optic (Optic): The optical system.
        field (tuple[float, float]): Normalized field coordinates (Hx, Hy).
        wavelength (float): The wavelength in micrometers.
        rays (RealRays): The chief, +Y, -Y, +X and -X rays.
        warn (bool): Whether to give the warnings.

    Returns:
        BEArray: The differences ``d(+1) - d(-1)`` of the direction-cosine
        vectors, for pupil Y (row 0) and pupil X (row 1).

    Raises:
        ValueError: If the chief ray is not finite, or if an axis has no usable
            edge pair.

    Warns:
        UserWarning: If an axis does not use an unclipped full-pupil pair.
    """
    finite, usable = _ray_validity(rays)
    error = "PSF/MTF frequency steps could not be calculated due to raytrace errors."
    if not finite[0]:
        raise ValueError(error)
    directions = be.stack([rays.L, rays.M, rays.N], axis=-1)
    rows = []
    for row, axis in enumerate(("tangential", "sagittal")):
        pair = slice(1 + 2 * row, 3 + 2 * row)
        difference = directions[1 + 2 * row] - directions[2 + 2 * row]
        if not usable[pair].all():
            retraced = _retrace_edge_pair(optic, field, wavelength, axis, warn)
            if retraced is not None:
                difference = retraced
            elif not finite[pair].all():
                raise ValueError(error)
            elif warn:
                warnings.warn(
                    f"PSF/MTF {axis} frequency axis at field {tuple(field)}: no "
                    "reduced pupil fraction gives an unclipped pair, so the axis "
                    "comes from the clipped full-pupil edge rays.",
                    UserWarning,
                    stacklevel=2,
                )
        rows.append(difference)
    return be.stack(rows)


def _retrace_edge_pair(
    optic: Optic,
    field: tuple[float, float],
    wavelength: float,
    axis: str,
    warn: bool,
) -> BEArray | None:
    """Retrace a +/- edge-ray pair inside the pupil and scale it to the edge.

    The largest fraction in ``_REDUCED_PUPIL_FRACTIONS`` at which both rays are
    finite and unclipped is used. The pair stays symmetric so that the
    even-order terms cancel, which one ray against the chief ray would not do.

    Args:
        optic (Optic): The optical system.
        field (tuple[float, float]): Normalized field coordinates (Hx, Hy).
        wavelength (float): The wavelength in micrometers.
        axis (str): "tangential" (pupil Y) or "sagittal" (pupil X).
        warn (bool): Whether to warn that a reduced pupil is used.

    Returns:
        BEArray | None: The direction difference divided by the pupil fraction,
        or None if no fraction works.

    Warns:
        UserWarning: Names the pupil fraction used.
    """
    for fraction in _REDUCED_PUPIL_FRACTIONS:
        pupil = be.array([fraction, -fraction])
        zeros = be.zeros_like(pupil)
        px, py = (zeros, pupil) if axis == "tangential" else (pupil, zeros)
        rays = optic.trace_generic(*field, Px=px, Py=py, wavelength=wavelength)
        if not _ray_validity(rays)[1].all():
            continue
        optic.image_surface.geometry.cs.localize(rays)
        if warn:
            warnings.warn(
                f"PSF/MTF {axis} frequency axis at field {tuple(field)}: an edge "
                "ray is clipped or failed to trace, so the axis comes from rays at "
                f"pupil fraction {fraction}.",
                UserWarning,
                stacklevel=3,
            )
        directions = be.stack([rays.L, rays.M, rays.N], axis=-1)
        return (directions[0] - directions[1]) / fraction
    return None
