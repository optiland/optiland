"""Value extraction of the batched ray evaluator.

Reads operand values from the traced surface group (or a ``_TraceView`` of it)
at the ray indices of a super-bundle, preserving the autograd graph. Private to
:mod:`optiland.optimization.batched_evaluator`.
"""

from __future__ import annotations

import optiland.backend as be
from optiland.optimization.operand.ray import _angle_of_incidence

_NAN_POLICIES = ("propagate", "omit", "raise")


def _attribute_reader(attr: str):
    """Reader of the ``attr`` ray attribute at the operand's surface and ray.

    Args:
        attr: Per-surface ray attribute name (``"x"``, ``"L"``, ...).

    Returns:
        A function ``(surface_group, input_data, ray_index) -> value``.
    """

    def read(surface_group, input_data, ray_index):
        return getattr(surface_group, attr)[input_data["surface_number"], ray_index]

    return read


def _local_intercept_reader(axis: str, squeeze_decenter: bool):
    """Reader of an intercept in the surface's local coordinates.

    Args:
        axis: Coordinate axis (``"x"``, ``"y"`` or ``"z"``).
        squeeze_decenter: Reshape an array-valued decenter to a scalar first.

    Returns:
        A function ``(surface_group, input_data, ray_index) -> value``.
    """

    def read(surface_group, input_data, ray_index):
        surface_number = input_data["surface_number"]
        intercept = getattr(surface_group, axis)[surface_number, ray_index]
        decenter = getattr(surface_group.surfaces[surface_number].geometry.cs, axis)
        if squeeze_decenter and be.is_array_like(decenter):
            decenter = be.reshape(decenter, ())
        return intercept - decenter

    return read


def _extract_aoi(surface_group, input_data, ray_index):
    """Extract angle of incidence from batched trace_generic result."""
    from optiland.rays import RealRays

    surface_number = input_data["surface_number"]
    wavelength = input_data["wavelength"]

    surface = surface_group.surfaces[surface_number]
    geometry = surface.geometry

    # Incident direction cosines (from previous surface)
    L_inc = surface_group.L[surface_number - 1, ray_index]
    M_inc = surface_group.M[surface_number - 1, ray_index]
    N_inc = surface_group.N[surface_number - 1, ray_index]

    rays_at_surface = RealRays(
        x=surface_group.x[surface_number, ray_index],
        y=surface_group.y[surface_number, ray_index],
        z=surface_group.z[surface_number, ray_index],
        L=L_inc,
        M=M_inc,
        N=N_inc,
        intensity=1.0,
        wavelength=wavelength,
    )

    # The recorded rays are global; surface_normal expects the local frame.
    geometry.cs.localize(rays_at_surface)
    nx, ny, nz = geometry.surface_normal(rays=rays_at_surface)
    return _angle_of_incidence(
        rays_at_surface.L, rays_at_surface.M, rays_at_surface.N, nx, ny, nz
    )


# Operand type -> reader of its value from a batched trace_generic result
_GENERIC_READERS = {
    "real_x_intercept": _attribute_reader("x"),
    "real_y_intercept": _attribute_reader("y"),
    "real_z_intercept": _attribute_reader("z"),
    "real_x_intercept_lcs": _local_intercept_reader("x", False),
    "real_y_intercept_lcs": _local_intercept_reader("y", False),
    "real_z_intercept_lcs": _local_intercept_reader("z", True),
    "real_L": _attribute_reader("L"),
    "real_M": _attribute_reader("M"),
    "real_N": _attribute_reader("N"),
    "AOI": _extract_aoi,
}


def _extract_value_generic(operand_type, surface_group, input_data, ray_index):
    """Extract a single operand value from a batched trace_generic result.

    This reads from the surface_group arrays at the correct ``ray_index``
    position, preserving the autograd computation graph.

    Args:
        operand_type: The type string of the operand.
        surface_group: The optic's surface group (post-trace).
        input_data: The operand's ``input_data`` dict.
        ray_index: The index of this operand's ray in the batch.

    Returns:
        The scalar value for the operand.
    """
    reader = _GENERIC_READERS.get(operand_type)
    if reader is None:
        raise ValueError(f"Unknown trace_generic operand type: {operand_type}")
    return reader(surface_group, input_data, ray_index)


def _spot_surface(input_data):
    """The surface an ``rms_spot_size`` operand is measured on."""
    try:
        return input_data["surface_number"]
    except KeyError:
        raise KeyError(
            "The 'rms_spot_size' operand requires 'surface_number' in its "
            "input_data, naming the surface the spot is measured on. Use -1 "
            "for the image surface, e.g. input_data={'optic': lens, 'Hx': 0, "
            "'Hy': 0, 'num_rings': 6, 'wavelength': 0.55, "
            "'surface_number': -1}."
        ) from None


def _extract_rms_spot(xs, ys, input_data, primary_index=None):
    """RMS spot size from sliced bundle data.

    This replicates the calculation of ``RayOperand.rms_spot_size`` exactly,
    including its ``nan_policy``, but reads from already-traced data,
    preserving autograd.

    Args:
        xs: Per-wavelength x intercepts on the spot surface (one entry unless
            the operand uses ``wavelength="all"``).
        ys: Per-wavelength y intercepts, matching ``xs``.
        input_data: The operand's ``input_data`` dict.
        primary_index: Index of the primary wavelength in ``xs`` for a
            ``wavelength="all"`` operand, else None.

    Returns:
        The RMS spot size.
    """
    nan_policy = input_data.get("nan_policy", "propagate")
    if nan_policy not in _NAN_POLICIES:
        raise ValueError(
            f"Invalid nan_policy '{nan_policy}'. Must be one of {_NAN_POLICIES}."
        )

    has_nan = any(be.any(be.isnan(a)) for a in (*xs, *ys))
    if primary_index is None:
        x, y = xs[0], ys[0]
        r2 = (x - be.nanmean(x)) ** 2 + (y - be.nanmean(y)) ** 2
        rms = be.sqrt(be.nanmean(r2))
    else:
        mean_x = be.nanmean(xs[primary_index])
        mean_y = be.nanmean(ys[primary_index])
        r2 = [
            (x - mean_x) ** 2 + (y - mean_y) ** 2 for x, y in zip(xs, ys, strict=True)
        ]
        rms = be.sqrt(be.nanmean(be.concatenate(r2)))

    if has_nan:
        if nan_policy == "raise":
            raise ValueError(
                "rms_spot_size encountered a NaN ray intersection on "
                f"surface {_spot_surface(input_data)}. This typically "
                "indicates total internal reflection or a vignetted ray. Use "
                "nan_policy='omit' to compute the RMS from valid rays "
                "only, or leave nan_policy='propagate' (default) to "
                "return NaN."
            )
        if nan_policy == "propagate":
            return rms * be.nan
    return rms


def _compute_delta(operand, value):
    """Compute the delta between the operand value and its target/bounds.

    This replicates the logic from ``Operand.delta()`` but accepts a
    pre-computed *value* so we avoid re-evaluating the operand.
    """
    # Some direct operands naturally return shape-(1,) tensors/arrays.
    # Standard (non-batched) inequality logic may collapse these to
    # scalars via Python max(...), so mirror that behavior here to avoid
    # mixed scalar/(1,) terms that cannot be stacked together.
    if be.size(value) == 1:
        value = be.ravel(value)[0]

    if operand.target is not None:
        return value - operand.target

    if operand.min_val is not None or operand.max_val is not None:
        lower_penalty = (
            be.maximum(be.array(0.0), be.array(operand.min_val) - value)
            if operand.min_val is not None
            else be.array(0.0)
        )
        upper_penalty = (
            be.maximum(be.array(0.0), value - be.array(operand.max_val))
            if operand.max_val is not None
            else be.array(0.0)
        )
        return lower_penalty + upper_penalty

    raise ValueError(f"Operand '{operand.operand_type}' has no target or bounds")
