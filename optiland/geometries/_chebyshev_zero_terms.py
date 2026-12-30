"""Derivative of the zero coefficients of a Chebyshev surface in reverse mode.

``ChebyshevPolynomialGeometry._with_zero_terms`` loads this module on the
Torch backend only, because the autograd function needs torch to be defined.
"""

from __future__ import annotations

import torch

# Largest broadcast product (in elements) of ``_product_sum`` on a GPU:
# 2**24 values are 128 MiB in float64.
_BROADCAST_LIMIT = 2**24
# Points per part of a matrix product that ``_product_sum`` splits on a CPU.
_POINTS_PER_PART = 2048


def _chebyshev_table(n_max, x, y, slopes):
    """Return Chebyshev values of x and y as one (n_max + 1, kinds, 2, points) table.

    Row n of kind 0 holds T_n(x) and T_n(y). With ``slopes``, row n of kind 1
    holds U_{n-1}(x) and U_{n-1}(y), with zero in row 0, so that n U_{n-1} is
    T_n'. Both kinds follow the recurrence row_n = 2 x row_{n-1} - row_{n-2};
    only the first two rows differ. The rows are written in place: x and y
    carry no graph, and only the backward pass of ``ZeroTermDerivative``
    calls this.

    Args:
        n_max (int): The largest degree.
        x (torch.Tensor): The normalized x-coordinates, a flat array.
        y (torch.Tensor): The normalized y-coordinates, a flat array.
        slopes (bool): Add kind 1 for the slopes.

    Returns:
        torch.Tensor: The table.
    """
    table = x.new_empty((n_max + 1, 2 if slopes else 1, 2, x.numel()))
    table[0, 0] = 1.0  # T_0
    table[0, 1:] = 0.0  # T_0' = 0
    if n_max > 0:
        table[1, 0, 0] = x  # T_1
        table[1, 0, 1] = y
        table[1, 1:] = 1.0  # U_0
    two_xy = 2.0 * table[1, 0]
    for n in range(2, n_max + 1):
        torch.mul(two_xy, table[n - 1], out=table[n])
        table[n] -= table[n - 2]
    return table


def _product_sum(a, b):
    """Return the sum over the points of a[i] * b[j], as an (i, j) array.

    Args:
        a (torch.Tensor): A (rows, points) array.
        b (torch.Tensor): A (columns, points) array.

    Returns:
        torch.Tensor: The (rows, columns) array of sums.
    """
    rows, points = a.shape
    if a.device.type == "cpu":
        parts = points // _POINTS_PER_PART
        if parts < 8:
            return a @ b.T
        # A matrix product with a very long inner dimension runs on one
        # core. The products of the parts run in parallel: from 16k points
        # on, this is faster (on 12 cores, 3x faster for 100k points).
        n = parts * _POINTS_PER_PART
        a_parts = a[:, :n].reshape(rows, parts, -1).transpose(0, 1)
        b_parts = b[:, :n].reshape(b.shape[0], parts, -1).permute(1, 2, 0)
        return (a_parts @ b_parts).sum(0) + a[:, n:] @ b[:, n:].T
    if rows * b.shape[0] * points <= _BROADCAST_LIMIT:
        # On a GPU, the library runs a slow kernel for a matrix product with
        # a very long inner dimension (all points): 20 ms for 100k points.
        # A broadcast product and a sum use fast reductions.
        return (a[:, None, :] * b[None, :, :]).sum(-1)
    # For very many points, one product per row needs less memory.
    return torch.stack([(a[i] * b).sum(-1) for i in range(rows)])


class ZeroTermDerivative(torch.autograd.Function):
    """Copy values; the backward pass adds the derivative of the zero terms.

    See ``ChebyshevPolynomialGeometry._with_zero_terms``. The forward pass
    only copies the values, which keeps their bits, and saves the
    coefficients and the positions (without a graph). The backward pass
    computes the derivative with respect to the zero coefficients from
    them. The non-zero coefficients get no derivative here, because their
    terms carry it. Inputs: the coefficients, the normalized x and y, the
    normalization radii (None for the sag), and the values.
    """

    @staticmethod
    def forward(ctx, coefficients, x, y, norms, *values):
        # The form with ctx in forward costs 6 us per call, the form with
        # setup_context 14 us. Only the second works inside torch.func
        # transforms, but _with_zero_terms uses this function only
        # outside them.
        ctx.norms = norms
        ctx.save_for_backward(coefficients, x, y)
        return tuple(value.clone() for value in values)

    @staticmethod
    def backward(ctx, *gradients):
        coefficients, x, y = ctx.saved_tensors
        rows, columns = coefficients.shape
        shape = gradients[0].shape
        x = x.expand(shape).reshape(-1)
        y = y.expand(shape).reshape(-1)
        slopes = ctx.norms is not None
        table = _chebyshev_table(max(rows, columns) - 1, x, y, slopes)
        t_x, t_y = table[:rows, 0, 0], table[:columns, 0, 1]
        # Out-of-place products with the gradients, so that a backward
        # pass with create_graph=True can differentiate them.
        g = [gradient.reshape(1, -1) for gradient in gradients]
        if not slopes:  # the sag: T_i(x) T_j(y)
            derivative = _product_sum(t_x, t_y * g[0])
        else:  # the slopes: T_i'(x) T_j(y) / norm_x, T_i(x) T_j'(y) / norm_y
            u_x, u_y = table[:rows, 1, 0], table[:columns, 1, 1]
            norm_x, norm_y = ctx.norms
            scale_x = torch.arange(rows, dtype=x.dtype, device=x.device) / norm_x
            scale_y = torch.arange(columns, dtype=x.dtype, device=x.device) / norm_y
            derivative = (
                _product_sum(u_x, t_y * g[0]) * scale_x[:, None]
                + _product_sum(t_x, u_y * g[1]) * scale_y
            )
        derivative = torch.where(coefficients == 0, derivative, 0.0)
        return (derivative, None, None, None, *gradients)
