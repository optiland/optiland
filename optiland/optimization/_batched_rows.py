"""Residual rows of the batched ray evaluator.

One evaluation reads the traced bundles into per-operand values and vectorized
residual chunks, then joins them into the residual vector in operand order.
Private to :mod:`optiland.optimization.batched_evaluator`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.coordinate_system import transform
from optiland.optimization._batched_extract import (
    _compute_delta,
    _extract_rms_spot,
    _extract_value_generic,
    _spot_surface,
)

if TYPE_CHECKING:
    from optiland.optimization._batched_bundle import _BundleJob


class _Evaluation:
    """Working state of one residual evaluation.

    Attributes:
        operands: The merit operands followed by the constraint row operands.
        weights: Effective weight per operand (zero for unread constraint rows).
        raw_values: Value per operand, ``None`` until evaluated.
        covered: Whether the operand's residual is already in ``chunks``.
        chunks: ``(operand indices, residuals)`` of the vectorized rows.
        traced: Per bundle, ``{part: (view, start, stop)}`` of its trace.
    """

    __slots__ = ("operands", "weights", "raw_values", "covered", "chunks", "traced")

    def __init__(self, operands: list[Any], weights: list[float]) -> None:
        self.operands = operands
        self.weights = weights
        self.raw_values: list[Any] = [None] * len(operands)
        self.covered = [False] * len(operands)
        self.chunks: list[tuple[list[int], Any]] = []
        self.traced: list[dict[int, tuple[Any, int, int]]] = []

    def add_vectorized(self, groups: dict, read: tuple | None) -> None:
        """Residuals of the scalar-target operands reading one ray attribute.

        Args:
            groups: ``{attr: (operand indices, surfaces, ray indices)}`` of the
                bundle.
            read: ``(view, start, stop)`` of the bundle's single rays, or None
                when their trace failed.
        """
        if read is None:
            return
        operands, weights = self.operands, self.weights
        for attr, (idx, surfs, rays) in groups.items():
            # Zero-weight operands are exact zeros (or dropped) in the assembly
            keep = [
                k
                for k, i in enumerate(idx)
                if operands[i].target is not None and weights[i] != 0.0
            ]
            if not keep:
                continue
            if len(keep) < len(idx):
                idx = [idx[k] for k in keep]
                surfs = [surfs[k] for k in keep]
                rays = [rays[k] for k in keep]
            values = getattr(read[0], attr)[surfs, rays]
            targets = be.array([float(operands[i].target) for i in idx])
            w = be.array([weights[i] for i in idx])
            self.chunks.append((idx, w * (values - targets)))
            for i in idx:
                self.covered[i] = True

    def add_single_rays(self, job: _BundleJob, read: tuple | None) -> None:
        """Values of the bounded, local-coordinate and AOI single-ray operands.

        Args:
            job: The bundle.
            read: ``(view, start, stop)`` of the bundle's single rays, or None
                when their trace failed (the operands become NaN).
        """
        operands, weights = self.operands, self.weights
        covered, raw_values = self.covered, self.raw_values
        for ray_idx, i in enumerate(job.operand_indices):
            if covered[i] or weights[i] == 0.0:
                continue
            if read is None:
                raw_values[i] = be.nan
                continue
            operand = operands[i]
            raw_values[i] = _extract_value_generic(
                operand.operand_type, read[0], operand.input_data, ray_idx
            )

    def add_spots(self, operand_plan: list[tuple[str, Any, Any]]) -> None:
        """Values of the spot operands, sliced from the traced bundles."""
        weights = self.weights
        for i, (plan_type, primary_index, reads) in enumerate(operand_plan):
            if plan_type != "distribution" or weights[i] == 0.0:
                continue
            self.raw_values[i] = self._spot_value(i, primary_index, reads)

    def _spot_value(self, i: int, primary_index: Any, reads: list) -> Any:
        """RMS spot size of operand ``i``; NaN if one of its segments failed."""
        data = self.operands[i].input_data
        traced = self.traced
        segments = [traced[b].get(part) for b, part in reads]
        if any(segment is None for segment in segments):
            return be.nan  # failure isolation
        surface_number = _spot_surface(data)
        xs, ys = [], []
        for view, lo, hi in segments:
            x, y, _ = transform(
                view.x[surface_number, lo:hi],
                view.y[surface_number, lo:hi],
                view.z[surface_number, lo:hi],
                view.surfaces[surface_number],
            )
            xs.append(x)
            ys.append(y)
        return _extract_rms_spot(xs, ys, data, primary_index)


class _RowBuckets:
    """Operand indices and values of the rows still to be vectorized.

    Attributes:
        eq_idx: Indices of the scalar-target operands.
        eq_values: Their values.
        eq_targets: Their targets.
        other_idx: Indices of the bounded operands.
        other_residuals: Their weighted deltas.
        zero_idx: Indices of the zero-weight operands (exact zeros if kept).
    """

    __slots__ = (
        "eq_idx",
        "eq_values",
        "eq_targets",
        "other_idx",
        "other_residuals",
        "zero_idx",
    )

    def __init__(self) -> None:
        self.eq_idx: list[int] = []
        self.eq_values: list[Any] = []
        self.eq_targets: list[float] = []
        self.other_idx: list[int] = []
        self.other_residuals: list[Any] = []
        self.zero_idx: list[int] = []


def _bucket_rows(
    operands: list[Any],
    raw_values: list[Any],
    covered: list[bool],
    weights: list[float],
) -> _RowBuckets:
    """Sort the operands not yet covered into target, bounded and zero rows.

    Zero-weight operands are collected in ``zero_idx`` whether or not the
    caller keeps them.

    Raises:
        RuntimeError: If a weighted operand has no value.
    """
    rows = _RowBuckets()
    eq_idx, eq_values, eq_targets = rows.eq_idx, rows.eq_values, rows.eq_targets
    other_idx, other_residuals = rows.other_idx, rows.other_residuals
    for i, operand in enumerate(operands):
        if covered[i]:
            continue
        if weights[i] == 0.0:
            rows.zero_idx.append(i)
            continue
        value = raw_values[i]
        if value is None:
            raise RuntimeError(
                f"Operand {i} ({operand.operand_type}) was not evaluated"
            )
        if operand.target is None:
            other_idx.append(i)
            other_residuals.append(weights[i] * _compute_delta(operand, value))
            continue
        if be.size(value) == 1:
            value = be.ravel(value)[0]
        eq_idx.append(i)
        eq_values.append(value)
        eq_targets.append(float(operand.target))
    return rows


def _append_row_chunks(
    chunks: list[tuple[list[int], Any]],
    rows: _RowBuckets,
    weights: list[float],
    include_zero: bool,
) -> None:
    """Append the vectorized residuals of the bucketed rows to ``chunks``.

    Zero-weight rows are appended as exact zeros if ``include_zero``.
    """
    if rows.eq_idx:
        w = be.array([weights[i] for i in rows.eq_idx])
        targets = be.array(rows.eq_targets)
        chunks.append((rows.eq_idx, w * (be.stack(rows.eq_values) - targets)))
    if rows.other_idx:
        chunks.append((rows.other_idx, be.stack(rows.other_residuals)))
    if include_zero and rows.zero_idx:
        chunks.append((rows.zero_idx, be.zeros((len(rows.zero_idx),))))


def _join_chunks(chunks: list[tuple[list[int], Any]]) -> Any:
    """Join the residual chunks into one vector in operand order.

    Returns:
        A 1-D array, or None when there is no chunk.
    """
    if not chunks:
        return None
    order = [i for idx, _ in chunks for i in idx]
    residuals = (
        chunks[0][1]
        if len(chunks) == 1
        else be.concatenate([values for _, values in chunks])
    )
    permutation = sorted(range(len(order)), key=order.__getitem__)
    if permutation != list(range(len(order))):
        residuals = residuals[permutation]
    return residuals
