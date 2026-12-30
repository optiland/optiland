"""Batched Ray Evaluator Module

This module provides the BatchedRayEvaluator class which accelerates
optimization by eliminating redundant ray tracing through intelligent batching
of operand evaluations.

The evaluator analyzes optimization problems to group every operand that
requires real rays with the same optic and wavelength into one super-bundle:
single-ray operands and the pupil samples of all ``rms_spot_size`` operands are
traced together in one ``optic.trace_generic`` call, and each operand reads its
slice of the shared result. ``wavelength="all"`` spot operands are split into
one sub-job per wavelength, merged into the matching bundles. The rays of
residual blocks join the same bundles. Each evaluation runs inside one
evaluation epoch, so per-design work is done once.

This approach works with both NumPy and PyTorch backends and preserves
automatic differentiation (autograd) by indexing directly into the traced
tensor data.

Kramer Harrison, 2025
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland import _epoch
from optiland.optimization._batched_bundle import (  # noqa: F401 (re-exported)
    _RAY_ATTRS,
    _SPOT_ATTRS,
    _BundleJob,
    _BundlePart,
    _PupilSegment,
    _TraceView,
)
from optiland.optimization._batched_extract import (  # noqa: F401 (re-exported)
    _NAN_POLICIES,
    _compute_delta,
    _extract_aoi,
    _extract_rms_spot,
    _extract_value_generic,
    _spot_surface,
)
from optiland.optimization._batched_plan import (  # noqa: F401 (re-exported)
    _GENERIC_ATTRS,
    _TRACE_GENERIC_OPERANDS,
    _TRACE_OPERANDS,
    _make_generic_trace_key,
    _make_trace_key,
    _PlanBuilder,
)
from optiland.optimization._batched_rows import (
    _append_row_chunks,
    _bucket_rows,
    _Evaluation,
    _join_chunks,
)
from optiland.optimization.block.base import BlockContext, evaluate_blocks
from optiland.optimization.failure import MACHINE_ERRORS
from optiland.optimization.operand.operand import operand_registry

if TYPE_CHECKING:
    from optiland.optimization.problem import OptimizationProblem


class BatchedRayEvaluator:
    """High-performance evaluator for optimization problems using batched
    ray tracing.

    This evaluator analyses the optimization problem to identify operands that
    can share ray traces, groups them into one super-bundle per optic and
    wavelength, and provides ``fun_array`` / ``sum_squared`` methods that
    compute all operand values efficiently.

    A bundle whose trace fails is retraced part by part, so a failure marks
    only the operands of the failing part as non-finite (NaN). The
    ``MACHINE_ERRORS`` are raised instead.

    The evaluator is fully compatible with both NumPy and PyTorch backends.
    When using PyTorch, the autograd computation graph is preserved because
    operand values are extracted by indexing into the traced tensor arrays
    (no detach / clone operations).

    Usage::

        problem = OptimizationProblem()
        # ... add operands and variables ...

        evaluator = BatchedRayEvaluator(problem)

        # Use instead of problem.sum_squared()
        loss = evaluator.sum_squared()

    Args:
        problem: The optimization problem to evaluate.
    """

    def __init__(self, problem: OptimizationProblem):
        self.problem = problem

        # Jobs populated by _analyze: one super-bundle per (optic, wavelength)
        self._bundles: list[_BundleJob] = []

        # Per-operand evaluation strategy:
        #   ("generic", bundle_idx, ray_index)
        #   ("distribution", primary_index, reads) -- reads: [(bundle, part)];
        #       primary_index is None unless wavelength="all"
        #   ("direct", None, None)   -- standard evaluation
        self._operand_plan: list[tuple[str, Any, Any]] = []

        # Per bundle: {attr: (operand indices, surfaces, ray indices)} of the
        # single-ray operands read straight from one ray attribute.
        self._attr_groups: list[dict[str, tuple[list, list, list]]] = []

        # Optics referenced by the operands (epoch debug guard), optics with
        # wavelength="all" operands, and the wavelength sets they expanded to.
        self._optics: tuple = ()
        self._all_optics: tuple = ()
        self._wavelength_signature: tuple = ()

        # Per block request key: (bundle index, part), and the blocks planned
        self._block_reads: dict[Any, tuple[int, int]] = {}
        self._block_ids: tuple[int, ...] = ()

        self._analyze()

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    def _all_operands(self) -> list[Any]:
        """The merit operands followed by one target operand per constraint row.

        Constraint rows are planned with the merit so they share its bundles.
        """
        return [*self.problem.operands, *self.problem.constraints.row_operands]

    def _analyze(self):
        """Analyse the problem and create batching plan."""
        plan = _PlanBuilder(self._all_operands(), self.problem.residual_blocks).build()
        self._bundles = plan.bundles
        self._operand_plan = plan.operand_plan
        self._attr_groups = plan.attr_groups
        self._optics = tuple(plan.optics.values())
        self._all_optics = tuple(plan.all_optics.values())
        self._block_reads = plan.block_reads
        self._block_ids = self._current_block_ids()
        self._wavelength_signature = self._current_wavelength_signature()

    def _current_block_ids(self) -> tuple[int, ...]:
        return tuple(id(block) for block in self.problem.residual_blocks)

    def _current_wavelength_signature(self) -> tuple:
        """Wavelength sets of the optics with ``wavelength="all"`` operands."""
        return tuple(
            (
                tuple(optic.wavelengths.get_wavelengths()),
                optic.wavelengths.primary_index,
            )
            for optic in self._all_optics
        )

    # ------------------------------------------------------------------
    # Re-analysis (if the problem structure has changed)
    # ------------------------------------------------------------------

    def refresh(self):
        """Re-analyse the problem.

        Call this if operands or variables have been added/removed since
        the evaluator was created.
        """
        self._analyze()

    def _ensure_plan_current(self) -> None:
        """Rebuild the plan when the problem size or a wavelength set changed."""
        if (
            len(self._operand_plan) != len(self._all_operands())
            or self._block_ids != self._current_block_ids()
            or (
                self._all_optics
                and self._current_wavelength_signature() != self._wavelength_signature
            )
        ):
            self._analyze()

    @staticmethod
    def _safe_execute(job):
        """Execute a trace job and return ``None`` on trace failures."""
        try:
            return job.execute()
        except MACHINE_ERRORS:
            raise
        except Exception:
            return None

    def _trace_bundle(self, job: _BundleJob) -> dict[int, tuple[Any, int, int]]:
        """Trace a bundle; return ``{part: (view, start, stop)}`` per traced part.

        A bundle that fails as a whole is retraced part by part, so only the
        parts that fail on their own are missing from the result.

        Single rays are read before the next bundle is traced; spot and block
        data is read after all bundles, so it is prefetched here.
        """
        parts = job.parts
        surface_group = self._safe_execute(job)
        if surface_group is not None:
            view = _TraceView(surface_group, job.segment_attrs if job.segments else ())
            # Part 0 (the single rays) always starts the bundle
            return {
                part: (view, *job.offsets.get(part, (0, len(job.ray_params))))
                for part in parts
            }

        reads: dict[int, tuple[Any, int, int]] = {}
        if len(parts) > 1:
            for part in parts:
                surface_group = self._safe_execute(_BundlePart(job, part))
                if surface_group is not None:
                    # Later parts overwrite the surface group: read now
                    prefetch = _RAY_ATTRS if part == 0 else job.segment_attrs
                    view = _TraceView(surface_group, prefetch)
                    reads[part] = (view, *job.offsets[part])
        return reads

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _evaluate_direct_operands(
        self, raw_values: list[Any], weights: list[float] | None = None
    ) -> None:
        """Populate values for non-ray operands evaluated directly."""
        for i, operand in enumerate(self._all_operands()):
            if raw_values[i] is not None:
                continue
            plan_type, _, _ = self._operand_plan[i]
            if plan_type == "direct":
                # Match OptimizationProblem.fun_array semantics: zero-effective-
                # weight operands are excluded and should not be evaluated.
                weight = operand.effective_weight() if weights is None else weights[i]
                if weight == 0.0:
                    continue
                metric_fn = operand_registry.get(operand.operand_type)
                if metric_fn is None:
                    raise ValueError(f"Unknown operand type: {operand.operand_type}")
                raw_values[i] = metric_fn(**operand.input_data)

    def _start_evaluation(self, constraints: bool) -> _Evaluation:
        """Operands and effective weights of one evaluation.

        Without ``constraints``, the constraint rows keep their rays in the
        bundles but nothing reads them (zero weight).
        """
        operands = self._all_operands()
        weights = [operand.effective_weight() for operand in operands]
        if not constraints:
            count = len(self.problem.operands)
            weights[count:] = [0.0] * (len(operands) - count)
        return _Evaluation(operands, weights)

    def _residuals(self, include_zero: bool, constraints: bool = False):
        """Residuals ``effective_weight * delta`` of the operands, in order,
        then the rows of the residual blocks.

        Args:
            include_zero: Keep zero-effective-weight operands as exact zeros
                (``residual_vector``) instead of dropping them
                (``fun_array``).
            constraints: Append the unsigned constraint rows.

        Returns:
            A 1-D array, or None when no operand contributes.
        """
        self._ensure_plan_current()
        evaluation = self._start_evaluation(constraints)

        # --- 1. Super-bundles: one trace per (optic, wavelength) ---
        for b, job in enumerate(self._bundles):
            reads = self._trace_bundle(job)
            evaluation.traced.append(reads)
            if job.ray_params:
                read = reads.get(0)
                evaluation.add_vectorized(self._attr_groups[b], read)
                evaluation.add_single_rays(job, read)

        # --- 2. Spot operands: slices of the bundles ---
        evaluation.add_spots(self._operand_plan)

        # --- 3. Direct operands ---
        self._evaluate_direct_operands(evaluation.raw_values, evaluation.weights)

        count = len(evaluation.operands)
        if not constraints:
            count = len(self.problem.operands)
        rows = self._assemble(
            evaluation.raw_values[:count],
            evaluation.chunks,
            evaluation.covered[:count],
            evaluation.weights[:count],
            include_zero,
        )
        return self._with_blocks(rows, evaluation.traced, constraints)

    def _with_blocks(self, rows: Any, traced: list[dict], constraints: bool) -> Any:
        """Insert the block rows after the merit operands, before any constraint."""
        blocks = self.problem.residual_blocks
        if not blocks:
            return rows
        reads = {
            key: traced[b].get(part) for key, (b, part) in self._block_reads.items()
        }
        block_rows = evaluate_blocks(blocks, BlockContext(reads))
        if rows is None:
            return block_rows
        stop = rows.shape[0] - (self.problem.constraints.n_rows if constraints else 0)
        return be.concatenate([rows[:stop], block_rows, rows[stop:]])

    def _assemble(
        self,
        raw_values: list[Any],
        chunks: list[tuple[list[int], Any]],
        covered: list[bool],
        weights: list[float],
        include_zero: bool,
    ):
        """Join vectorized and scalar residuals into one vector in operand order.

        The operands covered are the first ``len(weights)`` ones.

        Returns:
            A 1-D array, or None when no operand contributes.
        """
        operands = self._all_operands()[: len(weights)]
        rows = _bucket_rows(operands, raw_values, covered, weights)
        _append_row_chunks(chunks, rows, weights, include_zero)
        return _join_chunks(chunks)

    def fun_array(self):
        """Compute contribution terms for each active operand.

        This is the batched equivalent of
        ``OptimizationProblem.fun_array()``.

        All ray operands of one (optic, wavelength) share one trace; operand
        values are extracted right after each trace, before the next trace
        overwrites the shared ``surface_group`` state.
        """
        with _epoch.evaluation_epoch(self._optics):
            residuals = self._residuals(include_zero=False)
        if residuals is None:
            return be.array([0.0])
        return residuals**2

    def residual_vector(self):
        """Compute the vector of weighted operand deltas (unsquared).

        Returns a 1-D array whose *i*-th element is ``weight_i * delta_i``
        for each operand. This is the residual vector **r** needed by
        least-squares algorithms such as Levenberg-Marquardt.

        All ray operands of one (optic, wavelength) share one trace; operand
        values are extracted right after each trace, before the next trace
        overwrites the shared ``surface_group`` state.
        """
        with _epoch.evaluation_epoch(self._optics):
            residuals = self._residuals(include_zero=True)
        if residuals is None:
            return be.array([])
        return residuals

    def residuals_and_constraints(self):
        """Residuals followed by signed constraint rows, from one evaluation.

        Same epoch and same bundles for both. A constraint row is
        ``sign * effective_weight * (value - limit)``.
        """
        with _epoch.evaluation_epoch(self._optics):
            values = self._residuals(include_zero=True, constraints=True)
        if values is None:
            return be.array([])
        signs = [1.0] * self.problem.num_residuals + self.problem.constraints.signs
        return values * be.array(signs)

    def sum_squared(self):
        """Compute the sum of squared weighted deltas.

        This is the batched equivalent of
        ``OptimizationProblem.sum_squared()``.
        """
        with _epoch.evaluation_epoch(self._optics):
            return be.sum(self.fun_array())

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    _compute_delta = staticmethod(_compute_delta)
