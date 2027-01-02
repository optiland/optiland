"""First-order changes in tolerancing operands from a single Jacobian."""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import pandas as pd

import optiland.backend as be
import optiland.optimization.evaluators as evaluators
from optiland.optimization.operand import Operand
from optiland.optimization.problem import OptimizationProblem
from optiland.optimization.scaling import IdentityScaler
from optiland.surfaces._detached_copy import seed_detached_copies
from optiland.tolerancing.perturbation import Perturbation, RangeSampler
from optiland.tolerancing.tolerance import Tolerance

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from optiland.optic import Optic
    from optiland.tolerancing.core import Tolerancing


class _ValueOperand(Operand):
    """Keep the residual equal to the measured value, even for zero weights."""

    def effective_weight(self, optic: Optic | None = None) -> float:
        """Bypass the field and wavelength factors applied by the optimizer."""
        return 1.0


def _check_range(index: int, perturbation: Perturbation) -> None:
    """Require two finite range endpoints without consuming a sample."""
    sampler = perturbation.sampler
    if not isinstance(sampler, RangeSampler):
        raise ValueError(
            f"Perturbation {index} uses {type(sampler).__name__}. "
            "Only range samplers are supported. Use RangeSampler."
        )
    if len(sampler.values) < 2:
        raise ValueError(f"Perturbation {index} needs at least 2 range samples.")
    if not all(be.isfinite(sampler.values[i]) for i in (0, -1)):
        raise ValueError(f"Perturbation {index} requires finite range endpoints.")


def _validate(system: Tolerancing) -> None:
    """Check that each column represents an independent variable."""
    if system.compensator.has_variables or system.quick_focus is not None:
        raise NotImplementedError(
            "Use SensitivityAnalysis for systems with compensators or quick focus."
        )
    if not system.operands:
        raise ValueError("No operands found in the tolerancing system.")
    if not system.perturbations:
        raise ValueError("No perturbations found in the tolerancing system.")

    # Adding a variable would silently remove a pickup driving the same target.
    targets = {
        (p.target_surface_idx, p.attr_type) for p in system.optic.pickups.pickups
    }
    seen = []
    for j, p in enumerate(system.perturbations):
        if isinstance(p, Tolerance):
            raise NotImplementedError(
                f"Perturbation {j} ({p.label}) was added with add_tolerance. "
                "Use SensitivityAnalysis for drawing tolerances."
            )
        if not isinstance(p, Perturbation):
            raise TypeError(f"Unsupported perturbation {j} ({type(p).__name__}).")
        _check_range(j, p)
        variable = p.variable
        if (variable.kwargs.get("surface_number"), variable.type) in targets:
            raise ValueError(f"Perturbation {j} ({p.label}) is controlled by a pickup.")
        # Both evaluators write all coordinates. A later write would mask the first.
        key = (variable.type, variable.kwargs)
        if key in seen:
            raise ValueError(
                f"Perturbations {seen.index(key)} and {j} duplicate a variable."
            )
        seen.append(key)


def _build_problem(system: Tolerancing) -> OptimizationProblem:
    """Copy the shared optic once and differentiate unscaled, raw measurements."""
    # Copy together so that variable writes and operand reads see the same optic.
    # The variables themselves can hold non-leaf tensors outside the optic.
    root = (
        system.optic,
        system.perturbations,
        [op.input_data for op in system.operands],
    )
    memo = {}
    if be.get_backend() == "torch":
        seed_detached_copies(root, memo)
    optic, perturbations, inputs = deepcopy(root, memo)
    for p in reversed(perturbations):
        p.reset()

    problem = OptimizationProblem(batching=False)
    for p in perturbations:
        v = p.variable
        problem.add_variable(
            optic,
            v.type,
            scaler=IdentityScaler(),
            min_val=v.min_val,
            max_val=v.max_val,
            **v.kwargs,
        )
    # Build the batch plan only after all unit-weight operands are in place.
    for op, data in zip(system.operands, inputs, strict=True):
        problem.operands.operands.append(
            _ValueOperand(op.operand_type, target=0.0, weight=1.0, input_data=data)
        )
    problem.enable_batching()
    return problem


def _evaluate(system: Tolerancing, names: list[str]) -> pd.DataFrame:
    """Compute one Jacobian and project each column onto its two signed offsets."""
    problem = _build_problem(system)
    try:
        if be.get_backend() == "torch":
            evaluator = evaluators.AutogradEvaluator(problem, on_failure="raise")
        else:
            evaluator = evaluators.FiniteDiffEvaluator(
                problem, scheme="central", on_failure="raise"
            )
        x0 = evaluator.read_x()
        if not be.all(be.isfinite(x0)):
            raise ValueError("Perturbation nominal values must be finite.")
        jacobian = be.to_numpy(evaluator.jacobian(x0))
        nominal = be.to_numpy(x0)
    finally:
        problem.variables.release_graphs()

    if jacobian.shape != (len(names), len(system.perturbations)):
        raise ValueError("Each tolerancing operand must return one scalar.")

    rows = []
    for j, p in enumerate(system.perturbations):
        values = p.sampler.values
        start = values[0].item() - nominal[j]
        end = values[-1].item() - nominal[j]
        for i, name in enumerate(names):
            slope = jacobian[i, j]
            rows.append(
                {
                    "operand_index": i,
                    "operand": name,
                    "perturbation_index": j,
                    "perturbation": p.label,
                    "nominal_value": nominal[j],
                    "sensitivity": slope,
                    "delta_start": start,
                    "delta_end": end,
                    "predicted_change_start": slope * start,
                    "predicted_change_end": slope * end,
                }
            )
    return pd.DataFrame(rows)


class GradientSensitivityAnalysis:
    """Estimate the signed changes at both ends of each perturbation range.

    Rows of the Jacobian correspond to scalar operand values and columns to
    independent perturbation variables, both in registration order. NumPy
    uses central differences and torch uses autograd at the nominal design.
    Use ``SensitivityAnalysis`` to check nonlinear responses or compensation.

    Args:
        tolerancing: An uncompensated system with ``RangeSampler`` perturbations.

    Attributes:
        operand_names: Indexed operand labels for the results table.

    Raises:
        ValueError: For missing inputs, invalid ranges or dependent variables.
        NotImplementedError: For compensators or ``add_tolerance`` entries.
        TypeError: For an unknown perturbation class.
    """

    def __init__(self, tolerancing: Tolerancing) -> None:
        _validate(tolerancing)
        self.tolerancing = tolerancing
        self.operand_names = self._names()
        self._results = pd.DataFrame()

    def _names(self) -> list[str]:
        return [f"{i}: {op}" for i, op in enumerate(self.tolerancing.operands)]

    def run(self) -> None:
        """Evaluate a copy at nominal, leaving the optic and samplers unchanged.

        The system is validated again in case its configuration changed.
        If evaluation fails, the exception propagates and the last successful
        table remains available.
        """
        _validate(self.tolerancing)
        names = self._names()
        # Both problem construction and parameter synchronization can enable gradients.
        mode = (
            be.grad_mode.temporary_enable()
            if be.get_backend() == "torch"
            else nullcontext()
        )
        with mode:
            results = _evaluate(self.tolerancing, names)
        self.operand_names, self._results = names, results

    def get_results(self) -> pd.DataFrame:
        """Return signed first-order predictions in operand units.

        Returns:
            One row per perturbation and operand. ``nominal_value`` is the
            variable coordinate. ``sensitivity`` is the operand derivative
            per unit of that coordinate. ``predicted_change_start`` and
            ``predicted_change_end`` multiply the slope by ``delta_start``
            and ``delta_end``, the signed offsets from nominal.

        Raises:
            RuntimeError: If there is no completed run.
        """
        if self._results.empty:
            raise RuntimeError("No results. Call run() first.")
        return self._results

    def view(
        self,
        figsize: tuple[float, float] | None = None,
        cmap: str = "magma",
    ) -> tuple[Figure, Axes]:
        """Plot the larger absolute endpoint prediction for each pair.

        Args:
            figsize: Figure size in inches. Defaults to a size based on the grid.
            cmap: Matplotlib colormap for the magnitudes.

        Returns:
            Figure and axes with operands in rows and perturbations in columns.

        Raises:
            RuntimeError: If there is no completed run.
        """
        table = self.get_results()
        changes = table[["predicted_change_start", "predicted_change_end"]]
        # Index by position since different variables can share a display label.
        grid = table.assign(change=changes.abs().max(axis=1, skipna=False)).pivot(
            index="operand_index", columns="perturbation_index", values="change"
        )
        labels = table.drop_duplicates("perturbation_index").set_index(
            "perturbation_index"
        )
        m, n = grid.shape
        if figsize is None:
            figsize = (max(6, 2 + 1.6 * n), 3 + 0.55 * m)
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
        image = ax.imshow(grid, cmap=cmap, aspect="auto", vmin=0)
        ax.set_xticks(
            range(n), labels.loc[grid.columns, "perturbation"], rotation=30, ha="right"
        )
        ax.set_yticks(range(m), self.operand_names)
        for i in range(m):
            for j in range(n):
                value = grid.iat[i, j]
                r, g, b, _ = image.to_rgba(value)
                ink = "black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else "white"
                ax.text(j, i, f"{value:.3g}", ha="center", va="center", color=ink)
        fig.colorbar(image, ax=ax, label="Max. |predicted change| (operand units)")
        return fig, ax
