"""Color optical components by the local sensitivity of the merit function."""

from __future__ import annotations

from collections import defaultdict
from importlib import import_module
from math import isfinite
from typing import TYPE_CHECKING, Literal

import optiland.backend as be
from optiland.visualization.coloring.components import ComponentColorizer, ComponentRef
from optiland.visualization.coloring.scale import RGBA, ColorScale

if TYPE_CHECKING:
    from collections.abc import Sequence

    from optiland.optic import Optic
    from optiland.optimization.problem import OptimizationProblem


class MeritSensitivityColorizer(ComponentColorizer):
    """Map absolute merit derivatives in scaled coordinates to component colors.

    Args:
        problem: Optimization problem evaluated at the current design.
        aggregate: Combine variable magnitudes within each surface and then
            across the surfaces of each component by maximum or sum.
        scale: Optional color mapping. Defaults to magma with automatic limits.
    """

    def __init__(
        self,
        problem: OptimizationProblem,
        aggregate: Literal["max", "sum"] = "max",
        scale: ColorScale | None = None,
    ) -> None:
        if aggregate not in ("max", "sum"):
            raise ValueError("aggregate must be 'max' or 'sum'")
        self._problem = problem
        self._reduce = max if aggregate == "max" else sum
        self._requested_scale = scale or ColorScale(cmap="magma", label="|dMF/dx|")
        self._scale: ColorScale | None = None
        self._colors: dict[ComponentRef, RGBA] = {}

    def _magnitudes(self) -> list[float]:
        # Evaluators need real NumPy at import time, while autodoc mocks it.
        evaluators = import_module("optiland.optimization.evaluators")
        if be.get_backend() == "torch":
            # Parameter synchronization enables gradients during construction.
            with be.grad_mode.temporary_enable():
                evaluator = evaluators.AutogradEvaluator(self._problem)
        else:
            evaluator = evaluators.FiniteDiffEvaluator(self._problem, scheme="central")

        x = evaluator.read_x()
        # Restoring scaled x can introduce rounding in the inverse transform.
        variables = self._problem.variables
        original = [v.variable.get_value() for v in variables]
        try:
            r = evaluator.residuals(x)
            jacobian = evaluator.jacobian(x, r)
            return be.to_numpy(be.abs(2 * jacobian.T @ r)).tolist()
        finally:
            variables.release_graphs()
            for var, value in zip(variables, original, strict=True):
                var.variable.update_value(value)
            self._problem.update_optics()

    def prepare(self, optic: Optic, refs: Sequence[ComponentRef]) -> None:
        """Evaluate the current design once and cache colors for this draw."""
        self._colors.clear()
        self._scale = None
        variables = self._problem.variables
        if not refs or not variables:
            return

        by_surface: dict[int, list[float]] = defaultdict(list)
        magnitudes = self._magnitudes()
        for var, magnitude in zip(variables, magnitudes, strict=True):
            index = getattr(var, "surface_number", None)
            if var.optic is optic and index is not None and isfinite(magnitude):
                if index < 0:
                    index += len(optic.surfaces)
                by_surface[index].append(magnitude)

        surfaces = {i: self._reduce(values) for i, values in by_surface.items()}
        values = {}
        for ref in refs:
            parts = [surfaces[i] for i in ref.surface_indices if i in surfaces]
            if parts:
                values[ref] = self._reduce(parts)
        if values:
            scores = list(values.values())
            self._scale = self._requested_scale.resolved(scores)
            for ref, row in zip(values, self._scale.to_rgba(scores), strict=True):
                self._colors[ref] = tuple(float(channel) for channel in row)

    def color_for(self, ref: ComponentRef) -> RGBA | None:
        """Return the cached color or None for a component with no variables."""
        return self._colors.get(ref)

    @property
    def scale(self) -> ColorScale | None:
        """Resolved mapping for the current layout's colorbar."""
        return self._scale
