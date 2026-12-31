"""Torch Base Optimizer

This module contains a base class for all PyTorch-based optimizers.

Kramer Harrison, 2025
"""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from types import SimpleNamespace
from typing import TYPE_CHECKING

try:
    import torch
    import torch.optim as optim
    from torch.optim.lr_scheduler import ExponentialLR, LRScheduler
except (ImportError, ModuleNotFoundError):
    torch = None
    optim = None
    ExponentialLR = None
    LRScheduler = None

import optiland.backend as be
from optiland.optimization.failure import reject_hard_constraints
from optiland.optimization.variable.base import constant_copy

from ..base import BaseOptimizer
from ..live_plotter import LiveOptimizationPlotter

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...problem import OptimizationProblem


def _all_finite(tensors: list[torch.Tensor]) -> bool:
    """Return whether every entry of every tensor is finite.

    The tensors are joined first, so that the whole check costs one transfer
    to Python and not one per parameter.
    """
    if not tensors:
        return True
    joined = torch.cat([t.reshape(-1) for t in tensors])
    return bool(torch.isfinite(joined).all())


class _BestPoint:
    """The lowest finite loss of a run and the parameters that gave it.

    A point inside the bounds beats one outside them, whatever its loss.
    """

    def __init__(self) -> None:
        self.loss = math.inf
        self.feasible = True  # False while the kept point breaks a bound
        self._params: list[torch.Tensor] | None = None

    def record(
        self, loss: float, params: list[torch.nn.Parameter], feasible: bool
    ) -> None:
        """Keep a copy of ``params`` if ``loss`` is finite and the best yet.

        Only the first point of a run can be outside the bounds, so a kept
        infeasible point is replaced by any later one.
        """
        if math.isfinite(loss) and (loss < self.loss or not self.feasible):
            self.loss = loss
            self.feasible = feasible
            self._params = [p.detach().clone() for p in params]

    def restore(self, params: list[torch.nn.Parameter]) -> bool:
        """Write the kept copy into ``params``.

        Returns:
            bool: False if no finite loss was recorded; ``params`` then keep
                their values.
        """
        if self._params is None:
            return False
        with torch.no_grad():
            for param, best in zip(params, self._params, strict=True):
                param.copy_(best)
        return True


class TorchBaseOptimizer(BaseOptimizer, ABC):
    """
    A base class for all PyTorch-based optimizers.

    This class handles the common setup and optimization loop logic for any
    optimizer using the PyTorch backend.
    """

    def __init__(self, problem: OptimizationProblem):
        super().__init__(problem)
        if be.get_backend() != "torch":
            raise RuntimeError(
                f"{self.__class__.__name__} requires the 'torch' backend."
            )

        # Ensure gradients are enabled for PyTorch operations
        if not be.grad_mode.requires_grad:
            warnings.warn("Gradient tracking is enabled for PyTorch.", stacklevel=2)
            be.grad_mode.enable()

        # Initialize parameters as torch.nn.Parameter objects
        # Use var.value (scaled) to match the scaled bounds from var.bounds.
        # They get their own memory, because the optimizer steps them in place.
        initial_params = [var.value for var in self.problem.variables]
        self.params = [
            torch.nn.Parameter(constant_copy(be.array(p))) for p in initial_params
        ]

    @abstractmethod
    def _create_optimizer_and_scheduler(
        self, lr: float, gamma: float
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
        """
        Creates and returns the specific PyTorch optimizer and learning rate scheduler.
        Subclasses must implement this method.

        Args:
            lr (float): The learning rate.
            gamma (float): The decay factor for the learning rate.

        Returns:
            tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]: The
                optimizer and learning rate scheduler.
        """
        raise NotImplementedError

    def _apply_bounds(self):
        """
        Applies the defined bounds to the parameters in-place.
        This is called after each optimizer step to enforce constraints.
        """
        with torch.no_grad():
            for i, param in enumerate(self.params):
                var = self.problem.variables[i]
                min_val, max_val = var.bounds

                # Clamp the parameter data to the defined bounds
                if min_val is not None and max_val is not None:
                    param.data.clamp_(min_val, max_val)
                elif min_val is not None:
                    param.data.clamp_(min=min_val)
                elif max_val is not None:
                    param.data.clamp_(max=max_val)

    def _within_bounds(self) -> bool:
        """Return whether every parameter lies inside its variable's bounds."""
        for param, var in zip(self.params, self.problem.variables, strict=True):
            min_val, max_val = var.bounds
            if min_val is not None and not bool((param >= min_val).all()):
                return False
            if max_val is not None and not bool((param <= max_val).all()):
                return False
        return True

    def _update_model(self) -> None:
        """Write the current parameters into the optics.

        ``Variable.update`` inverse-scales from scaled space. The graph of the
        last step is dropped from shared arrays first, so that the next
        backward pass does not run into it.
        """
        self.problem.variables.release_graphs()
        for k, param in enumerate(self.params):
            self.problem.variables[k].update(param)
        self.problem.update_optics()

    def _guarded_step(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        loss: torch.Tensor,
        value: float,
    ) -> str | None:
        """Take one optimizer step unless it would use non-finite numbers.

        Args:
            optimizer: The torch optimizer.
            scheduler: The learning rate scheduler.
            loss: The merit at the current parameters.
            value: ``loss`` as a Python float.

        Returns:
            str | None: What was non-finite (``"loss"``, ``"gradient"`` or
                ``"parameters"``), or None if the step is sound.
        """
        if not math.isfinite(value):
            return "loss"

        loss.backward()
        if not _all_finite([p.grad for p in self.params if p.grad is not None]):
            return "gradient"
        optimizer.step()

        # Enforce constraints on the scaled parameters.
        self._apply_bounds()
        scheduler.step()

        return None if _all_finite([p.detach() for p in self.params]) else "parameters"

    def _finish_run(
        self,
        best: _BestPoint,
        n_steps: int,
        failure: tuple[int, str] | None,
        last_loss: float,
    ) -> float:
        """Leave the model at the parameters that the run returns.

        A run that completed is evaluated at its last parameters. A run that
        stopped early is not evaluated again.

        Args:
            best: The lowest finite loss of the run and its parameters.
            n_steps: The number of steps that were asked for.
            failure: The step, counted from 1, and the non-finite quantity that
                stopped the run, or None if it completed.
            last_loss: The loss of the last step taken.

        Returns:
            float: The merit of the returned parameters.
        """
        if failure is None:
            self._update_model()
            last_loss = self.problem.sum_squared().item()
            if n_steps and not math.isfinite(last_loss):
                failure = (n_steps, "loss")

        # "<=" is False for a NaN merit, so that one counts as worse. A kept
        # point outside the bounds never replaces the end of a completed run.
        if failure is None and (last_loss <= best.loss or not best.feasible):
            return last_loss

        restored = best.restore(self.params)
        self._update_model()
        if failure is not None:
            step, what = failure
            outcome = (
                "The parameters with the lowest finite loss were restored."
                if restored
                else "No finite loss was seen; the starting parameters were restored."
            )
            warnings.warn(
                f"{type(self).__name__} met a non-finite {what} at step {step}. "
                f"{outcome} Lower lr or add bounds to the variables.",
                UserWarning,
                # Skip this method, optimize() and its optimization_run wrapper.
                stacklevel=4,
            )
        return best.loss if restored else last_loss

    def optimize(
        self,
        n_steps: int = 100,
        lr: float = 1e-2,
        gamma: float = 0.99,
        disp: bool = True,
        plot: bool = False,
        callback: Callable[[int, float], None] | None = None,
    ):
        """
        Runs the optimization loop.

        The run stops early at the first non-finite loss, gradient or parameter,
        and a ``UserWarning`` is given.

        Args:
            n_steps (int): The number of optimization steps.
            lr (float): The learning rate.
            gamma (float): The decay factor for the learning rate.
            disp (bool): Whether to display progress.
            plot: If True, update live plots during optimization.
            callback (Callable[[int, float], None] | None): A callback function to
                be called after each step with the current step and loss value.

        Returns:
            SimpleNamespace: ``fun``, the final merit, and ``x``, the final
                scaled parameters.

        Notes:
            If the run stops early, or the final merit is non-finite or higher
            than the lowest merit seen, the parameters with the lowest finite
            merit are restored and ``fun`` is that merit. A finite run that ends
            worse than its best is restored without a warning. Starting
            parameters outside their bounds are restored only if the run stopped
            before any point inside the bounds had a finite merit.
        """
        reject_hard_constraints(self.problem, type(self).__name__)
        optimizer, scheduler = self._create_optimizer_and_scheduler(lr, gamma)

        live_plotter: LiveOptimizationPlotter | None = None
        if plot:
            live_plotter = LiveOptimizationPlotter(self)
            live_plotter.initialize()

        best = _BestPoint()
        failure: tuple[int, str] | None = None  # step number and quantity
        value = math.nan

        with be.grad_mode.temporary_enable():
            for i in range(n_steps):
                optimizer.zero_grad()

                # 1. Update the model from the current nn.Parameter values.
                self._update_model()

                # 2. Compute loss from the updated model. It belongs to the
                # parameters before this step, so record it before stepping.
                loss = self.problem.sum_squared()
                value = loss.item()
                # Every step ends inside the bounds, so only the start can
                # be outside them.
                best.record(value, self.params, i > 0 or self._within_bounds())

                # 3. Backpropagate and step.
                what = self._guarded_step(optimizer, scheduler, loss, value)

                # 4. Call the user-provided callback, also for a failed step, so
                # that callers can count it.
                if callback:
                    callback(i, value)
                if what is not None:
                    failure = (i + 1, what)
                    break
                if live_plotter is not None:
                    live_plotter.update()

                # 5. Print loss if display is enabled.
                if disp and (i % 10 == 0 or i == n_steps - 1):
                    print(f"  Step {i + 1:04d}/{n_steps}, Loss: {value:.6f}")

        final_loss = self._finish_run(best, n_steps, failure, value)

        if live_plotter is not None:
            live_plotter.update()
            live_plotter.finalize()

        return SimpleNamespace(fun=final_loss, x=[p.item() for p in self.params])


class _TorchSchedulerOptimizer(TorchBaseOptimizer):
    """Private base for optimizers built from a ``torch.optim`` class.

    Subclasses set ``_optim_name`` to the name of the ``torch.optim`` class. The
    optimizer is paired with an ``ExponentialLR`` scheduler.
    """

    _optim_name: str = ""

    def _create_optimizer_and_scheduler(
        self, lr: float, gamma: float
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
        """
        Creates and returns the optimizer and an ExponentialLR scheduler.

        Args:
            lr (float): The learning rate.
            gamma (float): The decay factor for the learning rate.

        Returns:
            tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]: The
                optimizer and learning rate scheduler.
        """
        optimizer = getattr(optim, self._optim_name)(self.params, lr=lr)
        scheduler = ExponentialLR(optimizer, gamma=gamma)
        return optimizer, scheduler
