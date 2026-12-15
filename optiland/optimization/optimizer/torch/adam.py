"""Torch Adam Optimizer

This module contains an implementation of the Adam optimizer for PyTorch.

Kramer Harrison, 2025
"""

from __future__ import annotations

from .base import _TorchSchedulerOptimizer


class TorchAdamOptimizer(_TorchSchedulerOptimizer):
    """
    An optimizer that uses the PyTorch Adam algorithm.

    This optimizer leverages automatic differentiation to perform gradient-based
    optimization on an OptimizationProblem.
    """

    _optim_name = "Adam"
