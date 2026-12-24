# flake8: noqa

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

from .variable import (
    VariableBehavior,
    RadiusVariable,
    ConicVariable,
    ThicknessVariable,
    IndexVariable,
    AsphereCoeffVariable,
    PolynomialCoeffVariable,
    ChebyshevCoeffVariable,
    Variable,
)
from .operand import ParaxialOperand, AberrationOperand, RayOperand, Operand
from .constraint import Constraint, ConstraintManager
from .block import BlockContext, BundleRequest, DefaultMeritBlock, ResidualBlock
from .problem import OptimizationProblem
from .api import minimize
from .multistart import (
    MultiStartOptions,
    MultiStartResult,
    MultiStartRun,
    multi_start,
    perturbed_starts,
)
from .state import OptimizationResult
from .failure import ConfigurationError
from .observers import (
    CancelToken,
    CheckpointObserver,
    ConsoleObserver,
    HistoryObserver,
    Observer,
)
from .stopping import (
    CostTolerance,
    GradNormTolerance,
    MaxEvals,
    MaxIter,
    StepStall,
    StoppingCriterion,
)
from .optimizer.scipy import (
    OptimizerGeneric,
    LeastSquares,
    DualAnnealing,
    DifferentialEvolution,
    SHGO,
    BasinHopping,
    GlassExpert,
    OrthogonalDescent,
)

from .optimizer.scipy import glass_expert

from .optimizer.custom import (
    CMAES,
    IteratedLocalSearch,
    ParticleSwarm,
)

import sys

optimization = sys.modules[__name__]

if TYPE_CHECKING:
    from .optimizer.torch.adam import TorchAdamOptimizer
    from .optimizer.torch.sgd import TorchSGDOptimizer

# Loaded on first access, because their modules import torch.
_TORCH_OPTIMIZERS = {
    "TorchAdamOptimizer": ".optimizer.torch.adam",
    "TorchSGDOptimizer": ".optimizer.torch.sgd",
}


def _torch_optimizer(name: str) -> type | None:
    """Return a torch optimizer class, or None if its module does not load."""
    try:
        return getattr(_import_module(_TORCH_OPTIMIZERS[name], __name__), name)
    except (ImportError, OSError):
        return None


def __getattr__(name: str) -> type | list[str]:
    """Load the torch optimizers on first access."""
    if name in _TORCH_OPTIMIZERS and (found := _torch_optimizer(name)) is not None:
        return found
    if name == "__all__":
        # ``import *`` reads this name. It must still give the torch optimizers.
        lazy = [key for key in _TORCH_OPTIMIZERS if _torch_optimizer(key) is not None]
        return [key for key in globals() if not key.startswith("_")] + lazy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List the torch optimizers too, without loading them."""
    return sorted({*globals(), *_TORCH_OPTIMIZERS})
