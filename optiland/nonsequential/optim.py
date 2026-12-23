"""Torch-native optimization of non-sequential scenes.

Differentiable detector losses and :class:`NSQOptimizationProblem`, a small
loop that rebuilds a scene from optimizable parameters, traces it, scores the
detector image and takes an optimizer step. It works on any backend that
supports gradients (Torch today; a plugin backend later) through the same
object API: the problem only calls ``scene.trace`` and ``loss.backward()``.

Losses read the attached detector buffer (``IrradianceMap.data``), so the
gradient flows through the detector's bilinear or Gaussian splat. A ``hard``
splat detector has no gradient.

Kramer Harrison, 2026
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

import optiland.backend as be
from optiland.geometries.bspline_sag import BSplineSagGeometry

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def _irradiance_map(result: Any, detector: str | None = None) -> Any:
    """Return the ``IrradianceMap`` of ``result``.

    Args:
        result: An ``IrradianceMap`` or a ``SimulationResult``.
        detector: Detector name, needed for a ``SimulationResult`` with more
            than one detector.

    Returns:
        The irradiance map.

    Raises:
        ValueError: If the detector cannot be resolved or has no attached buffer.
    """
    if hasattr(result, "detectors"):
        dets = result.detectors
        if detector is None:
            if len(dets) != 1:
                raise ValueError(
                    f"Result has detectors {sorted(dets)}; pass detector=<name>."
                )
            detector = next(iter(dets))
        result = dets[detector]
    if getattr(result, "data", None) is None:
        raise ValueError("The detector result has no attached flux buffer.")
    return result


def _image(result: Any, detector: str | None) -> Any:
    """Attached flux image of shape ``(ny, nx)``."""
    imap = _irradiance_map(result, detector)
    ny, nx = len(imap.y_coords), len(imap.x_coords)
    return be.reshape(imap.data, (ny, nx))


def _target_image(target: Any, shape: tuple[int, int]) -> Any:
    """Target as a backend array; ``target`` may be a callable ``(ny, nx) -> array``."""
    if callable(target):
        target = target(*shape)
    arr = be.array(np.asarray(be.to_numpy(target), dtype=float))
    if tuple(arr.shape) != tuple(shape):
        raise ValueError(
            f"target shape {tuple(arr.shape)} does not match detector {shape}. "
            "Pass a callable (ny, nx) -> array when the resolution changes."
        )
    return arr


def target_irradiance_loss(
    result: Any,
    detector: str | None,
    target: Any,
    metric: Literal["mse", "kl"] = "mse",
    normalize: bool = True,
) -> Any:
    """Distance between a detector image and a target image.

    Args:
        result: ``SimulationResult`` or ``IrradianceMap``.
        detector: Detector name (``None`` if there is only one, or if
            ``result`` is an ``IrradianceMap``).
        target: Target image ``(ny, nx)``, or a callable ``(ny, nx) -> array``
            for coarse-to-fine schedules that change the resolution.
        metric: ``"mse"`` is the mean squared pixel difference. ``"kl"`` is
            ``KL(target || image) = sum t log(t / p)``, with ``1e-12`` added
            inside the log to keep zero pixels finite.
        normalize: Scale image and target to unit sum first, so the loss
            compares shape and not total flux.

    Returns:
        Scalar loss, attached to the autograd graph.

    Raises:
        ValueError: If ``metric`` is unknown or the shapes differ.
    """
    if metric not in ("mse", "kl"):
        raise ValueError(f"metric must be 'mse' or 'kl', got {metric!r}.")
    img = _image(result, detector)
    tgt = _target_image(target, tuple(img.shape))
    if normalize:
        img = img / (be.sum(img) + _EPS)
        tgt = tgt / (be.sum(tgt) + _EPS)
    if metric == "mse":
        return be.mean((img - tgt) ** 2)
    return be.sum(tgt * (be.log(tgt + _EPS) - be.log(img + _EPS)))


def uniformity_loss(result: Any, detector: str | None = None, mask: Any = None) -> Any:
    """Squared coefficient of variation of the detector image, ``var / mean**2``.

    Zero for a perfectly uniform image.

    Args:
        result: ``SimulationResult`` or ``IrradianceMap``.
        detector: Detector name (see :func:`target_irradiance_loss`).
        mask: Optional boolean ``(ny, nx)`` array; only ``True`` pixels count.

    Returns:
        Scalar loss, attached to the autograd graph.
    """
    img = _image(result, detector)
    if mask is not None:
        img = img[be.array(np.asarray(be.to_numpy(mask), dtype=bool))]
    mean = be.mean(img)
    return be.mean((img - mean) ** 2) / (mean**2 + _EPS)


def efficiency(
    result: Any, detector: str | None = None, total_flux_in: float | None = None
) -> Any:
    """Fraction of the launched flux that the detector recorded.

    Use ``1 - efficiency(...)`` as a loss to maximize it.

    Args:
        result: ``SimulationResult`` or ``IrradianceMap``.
        detector: Detector name (see :func:`target_irradiance_loss`).
        total_flux_in: Launched flux [W]. Defaults to
            ``result.total_flux_in`` for a ``SimulationResult``; required for
            an ``IrradianceMap``.

    Returns:
        Scalar in [0, 1], attached to the autograd graph.

    Raises:
        ValueError: If the launched flux is unknown or not positive.
    """
    if total_flux_in is None:
        total_flux_in = getattr(result, "total_flux_in", None)
    if total_flux_in is None or float(total_flux_in) <= 0.0:
        raise ValueError("total_flux_in must be given and positive.")
    imap = _irradiance_map(result, detector)
    return be.sum(imap.data) / float(total_flux_in)


# ---------------------------------------------------------------------------
# Optimization problem
# ---------------------------------------------------------------------------


@dataclass
class ScheduleStage:
    """The settings in force for a step; passed to a two-argument scene builder.

    Attributes:
        num_rays: Rays traced per step.
        resolution: Detector resolution in pixels per side (``None`` until a
            schedule or the constructor sets it).
        refinements: How many times each coefficient parameter has been refined.
    """

    num_rays: int
    resolution: int | None = None
    refinements: dict[str, int] = field(default_factory=dict)


def refine_coefficients(coefficients: Any, factor: int = 2) -> Any:
    """Refine a B-spline coefficient grid exactly with ``BSplineSagGeometry.refine``.

    Knot insertion does not depend on the domain, so a unit-domain flat
    geometry is enough to carry the coefficients through ``refine()``.

    Args:
        coefficients: 2D coefficient grid.
        factor: Spans per old span, >= 2.

    Returns:
        The refined grid, detached from any graph.
    """
    from optiland.coordinate_system import CoordinateSystem  # noqa: PLC0415

    geom = BSplineSagGeometry(
        CoordinateSystem(),
        float("inf"),
        (-1.0, 1.0, -1.0, 1.0),
        be.copy(be.array(coefficients)),
    )
    return geom.refine(factor).coefficients


class NSQOptimizationProblem:
    """Gradient-based optimization of a non-sequential scene.

    Each step: rebuild the scene from the current parameters, trace it, score
    the result with ``loss_fn``, back-propagate and update.

    Args:
        scene_fn_or_scene: A callable ``scene_fn(params) -> NSQScene`` or
            ``scene_fn(params, stage) -> NSQScene``, or a fixed ``NSQScene``.
            ``params`` is the dict given below (the live tensors, so the
            graph reaches them); ``stage`` is a :class:`ScheduleStage` that
            carries the current detector resolution. A callable is how a
            detector resolution or a refined coefficient grid takes effect:
            the scene is rebuilt every step.
        params: Name to leaf tensor (``requires_grad`` is set). Updated in
            place of the dict entries when a ``refine`` stage swaps a tensor.
        loss_fn: ``loss_fn(simulation_result, stage) -> scalar`` or
            ``loss_fn(simulation_result) -> scalar``, e.g. a lambda around
            :func:`target_irradiance_loss`.
        backend: Tracer backend for ``scene.trace`` (``"auto"`` lets the scene
            choose). The active ``optiland.backend`` must support gradients.
        seed_schedule: ``"fresh"`` draws a new seed every step (unbiased,
            noisy); ``"fixed"`` reuses ``seed`` (common random numbers: a
            deterministic objective, optimal for that sample only).
        ray_schedule: Coarse-to-fine plan, a mapping from step index to a dict
            with any of ``num_rays``, ``resolution`` and ``refine`` (a dict
            parameter name to factor, or a list of names for factor 2). It is
            applied at the start of that step. ``refine`` calls
            ``BSplineSagGeometry.refine`` on the named coefficient parameter
            and the optimizer is then rebuilt (see :meth:`run`).
        num_rays: Initial rays per step.
        resolution: Initial detector resolution (pixels per side) passed
            through ``stage``.
        seed: Base seed. With ``"fresh"`` step ``i`` uses ``seed + i``.
        trace_kwargs: Extra keyword arguments for ``scene.trace``.

    Attributes:
        history: List of per-step loss floats.
        step_index: Number of steps taken.
        stage: The current :class:`ScheduleStage`.
    """

    def __init__(
        self,
        scene_fn_or_scene: Callable[..., Any] | Any,
        params: Mapping[str, Any],
        loss_fn: Callable[..., Any],
        backend: str = "auto",
        seed_schedule: Literal["fresh", "fixed"] = "fresh",
        ray_schedule: Mapping[int, Mapping[str, Any]] | None = None,
        num_rays: int = 20_000,
        resolution: int | None = None,
        seed: int = 0,
        trace_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize the problem; arguments are described on the class."""
        if seed_schedule not in ("fresh", "fixed"):
            raise ValueError("seed_schedule must be 'fresh' or 'fixed'.")
        if be.get_backend() != "torch":
            raise RuntimeError(
                "NSQOptimizationProblem needs a backend with gradients; call "
                "optiland.backend.set_backend('torch') first."
            )
        be.grad_mode.enable()
        self._scene_fn = scene_fn_or_scene
        self.loss_fn = loss_fn
        self.backend = backend
        self.seed_schedule = seed_schedule
        self.ray_schedule = {int(k): dict(v) for k, v in (ray_schedule or {}).items()}
        self.seed = int(seed)
        self.trace_kwargs = dict(trace_kwargs or {})
        self.params: dict[str, Any] = {}
        for name, value in params.items():
            tensor = be.array(value).detach().clone()
            tensor.requires_grad_(True)
            self.params[name] = tensor
        self.stage = ScheduleStage(num_rays=int(num_rays), resolution=resolution)
        self.history: list[float] = []
        self.step_index = 0
        self._optimizer: Any = None
        self._optimizer_factory: Callable[[list[Any]], Any] | None = None

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def _n_args(fn: Callable[..., Any]) -> int:
        try:
            return len(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            return 1

    def _build_scene(self) -> Any:
        if not callable(self._scene_fn):
            return self._scene_fn
        if self._n_args(self._scene_fn) >= 2:
            return self._scene_fn(self.params, self.stage)
        return self._scene_fn(self.params)

    def _seed_for(self, index: int) -> int:
        return self.seed + index if self.seed_schedule == "fresh" else self.seed

    def _apply_schedule(self, index: int) -> bool:
        """Apply the schedule entry for ``index``; return True if a tensor changed."""
        entry = self.ray_schedule.get(index)
        if not entry:
            return False
        if "num_rays" in entry:
            self.stage.num_rays = int(entry["num_rays"])
        if "resolution" in entry:
            self.stage.resolution = int(entry["resolution"])
        refine = entry.get("refine") or {}
        if not isinstance(refine, Mapping):
            refine = {name: 2 for name in refine}
        for name, factor in refine.items():
            new = refine_coefficients(self.params[name].detach(), int(factor))
            new = be.array(new).detach().clone()
            new.requires_grad_(True)
            self.params[name] = new
            n = self.stage.refinements.get(name, 0)
            self.stage.refinements[name] = n + 1
        return bool(refine)

    def _rebuild_optimizer(self) -> None:
        if self._optimizer_factory is not None:
            self._optimizer = self._optimizer_factory(list(self.params.values()))

    def evaluate(self, seed: int | None = None, num_rays: int | None = None) -> float:
        """Loss of the current parameters without a gradient step.

        Args:
            seed: Seed for the trace (defaults to the base seed).
            num_rays: Rays to trace (defaults to the current stage).

        Returns:
            The loss as a float.
        """
        import torch  # noqa: PLC0415

        with torch.no_grad():
            return float(self._loss(seed if seed is not None else self.seed, num_rays))

    def _loss(self, seed: int, num_rays: int | None = None) -> Any:
        scene = self._build_scene()
        result = scene.trace(
            num_rays=num_rays or self.stage.num_rays,
            seed=seed,
            backend=self.backend,
            **self.trace_kwargs,
        )
        if self._n_args(self.loss_fn) >= 2:
            return self.loss_fn(result, self.stage)
        return self.loss_fn(result)

    def loss_and_grads(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        """Loss and its gradients for the current parameters (no update).

        Args:
            seed: Trace seed (defaults to the base seed).

        Returns:
            ``(loss, grads)`` with ``grads`` mapping parameter name to a
            gradient tensor (zeros if the loss does not depend on it).
        """
        for p in self.params.values():
            p.grad = None
        loss = self._loss(self.seed if seed is None else seed)
        loss.backward()
        grads = {
            n: (p.grad if p.grad is not None else p.detach() * 0.0)
            for n, p in self.params.items()
        }
        return loss.detach(), grads

    # -- stepping ---------------------------------------------------------

    def step(self) -> float:
        """Take one optimizer step.

        Applies the ray-schedule entry for this step index (rebuilding the
        optimizer if a parameter was refined), then traces, back-propagates
        and updates. :meth:`run` must have configured the optimizer (or call
        :meth:`configure_optimizer`).

        Returns:
            The loss before the update.

        Raises:
            RuntimeError: If no optimizer is configured.
        """
        if self._optimizer_factory is None:
            raise RuntimeError("Call configure_optimizer() or run() first.")
        if self._apply_schedule(self.step_index):
            self._rebuild_optimizer()
        self._optimizer.zero_grad()
        loss = self._loss(self._seed_for(self.step_index))
        loss.backward()
        self._optimizer.step()
        value = float(loss.detach())
        self.history.append(value)
        self.step_index += 1
        return value

    def configure_optimizer(
        self, optimizer: Any = None, **optimizer_kwargs: Any
    ) -> None:
        """Set the optimizer class and its keyword arguments.

        Args:
            optimizer: A ``torch.optim`` class. Defaults to ``torch.optim.Adam``.
            **optimizer_kwargs: Passed to the optimizer, e.g. ``lr=0.01``.
        """
        import torch  # noqa: PLC0415

        cls = optimizer or torch.optim.Adam
        self._optimizer_factory = lambda params: cls(params, **optimizer_kwargs)
        self._rebuild_optimizer()

    def run(
        self, optimizer: Any = None, steps: int = 100, **optimizer_kwargs: Any
    ) -> list[float]:
        """Run ``steps`` optimizer steps.

        When a ``refine`` stage swaps a coefficient tensor, the optimizer is
        re-created with the same class and arguments over the new tensors.
        Moment estimates (Adam) therefore restart at each refinement, which is
        deliberate: they describe a coarser parameterization.

        Args:
            optimizer: A ``torch.optim`` class. Defaults to ``torch.optim.Adam``.
            steps: Number of steps to take in this call.
            **optimizer_kwargs: Passed to the optimizer, e.g. ``lr=0.01``.

        Returns:
            The loss history of the whole problem (all steps so far).
        """
        if optimizer is not None or optimizer_kwargs or self._optimizer_factory is None:
            self.configure_optimizer(optimizer, **optimizer_kwargs)
        for _ in range(int(steps)):
            self.step()
        return self.history
