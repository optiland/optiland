"""Analytic-vs-finite-difference gradient comparison.

Kramer Harrison, 2026
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland.backend.utils import to_numpy
from optiland.nonsequential.backends.registry import get_backend
from optiland.nonsequential.testing.compare import (
    ComparisonReport,
    GradientComparison,
    gradient_report,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from optiland.nonsequential.backends.base import TracerBackend
    from optiland.nonsequential.testing.conformance import (
        ConformanceScene,
        GradientParam,
    )

#: Independent seeds averaged per gradient estimate.
NUM_BATCHES = 8
_SEED_STRIDE = 7919


def resolve(backend: TracerBackend | str) -> TracerBackend:
    """Return a backend instance for a name or pass an instance through."""
    return get_backend(backend) if isinstance(backend, str) else backend


@contextmanager
def active_engine(backend: TracerBackend) -> Iterator[None]:
    """Activate the ``optiland.backend`` matching a tracer backend, then restore.

    The built-in Torch tracer runs on the Torch array backend (CPU, float64,
    gradients enabled); every other tracer is driven with the NumPy one.
    Device, precision and gradient mode are restored on exit.
    """
    from optiland.nonsequential.backends.torch_backend import (  # noqa: PLC0415
        TorchBackend,
    )

    previous = be.get_backend()
    if not isinstance(backend, TorchBackend):
        be.set_backend("numpy")
        try:
            yield
        finally:
            be.set_backend(previous)
        return

    be.set_backend("torch")
    old_device = be.get_device()
    old_precision = be.get_precision()
    old_grad = be.grad_mode.requires_grad
    be.set_device("cpu")
    be.set_precision("float64")
    be.grad_mode.enable()
    try:
        yield
    finally:
        be.grad_mode.requires_grad = old_grad
        be.set_precision("float64" if "64" in str(old_precision) else "float32")
        be.set_device(old_device)
        be.set_backend(previous)


def _central_difference(
    scene: ConformanceScene,
    param: GradientParam,
    backend: TracerBackend,
    seed: int,
    step: float,
) -> tuple[float, float]:
    """CRN central difference at ``step`` and the worse ledger error of the pair."""
    values = []
    ledger = 0.0
    for sign in (+1.0, -1.0):
        built = scene.build()
        param.set(built, param.get(built) + sign * step)
        result = built.trace(
            num_rays=scene.num_rays,
            max_depth=scene.max_depth,
            seed=seed,
            backend=backend,
        )
        values.append(float(to_numpy(scene.metric(result))))
        ledger = max(ledger, float(result.flux_conservation_error))
    return (values[0] - values[1]) / (2.0 * step), ledger


def _fd_gradient(
    scene: ConformanceScene, param: GradientParam, backend: TracerBackend, seed: int
) -> tuple[float, float, float]:
    """Richardson-extrapolated CRN finite difference.

    Returns:
        ``(gradient, truncation_estimate, ledger)``. With ``D(h)`` the central
        difference, the gradient is ``(4 D(h) - D(2h)) / 3`` (the O(h^2) error
        cancels) and ``|D(2h) - D(h)| / 3`` estimates the O(h^2) error of the
        plain difference, an upper bound for the extrapolated one.
    """
    d1, led1 = _central_difference(scene, param, backend, seed, param.step)
    d2, led2 = _central_difference(scene, param, backend, seed, 2.0 * param.step)
    return (4.0 * d1 - d2) / 3.0, abs(d2 - d1) / 3.0, max(led1, led2)


def _analytic_gradients(
    scene: ConformanceScene,
    params: Sequence[GradientParam],
    backend: TracerBackend,
    seed: int,
) -> tuple[list[float] | None, float]:
    """Autograd gradients of the metric w.r.t. every param (None if unavailable)."""
    import torch  # noqa: PLC0415

    if be.get_backend() != "torch":
        return None, 0.0
    built = scene.build()
    leaves = [
        torch.tensor(p.get(built), dtype=torch.float64, requires_grad=True)
        for p in params
    ]
    for p, leaf in zip(params, leaves, strict=True):
        p.set(built, leaf)
    result = built.trace(
        num_rays=scene.num_rays, max_depth=scene.max_depth, seed=seed, backend=backend
    )
    ledger = float(result.flux_conservation_error)
    metric = scene.metric(result)
    if not (isinstance(metric, torch.Tensor) and metric.requires_grad):
        return None, ledger
    metric.backward()
    return [0.0 if leaf.grad is None else float(leaf.grad) for leaf in leaves], ledger


def _mean_se(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1) / np.sqrt(arr.size))


def compare_gradients(
    ref_backend: TracerBackend | str,
    test_backend: TracerBackend | str,
    scene: ConformanceScene,
    params: Sequence[GradientParam] | None = None,
    *,
    num_batches: int = NUM_BATCHES,
    seed_offset: int = 0,
) -> ComparisonReport:
    """Compare analytic gradients with common-random-numbers finite differences.

    For each of ``num_batches`` independent seeds, ``test_backend`` returns the
    autograd gradient of ``scene.metric`` and ``ref_backend`` returns a
    central finite difference of the same metric (same seed at ``theta + h``
    and ``theta - h``). With the batch means and standard errors,
    ``z = (mean_analytic - mean_fd) / sqrt(se_analytic**2 + se_fd**2)`` per
    parameter. The finite difference is Richardson-extrapolated (``h`` and
    ``2h``); its estimated O(h^2) truncation error is added in quadrature to
    its standard error, so a deterministic gradient is not failed for a
    discretisation error far below any physical tolerance. The pass rules are those of
    :func:`~optiland.nonsequential.testing.compare.compare_results` applied to
    the z-scores, with the ledger rule applied to every trace.

    Args:
        ref_backend: Backend (or name) for the finite differences.
        test_backend: Backend (or name) for the analytic gradients. It must
            return a metric that carries an autograd graph (Torch for now);
            otherwise the report fails.
        scene: A gradient-level :class:`ConformanceScene`.
        params: Parameters to check; defaults to ``scene.params``.
        num_batches: Independent seeds averaged (at least 2).
        seed_offset: Added to the seed of the test backend, so identical
            backends are compared on independent samples.

    Returns:
        A report whose ``parameters`` hold one entry per parameter.
    """
    if scene.metric is None:
        raise ValueError(f"scene {scene.name!r} has no metric for a gradient test")
    params = tuple(scene.params if params is None else params)
    ref, test = resolve(ref_backend), resolve(test_backend)
    analytic: list[list[float]] = [[] for _ in params]
    fd: list[list[float]] = [[] for _ in params]
    trunc: list[list[float]] = [[] for _ in params]
    ledger: list[float] = []
    for i in range(num_batches):
        seed = scene.seed + _SEED_STRIDE * i
        try:
            with active_engine(test):
                grads, led = _analytic_gradients(
                    scene, params, test, seed + seed_offset
                )
        except Exception as exc:  # noqa: BLE001 -- a crash is a failed scene
            return _failed_report(
                f"{scene.name}: analytic gradient failed: {type(exc).__name__}: {exc}",
                tuple(ledger),
            )
        ledger.append(led)
        if grads is None:
            return _failed_report(
                f"{scene.name}: the test backend returned a metric without an "
                "autograd graph; it provides no analytic gradients",
                tuple(ledger),
            )
        with active_engine(ref):
            for j, p in enumerate(params):
                g, t, led = _fd_gradient(scene, p, ref, seed)
                fd[j].append(g)
                trunc[j].append(t)
                ledger.append(led)
                analytic[j].append(grads[j])

    comparisons = []
    for p, a_vals, f_vals, t_vals in zip(params, analytic, fd, trunc, strict=True):
        a, a_se = _mean_se(a_vals)
        f, f_se = _mean_se(f_vals)
        f_se = float(np.hypot(f_se, np.mean(t_vals)))
        den = float(np.hypot(a_se, f_se))
        z = (a - f) / den if den > 0.0 else (0.0 if a == f else float("inf"))
        comparisons.append(GradientComparison(p.name, a, a_se, f, f_se, z))
    return gradient_report(comparisons, (max(ledger),))


def _failed_report(reason: str, ledger: tuple[float, ...]) -> ComparisonReport:
    report = gradient_report([], ledger)
    return replace(report, passed=False, failures=(reason,))
