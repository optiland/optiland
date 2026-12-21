"""``run_conformance``: hold a backend to the conformance scenes.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from optiland.nonsequential.testing.compare import ComparisonReport, compare_results
from optiland.nonsequential.testing.conformance import (
    ConformanceScene,
    conformance_scenes,
)
from optiland.nonsequential.testing.gradients import (
    active_engine,
    compare_gradients,
    resolve,
)

if TYPE_CHECKING:
    from optiland.nonsequential.backends.base import TracerBackend


@dataclass(frozen=True)
class ConformanceReport:
    """Per-scene outcome of :func:`run_conformance`.

    Attributes:
        backend: Name of the backend under test.
        reference: Name of the reference backend.
        level: ``"forward"`` or ``"gradient"``.
        seed_offset: Seed offset applied to the backend under test.
        scenes: ``(scene_name, report)`` pairs in scene order.
    """

    backend: str
    reference: str
    level: str
    seed_offset: int
    scenes: tuple[tuple[str, ComparisonReport], ...]

    @property
    def passed(self) -> bool:
        """True if every scene passed (and at least one scene ran)."""
        return bool(self.scenes) and all(r.passed for _, r in self.scenes)

    def summary(self) -> str:
        """Table of per-scene numbers followed by the verdict and any failures."""
        head = (
            f"{'scene':<30}{'n_lit':>7}{'|z|>4':>8}{'limit':>8}"
            f"{'chi2 p':>10}{'ledger':>10}  result"
        )
        lines = [
            f"conformance: {self.backend} vs {self.reference} "
            f"({self.level}, seed_offset={self.seed_offset})",
            head,
        ]
        for name, r in self.scenes:
            lines.append(
                f"{name:<30}{r.n_lit:>7}{r.exceed_fraction:>8.1e}"
                f"{r.exceed_limit:>8.1e}{r.chi2_p:>10.2e}"
                f"{max(r.ledger_errors, default=0.0):>10.1e}  "
                f"{'ok' if r.passed else 'FAIL'}"
            )
            lines.extend(f"    - {f}" for f in r.failures)
            lines.extend(
                f"    {p.name}: analytic {p.analytic:.4g} +/- {p.analytic_se:.2g}, "
                f"fd {p.finite_difference:.4g} +/- {p.finite_difference_se:.2g}, "
                f"z={p.z:.2f}"
                for p in r.parameters
            )
        lines.append("PASSED" if self.passed else "FAILED")
        return "\n".join(lines)


def _name(backend: TracerBackend) -> str:
    return type(backend).__name__


def _trace(scene: ConformanceScene, backend: TracerBackend, seed: int):
    with active_engine(backend):
        return scene.build().trace(
            num_rays=scene.num_rays,
            max_depth=scene.max_depth,
            seed=seed,
            backend=backend,
        )


def run_conformance(
    backend: TracerBackend | str,
    level: Literal["forward", "gradient"] = "forward",
    *,
    reference: TracerBackend | str | None = None,
    seed_offset: int = 0,
) -> ConformanceReport:
    """Run the conformance scenes of one level against a reference backend.

    A plugin backend calls this from its own CI::

        from optiland.nonsequential.testing import run_conformance

        def test_forward():
            report = run_conformance("mybackend", "forward")
            assert report.passed, report.summary()

        def test_independent_samples():
            report = run_conformance("mybackend", "forward", seed_offset=1)
            assert report.passed, report.summary()

    ``backend`` may be a registered name or a ``TracerBackend`` instance. Each
    scene of ``level`` is traced by the reference at the scene's seed and by
    ``backend`` at ``seed + seed_offset``, then compared with
    :func:`~optiland.nonsequential.testing.compare_results` (forward) or
    :func:`~optiland.nonsequential.testing.compare_gradients` (gradient).
    The scene's thresholds are fixed; a failure is a backend difference, not
    a tolerance to adjust. With ``seed_offset=0`` backends that share the
    random stream see nearly identical rays; use a non-zero offset to compare
    independent samples (the default sanity check of a backend against
    itself).

    Args:
        backend: Backend (or name) under test.
        level: ``"forward"`` or ``"gradient"``.
        reference: Reference backend (or name). Defaults to ``"numpy"`` for
            forward and ``"torch"`` for gradient. At the gradient level the
            reference computes the finite differences and ``backend`` the
            analytic gradients.
        seed_offset: Added to the seed used by ``backend``.

    Returns:
        The :class:`ConformanceReport`.
    """
    if level not in ("forward", "gradient"):
        raise ValueError(f"level must be 'forward' or 'gradient', got {level!r}")
    test = resolve(backend)
    ref = resolve(reference or ("numpy" if level == "forward" else "torch"))
    results: list[tuple[str, ComparisonReport]] = []
    for scene in (s for s in conformance_scenes() if s.level == level):
        if level == "forward":
            report = compare_results(
                _trace(scene, ref, scene.seed),
                _trace(scene, test, scene.seed + seed_offset),
            )
        else:
            report = compare_gradients(ref, test, scene, seed_offset=seed_offset)
        results.append((scene.name, report))
    return ConformanceReport(
        _name(test), _name(ref), level, seed_offset, tuple(results)
    )
