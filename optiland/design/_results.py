"""Result containers returned by :func:`optiland.design.starting_points`."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, overload

import pandas as pd

if TYPE_CHECKING:
    from optiland.optic import Optic
    from optiland.optimization import OptimizationProblem


class StartingPointError(RuntimeError):
    """Raised when no valid starting point remains for a request."""


@dataclass
class StartingPoint:
    """One candidate lens design.

    Attributes:
        optic: The lens, scaled to the requested EFL with catalog glasses.
        metrics: Figures of merit (``rms_spot_um``, ``rms_wfe_waves``,
            ``strehl_est``, ``efl_mm``, ``fno``, ``ttl_mm``, ``bfd_mm``,
            ``max_distortion_pct``).
        flags: ``valid``, ``out_of_domain``, ``near_known_design`` and
            ``constraint_violated``.
        n_elements: Number of lens elements.
        glasses: Glass names, in surface order.
        rank: 1-based rank within the result set.
        specs: The request that produced this design.
    """

    optic: Optic
    metrics: dict[str, float]
    flags: dict[str, bool]
    n_elements: int
    glasses: list[str]
    rank: int = 0
    specs: dict[str, Any] = field(default_factory=dict)

    def optimization_problem(
        self,
        *,
        num_rays: int = 5,
        min_center_thickness: float | None = None,
        min_edge_thickness: float | None = None,
    ) -> OptimizationProblem:
        """Build an optimization problem for this design.

        See :func:`optiland.design._problem.build_problem` for the variables
        and operands.

        Args:
            num_rays: Hexapolar rings used by the RMS spot operands.
            min_center_thickness: Minimum glass center thickness in mm.
                Defaults to 2 % of the EFL.
            min_edge_thickness: Minimum glass edge thickness in mm. Defaults
                to 1 % of the EFL.

        Returns:
            An :class:`~optiland.optimization.OptimizationProblem`.
        """
        from optiland.design._problem import build_problem

        return build_problem(
            self.optic,
            efl=self.specs.get("efl", self.metrics["efl_mm"]),
            max_ttl=self.specs.get("max_ttl"),
            min_bfd=self.specs.get("min_bfd"),
            num_rays=num_rays,
            min_center_thickness=min_center_thickness,
            min_edge_thickness=min_edge_thickness,
        )

    def draw(self, *args: Any, **kwargs: Any) -> Any:
        """Draw the lens; arguments pass through to :meth:`Optic.draw`."""
        return self.optic.draw(*args, **kwargs)


class StartingPoints(Sequence):
    """Ranked, immutable sequence of :class:`StartingPoint`.

    Attributes:
        specs: The request that produced the set.
        warnings: Human-readable warnings raised while generating.
    """

    def __init__(
        self,
        points: Sequence[StartingPoint],
        specs: dict[str, Any],
        warnings: Sequence[str] = (),
    ) -> None:
        self._points = list(points)
        for rank, point in enumerate(self._points, start=1):
            point.rank = rank
            point.specs = specs
        self.specs = dict(specs)
        self.warnings = list(warnings)

    def __len__(self) -> int:
        return len(self._points)

    @overload
    def __getitem__(self, index: int) -> StartingPoint: ...
    @overload
    def __getitem__(self, index: slice) -> list[StartingPoint]: ...
    def __getitem__(self, index):
        return self._points[index]

    def __iter__(self) -> Iterator[StartingPoint]:
        return iter(self._points)

    def __repr__(self) -> str:
        return f"StartingPoints(n={len(self)}, specs={self.specs})"

    def summary(self) -> pd.DataFrame:
        """Tabulate the set, one row per candidate, best first.

        Returns:
            DataFrame with rank, elements, RMS spot (um), RMS WFE (waves),
            estimated Strehl, TTL (mm), BFD (mm), glasses and flags.
        """
        rows = []
        for p in self._points:
            m = p.metrics
            rows.append(
                {
                    "rank": p.rank,
                    "elements": p.n_elements,
                    "rms_spot_um": m.get("rms_spot_um"),
                    "rms_wfe_waves": m.get("rms_wfe_waves"),
                    "strehl_est": m.get("strehl_est"),
                    "ttl_mm": m.get("ttl_mm"),
                    "bfd_mm": m.get("bfd_mm"),
                    "glasses": ", ".join(p.glasses),
                    "flags": ", ".join(
                        k for k, v in p.flags.items() if v and k != "valid"
                    ),
                }
            )
        return pd.DataFrame(rows)
