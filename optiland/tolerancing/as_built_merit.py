"""As-Built Merit Module

An optimization merit for the lens as it will be built, not as it is drawn: the
expected square of the RMS wavefront error, given the tolerances and the
compensators of a :class:`~optiland.tolerancing.core.Tolerancing` problem.

With ``W`` the wavefront of all rays, fields and wavelengths, ``D_j`` its
derivative by deviation ``j`` (mean ``m_j``, standard deviation ``s_j``) and
``P`` the projection that removes what the compensators can correct,

``E |W|^2 = |P (W + sum_j m_j D_j)|^2 + sum_j s_j^2 |P D_j|^2``

for small independent deviations (Bauman and Schneider, Opt. Express 26, 13819,
2018). This is a sum of squares, so least-squares optimizers minimize it
directly. Every ``D_j`` comes from the nominal rays (see
:mod:`optiland.tolerancing.ray_path`), so an evaluation needs no trace per
tolerance.

Assumptions:

- The wavefront is linear in the deviations. Check the final design with
  :class:`~optiland.tolerancing.monte_carlo.MonteCarlo`.
- Compensators minimize the RMS wavefront over all fields and wavelengths, and
  their travel is not limited.
- Piston and tilt are removed per field and wavelength. So image shifts,
  distortion and lateral color are not part of the merit.
- As in ``DefaultMeritBlock``, the pupil is evenly filled: apodization, coatings
  and rays that an aperture clips have no effect.

Experimental: part of the optimization facade, subject to change.

Kramer Harrison, 2026
"""

from __future__ import annotations

import operator
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

import optiland.backend as be
from optiland.distribution import create_distribution
from optiland.optimization.block import (
    BlockContext,
    BundleRequest,
    ResidualBlock,
    direct_context,
)
from optiland.optimization.failure import ConfigurationError
from optiland.tolerancing._as_built_checks import (
    check_optic,
    compensator_type,
    looks_the_same_from_both_sides,
    supported_tolerances,
    to_numpy,
)
from optiland.tolerancing._piston_tilt import MIN_TILT, PistonTilt, orthonormal
from optiland.tolerancing.base import Phase
from optiland.tolerancing.ray_path import RayPath, UnsupportedDeviationError
from optiland.wavefront.strategy import _COLLIMATED_FIELDS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from optiland._types import BEArray
    from optiland.optic import Optic
    from optiland.tolerancing.core import Tolerancing
    from optiland.tolerancing.registry import ToleranceType

_POSITIONS = ("x", "y", "z")
_DIRECTIONS = ("L", "M", "N")


@dataclass(frozen=True)
class AsBuiltEstimate:
    """Predicted RMS wavefront error of the lens as built. *Experimental.*

    All values are in waves. They are the root of the mean square over the
    fields and wavelengths (with their weights), with piston and tilt removed.

    Attributes:
        nominal: The nominal design, without deviations.
        expected: Root of the expected square of the as-built error, after
            compensation.
        median: Median of the as-built error.
        p90: 90th percentile of the as-built error.
        contributions: One row per tolerance, the largest first: ``tolerance``,
            ``minus``, ``plus``, ``rms`` (what it adds in quadrature to
            ``expected``) and ``share`` of the variance of all tolerances.
    """

    nominal: float
    expected: float
    median: float
    p90: float
    contributions: pd.DataFrame

    def __str__(self) -> str:
        """The four numbers and the largest contributions."""
        table = self.contributions.head(10).to_string(
            index=False, formatters={"rms": "{:.4f}".format, "share": "{:.1%}".format}
        )
        return (
            "RMS wavefront error (waves)\n"
            f"  nominal  {self.nominal:.4f}\n"
            f"  as built {self.expected:.4f} expected, {self.median:.4f} median, "
            f"{self.p90:.4f} 90th percentile\n"
            f"Largest contributions of {len(self.contributions)} tolerances\n{table}"
        )


@dataclass(frozen=True)
class _Group:
    """The rays of one field point and wavelength."""

    field: int
    wavelength: int
    share: float
    request: BundleRequest


class AsBuiltMeritBlock(ResidualBlock):
    """Expected square of the as-built RMS wavefront error. *Experimental.*

    Add it to a problem with ``OptimizationProblem.add_residual_block``. The
    module docstring gives the model and its assumptions. The operands of the
    tolerancing problem are not used.

    The rows are the nominal wavefront, in waves, then one copy of the pupil
    per tolerance. They are weighted like those of ``DefaultMeritBlock``. The
    nominal rows are not compensated, so that the optimizer keeps the nominal
    design in focus.

    The lens is read at each evaluation and never changed. The limits and
    distributions of the tolerances, and the field and wavelength weights, may
    change later; after adding or removing a tolerance or a compensator, create
    a new block.

    Args:
        tolerancing: The tolerances (``add_tolerance``) and compensators.
        rings: Rings of the Gaussian quadrature pupil, at least 2. The default
            is one more than in ``DefaultMeritBlock``: an optimizer can hide
            the high orders of a fast lens or of an asphere between 3 rings.
        arms: Arms of the pupil, at least 3.
        fields: ``"mirrored"`` (default) adds the mirror image of each field
            point that has none and shares the weight between the two. A
            tilted image surface looks like defocus if all fields are on one
            side, so a focus compensator would wrongly remove it. ``"all"``
            uses the fields as they are, for lenses that half a turn about
            the axis would change.
        tolerance_weight: Factor on the tolerance rows. 1 (default) gives the
            expected square; a larger value favors the worst lenses of a batch
            over the typical one.

    Raises:
        ConfigurationError: If an argument is invalid, or if the problem has
            something that the model cannot describe. The message names it.
    """

    def __init__(
        self,
        tolerancing: Tolerancing,
        *,
        rings: int = 4,
        arms: int = 8,
        fields: str = "mirrored",
        tolerance_weight: float = 1.0,
    ) -> None:
        if rings < 2 or arms < 3:
            # fewer rays show no aberration once piston and tilt are removed
            raise ConfigurationError("rings must be at least 2 and arms at least 3.")
        if not tolerance_weight >= 0:
            raise ConfigurationError("tolerance_weight must not be negative.")
        if fields not in ("mirrored", "all"):
            raise ConfigurationError(
                f"Unknown fields {fields!r}; expected 'mirrored' or 'all'."
            )
        self.tolerancing = tolerancing
        self.optic: Optic = tolerancing.optic
        self.tolerance_weight = float(tolerance_weight)
        self._tolerances = supported_tolerances(tolerancing)
        self._variables = list(tolerancing.compensator.variables)
        self._compensators = [compensator_type(self.optic, v) for v in self._variables]
        self._check_optic()
        self._samples = self._sampled_points()

        pupil = create_distribution("gaussian_quad")
        pupil.generate_points(rings, arms)
        self._quadrature = pupil.weights
        self._rays = be.size(pupil.x)
        self._groups = self._create_groups(pupil.x, pupil.y, fields == "mirrored")
        # find what the model cannot describe now: evaluate() would hide the error
        self._statistics()
        path = self._path(direct_context([self]), check_geometry=True)
        self._path_changes(path)
        tilts = np.stack([to_numpy(t) for t in path.image_shifts()])
        spread = np.ptp(tilts.reshape(2, -1, self._rays), axis=2)
        if np.any(np.all(spread < MIN_TILT, axis=0)):
            raise ConfigurationError(
                "The as-built merit needs an image at a finite distance."
            )

    def size(self) -> int:
        """Return the number of residual rows."""
        return (1 + len(self._tolerances)) * len(self._groups) * self._rays

    def trace_requests(self) -> list[BundleRequest]:
        """Return one request per field point and wavelength."""
        return [group.request for group in self._groups]

    def describe(self) -> dict:
        """Return one summary row for the info printers."""
        return {
            "Kind": "as built",
            "Tolerances": len(self._tolerances),
            "Compensators": len(self._compensators),
            "Field points": len({g.request.key[2:4] for g in self._groups}),
            "Rays": len(self._groups) * self._rays,
            "Tolerance weight": self.tolerance_weight,
        }

    def residuals(self, context: BlockContext) -> BEArray:
        """Return the weighted rows at the current design."""
        nominal, changes, _, valid = self._wavefronts(context)
        mean, std = self._statistics()
        if np.any(mean != 0):
            nominal = nominal + be.matmul(be.array(mean), changes)
        spread = changes * be.array(self.tolerance_weight * std)[:, None]
        rows = be.concatenate([be.reshape(nominal, (1, -1)), spread])
        # a row of a failed ray must report the failure
        rows = be.where(valid[None, :], rows, be.nan * be.ones_like(rows))
        return be.ravel(rows)

    def estimate(self, num_samples: int = 2000, seed: int = 0) -> AsBuiltEstimate:
        """Predict the as-built performance of the present design.

        The percentiles come from random deviations put through the linear
        model, not from traces. ``tolerance_weight`` has no effect.

        Args:
            num_samples: Number of random lenses.
            seed: Seed of the random deviations.

        Returns:
            The estimate.

        Raises:
            ConfigurationError: If the tolerances, compensators, field points
                or wavelengths are not those the block was created with, or
                the lens now has something that the model cannot describe.
            ValueError: If a ray fails, so that the wavefront is incomplete.
        """
        if (
            not _same(self.tolerancing.perturbations, self._tolerances)
            or not _same(self.tolerancing.compensator.variables, self._variables)
            or self._sampled_points() != self._samples
        ):
            raise ConfigurationError(
                "Tolerances, compensators, fields or wavelengths were changed. "
                "Create a new AsBuiltMeritBlock."
            )
        self._check_optic()
        nominal, changes, compensated, valid = self._wavefronts(direct_context([self]))
        if not bool(be.all(valid)):
            raise ValueError("Some rays of the present design cannot be traced.")
        nominal, changes, compensated = map(to_numpy, (nominal, changes, compensated))
        total = sum(g.share * self._group_weight(g) for g in self._groups)
        mean, std = self._statistics()

        rng = np.random.default_rng(seed)
        draws = np.array(
            [
                [t.distribution.sample(rng, *t.limits) for t in self._tolerances]
                for _ in range(num_samples)
            ]
        )
        # |w + t D|^2, from the products of the rows
        squares = (
            compensated @ compensated
            + 2 * draws @ (changes @ compensated)
            + np.sum((draws @ (changes @ changes.T)) * draws, axis=1)
        )
        rms = np.sqrt(np.maximum(squares, 0) / total)
        variances = std**2 * np.sum(changes**2, axis=1) / total
        shifted = compensated + mean @ changes
        spread = variances.sum()
        table = pd.DataFrame(
            {
                "tolerance": [t.label for t in self._tolerances],
                "minus": [t.minus for t in self._tolerances],
                "plus": [t.plus for t in self._tolerances],
                "rms": np.sqrt(variances),
                "share": variances / spread if spread > 0 else variances,
            }
        ).sort_values("rms", ascending=False, ignore_index=True, kind="stable")
        return AsBuiltEstimate(
            nominal=float(np.sqrt(nominal @ nominal / total)),
            expected=float(np.sqrt(shifted @ shifted / total + spread)),
            median=float(np.median(rms)),
            p90=float(np.percentile(rms, 90)),
            contributions=table,
        )

    def _check_optic(self) -> None:
        kinds = [*(t.type for t in self._tolerances), *self._compensators]
        check_optic(self.optic, kinds)

    def _sampled_points(self) -> list:
        """Fields with their vignetting, and wavelengths, which set the rays."""
        fields = [
            tuple(float(v) for v in (f.x, f.y, f.vx, f.vy))
            for f in self.optic.fields.fields
        ]
        return [fields, [float(w) for w in self.optic.wavelengths.get_wavelengths()]]

    def _create_groups(self, Px: BEArray, Py: BEArray, mirrored: bool) -> list[_Group]:
        """Return the rays per field point and wavelength."""
        optic = self.optic
        coords = [(float(x), float(y)) for x, y in optic.fields.get_field_coords()]
        points = []
        one_sided = False
        for index, (Hx, Hy) in enumerate(coords):
            paired = any(abs(Hx + x) < 1e-9 and abs(Hy + y) < 1e-9 for x, y in coords)
            one_sided = one_sided or not paired
            if paired or not mirrored:
                points.append((index, Hx, Hy, 1.0))
            else:
                points += [(index, Hx, Hy, 0.5), (index, -Hx, -Hy, 0.5)]
        if one_sided and not mirrored and self._breaks_symmetry():
            warnings.warn(
                "Field points without a mirror image cannot tell a tilted image "
                "surface from defocus, so the effect of tilts and decenters may be "
                "underestimated. Add fields on both sides or use fields='mirrored'.",
                stacklevel=3,
            )
        groups = []
        for index, Hx, Hy, share in points:
            # a trace takes the vignetting of the nearest defined field, which for
            # a mirrored point is not that of its own field
            wanted = optic.fields.get_vig_factor(*coords[index])
            applied = optic.fields.get_vig_factor(Hx, Hy)
            px, py = (
                p * float((1 - w) / (1 - a))
                for p, w, a in zip((Px, Py), wanted, applied, strict=True)
            )
            for k, wavelength in enumerate(optic.wavelengths.get_wavelengths()):
                request = BundleRequest(
                    optic,
                    float(wavelength),
                    Hx,
                    Hy,
                    px,
                    py,
                    (*_POSITIONS, *_DIRECTIONS, "opd"),
                )
                groups.append(_Group(index, k, share, request))
        if mirrored and one_sided and not looks_the_same_from_both_sides(optic):
            raise ConfigurationError(
                "fields='mirrored' needs a lens that looks the same after half a turn "
                "about its axis, without nominal tilts and decenters. Use "
                "fields='all'."
            )
        return groups

    def _breaks_symmetry(self) -> bool:
        return any(t.phase == Phase.RIGID_BODY for t in self._tolerances)

    def _group_weight(self, group: _Group) -> float:
        """Product of the field and the wavelength weight."""
        field = self.optic.fields.fields[group.field]
        wavelength = self.optic.wavelengths.wavelengths[group.wavelength]
        return float(field.weight) * float(wavelength.weight)

    def _statistics(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation of every deviation."""
        mean, std = np.array(
            [t.distribution.moments(*t.limits) for t in self._tolerances]
        ).T
        return mean, std

    def _path(self, context: BlockContext, check_geometry: bool = False) -> RayPath:
        """Collect the rays of all groups, side by side."""

        def gather(name: str) -> BEArray:
            return be.concatenate(
                [context.read_surfaces(g.request, name) for g in self._groups], axis=1
            )

        surfaces = self.optic.surfaces
        ones = be.ones((surfaces.num_surfaces, self._rays))
        by_wavelength = {
            g.wavelength: be.reshape(surfaces.n(g.request.wavelength), (-1, 1)) * ones
            for g in self._groups
        }
        index = be.concatenate(
            [by_wavelength[g.wavelength] for g in self._groups], axis=1
        )
        return RayPath(
            self.optic,
            [gather(name) for name in _POSITIONS],
            [gather(name) for name in _DIRECTIONS],
            index,
            check_geometry,
        )

    def _path_changes(self, path: RayPath) -> tuple[list[BEArray], list[BEArray]]:
        """Path changes of the tolerances and of the compensators."""

        def change(kind: ToleranceType, name: str) -> BEArray:
            try:
                result = kind.path_change(path)
            except UnsupportedDeviationError as error:
                raise ConfigurationError(f"{name} is not supported: {error}.") from None
            if result is None:
                raise ConfigurationError(
                    f"{name} is not supported: {type(kind).__name__} has no "
                    "path_change()."
                )
            return result

        return (
            [change(t.type, f"Tolerance {t.label!r}") for t in self._tolerances],
            [change(c, f"Compensator {c.label!r}") for c in self._compensators],
        )

    def _wavefronts(
        self, context: BlockContext
    ) -> tuple[BEArray, BEArray, BEArray, BEArray]:
        """Return the wavefront and its compensated derivatives, in waves.

        Returns:
            The nominal wavefront of shape ``(rays,)``, its derivative by each
            tolerance after compensation of shape ``(tolerances, rays)``, the
            nominal wavefront after compensation, and which rays are valid.
            Rows are scaled by the root of the quadrature, field and wavelength
            weights. Failed rays are 0.
        """
        path = self._path(context)
        tolerances, compensators = self._path_changes(path)
        changes = be.stack([*tolerances, *compensators])
        valid = be.all(be.isfinite(changes), axis=0) & be.isfinite(
            path.positions[0][-1]
        )
        valid = valid & self._kept_rays()
        removal = PistonTilt(self._quadrature, path.image_shifts(), valid)
        opd = self._path_length(context, path, removal)
        wavelengths = np.repeat(
            [g.request.wavelength * 1e-3 for g in self._groups], self._rays
        )
        scale = be.array(
            np.repeat(
                [np.sqrt(g.share * self._group_weight(g)) for g in self._groups],
                self._rays,
            )
            / wavelengths
        )
        rows = removal.apply(be.concatenate([be.reshape(opd, (1, -1)), changes]))
        rows = -scale * rows

        count = 1 + len(tolerances)
        basis = orthonormal(rows[count:], removal.sizes(scale * changes[count - 1 :]))
        compensated = rows[:count]
        for vector in basis:
            compensated = compensated - be.matmul(compensated, vector)[:, None] * vector
        return rows[0], compensated[1:], compensated[0], valid

    def _kept_rays(self) -> BEArray:
        """Which rays have no dropped row."""
        kept = np.ones(len(self._groups) * self._rays, dtype=bool)
        kept[self.dropped_rows % kept.size] = False
        return be.array(kept)

    def _path_length(
        self, context: BlockContext, path: RayPath, removal: PistonTilt
    ) -> BEArray:
        """Optical path up to a reference sphere, per ray.

        The sphere of each group is centered on the centroid of its rays and
        runs through the exit pupil, as in ``DefaultMeritBlock``.
        """
        opd = be.concatenate([context.read(g.request, "opd") for g in self._groups])
        n_image = path.index[-1]
        offset = [p[-1] - removal.mean(p[-1]) for p in path.positions]
        along = sum(d[-1] * v for d, v in zip(path.directions, offset, strict=True))
        # rays that miss the center: the sphere is reached a little earlier, or a
        # little later if the exit pupil lies beyond the image
        across = sum(v**2 for v in offset) - along**2
        pupil = [be.ravel(p)[0] for p in self.optic.paraxial.exit_pupil_point_gcs()]
        if all(bool(be.isfinite(p)) for p in pupil):
            to_pupil = [
                q - removal.mean(p[-1])
                for p, q in zip(path.positions, pupil, strict=True)
            ]
            radius = be.sqrt(sum(v**2 for v in to_pupil))
            ahead = removal.mean(
                sum(d[-1] * v for d, v in zip(path.directions, to_pupil, strict=True))
            )
            along = along - be.where(ahead > 0, -across, across) / (
                radius + be.sqrt(be.maximum(radius**2 - across, 0.0))
            )
        length = opd - n_image * along
        if self.optic.object_surface.is_infinite and isinstance(
            self.optic.fields.field_definition, _COLLIMATED_FIELDS
        ):
            # rays start on a plane, not on a wavefront
            for direction, position in zip(
                path.directions, path.positions, strict=True
            ):
                start = position[0] - removal.mean(position[0])
                length = length + path.index[0] * direction[0] * start
        return length


def _same(current: Sequence, known: Sequence) -> bool:
    """Whether two sequences hold the same objects."""
    return len(current) == len(known) and all(map(operator.is_, current, known))
