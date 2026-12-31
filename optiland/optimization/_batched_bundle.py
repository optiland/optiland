"""Super-bundle jobs of the batched ray evaluator.

A bundle gathers every ray traced for one (optic, wavelength) so that a single
``optic.trace_generic`` call serves all operands and residual blocks reading it.
Private to :mod:`optiland.optimization.batched_evaluator`.
"""

from __future__ import annotations

from typing import Any

import optiland.backend as be
from optiland.distribution import create_distribution

# Per-surface ray attributes read by the single-ray and spot operands
_RAY_ATTRS = ("x", "y", "z", "L", "M", "N")
_SPOT_ATTRS = ("x", "y", "z")


class _PupilSegment:
    """Pupil samples of one distribution at one field point, inside a bundle."""

    __slots__ = ("Hx", "Hy", "num_rays", "distribution")

    def __init__(self, Hx, Hy, num_rays, distribution):
        self.Hx = Hx
        self.Hy = Hy
        self.num_rays = num_rays
        self.distribution = distribution

    def pupil(self, samples: dict) -> tuple[Any, Any]:
        """Pupil coordinates, generated as ``optic.trace`` would generate them.

        A distribution named by string is generated once per bundle execution
        and shared by every segment that names it with the same ``num_rays``.
        """
        distribution = self.distribution
        if not isinstance(distribution, str):
            return distribution.x, distribution.y
        key = (distribution, self.num_rays)
        if key not in samples:
            generated = create_distribution(distribution)
            generated.generate_points(self.num_rays)
            samples[key] = (generated.x, generated.y)
        return samples[key]


class _BundleJob:
    """Super-bundle of all rays traced for one (optic, wavelength).

    The bundle is made of parts traced together in one ``trace_generic`` call.
    Part 0 holds the single rays of the single-ray operands, in registration
    order, so a single ray's index in the bundle is its index in
    ``ray_params``. Part ``k >= 1`` holds the pupil samples of
    ``segments[k - 1]``, which may belong to spot operands or residual blocks.
    """

    __slots__ = (
        "optic",
        "wavelength",
        "ray_params",
        "operand_indices",
        "segments",
        "offsets",
        "block_attrs",
        "_segment_index",
    )

    def __init__(self, optic, wavelength):
        self.optic = optic
        self.wavelength = wavelength
        self.ray_params: list[tuple[float, float, float, float]] = []
        self.operand_indices: list[int] = []
        self.segments: list[_PupilSegment] = []
        # part -> (first ray, end ray) of the last execution
        self.offsets: dict[int, tuple[int, int]] = {}
        self.block_attrs: set[str] = set()
        self._segment_index: dict[tuple, int] = {}

    def add_operand(self, operand_idx: int, Hx: float, Hy: float, Px: float, Py: float):
        """Register a single-ray operand; return its ray index in the bundle."""
        ray_index = len(self.ray_params)
        self.ray_params.append((Hx, Hy, Px, Py))
        self.operand_indices.append(operand_idx)
        return ray_index

    def add_segment(self, key: tuple, segment: _PupilSegment) -> int:
        """Register a pupil sample segment (shared by key); return its index."""
        if key not in self._segment_index:
            self._segment_index[key] = len(self.segments)
            self.segments.append(segment)
        return self._segment_index[key]

    @property
    def segment_attrs(self) -> tuple[str, ...]:
        """Ray attributes read from the pupil segments after later traces."""
        return tuple(dict.fromkeys((*_SPOT_ATTRS, *sorted(self.block_attrs))))

    @property
    def parts(self) -> list[int]:
        """The parts of the bundle, in ray order."""
        first = [0] if self.ray_params else []
        return first + list(range(1, len(self.segments) + 1))

    def execute(self, parts: list[int] | None = None):
        """Trace the given parts (all by default) in one ``trace_generic`` call.

        Records the ray range of each traced part in ``offsets``.

        Returns the optic's surface_group (with traced data stored on
        surfaces).
        """
        if parts is None:
            parts = self.parts
        if not parts:
            return None

        columns: list[list[Any]] = [[], [], [], []]
        samples: dict = {}
        offsets: dict[int, tuple[int, int]] = {}
        start = 0
        for part in parts:
            if part == 0:
                rays = zip(*self.ray_params, strict=True)
                for column, values in zip(columns, rays, strict=True):
                    column.append(be.array(list(values)))
                count = len(self.ray_params)
            else:
                segment = self.segments[part - 1]
                Px, Py = segment.pupil(samples)
                count = be.size(Px)
                columns[0].append(be.full((count,), float(segment.Hx)))
                columns[1].append(be.full((count,), float(segment.Hy)))
                columns[2].append(Px)
                columns[3].append(Py)
            offsets[part] = (start, start + count)
            start += count

        Hx, Hy, Px, Py = (
            column[0] if len(column) == 1 else be.concatenate(column)
            for column in columns
        )
        self.offsets = offsets
        self.optic.trace_generic(Hx, Hy, Px, Py, self.wavelength)
        return self.optic.surfaces


class _BundlePart:
    """One part of a bundle traced on its own, used to isolate a failure."""

    __slots__ = ("job", "part")

    def __init__(self, job: _BundleJob, part: int):
        self.job = job
        self.part = part

    def execute(self):
        """Trace only this part of the bundle."""
        return self.job.execute([self.part])


class _TraceView:
    """Read-once view of a traced surface group.

    ``SurfaceGroup.x`` and friends stack every surface on each access, so each
    attribute is read once per trace and shared by all operands reading it.
    Attributes are read lazily: those needed after the next trace overwrites
    the surface group must be listed in ``prefetch``.
    """

    __slots__ = ("_surface_group", "_cache")

    def __init__(self, surface_group, prefetch: tuple[str, ...] = ()):
        self._surface_group = surface_group
        self._cache: dict[str, Any] = {
            name: getattr(surface_group, name) for name in prefetch
        }

    def __getattr__(self, name: str):
        cache = self._cache
        if name not in cache:
            cache[name] = getattr(self._surface_group, name)
        return cache[name]
