"""Path filters and path ranking for non-sequential traces.

A *path filter* selects rays by what happened to them on the way, for example
"second-order ghosts" or "scattered at the baffle". Filters are built from the
functions below, combined with ``&``, ``|`` and ``~``, and given to a detector
through its config's ``path_filter`` field. The detector then accumulates only
the matching rays::

    from optiland.nonsequential.paths import ghost_order, reflected_at

    scene.add_detector("ghosts", cs, IrradianceDetectorConfig(
        width=20, height=20, path_filter=ghost_order(2) & reflected_at("L1")))

Detectors that share one plane (same placement and extent) each see every ray
arriving there, provided at least one of them has a filter. If any of them
absorbs, every ray ends at that plane, whether or not a filter matches it.

:class:`PathTable`, returned by ``result.paths.rank(detector)`` after a trace
with ``paths=True``, lists the paths that reached a detector by flux.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from optiland.backend.utils import to_numpy
from optiland.nonsequential.ir.path_filter_ir import PathFilterIR
from optiland.nonsequential.results._variance import (
    relative_error_of_sum,
    variance_of_sum,
)
from optiland.nonsequential.signatures import (
    NO_EVENT,
    EventType,
    commit_events,
    decode_event,
    resolve_max_events,
    start_signatures,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from optiland.nonsequential.detectors.base import BaseDetector
    from optiland.nonsequential.ir.lower import NameResolver
    from optiland.nonsequential.ir.scene_ir import SceneIR
    from optiland.nonsequential.ray_bundle import NSQRayBundle
    from optiland.nonsequential.scene import NSQScene

# ``rays.touched`` is one uint64 per ray: one bit per distinct ``hit()`` target.
MAX_TRACKED = 64


# ---------------------------------------------------------------------------
# Filter expressions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PathFilter:
    """A path-filter expression. Build one with the functions of this module.

    Attributes:
        op: Node type; see
            :class:`~optiland.nonsequential.ir.path_filter_ir.PathFilterIR`.
        operands: Child filters of ``&``, ``|`` and ``~`` nodes.
        name: Component name (``"L1"``) or surface name (``"L1.front"``) of a
            leaf that refers to one.
        min_order: Lower bound of a ghost-order leaf.
        max_order: Upper bound of a ghost-order leaf, ``None`` for unbounded.
        events: Event codes of an exact-path leaf.
    """

    op: str
    operands: tuple[PathFilter, ...] = ()
    name: str | None = None
    min_order: int = 0
    max_order: int | None = None
    events: tuple[int, ...] = ()

    def __and__(self, other: PathFilter) -> PathFilter:
        """Rays matching both filters."""
        return _combine("and", self, other)

    def __or__(self, other: PathFilter) -> PathFilter:
        """Rays matching either filter."""
        return _combine("or", self, other)

    def __invert__(self) -> PathFilter:
        """Rays not matching this filter."""
        return PathFilter("not", operands=(self,))

    def __bool__(self) -> bool:
        """Reject truth testing, so ``a and b`` cannot silently drop ``a``.

        Raises:
            TypeError: Always.
        """
        raise TypeError("Combine path filters with &, | and ~, not and/or/not.")

    def lower(self, resolve: NameResolver) -> PathFilterIR:
        """Lower to IR, resolving names to primitive ids.

        Args:
            resolve: Maps a component or surface name to primitive ids.

        Returns:
            The expression as plain data.
        """
        return PathFilterIR(
            op=self.op,
            operands=tuple(f.lower(resolve) for f in self.operands),
            primitive_ids=None if self.name is None else resolve(self.name),
            min_order=self.min_order,
            max_order=self.max_order,
            events=self.events,
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form, restored by :meth:`from_dict`."""
        return {
            "op": self.op,
            "operands": [f.to_dict() for f in self.operands],
            "name": self.name,
            "min_order": self.min_order,
            "max_order": self.max_order,
            "events": list(self.events),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PathFilter:
        """Rebuild a filter written by :meth:`to_dict`.

        Args:
            d: The serialized filter.

        Returns:
            The filter.
        """
        return cls(
            op=d["op"],
            operands=tuple(cls.from_dict(o) for o in d["operands"]),
            name=d["name"],
            min_order=d["min_order"],
            max_order=d["max_order"],
            events=tuple(d["events"]),
        )


def _combine(op: str, a: PathFilter, b: PathFilter) -> PathFilter:
    if not isinstance(b, PathFilter):
        return NotImplemented
    return PathFilter(op, operands=(a, b))


def ghost_order(
    n: int | None = None, *, min: int | None = None, max: int | None = None
) -> PathFilter:
    """Rays with a given number of Fresnel reflections.

    A classic two-reflection ghost has order 2. Only the recorded events
    count, so for an overflowed ray (see :func:`overflowed`) the number is a
    lower bound.

    Args:
        n: Exact order. Give either this or a range.
        min: Smallest order accepted (default 0).
        max: Largest order accepted (default unbounded).

    Returns:
        The filter.

    Raises:
        ValueError: If neither or both of ``n`` and a range are given.
    """
    if (n is None) == (min is None and max is None):
        raise ValueError("ghost_order takes either n or min/max.")
    if n is not None:
        min = max = n
    return PathFilter(
        "ghost_order",
        min_order=0 if min is None else int(min),
        max_order=None if max is None else int(max),
    )


def reflected_at(name: str) -> PathFilter:
    """Rays that reflected specularly (Fresnel or mirror) at a component.

    Args:
        name: Component name (``"L1"``) or surface name (``"L1.front"``).

    Returns:
        The filter.
    """
    return PathFilter("reflected_at", name=name)


def scattered_at(name: str | None = None) -> PathFilter:
    """Rays that a BSDF scattered, anywhere or at one component.

    Args:
        name: Component or surface name; ``None`` accepts any surface.

    Returns:
        The filter.
    """
    return PathFilter("scattered_at", name=name)


def hit(name: str) -> PathFilter:
    """Rays that touched a component in any way, transmission included.

    Args:
        name: Component or surface name.

    Returns:
        The filter.
    """
    return PathFilter("hit", name=name)


def nominal() -> PathFilter:
    """Rays with no significant event: transmitted everywhere."""
    return PathFilter("exact")


def overflowed() -> PathFilter:
    """Rays with more significant events than the signature can hold."""
    return PathFilter("overflowed")


def exact_path(path: PathRow | Iterable[int]) -> PathFilter:
    """Rays that followed exactly one path.

    Args:
        path: A row of a :class:`PathTable`, or its ``signature`` (event
            codes). Codes refer to surfaces by index, so they are valid only
            for a scene with the same components in the same order.

    Returns:
        The filter.

    Raises:
        ValueError: If ``path`` is the overflow row, which is not one path.
    """
    if isinstance(path, PathRow):
        if path.overflow:
            raise ValueError("The overflow row aggregates many different paths.")
        path = path.signature
    return PathFilter("exact", events=tuple(int(c) for c in path))


# ---------------------------------------------------------------------------
# Evaluation on signatures
# ---------------------------------------------------------------------------


def _events_at(ir: PathFilterIR, events: np.ndarray, types: Sequence[int]):
    """Rays with an event of one of ``types`` at one of the node's primitives."""
    match = (events != NO_EVENT) & np.isin(events & 3, types)
    if ir.primitive_ids is not None:
        match &= np.isin(events >> 2, ir.primitive_ids)
    return match.any(axis=1)


def evaluate_filter(
    ir: PathFilterIR,
    rays: NSQRayBundle,
    rows: np.ndarray,
    bit_of: dict[tuple[int, ...], int],
) -> np.ndarray:
    """Evaluate a lowered filter on some rays.

    Args:
        ir: The lowered filter.
        rays: Ray bundle with signatures.
        rows: Indices of the rays to test, shape (M,).
        bit_of: Bit index in ``rays.touched`` of each ``hit()`` target.

    Returns:
        Boolean array, shape (M,).
    """
    if ir.op == "not":
        return ~evaluate_filter(ir.operands[0], rays, rows, bit_of)
    if ir.op in ("and", "or"):
        a, b = (evaluate_filter(o, rays, rows, bit_of) for o in ir.operands)
        return a & b if ir.op == "and" else a | b
    if ir.op == "overflowed":
        return rays.sig_overflow[rows]
    if ir.op == "hit":
        bit = np.uint64(1 << bit_of[ir.primitive_ids])
        return (rays.touched[rows] & bit) != 0

    events = rays.sig_events[rows]
    if ir.op == "reflected_at":
        return _events_at(ir, events, (EventType.FRESNEL_R, EventType.MIRROR_R))
    if ir.op == "scattered_at":
        return _events_at(ir, events, (EventType.SCATTER_R, EventType.SCATTER_T))
    if ir.op == "ghost_order":
        fresnel = (events != NO_EVENT) & ((events & 3) == EventType.FRESNEL_R)
        order = fresnel.sum(axis=1)
        ok = order >= ir.min_order
        return ok if ir.max_order is None else ok & (order <= ir.max_order)
    if ir.op == "exact":
        n = len(ir.events)
        if n > events.shape[1]:
            return np.zeros(len(rows), dtype=bool)
        ok = (rays.sig_len[rows] == n) & ~rays.sig_overflow[rows]
        return ok & (events[:, :n] == np.array(ir.events, dtype=np.int32)).all(axis=1)
    raise ValueError(f"Unknown path-filter op {ir.op!r}.")


def _hit_targets(ir: PathFilterIR) -> Iterable[tuple[int, ...]]:
    """Primitive groups named by the ``hit()`` leaves of a lowered filter."""
    if ir.op == "hit":
        yield ir.primitive_ids
    for operand in ir.operands:
        yield from _hit_targets(operand)


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

_EVENT_LABELS = {
    EventType.FRESNEL_R: "R",
    EventType.SCATTER_R: "scatter R",
    EventType.SCATTER_T: "scatter T",
    EventType.MIRROR_R: "mirror",
}


@dataclass(frozen=True)
class PathRow:
    """One path that reached a detector.

    Attributes:
        signature: Exact event codes in order; empty for the nominal path and
            for the overflow row.
        path: Readable form, e.g. ``"L2.back R, L1.front R"``.
        ghost_order: Number of Fresnel reflections (``-1`` for the overflow
            row).
        flux: Detected flux [W].
        share: ``flux`` as a fraction of everything the detector recorded.
        relative_error: Monte Carlo relative standard error of ``flux``.
        num_rays: Number of detected rays.
        overflow: True for the row that aggregates every path with more
            events than the signature holds.
    """

    signature: tuple[int, ...]
    path: str
    ghost_order: int
    flux: float
    share: float
    relative_error: float
    num_rays: int
    overflow: bool = False


@dataclass(frozen=True)
class PathTable:
    """Paths into one detector, sorted by flux.

    Attributes:
        detector: Detector name.
        rows: The listed paths, strongest first.
        num_paths: Number of distinct paths found, before ``top_k``.
        total_flux: Flux the detector recorded over all paths [W].
    """

    detector: str
    rows: tuple[PathRow, ...]
    num_paths: int
    total_flux: float

    def __len__(self) -> int:
        """Number of listed rows."""
        return len(self.rows)

    def __iter__(self):
        """Iterate over the rows."""
        return iter(self.rows)

    def __getitem__(self, index: int) -> PathRow:
        """Row by rank."""
        return self.rows[index]

    def to_dataframe(self):
        """Rows as a pandas ``DataFrame``, one column per row attribute."""
        import pandas as pd  # noqa: PLC0415

        columns = list(PathRow.__dataclass_fields__)
        return pd.DataFrame(
            [[getattr(r, c) for c in columns] for r in self.rows], columns=columns
        )

    def __str__(self) -> str:
        """Fixed-width text table."""
        lines = [
            f"{self.detector}: {len(self.rows)} of {self.num_paths} paths, "
            f"{self.total_flux:.4g} W",
            f"{'order':>5}  {'flux [W]':>10}  {'share':>9}  {'rel.err':>7}  "
            f"{'rays':>8}  path",
        ]
        for r in self.rows:
            order = "-" if r.overflow else str(r.ghost_order)
            lines.append(
                f"{order:>5}  {r.flux:>10.3e}  {r.share:>9.2e}  "
                f"{r.relative_error:>7.1%}  {r.num_rays:>8d}  {r.path}"
            )
        return "\n".join(lines)


@dataclass
class _PathTotals:
    """Running sums of one path into one detector."""

    flux: float = 0.0
    flux_sq: float = 0.0
    num_rays: int = 0

    def add(self, flux: float, flux_sq: float, num_rays: int) -> None:
        self.flux += flux
        self.flux_sq += flux_sq
        self.num_rays += num_rays


_OVERFLOW_KEY = "overflow"


@dataclass
class PathResult:
    """Paths recorded by a trace, as ``SimulationResult.paths``.

    Attributes:
        primitive_names: Surface names, indexed by primitive id.
        max_events: Event slots per ray, K.
        num_rays_launched: Rays launched in the trace.
    """

    primitive_names: tuple[str, ...]
    max_events: int
    num_rays_launched: int
    _totals: dict[str, dict[Any, _PathTotals]] = field(default_factory=dict, repr=False)

    def describe(self, signature: Iterable[int]) -> str:
        """Readable form of a signature.

        Args:
            signature: Event codes in order.

        Returns:
            For example ``"L2.back R, L1.front R"``; ``"nominal"`` if empty.
        """
        parts = []
        for code in signature:
            primitive_id, event_type = decode_event(code)
            name = self.primitive_names[primitive_id]
            parts.append(f"{name} {_EVENT_LABELS[event_type]}")
        return ", ".join(parts) or "nominal"

    def rank(self, detector: str, top_k: int | None = 20) -> PathTable:
        """Rank the paths that reached a detector by flux.

        Args:
            detector: Detector name.
            top_k: Number of rows to keep; ``None`` keeps all.

        Returns:
            The table. Rays with more than ``max_events`` events share one
            "overflow" row, ranked by its total flux like any other.

        Raises:
            KeyError: If there is no such detector.
        """
        if detector not in self._totals:
            raise KeyError(
                f"No detector named {detector!r}; have {sorted(self._totals)}."
            )
        totals = self._totals[detector]
        total_flux = sum(t.flux for t in totals.values())
        ordered = sorted(totals.items(), key=lambda kv: (-kv[1].flux, str(kv[0])))
        rows = tuple(self._row(k, t, total_flux) for k, t in ordered[:top_k])
        return PathTable(detector, rows, len(totals), total_flux)

    def _row(self, key: Any, totals: _PathTotals, total_flux: float) -> PathRow:
        flux = np.array([totals.flux])
        variance = variance_of_sum(
            flux, np.array([totals.flux_sq]), self.num_rays_launched
        )
        overflow = key == _OVERFLOW_KEY
        codes = () if overflow else key
        order = sum(decode_event(c)[1] is EventType.FRESNEL_R for c in codes)
        return PathRow(
            signature=codes,
            path=(
                f"overflow (> {self.max_events} events)"
                if overflow
                else self.describe(codes)
            ),
            ghost_order=-1 if overflow else order,
            flux=totals.flux,
            share=totals.flux / total_flux if total_flux > 0 else 0.0,
            relative_error=float(relative_error_of_sum(flux, variance)[0]),
            num_rays=totals.num_rays,
            overflow=overflow,
        )


# Odd 64-bit multiplier for the polynomial row hash (2**64 / golden ratio).
_HASH_MULTIPLIER = 0x9E3779B97F4A7C15


def _group_rows(events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group identical event rows.

    A 64-bit hash buckets the rows, then every row is compared with its
    bucket's representative. If two different rows ever share a hash, the
    grouping falls back to an exact sort.

    Args:
        events: Event codes, shape (M, K).

    Returns:
        ``(first, inverse)``: the index of one representative row per group,
        and each row's group.
    """
    h = np.zeros(len(events), dtype=np.uint64)
    multiplier = np.uint64(_HASH_MULTIPLIER)
    for column in events.T:
        h = (h ^ (h >> np.uint64(29))) * multiplier + column.astype(np.int64).astype(
            np.uint64
        )
    _, first, inverse = np.unique(h, return_index=True, return_inverse=True)
    if (events[first][inverse] == events).all():
        return first, inverse
    _, first, inverse = np.unique(
        events, axis=0, return_index=True, return_inverse=True
    )
    return first, inverse.reshape(-1)


# ---------------------------------------------------------------------------
# Per-trace tracking
# ---------------------------------------------------------------------------


def _same_value(p: Any, q: Any) -> bool:
    """Equality that also covers arrays, tensors and ``None``."""
    if p is None or q is None:
        return p is q
    return bool(np.array_equal(to_numpy(p), to_numpy(q)))


def _same_plane(a: BaseDetector, b: BaseDetector) -> bool:
    """True if two detectors have identical placement and geometry."""
    from optiland.nonsequential.components.base import _get_transform  # noqa: PLC0415

    if type(a.geometry) is not type(b.geometry):
        return False
    va, vb = vars(a.geometry), vars(b.geometry)
    if va.keys() != vb.keys():
        return False
    pairs = [
        *((va[k], vb[k]) for k in va),
        *zip(_get_transform(a.cs), _get_transform(b.cs), strict=True),
    ]
    return all(_same_value(p, q) for p, q in pairs)


class PathTracker:
    """Signature state of one trace, shared by both reference engines.

    Attributes:
        max_events: Event slots per ray, K.
        tapped_flux: Flux read by a detector that did not end the ray, or
            read again by another detector of the same plane [W].
        filtered_flux: Flux that ended at an absorbing detector without any
            detector recording it [W].
        plane_leaders: Index of the first detector of every shared plane (and
            of every detector alone on its plane): the ones to intersect.
        has_filters: Whether any detector has a path filter.
    """

    def __init__(
        self,
        scene: NSQScene,
        ir: SceneIR,
        names: Sequence[str],
        paths: bool | int,
        num_rays: int,
    ) -> None:
        """Resolve the scene's filters and allocate the per-detector tables.

        Args:
            scene: Scene being traced.
            ir: Its lowered form, holding the lowered filters.
            names: Detector registry names, in ``scene.detectors`` order.
            paths: The trace's ``paths`` argument.
            num_rays: Rays launched.

        Raises:
            ValueError: If the filters name more than 64 ``hit()`` targets.
        """
        self.max_events = resolve_max_events(paths)
        self._names = list(names)
        self._filters = [s.path_filter for s in ir.sensors]
        self.has_filters = any(f is not None for f in self._filters)
        self._bit_of = self._assign_bits()
        self._touch_masks = [
            sum(1 << bit for ids, bit in self._bit_of.items() if p.id in ids)
            for p in ir.primitives
        ]
        self._group = self._plane_groups(scene.detectors)
        self.plane_leaders = np.unique(self._group).tolist()
        self._absorbs = np.array(
            [
                any(
                    d.absorb
                    for d, g in zip(scene.detectors, self._group, strict=True)
                    if g == group
                )
                for group in self._group
            ],
            dtype=bool,
        )
        self.tapped_flux = 0.0
        self.filtered_flux = 0.0
        self.result = PathResult(
            primitive_names=tuple(p.name for p in ir.primitives),
            max_events=self.max_events,
            num_rays_launched=int(num_rays),
            _totals={name: {} for name in self._names},
        )

    def _assign_bits(self) -> dict[tuple[int, ...], int]:
        targets = [t for f in self._filters if f is not None for t in _hit_targets(f)]
        unique = list(dict.fromkeys(targets))
        if len(unique) > MAX_TRACKED:
            raise ValueError(
                f"The path filters of this scene name {len(unique)} different "
                f"hit() targets; at most {MAX_TRACKED} can be tracked."
            )
        return {ids: bit for bit, ids in enumerate(unique)}

    def _plane_groups(self, detectors: Sequence[BaseDetector]) -> np.ndarray:
        """Label detectors so that those sharing a plane share a label.

        Only a plane with a filtered detector is grouped: without filters the
        first detector of a plane keeps taking every ray, as it always has.
        """
        group = np.arange(len(detectors))
        for i, a in enumerate(detectors):
            for j in range(i):
                if group[j] == j and _same_plane(detectors[j], a):
                    group[i] = j
                    break
        for g in np.unique(group):
            members = np.flatnonzero(group == g)
            if all(self._filters[m] is None for m in members):
                group[members] = members
        return group

    def start(self, rays: NSQRayBundle) -> None:
        """Attach empty signatures to freshly generated rays."""
        start_signatures(rays, self.max_events)

    def commit(self, rays: NSQRayBundle, mask: np.ndarray, primitive_id: int) -> None:
        """Append one primitive's interaction events to the signatures.

        Args:
            rays: Ray bundle.
            mask: Rays that hit the primitive this bounce, shape (N,).
            primitive_id: The primitive's id.
        """
        commit_events(rays, mask, primitive_id, self._touch_masks[primitive_id])

    def detector_masks(
        self, rays: NSQRayBundle, det_first: np.ndarray, det_idx: np.ndarray
    ) -> list[np.ndarray]:
        """Rays each detector records this bounce, after filtering.

        Also books the recorded paths and the detector part of the energy
        ledger, so call it once per bounce.

        Args:
            rays: Ray bundle, flux already attenuated up to the detectors.
            det_first: Rays whose nearest hit is a detector, shape (N,).
            det_idx: Index of that detector, shape (N,).

        Returns:
            One boolean mask of shape (N,) per detector.
        """
        det_first = np.asarray(det_first, dtype=bool)
        arrived = np.flatnonzero(det_first)
        masks = [np.zeros(det_first.shape, dtype=bool) for _ in self._filters]
        if arrived.size == 0:
            return masks

        group = self._group[det_idx[arrived]]
        flux = to_numpy(rays.flux)[arrived].astype(np.float64)
        reads = np.zeros(arrived.size, dtype=np.int64)
        for di, path_filter in enumerate(self._filters):
            local = np.flatnonzero(group == self._group[di])
            if path_filter is not None and local.size:
                keep = evaluate_filter(path_filter, rays, arrived[local], self._bit_of)
                local = local[keep]
            if local.size == 0:
                continue
            masks[di][arrived[local]] = True
            reads[local] += 1
            self._book_paths(self._names[di], rays, arrived[local], flux[local])

        ended = self._absorbs[det_idx[arrived]]
        self.tapped_flux += float((flux * (reads - (ended & (reads > 0)))).sum())
        self.filtered_flux += float(flux[ended & (reads == 0)].sum())
        return masks

    def absorb_mask(self, det_idx: np.ndarray) -> np.ndarray:
        """Per-ray flag: does any detector of the plane hit absorb the ray?

        Args:
            det_idx: Index of the detector hit, or -1, shape (N,).

        Returns:
            Boolean array, shape (N,); meaningless where nothing was hit.
        """
        return self._absorbs[det_idx]

    def _book_paths(
        self, name: str, rays: NSQRayBundle, rows: np.ndarray, flux: np.ndarray
    ) -> None:
        totals = self.result._totals[name]
        # A split child of a totally reflected ray carries exactly zero flux.
        lit = flux > 0.0
        rows, flux = rows[lit], flux[lit]

        over = rays.sig_overflow[rows]
        if over.any():
            f = flux[over]
            totals.setdefault(_OVERFLOW_KEY, _PathTotals()).add(
                float(f.sum()), float((f**2).sum()), f.size
            )
            rows, flux = rows[~over], flux[~over]
        if rows.size == 0:
            return

        events = rays.sig_events[rows]
        first, inverse = _group_rows(events)
        n = first.size
        sums = np.bincount(inverse, weights=flux, minlength=n)
        squares = np.bincount(inverse, weights=flux**2, minlength=n)
        counts = np.bincount(inverse, minlength=n)
        lengths = rays.sig_len[rows][first]
        for g in range(n):
            key = tuple(events[first[g], : lengths[g]].tolist())
            totals.setdefault(key, _PathTotals()).add(
                float(sums[g]), float(squares[g]), int(counts[g])
            )


def make_tracker(
    scene: NSQScene,
    ir: SceneIR,
    names: Sequence[str],
    paths: bool | int,
    num_rays: int,
) -> PathTracker | None:
    """Tracker for a trace, or ``None`` when nothing needs signatures.

    Args:
        scene: Scene being traced.
        ir: Its lowered form.
        names: Detector registry names, in ``scene.detectors`` order.
        paths: The trace's ``paths`` argument.
        num_rays: Rays launched.

    Returns:
        A :class:`PathTracker` if ``paths`` is truthy or any detector has a
        path filter, else ``None``.
    """
    if not paths and all(s.path_filter is None for s in ir.sensors):
        return None
    return PathTracker(scene, ir, names, paths, num_rays)
