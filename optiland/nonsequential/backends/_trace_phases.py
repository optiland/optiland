"""Shared private state and bookkeeping for the NSQ trace loops.

The NumPy/array and Torch backends run the same Monte Carlo loop and finish
with identical result assembly. This module holds the per-trace state that
travels through the loop phases (:class:`TraceContext`), the running counters
(:class:`TraceStats`), the per-bounce hit classification
(:class:`BounceHits`), source batching and the final result assembly.

Kramer Harrison, 2026
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from optiland.backend.utils import to_numpy
from optiland.nonsequential._utils import (
    distribute_ray_budget,
    estimate_bounding_scale,
    get_detector_names,
)
from optiland.nonsequential.backends._intersect import SceneIntersector
from optiland.nonsequential.detectors.dispatch import (
    detector_absorb_mask,
    intersect_detectors,
)
from optiland.nonsequential.diagnostics import build_diagnostics
from optiland.nonsequential.ir.lower import lower
from optiland.nonsequential.path_recording import PathRecorder
from optiland.nonsequential.paths import PathTracker, make_tracker
from optiland.nonsequential.sampling import russian_roulette

if TYPE_CHECKING:
    from collections.abc import Iterator

    from optiland.nonsequential.ir.scene_ir import SceneIR
    from optiland.nonsequential.ray_bundle import NSQRayBundle
    from optiland.nonsequential.rng import NSQRng
    from optiland.nonsequential.scene import NSQScene
    from optiland.nonsequential.tracer import SimulationResult


@dataclass
class TraceStats:
    """Running counters accumulated while tracing.

    Attributes:
        num_rays_escaped: Rays that left the scene without a hit.
        num_rays_flux_killed: Rays killed by roulette / budget culling.
        num_rays_depth_killed: Rays killed by the bounce-count cap.
        total_flux_escaped: Flux carried by escaped rays.
        total_flux_bulk_absorbed: Flux lost to Beer-Lambert absorption.
        total_flux_depth_killed: Flux of depth-killed rays.
        total_flux_rr_killed: Flux of roulette/culled rays.
        hit_component_ids: Every primitive that was ever a nearest hit.
        split_budget_saturated: Whether bounded splitting hit its budget.
        total_medium_stack_underflows: Medium-stack underflow count.
    """

    num_rays_escaped: int = 0
    num_rays_flux_killed: int = 0
    num_rays_depth_killed: int = 0
    total_flux_escaped: float = 0.0
    total_flux_bulk_absorbed: float = 0.0
    total_flux_depth_killed: float = 0.0
    total_flux_rr_killed: float = 0.0
    hit_component_ids: set[int] = field(default_factory=set)
    split_budget_saturated: bool = False
    total_medium_stack_underflows: int = 0


@dataclass
class BounceHits:
    """Nearest-hit classification of one bounce.

    Attributes:
        t_min: Nearest component distance.
        normals: Component hit normals.
        n_geom: Geometric hit normals.
        comp_idx: Component index per ray (-1 for none).
        det_idx: Detector index per ray (-1 for none).
        det_t_safe: Detector distance with misses zeroed.
        comp_first: Mask of rays whose nearest hit is a component.
        det_first: Mask of rays whose nearest hit is a detector (NumPy).
        any_comp_hit: Mask of rays that hit any component.
        any_det_hit: Mask of rays that hit any detector.
        det_first_be: ``det_first`` as a backend array (Torch backend only).
    """

    t_min: Any
    normals: Any
    n_geom: Any
    comp_idx: np.ndarray
    det_idx: np.ndarray
    det_t_safe: Any
    comp_first: np.ndarray
    det_first: np.ndarray
    any_comp_hit: np.ndarray
    any_det_hit: np.ndarray
    det_first_be: Any = None


class RayIdCounter:
    """Monotonic ray-id allocator shared by source births and splitting."""

    def __init__(self) -> None:
        """Start the counter at zero."""
        self._next = 0

    def take(self, n: int) -> np.ndarray:
        """Allocate ``n`` fresh consecutive ray ids.

        Args:
            n: Number of ids.

        Returns:
            int64 array of the new ids.
        """
        start = self._next
        self._next += n
        return np.arange(start, start + n, dtype=np.int64)


@dataclass
class TraceContext:
    """Per-trace state shared by all loop phases.

    Attributes:
        scene: The scene being traced.
        ir: Lowered scene IR.
        rng: Keyed RNG.
        path_recorder: Path recorder.
        stats: Running counters.
        ids: Ray-id allocator.
        flux_per_ray: Nominal per-ray flux (roulette reference).
        max_depth: Bounce cap.
        min_flux_fraction: Roulette threshold fraction.
        batch_size: Rays per batch.
        total_flux_in: Total launched flux.
        num_rays_total: Total launched rays.
        t_start: Trace start time.
        intersector: Batched nearest-hit intersection over the scene's
            components, with transforms and parameters cached for this trace.
        path_tracker: Path-signature state, or ``None`` when neither
            ``paths`` nor any detector path filter asks for signatures.
    """

    scene: NSQScene
    ir: SceneIR
    rng: NSQRng
    path_recorder: PathRecorder
    flux_per_ray: float
    max_depth: int
    min_flux_fraction: float
    batch_size: int
    total_flux_in: float
    num_rays_total: int
    t_start: float
    intersector: SceneIntersector
    path_tracker: PathTracker | None = None
    stats: TraceStats = field(default_factory=TraceStats)
    ids: RayIdCounter = field(default_factory=RayIdCounter)
    _bounding_scale: float | None = None

    @property
    def bounding_scale(self) -> float:
        """Scene bounding-box diagonal, computed once per trace.

        Returns:
            See :func:`~optiland.nonsequential._utils.estimate_bounding_scale`.
        """
        if self._bounding_scale is None:
            self._bounding_scale = estimate_bounding_scale(self.scene)
        return self._bounding_scale


def nearest_component_hits(
    backend: object, rays: NSQRayBundle, ctx: TraceContext
) -> tuple[Any, Any, np.ndarray, Any]:
    """Each ray's nearest component hit for one bounce.

    Uses the per-trace :class:`SceneIntersector` unless ``backend`` is a
    subclass that overrides ``intersect_scene``, which is then honoured.

    Args:
        backend: The tracing backend.
        rays: Current ray bundle.
        ctx: Trace context.

    Returns:
        ``(t_min, hit_normals, component_indices, hit_n_geom)``.
    """
    impl = getattr(type(backend), "intersect_scene", None)
    if impl is None or getattr(impl, "_uses_scene_intersector", False):
        return ctx.intersector.intersect(rays)
    return backend.intersect_scene(rays, ctx.scene.surfaces)


def begin_trace(
    scene: NSQScene,
    rng: NSQRng,
    num_rays: int,
    record_paths: bool | int,
    limits: tuple[int, float, int],
    paths: bool | int = False,
) -> TraceContext:
    """Reset the scene and build the context for a new trace.

    Args:
        scene: Scene to trace.
        rng: Keyed RNG (already seeded).
        num_rays: Total rays to launch.
        record_paths: Path-recording request.
        limits: ``(max_depth, min_flux_fraction, batch_size)``.
        paths: Path-signature request; see ``TracerBackend.trace``.

    Returns:
        The initialised :class:`TraceContext`.
    """
    from optiland.nonsequential.components.absorbing import (  # noqa: PLC0415
        AbsorbingComponent,
    )
    from optiland.nonsequential.components.ledger import (  # noqa: PLC0415
        LedgerBooking,
    )

    for det in scene.detectors:
        det.reset()
    for comp in scene.surfaces:
        if isinstance(comp, AbsorbingComponent):
            comp.reset_stats()
        if isinstance(comp, LedgerBooking):
            comp.reset_ledger()

    # The per-bounce interaction loop is driven by this IR, not by iterating
    # scene.surfaces and branching on Python class identity.
    # The reference engines evaluate media and coatings exactly; they never
    # read the IR tables, so they skip building them.
    ir = lower(scene, strict=False, tables=False)
    intersector = SceneIntersector.from_ir(ir, scene.surfaces)
    t_start = time.perf_counter()
    # Float-cast for stats / kill-threshold; source.generate() uses the
    # raw total_flux (may be a torch Tensor for autograd).
    total_flux_in = sum(float(s.total_flux) for s in scene.sources)
    num_rays_total = int(num_rays)
    flux_per_ray = total_flux_in / num_rays_total if num_rays_total > 0 else 1.0
    max_depth, min_flux_fraction, batch_size = limits
    return TraceContext(
        scene=scene,
        ir=ir,
        rng=rng,
        path_recorder=PathRecorder(record_paths, num_rays_total, rng.seed),
        flux_per_ray=flux_per_ray,
        max_depth=max_depth,
        min_flux_fraction=min_flux_fraction,
        batch_size=batch_size,
        total_flux_in=total_flux_in,
        num_rays_total=num_rays_total,
        t_start=t_start,
        intersector=intersector,
        path_tracker=make_tracker(
            scene, ir, get_detector_names(scene), paths, num_rays_total
        ),
    )


def source_batches(ctx: TraceContext) -> Iterator[tuple[NSQRayBundle, str]]:
    """Yield each source batch's freshly generated rays.

    Args:
        ctx: Trace context.

    Yields:
        ``(rays, source_name)`` per batch, in source order.
    """
    sources = ctx.scene.sources
    rays_per_source = distribute_ray_budget(
        ctx.num_rays_total, [float(s.total_flux) for s in sources]
    )
    for source_idx, (source, source_num_rays) in enumerate(
        zip(sources, rays_per_source, strict=False)
    ):
        source_name = getattr(source, "name", f"source_{source_idx}")
        source_remaining = source_num_rays
        while source_remaining > 0:
            batch = min(ctx.batch_size, source_remaining)
            rays = source.generate(ctx.ids.take(batch), ctx.rng)
            # source.generate() spreads the source's whole total_flux over
            # the rays it is asked for, so a batched source would re-emit
            # the full flux once per batch. Rescale to this batch's share
            # of the source's ray budget. A no-op when batch == the budget.
            if batch != source_num_rays:
                rays.flux = rays.flux * (batch / source_num_rays)
            if ctx.path_tracker is not None:
                ctx.path_tracker.start(rays)
            yield rays, source_name
            source_remaining -= batch


def nearest_detector_hits(
    rays: NSQRayBundle, ctx: TraceContext
) -> tuple[Any, Any, np.ndarray]:
    """Each ray's nearest detector hit for one bounce.

    Args:
        rays: Current ray bundle.
        ctx: Trace context.

    Returns:
        ``(t_min, hit_normals, detector_indices)``; see
        :func:`~optiland.nonsequential.detectors.dispatch.intersect_detectors`.
    """
    active = None if ctx.path_tracker is None else ctx.path_tracker.plane_leaders
    return intersect_detectors(rays, ctx.scene.detectors, active)


def detector_record_masks(
    rays: NSQRayBundle, hits: BounceHits, ctx: TraceContext
) -> Iterator[np.ndarray]:
    """Yield, per detector in scene order, the rays it records this bounce.

    Args:
        rays: Current ray bundle, flux already attenuated up to the detectors.
        hits: Hits of this bounce.
        ctx: Trace context.

    Yields:
        One NumPy boolean mask of shape (N,) per detector.
    """
    if ctx.path_tracker is not None:
        yield from ctx.path_tracker.detector_masks(rays, hits.det_first, hits.det_idx)
        return
    for di in range(len(ctx.scene.detectors)):
        yield hits.det_first & (hits.det_idx == di)


def absorbed_at_detector(hits: BounceHits, ctx: TraceContext) -> np.ndarray:
    """Rays that end at the detector they hit this bounce.

    Args:
        hits: Hits of this bounce.
        ctx: Trace context.

    Returns:
        NumPy boolean mask, shape (N,).
    """
    if ctx.path_tracker is not None:
        absorb = ctx.path_tracker.absorb_mask(hits.det_idx)
    else:
        absorb = detector_absorb_mask(hits.det_idx, ctx.scene.detectors)
    return np.asarray(hits.det_first) & absorb


def apply_roulette(rays: NSQRayBundle, ctx: TraceContext) -> None:
    """Unbiased stochastic termination of low-flux rays.

    Kill with probability p and boost survivors by 1/(1-p), so
    ``total_flux_lost`` reports a genuine diagnostic -- ~0 for a
    well-configured scene -- rather than a biased hard kill. A killed ray
    simply gets ``alive=False``, so no shape change is needed.

    Args:
        rays: Current ray bundle (flux and alive replaced).
        ctx: Trace context.
    """
    stats = ctx.stats
    rr_threshold_fraction = max(ctx.min_flux_fraction, ctx.ir.sampling.rr_start_flux)
    flux_before_rr = rays.flux
    rays.flux, rays.alive, rr_killed_np = russian_roulette(
        rays.flux,
        rays.alive,
        rr_threshold_fraction,
        ctx.flux_per_ray,
        ctx.rng,
        to_numpy(rays.ray_id),
        to_numpy(rays.bounce),
    )
    if rr_killed_np.any():
        stats.num_rays_flux_killed += int(rr_killed_np.sum())
        stats.total_flux_rr_killed += float(
            to_numpy(flux_before_rr)[rr_killed_np].sum()
        )
        ctx.path_recorder.log_deaths(rays, rr_killed_np, "flux_killed")


def _collect_detectors(
    scene: NSQScene, num_rays_launched: int = 0
) -> tuple[dict[str, object], float, float]:
    """Collect detector results and detected / tapped flux.

    A transmissive (``absorb=False``) detector samples the beam and lets the
    ray continue, so the watt it reads is still in the trace and is booked
    again at whatever finally removes it. Its reading is therefore not a
    destination, and the conservation identity uses ``detected - tapped``.

    Args:
        scene: Traced scene.
        num_rays_launched: Rays launched in the trace; stored on each result
            so its ``variance`` map can use the fixed-N estimator.

    Returns:
        ``(detector_results, total_flux_detected, total_flux_tapped)``.
    """
    detector_results: dict[str, object] = {}
    total_flux_detected = 0.0
    total_flux_tapped = 0.0
    det_names = get_detector_names(scene)
    for i, det in enumerate(scene.detectors):
        name = det_names[i] if i < len(det_names) else (det.name or f"detector_{i}")
        result = det.get_result()
        detector_results[name] = result
        if hasattr(result, "num_rays_launched"):
            result.num_rays_launched = int(num_rays_launched)
        if hasattr(result, "total_flux"):
            # IrradianceMap.total_flux may be an attached backend array;
            # SimulationResult's aggregate stays a plain float.
            flux_here = float(to_numpy(result.total_flux))
            total_flux_detected += flux_here
            if not getattr(det, "absorb", True):
                total_flux_tapped += flux_here
    return detector_results, total_flux_detected, total_flux_tapped


def finalize_trace(ctx: TraceContext) -> SimulationResult:
    """Assemble the :class:`SimulationResult` after the trace loop.

    Args:
        ctx: Trace context holding the final counters.

    Returns:
        The simulation result.
    """
    from optiland.nonsequential.components.absorbing import (  # noqa: PLC0415
        AbsorbingComponent,
    )
    from optiland.nonsequential.components.ledger import (  # noqa: PLC0415
        LedgerBooking,
    )
    from optiland.nonsequential.tracer import (  # noqa: PLC0415, I001
        SimulationResult,
    )

    t_end = time.perf_counter()
    scene = ctx.scene
    stats = ctx.stats
    total_flux_in = ctx.total_flux_in

    # Collect absorbed stats from AbsorbingComponents
    total_flux_absorbed = sum(
        c._absorbed_flux for c in scene.surfaces if isinstance(c, AbsorbingComponent)
    )
    num_rays_absorbed = 0
    for comp in scene.surfaces:
        if isinstance(comp, AbsorbingComponent):
            num_rays_absorbed += comp._absorbed_count

    # Collect the mirror, coating and BSDF lobe loss from the surfaces
    # that booked it. Zero for a lossless scene.
    total_flux_coating = sum(
        comp.coating_loss for comp in scene.surfaces if isinstance(comp, LedgerBooking)
    )

    detector_results, total_flux_detected, total_flux_tapped = _collect_detectors(
        scene, ctx.num_rays_total
    )

    # With path filters a detector may end a ray it does not record, and
    # detectors sharing a plane may each read the same ray, so the per-detector
    # sums no longer say what was tapped. The tracker booked it ray by ray.
    total_flux_filtered = 0.0
    if ctx.path_tracker is not None and ctx.path_tracker.has_filters:
        total_flux_tapped = ctx.path_tracker.tapped_flux
        total_flux_filtered = ctx.path_tracker.filtered_flux

    total_flux_lost = stats.total_flux_depth_killed + stats.total_flux_rr_killed

    # Every launched watt ends up detected at a detector that removed the
    # ray, absorbed at a surface, lost in a mirror or a coating, absorbed
    # in the bulk, escaped, or killed by the flux/depth cutoffs.
    # Omitting total_flux_lost makes the metric report a large error for
    # any scene that depth-kills rays, which is exactly the stray-light
    # case this diagnostic exists to serve.
    flux_err = (
        abs(
            total_flux_in
            - (total_flux_detected - total_flux_tapped)
            - total_flux_filtered
            - total_flux_absorbed
            - total_flux_coating
            - stats.total_flux_bulk_absorbed
            - stats.total_flux_escaped
            - total_flux_lost
        )
        / total_flux_in
        if total_flux_in > 0
        else 0.0
    )

    # Vectorised: single conversion of the columnar buffers to the
    # structured-array format, done once here rather than per event.
    ray_paths = ctx.path_recorder.finalize()

    diagnostics = build_diagnostics(
        scene,
        stats.hit_component_ids,
        ctx.num_rays_total,
        total_flux_in,
        stats.total_flux_depth_killed,
        stats.total_flux_rr_killed,
        flux_err,
        stats.split_budget_saturated,
        detector_results,
        medium_stack_underflows=stats.total_medium_stack_underflows,
        coating_loss=total_flux_coating,
    )

    return SimulationResult(
        detectors=detector_results,
        num_rays_total=ctx.num_rays_total,
        num_rays_absorbed=num_rays_absorbed,
        num_rays_escaped=stats.num_rays_escaped,
        num_rays_flux_killed=stats.num_rays_flux_killed,
        num_rays_depth_killed=stats.num_rays_depth_killed,
        total_flux_in=total_flux_in,
        total_flux_detected=total_flux_detected,
        total_flux_tapped=total_flux_tapped,
        total_flux_filtered=total_flux_filtered,
        total_flux_absorbed=total_flux_absorbed,
        total_flux_coating=total_flux_coating,
        total_flux_bulk_absorbed=stats.total_flux_bulk_absorbed,
        total_flux_escaped=stats.total_flux_escaped,
        total_flux_lost=total_flux_lost,
        flux_conservation_error=flux_err,
        trace_time_sec=t_end - ctx.t_start,
        ray_paths=ray_paths,
        diagnostics=diagnostics,
        paths=None if ctx.path_tracker is None else ctx.path_tracker.result,
    )
