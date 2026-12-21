"""ArrayBackend -- base class for array-based tracing backends.

Provides the shared Monte Carlo trace loop for NumPy and Torch backends.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland.backend.utils import to_numpy
from optiland.nonsequential._utils import (
    DEFAULT_BATCH_SIZE,
)
from optiland.nonsequential.backends._trace_phases import (
    BounceHits,
    TraceContext,
    TraceStats,
    absorbed_at_detector,
    apply_roulette,
    begin_trace,
    detector_record_masks,
    finalize_trace,
    nearest_component_hits,
    nearest_detector_hits,
    source_batches,
)
from optiland.nonsequential.backends.base import TracerBackend
from optiland.nonsequential.ir.interpreter import apply_primitive_interactions
from optiland.nonsequential.path_recording import (  # noqa: F401
    _EVENT_DTYPE,
    PathRecorder,
)
from optiland.nonsequential.ray_bundle import NSQRayBundle
from optiland.nonsequential.rng import EventSlot

if TYPE_CHECKING:
    from optiland.nonsequential.scene import NSQScene
    from optiland.nonsequential.tracer import SimulationResult


# Floor on the split-budget culling survival probability, mirroring
# sampling._RR_SURVIVE_FLOOR: bounds the worst-case flux boost so a nearly
# -saturated budget cannot produce an arbitrarily large boosted flux.
_BUDGET_CULL_SURVIVE_FLOOR = 0.02


def _cull_to_budget(
    spawned: NSQRayBundle, headroom: int, rng
) -> tuple[NSQRayBundle, np.ndarray, np.ndarray]:
    """Russian-roulette a spawned batch down to ``headroom`` rays.

    Bounded splitting (``ir.sampling.split_depth > 0``) caps live rays at
    ``split_budget * batch_size``; a batch of spawned transmit children that
    would exceed the remaining headroom is culled by roulette rather than
    truncated, so the excess is an unbiased kill + boost (like
    :func:`optiland.nonsequential.sampling.russian_roulette`) instead of a
    silent flux-truncation bias.

    Args:
        spawned: The spawned-ray batch to cull (already smaller-than
            -headroom batches must not be passed in -- callers check
            ``spawned.num_rays > headroom`` first).
        headroom: Number of additional live rays the budget can still admit.
            May be 0 (budget already saturated).
        rng: Keyed PCG32 RNG.

    Returns:
        ``(kept, culled_flux, culled_mask)``: the surviving (boosted-flux)
        subset as a new bundle, the pre-cull flux of the rays that were
        killed (for ``total_flux_lost`` bookkeeping), and the NumPy bool
        mask of which input rows were culled.
    """
    n = spawned.num_rays
    keep_prob = max(headroom / n, _BUDGET_CULL_SURVIVE_FLOOR) if n > 0 else 1.0
    ray_id_np = to_numpy(spawned.ray_id)
    bounce_np = to_numpy(spawned.bounce)
    u = rng.uniform(ray_id_np, bounce_np, EventSlot.RR, offset=1)
    keep_np = u < keep_prob
    culled_np = ~keep_np

    flux_np = to_numpy(spawned.flux)
    culled_flux = flux_np[culled_np].copy()

    idx = np.where(keep_np)[0]
    kept = spawned.select(idx)
    kept.flux = kept.flux / keep_prob  # unbiased boost
    return kept, culled_flux, culled_np


class ArrayBackend(TracerBackend):
    """Abstract base class for array-based tracing backends."""

    supports_paths = True

    def _maybe_compact(self, rays: NSQRayBundle) -> NSQRayBundle:
        """Post-bounce hook: optionally compact dead rays from the bundle.

        Default is a no-op (TorchBackend keeps fixed-shape tensors for the
        autograd graph). NumpyBackend overrides this to call rays.compact(),
        removing dead rays before each subsequent intersection test.

        Args:
            rays: Current ray bundle.

        Returns:
            Possibly compacted ray bundle.
        """
        return rays

    def trace(
        self,
        scene: NSQScene,
        num_rays: int,
        max_depth: int = 16,
        min_flux_fraction: float = 1e-6,
        batch_size: int = DEFAULT_BATCH_SIZE,
        seed: int | None = None,
        record_paths: bool | int = False,
        paths: bool | int = False,
    ) -> SimulationResult:
        """Run the full Monte Carlo simulation.

        Args:
            scene: The NSQScene to simulate.
            num_rays: Total rays to launch.
            max_depth: Maximum surface hits per ray.
            min_flux_fraction: Russian-roulette threshold, relative to
                per-ray initial flux -- combined with the scene's
                ``sampling_policy.rr_start_flux`` (the larger of the two
                wins). Below threshold, rays are killed with an unbiased
                probability and survivors' flux is boosted accordingly,
                rather than truncated outright.
            batch_size: Rays per processing batch. Does not change the result,
                only the speed; see ``DEFAULT_BATCH_SIZE``.
            seed: RNG seed for reproducibility.
            record_paths: ``False`` (default) records nothing. ``True``
                records every ray's full path -- fine for small traces, but
                O(rays x bounces) memory for large ones. A positive ``int``
                records an approximately that-many-ray subset, selected by a
                PCG32 hash of ``ray_id`` so the trace stays
                full-size and cheap while a bounded, deterministic sample is
                available for visualization/diagnosis -- e.g.
                ``scene.trace(num_rays=10_000_000, record_paths=1_000)``.
            paths: ``True`` tracks each ray's path signature (its Fresnel
                reflections, scatters and mirror reflections, in order) and
                fills ``result.paths``. An ``int`` from 4 to 16 sets how many
                events are kept per ray (default 8). Detectors with a
                ``path_filter`` turn tracking on by themselves. See
                :mod:`optiland.nonsequential.paths`.

        Returns:
            SimulationResult.
        """
        from optiland.nonsequential.rng import NSQRng  # noqa: PLC0415

        if seed is not None:
            self.rng = NSQRng(seed)

        ctx = begin_trace(
            scene,
            self.rng,
            num_rays,
            record_paths,
            (max_depth, min_flux_fraction, batch_size),
            paths,
        )
        for rays, source_name in source_batches(ctx):
            ctx.path_recorder.log_birth(rays, source_name)
            self._trace_batch(rays, ctx)
        return finalize_trace(ctx)

    def _trace_batch(self, rays: NSQRayBundle, ctx: TraceContext) -> None:
        """Bounce one batch of rays until none are left alive.

        Args:
            rays: Freshly generated ray bundle.
            ctx: Trace context.
        """
        stats = ctx.stats
        while rays.num_rays_alive > 0:
            hits = self._find_hits(rays, ctx)
            self._attenuate_bulk(rays, hits, stats)
            self._record_detector_hits(rays, hits, ctx)
            self._advance_detector_rays(rays, hits, ctx)

            # Component interactions, dispatched from the IR
            # (ir.primitives[i].component_kind / .bsdf.kind). ray_id_allocator
            # enables bounded splitting (NumPy forward engine only): a hit ray
            # below ir.sampling.split_depth spawns both Fresnel children
            # instead of drawing one, and the transmit child comes back as
            # spawned (merged into `rays` below, after this bounce's own kill
            # checks -- see the merge comment).
            spawned = apply_primitive_interactions(
                rays,
                ctx.ir,
                ctx.scene.surfaces,
                hits.t_min,
                hits.normals,
                hits.n_geom,
                hits.comp_idx,
                hits.comp_first,
                ctx.rng,
                log_hit_fn=ctx.path_recorder.log_hits,
                ray_id_allocator=ctx.ids.take,
                path_tracker=ctx.path_tracker,
            )

            self._kill_escaped(rays, hits, ctx)
            self._kill_depth(rays, ctx)
            apply_roulette(rays, ctx)
            rays = self._merge_spawned(rays, spawned, ctx)

            # D1: flush this bounce's medium-stack underflow counts
            # (see RefractiveComponent.interact) into the running
            # total, then reset so they are counted exactly once
            # regardless of subsequent compaction/concat.
            stats.total_medium_stack_underflows += int(
                rays.medium_stack_underflows.sum()
            )
            rays.medium_stack_underflows[:] = 0

            rays = self._maybe_compact(rays)
            if rays.num_rays == 0:
                break

    def _find_hits(self, rays: NSQRayBundle, ctx: TraceContext) -> BounceHits:
        """Intersect components and detectors and pick each ray's nearest hit.

        Args:
            rays: Current ray bundle.
            ctx: Trace context.

        Returns:
            The classified hits of this bounce.
        """
        t_min, hit_normals, comp_idx, hit_n_geom = nearest_component_hits(
            self, rays, ctx
        )

        # Detector intersections (shared with TorchBackend; D-10)
        det_t_min, _det_normals, det_idx = nearest_detector_hits(rays, ctx)

        # Nearest hit: component vs detector
        comp_closer = t_min <= det_t_min
        any_comp_hit = comp_idx >= 0
        any_det_hit = det_idx >= 0

        det_first = any_det_hit & (~comp_closer | ~any_comp_hit)
        comp_first = any_comp_hit & (~det_first)

        # unreached_geometry: cheap running set of
        # every primitive that was ever the nearest hit.
        if comp_first.any():
            ctx.stats.hit_component_ids.update(np.unique(comp_idx[comp_first]).tolist())

        # Rays that reach no detector carry t = inf. Zero those
        # before multiplying by a direction: inf * 0 is NaN, which
        # the be.where below discards but not before NumPy warns.
        det_t_safe = np.where(det_first, det_t_min, 0.0)
        return BounceHits(
            t_min=t_min,
            normals=hit_normals,
            n_geom=hit_n_geom,
            comp_idx=comp_idx,
            det_idx=det_idx,
            det_t_safe=det_t_safe,
            comp_first=comp_first,
            det_first=det_first,
            any_comp_hit=any_comp_hit,
            any_det_hit=any_det_hit,
        )

    def _attenuate_bulk(
        self, rays: NSQRayBundle, hits: BounceHits, stats: TraceStats
    ) -> None:
        """Apply Beer-Lambert bulk absorption over each ray's last segment.

        Attenuates flux over the segment each ray just travelled through its
        *current* medium (``rays.k_current``) before this bounce's nearest
        hit -- component or detector, whichever is closer. Applied before
        interact()/detector recording touch flux or ``k_current`` so both see
        the already-attenuated value; ``k_current`` itself is only updated
        afterwards, by RefractiveComponent.interact().

        Args:
            rays: Current ray bundle (flux modified in place).
            hits: Hits of this bounce.
            stats: Running counters.
        """
        comp_first = hits.comp_first
        hit_first = comp_first | hits.det_first
        if not hit_first.any():
            return
        comp_t_safe = be.where(
            be.array(comp_first), hits.t_min, be.zeros_like(hits.t_min)
        )
        hit_t = be.where(be.array(comp_first), comp_t_safe, be.array(hits.det_t_safe))
        alpha = 4.0 * be.pi * rays.k_current / rays.wavelength
        # hit_t is in mm; alpha is in 1/um -> convert to um.
        transmittance = be.exp(-alpha * hit_t * 1e3)
        flux_before = rays.flux
        rays.flux = flux_before * be.where(
            be.array(hit_first), transmittance, be.ones_like(rays.flux)
        )
        stats.total_flux_bulk_absorbed += float(to_numpy(flux_before - rays.flux).sum())

    def _record_detector_hits(
        self, rays: NSQRayBundle, hits: BounceHits, ctx: TraceContext
    ) -> None:
        """Record each detector's hits in the detector and path recorder.

        Args:
            rays: Current ray bundle.
            hits: Hits of this bounce.
            ctx: Trace context.
        """
        masks = detector_record_masks(rays, hits, ctx)
        for di, (det, mask_di) in enumerate(
            zip(ctx.scene.detectors, masks, strict=True)
        ):
            if not mask_di.any():
                continue
            det_name = getattr(det, "name", f"detector_{di}")
            ctx.path_recorder.log_hits(
                rays, mask_di, det_name, t_offset=hits.det_t_safe
            )
            det.record(rays, hits.det_t_safe, mask_di)

    def _advance_detector_rays(
        self, rays: NSQRayBundle, hits: BounceHits, ctx: TraceContext
    ) -> None:
        """Move detector-hit rays to the hit point and kill absorbed ones.

        Absorbing detectors terminate the ray; ``absorb=False`` detectors are
        transmissive: the hit is recorded and the ray continues on its
        unchanged direction.

        Args:
            rays: Current ray bundle (modified in place).
            hits: Hits of this bounce.
            ctx: Trace context.
        """
        det_first = hits.det_first
        if not det_first.any():
            return
        rays.advance_hits(hits.det_t_safe, det_first)
        rays.bounce = be.where(det_first, rays.bounce + 1, rays.bounce)

        rays.alive = rays.alive & ~be.array(absorbed_at_detector(hits, ctx))

    def _kill_escaped(
        self, rays: NSQRayBundle, hits: BounceHits, ctx: TraceContext
    ) -> None:
        """Kill rays that hit nothing and push them out of the scene.

        Args:
            rays: Current ray bundle (modified in place).
            hits: Hits of this bounce.
            ctx: Trace context.
        """
        stats = ctx.stats
        no_hit = ~hits.any_comp_hit & ~hits.any_det_hit
        escaped_now = no_hit & rays.alive
        if escaped_now.any():
            stats.num_rays_escaped += int(escaped_now.sum())
            stats.total_flux_escaped += float(to_numpy(rays.flux[escaped_now]).sum())
            ctx.path_recorder.log_deaths(rays, escaped_now, "escaped")
            bounding_scale = ctx.bounding_scale
            ex = bounding_scale * rays.L
            ey = bounding_scale * rays.M
            ez = bounding_scale * rays.N
            rays.x = be.where(escaped_now, rays.x + ex, rays.x)
            rays.y = be.where(escaped_now, rays.y + ey, rays.y)
            rays.z = be.where(escaped_now, rays.z + ez, rays.z)
        rays.alive = rays.alive & ~no_hit

    def _kill_depth(self, rays: NSQRayBundle, ctx: TraceContext) -> None:
        """Depth truncation: hard kill of rays past ``max_depth``.

        An inherent, reported bias (this is not replaced by roulette -- there
        is no unbiased way to "continue" a ray past a hard bounce-count cap).

        Args:
            rays: Current ray bundle (modified in place).
            ctx: Trace context.
        """
        stats = ctx.stats
        alive_depth = rays.bounce < ctx.max_depth
        newly_depth_killed = rays.alive & ~alive_depth
        if newly_depth_killed.any():
            stats.num_rays_depth_killed += int(newly_depth_killed.sum())
            stats.total_flux_depth_killed += float(
                to_numpy(rays.flux[newly_depth_killed]).sum()
            )
            ctx.path_recorder.log_deaths(rays, newly_depth_killed, "depth_killed")
        rays.alive = rays.alive & alive_depth

    def _merge_spawned(
        self, rays: NSQRayBundle, spawned: NSQRayBundle | None, ctx: TraceContext
    ) -> NSQRayBundle:
        """Merge bounded-splitting transmit children into the live bundle.

        Done after this bounce's own escape/depth/RR kill checks (all sized to
        the pre-spawn ray count). Spawned rays start fresh at the next
        iteration's intersect_scene call, like any other live ray.

        Args:
            rays: Live ray bundle.
            spawned: Spawned children, or ``None`` when splitting is off.
            ctx: Trace context.

        Returns:
            The bundle to continue with.
        """
        if spawned is None or spawned.num_rays <= 0:
            return rays
        budget = int(ctx.ir.sampling.split_budget * ctx.batch_size)
        headroom = max(0, budget - rays.num_rays_alive)
        if spawned.num_rays > headroom:
            spawned = self._cull_spawned(spawned, headroom, ctx)
        if spawned.num_rays > 0:
            rays = NSQRayBundle.concat([rays, spawned])
        return rays

    def _cull_spawned(
        self, spawned: NSQRayBundle, headroom: int, ctx: TraceContext
    ) -> NSQRayBundle:
        """Cull spawned children down to the split budget's headroom.

        Args:
            spawned: Spawned children exceeding the headroom.
            headroom: Number of rays the budget can still admit.
            ctx: Trace context.

        Returns:
            The surviving (boosted-flux) children.
        """
        stats = ctx.stats
        stats.split_budget_saturated = True
        spawned, culled_flux_np, culled_np = _cull_to_budget(spawned, headroom, ctx.rng)
        if culled_np.any():
            stats.num_rays_flux_killed += int(culled_np.sum())
            stats.total_flux_rr_killed += float(culled_flux_np.sum())
        return spawned

    def _to_numpy(self, arr: object) -> np.ndarray:
        """Backward-compatible alias."""
        return to_numpy(arr)
