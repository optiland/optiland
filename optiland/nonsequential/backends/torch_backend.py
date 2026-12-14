"""TorchBackend -- differentiable PyTorch backend for Non-Sequential Raytracing.

Implements a fixed-depth wavefront megakernel loop with autograd support.
Compaction is disabled to keep fixed-shape tensors for the autograd graph.

Memory scaling: O(num_rays x max_depth) activations when gradient_mode is
"autograd". The recommended envelope is ~1e5 rays at depth 16 on a single
GPU.

Kramer Harrison, 2026
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal

import numpy as np

import optiland.backend as be
from optiland.backend.utils import to_numpy
from optiland.nonsequential._utils import (
    DEFAULT_BATCH_SIZE,
    estimate_bounding_scale,
)
from optiland.nonsequential.backends._trace_phases import (
    BounceHits,
    TraceContext,
    TraceStats,
    apply_roulette,
    begin_trace,
    finalize_trace,
    source_batches,
)
from optiland.nonsequential.backends.base import TracerBackend
from optiland.nonsequential.detectors.dispatch import (
    detector_absorb_mask,
    intersect_detectors,
)
from optiland.nonsequential.ir.interpreter import apply_primitive_interactions
from optiland.nonsequential.rng import NSQRng

if TYPE_CHECKING:
    from optiland.nonsequential.components.base import BaseComponent
    from optiland.nonsequential.ray_bundle import NSQRayBundle
    from optiland.nonsequential.scene import NSQScene
    from optiland.nonsequential.tracer import SimulationResult


class TorchBackend(TracerBackend):
    """Differentiable PyTorch backend for NSQ raytracing.

    Uses ``optiland.backend`` (configured to torch) for all computation.
    The fixed-depth wavefront loop lets PyTorch build an autograd graph
    through the entire trace so that ``result.detectors[name].data.backward()``
    propagates gradients to scene parameters.

    Compaction is disabled: dead rays (``alive=False``) carry zero throughput
    and participate in all operations as no-ops; the tensor shape stays fixed
    across bounces so the graph remains clean.

    Gradient strategy is "autograd" (naive attached graph) in v1. A pluggable
    ``gradient_mode`` seam is provided for future Path Replay Backpropagation.

    Attributes:
        seed: RNG seed.
        gradient_mode: Gradient strategy (currently only "autograd").
        rng: Keyed PCG32 RNG for detached sampling decisions (see
            :mod:`optiland.nonsequential.rng`).
    """

    def __init__(
        self,
        seed: int | None = None,
        gradient_mode: Literal["autograd"] = "autograd",
    ) -> None:
        """Initialize TorchBackend.

        Args:
            seed: Optional random seed for reproducibility.
            gradient_mode: Gradient computation strategy. Currently only
                ``"autograd"`` is supported; "prb" is the planned follow-up.
        """
        self.seed = seed
        self.gradient_mode = gradient_mode
        # Detached sampling uses a keyed RNG (sampling decisions are detached)
        self.rng = NSQRng(seed)

    def intersect_scene(
        self,
        rays: NSQRayBundle,
        components: list[BaseComponent],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Find nearest intersection of each ray with all scene components.

        t_min and hit_normals stay in the torch graph (attached to geometry
        parameters). comp_indices are numpy ints (no grad needed). n_geom is
        purely geometric (never a function of a differentiable material
        parameter), but is still built via be.where to stay consistent with
        the rest of this method and to support a differentiable geometry
        (radius, conic, ...) tilting n_geom itself.

        Args:
            rays: Current ray bundle.
            components: List of scene components.

        Returns:
            ``(t_min, hit_normals, component_indices, hit_n_geom)``.
        """
        N = rays.num_rays
        t_min = be.ones(N) * be.inf
        hit_normals = be.zeros((N, 3))
        hit_n_geom = be.zeros((N, 3))
        comp_indices = np.full(N, -1, dtype=np.int32)

        for i, comp in enumerate(components):
            t_c, normals_c, hit_c, n_geom_c = comp.intersect(rays)
            hit_c_np = to_numpy(hit_c).astype(bool)
            t_c_np = to_numpy(t_c)
            better_np = hit_c_np & (t_c_np < to_numpy(t_min))
            # Update t_min and hit_normals via be.where (stays in graph)
            better = be.array(better_np)
            t_min = be.where(better, t_c, t_min)
            hit_normals = be.where(better[:, None], normals_c, hit_normals)
            hit_n_geom = be.where(better[:, None], n_geom_c, hit_n_geom)
            comp_indices = np.where(better_np, i, comp_indices)

        return t_min, hit_normals, comp_indices, hit_n_geom

    def trace(
        self,
        scene: NSQScene,
        num_rays: int,
        max_depth: int = 16,
        min_flux_fraction: float = 1e-6,
        batch_size: int = DEFAULT_BATCH_SIZE,
        seed: int | None = None,
        record_paths: bool | int = False,
    ) -> SimulationResult:
        """Run the differentiable fixed-depth trace.

        Args:
            scene: NSQScene to simulate.
            num_rays: Total rays to launch.
            max_depth: Fixed number of bounces. Rays exceeding this are
                depth-killed. Memory scales O(num_rays × max_depth).
            min_flux_fraction: Russian-roulette threshold, relative to
                per-ray initial flux -- combined with the scene's
                ``sampling_policy.rr_start_flux`` (the larger of the two
                wins). Below threshold, rays are killed with an unbiased
                probability and survivors' flux is boosted accordingly,
                rather than truncated outright.
            batch_size: Rays per processing batch (forward pass only). Does not
                change the result, only the speed; see ``DEFAULT_BATCH_SIZE``.
            seed: RNG seed override (overrides constructor seed if provided).
            record_paths: ``False`` records nothing, ``True`` records every
                ray's path (numpy, detached), and a positive ``int`` records
                an approximately that-many-ray subset selected
                deterministically by ``ray_id`` hash -- see
                :mod:`optiland.nonsequential.path_recording`.

        Returns:
            SimulationResult with differentiable detector ``data`` tensors.
        """
        if seed is not None:
            self.rng = NSQRng(seed)

        ctx = begin_trace(
            scene,
            self.rng,
            num_rays,
            record_paths,
            (max_depth, min_flux_fraction, batch_size),
        )

        # Bounded splitting is the NumPy forward engine only: it
        # grows the live ray bundle, which conflicts with the fixed tensor
        # shapes this backend's autograd graph requires. Never silently
        # ignored (D-14-class failure mode) -- warn and fall back to
        # importance-biased single-branch sampling, which this backend
        # always uses regardless of split_depth.
        if ctx.ir.sampling.split_depth > 0:
            warnings.warn(
                f"TorchBackend does not support bounded splitting "
                f"(sampling_policy.split_depth={ctx.ir.sampling.split_depth}); "
                "fixed tensor shapes are required for the autograd graph. "
                "Falling back to importance-biased single-branch sampling "
                "(split_depth is ignored). Use NumpyBackend for bounded "
                "splitting.",
                stacklevel=2,
            )

        # Main trace loop (no compaction -- fixed-shape for autograd)
        for rays, source_name in source_batches(ctx):
            # Ensure all physics arrays are torch tensors.  Sources
            # produce numpy arrays by default; NumPy 2.0 disallows
            # mixed numpy/torch arithmetic, so we promote upfront.
            rays = self._ensure_torch_bundle(rays)
            ctx.path_recorder.log_birth(rays, source_name)
            self._trace_batch(rays, ctx)
        return finalize_trace(ctx)

    def _trace_batch(self, rays: NSQRayBundle, ctx: TraceContext) -> None:
        """Run the fixed-depth bounce loop (no compaction) on one batch.

        Args:
            rays: Ray bundle with torch tensors.
            ctx: Trace context.
        """
        stats = ctx.stats
        for _depth in range(ctx.max_depth):
            alive_np = to_numpy(rays.alive).astype(bool)
            if not alive_np.any():
                break

            hits = self._find_hits(rays, ctx)
            self._attenuate_bulk(rays, hits, stats)
            self._record_detector_hits(rays, hits, ctx)
            self._advance_detector_rays(rays, hits, ctx)

            # Component interactions, dispatched from the IR
            # (ir.primitives[i].component_kind / .bsdf.kind) rather
            # than by iterating scene.surfaces and checking isinstance.
            apply_primitive_interactions(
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
            )

            # D1: flush this bounce's medium-stack underflow counts
            # (see RefractiveComponent.interact) into the running
            # total, then reset -- counted exactly once per bounce.
            stats.total_medium_stack_underflows += int(
                rays.medium_stack_underflows.sum()
            )
            rays.medium_stack_underflows[:] = 0

            self._kill_escaped(rays, hits, alive_np, ctx)
            self._kill_depth(rays, ctx)
            apply_roulette(rays, ctx)

    def _find_hits(self, rays: NSQRayBundle, ctx: TraceContext) -> BounceHits:
        """Intersect components and detectors and pick each ray's nearest hit.

        Args:
            rays: Current ray bundle.
            ctx: Trace context.

        Returns:
            The classified hits of this bounce (masks as NumPy arrays).
        """
        scene = ctx.scene
        t_min, hit_normals, comp_idx, hit_n_geom = self.intersect_scene(
            rays, scene.surfaces
        )

        # Detector intersections. Dispatch is numpy; t stays
        # attached (shared with ArrayBackend/NumpyBackend; D-10).
        det_t_min, _det_normals, det_idx_np = intersect_detectors(rays, scene.detectors)
        det_t_min_np = to_numpy(det_t_min)
        t_min_np = to_numpy(t_min)

        # Nearest hit: component vs detector
        comp_closer_np = t_min_np <= det_t_min_np
        any_comp_hit_np = comp_idx >= 0
        any_det_hit_np = det_idx_np >= 0

        det_first_np = any_det_hit_np & (~comp_closer_np | ~any_comp_hit_np)
        comp_first_np = any_comp_hit_np & (~det_first_np)

        # unreached_geometry: cheap running set of
        # every primitive that was ever the nearest hit.
        if comp_first_np.any():
            ctx.stats.hit_component_ids.update(
                np.unique(comp_idx[comp_first_np]).tolist()
            )

        det_first = be.array(det_first_np)
        # Rays that hit no detector carry t = inf. Zero those before
        # any multiplication: the discarded branch of be.where still
        # backpropagates 0 * inf = NaN into the ray directions.
        det_t_safe = be.where(det_first, det_t_min, be.zeros_like(det_t_min))
        return BounceHits(
            t_min=t_min,
            normals=hit_normals,
            n_geom=hit_n_geom,
            comp_idx=comp_idx,
            det_idx=det_idx_np,
            det_t_safe=det_t_safe,
            comp_first=comp_first_np,
            det_first=det_first_np,
            any_comp_hit=any_comp_hit_np,
            any_det_hit=any_det_hit_np,
            det_first_be=det_first,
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
            rays: Current ray bundle (flux replaced out of place).
            hits: Hits of this bounce.
            stats: Running counters.
        """
        hit_first_np = hits.comp_first | hits.det_first
        if not hit_first_np.any():
            return
        hit_first = be.array(hit_first_np)
        comp_first = be.array(hits.comp_first)
        comp_t_safe = be.where(comp_first, hits.t_min, be.zeros_like(hits.t_min))
        hit_t = be.where(comp_first, comp_t_safe, hits.det_t_safe)
        alpha = 4.0 * be.pi * rays.k_current / rays.wavelength
        # hit_t is in mm; alpha is in 1/um -> convert to um.
        transmittance = be.exp(-alpha * hit_t * 1e3)
        flux_before = rays.flux
        rays.flux = flux_before * be.where(
            hit_first, transmittance, be.ones_like(rays.flux)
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
        for di, det in enumerate(ctx.scene.detectors):
            mask_di_np = hits.det_first & (hits.det_idx == di)
            if not mask_di_np.any():
                continue
            mask_di = be.array(mask_di_np)
            det_name = getattr(det, "name", f"detector_{di}")
            ctx.path_recorder.log_hits(
                rays, mask_di_np, det_name, t_offset=hits.det_t_safe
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
            rays: Current ray bundle (positions replaced out of place).
            hits: Hits of this bounce.
            ctx: Trace context.
        """
        if not hits.det_first.any():
            return
        det_first = hits.det_first_be
        det_t_safe = hits.det_t_safe
        dx_det = det_t_safe * rays.L
        dy_det = det_t_safe * rays.M
        dz_det = det_t_safe * rays.N
        rays.x = be.where(det_first, rays.x + dx_det, rays.x)
        rays.y = be.where(det_first, rays.y + dy_det, rays.y)
        rays.z = be.where(det_first, rays.z + dz_det, rays.z)
        rays.bounce = be.where(det_first, rays.bounce + 1, rays.bounce)

        absorb_np = detector_absorb_mask(hits.det_idx, ctx.scene.detectors)
        kill_np = hits.det_first & absorb_np
        rays.alive = rays.alive & ~be.array(kill_np)

    def _kill_escaped(
        self,
        rays: NSQRayBundle,
        hits: BounceHits,
        alive_np: np.ndarray,
        ctx: TraceContext,
    ) -> None:
        """Kill rays that hit nothing and push them out of the scene.

        Args:
            rays: Current ray bundle.
            hits: Hits of this bounce.
            alive_np: Alive mask taken at the start of the bounce.
            ctx: Trace context.
        """
        stats = ctx.stats
        no_hit_np = ~hits.any_comp_hit & ~hits.any_det_hit
        escaped_np = no_hit_np & alive_np
        if escaped_np.any():
            stats.num_rays_escaped += int(escaped_np.sum())
            stats.total_flux_escaped += float(to_numpy(rays.flux)[escaped_np].sum())
            ctx.path_recorder.log_deaths(rays, escaped_np, "escaped")
            escaped = be.array(escaped_np)
            bs = estimate_bounding_scale(ctx.scene)
            rays.x = be.where(escaped, rays.x + bs * rays.L, rays.x)
            rays.y = be.where(escaped, rays.y + bs * rays.M, rays.y)
            rays.z = be.where(escaped, rays.z + bs * rays.N, rays.z)
        rays.alive = rays.alive & ~be.array(no_hit_np)

    def _kill_depth(self, rays: NSQRayBundle, ctx: TraceContext) -> None:
        """Depth truncation: hard kill of rays past ``max_depth``.

        An inherent, reported bias (not replaced by roulette; there is no
        unbiased way to "continue" a ray past a hard bounce-count cap).

        Args:
            rays: Current ray bundle.
            ctx: Trace context.
        """
        stats = ctx.stats
        alive_np_now = to_numpy(rays.alive).astype(bool)
        bounce_np = to_numpy(rays.bounce)
        alive_depth_np = bounce_np < ctx.max_depth
        newly_depth_killed = alive_np_now & ~alive_depth_np
        if newly_depth_killed.any():
            stats.num_rays_depth_killed += int(newly_depth_killed.sum())
            stats.total_flux_depth_killed += float(
                to_numpy(rays.flux)[newly_depth_killed].sum()
            )
            ctx.path_recorder.log_deaths(rays, newly_depth_killed, "depth_killed")
        rays.alive = rays.alive & be.array(alive_depth_np)

    def _ensure_torch_bundle(self, rays: NSQRayBundle) -> NSQRayBundle:
        """Convert all NSQRayBundle float arrays to torch tensors.

        Sources produce numpy arrays by default.  NumPy 2.0 disallows mixed
        numpy/torch arithmetic, so we promote every field to the current
        backend format at batch start.  Gradient-carrying fields (flux)
        are left untouched if already a Tensor.

        Args:
            rays: Ray bundle from source.generate().

        Returns:
            Same ray bundle with all physics arrays as torch Tensors.
        """
        import torch as _torch  # noqa: PLC0415

        def _to_float(x: object) -> _torch.Tensor:
            if isinstance(x, _torch.Tensor):
                return x
            return be.array(x)

        def _to_bool(x: object) -> _torch.Tensor:
            if isinstance(x, _torch.Tensor) and x.dtype == _torch.bool:
                return x
            arr = to_numpy(x) if isinstance(x, _torch.Tensor) else x
            return _torch.from_numpy(np.asarray(arr, dtype=bool).copy())

        rays.x = _to_float(rays.x)
        rays.y = _to_float(rays.y)
        rays.z = _to_float(rays.z)
        rays.L = _to_float(rays.L)
        rays.M = _to_float(rays.M)
        rays.N = _to_float(rays.N)
        rays.flux = _to_float(rays.flux)
        rays.wavelength = _to_float(rays.wavelength)
        rays.n_current = _to_float(rays.n_current)
        rays.k_current = _to_float(rays.k_current)
        rays.alive = _to_bool(rays.alive)
        # bounce: keep as int32 tensor (used for depth comparisons)
        if not isinstance(rays.bounce, _torch.Tensor):
            rays.bounce = _torch.from_numpy(
                np.asarray(rays.bounce, dtype=np.int32).copy()
            )
        return rays
