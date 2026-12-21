"""Batched nearest-hit intersection for the reference NSQ engines.

Before C2, both reference engines looped over ``scene.surfaces`` in Python on
every bounce, rebuilt each component's transform from its coordinate system,
and evaluated every component against every ray. :class:`SceneIntersector`
replaces that loop:

1. At trace setup it groups the primitives by IR kind (and, within a kind, by
   the variant that changes the code path, e.g. circular vs rectangular
   finite planes), caches each primitive's local-to-global transform, stacks
   the group's parameters into arrays and computes a conservative world-space
   bounding sphere per primitive.
2. On each bounce it culls (ray, primitive) pairs whose ray cannot reach the
   primitive's bounding sphere, evaluates every surviving pair of a group in
   one vectorized call of that kind's intersection routine, and picks each
   ray's nearest hit across all groups at once.

The intersection math is not duplicated. A group is evaluated by an instance
of the geometry's own class whose parameters are per-pair arrays (see
:class:`BatchedKernel.pair_geometry`), so the batched path runs exactly the
code the per-component path runs, elementwise.

Kinds without a batched kernel (meshes, and any kind added later, such as the
sag kinds of C3b) take the per-component fallback path: the component's own
``intersect`` with its cached transform, over every ray, exactly as before.
To give a new kind a batched kernel, subclass :class:`BatchedKernel` and call
:func:`register_batched_kernel`; nothing else changes.

Tie rule: equal distances resolve to the lowest component index, which is
what the sequential loop's strict ``t < t_min`` update did.

Kramer Harrison, 2026
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.backend.utils import to_numpy
from optiland.nonsequential import _tol
from optiland.nonsequential._utils import as_float, is_tensor
from optiland.nonsequential.components.base import BaseComponent, _get_transform
from optiland.nonsequential.components.geometry.analytic.annulus import (
    AnnularPlaneGeometry,
)
from optiland.nonsequential.components.geometry.analytic.conic import (
    ConicGeometry,
    ParaboloidGeometry,
)
from optiland.nonsequential.components.geometry.analytic.frustum import (
    CylindricalFrustumGeometry,
)
from optiland.nonsequential.components.geometry.analytic.plane import (
    FinitePlaneGeometry,
    PlaneGeometry,
)
from optiland.nonsequential.components.geometry.analytic.sphere import (
    SphereGeometry,
)

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence

    from optiland.nonsequential.components.geometry.base import ComponentGeometry
    from optiland.nonsequential.ir.scene_ir import SceneIR
    from optiland.nonsequential.ray_bundle import NSQRayBundle

# Bounding spheres are padded by this relative and absolute margin [mm], far
# above the rounding error of any hit point, so culling never drops a pair
# the exact routine would accept.
_BOUND_PAD_REL = 1e-6
_BOUND_PAD_ABS = 1e-6
# Relative slack on the expanded squared ray-to-centre distance, which
# loses absolute precision as |centre|^2 + |origin|^2 grows.
_DIST2_SLACK = 1e-12
# The exact routine runs in the working dtype, so a hit point it accepts can
# sit this many working-dtype ulps of (|origin| + |centre|) outside the bound.
_DTYPE_ULPS = 64.0


class BatchedKernel(ABC):
    """Evaluates every primitive of one IR kind in one vectorized call.

    A kernel never re-derives intersection math. It builds an instance of
    the geometry's own class whose parameters are arrays with one entry per
    (ray, primitive) pair, so the class's ``ray_intersect`` runs elementwise
    over all pairs at once.
    """

    @abstractmethod
    def group_key(self, geometry: ComponentGeometry) -> Hashable | None:
        """Return the batching group of ``geometry``, or None to fall back.

        Geometries with equal keys run through the same code path and are
        evaluated together. ``None`` sends this primitive to the
        per-component fallback path (an unknown subclass, a degenerate
        shape).

        Args:
            geometry: A primitive's live geometry.

        Returns:
            A hashable group key, or ``None``.
        """

    @abstractmethod
    def stack(self, key: Hashable, geometries: Sequence[Any]) -> dict[str, Any]:
        """Stack the group's parameters into backend arrays of shape (K,).

        Args:
            key: The group key.
            geometries: The group's geometries, in component order.

        Returns:
            Parameter name to array. Torch parameters stay attached.
        """

    @abstractmethod
    def local_bound(self, geometry: Any) -> tuple[np.ndarray, float] | None:
        """Conservative bounding sphere of every accepted hit, local frame.

        Args:
            geometry: One geometry of the group.

        Returns:
            ``(centre, radius)`` with centre shape (3,), or ``None`` when
            the primitive is unbounded (it is then tested against every ray).
        """

    @abstractmethod
    def pair_geometry(self, key: Hashable, params: dict[str, Any]) -> ComponentGeometry:
        """Build a geometry whose parameters are per-pair arrays.

        Args:
            key: The group key.
            params: :meth:`stack` output gathered to one entry per pair.

        Returns:
            A geometry instance of the group's class.
        """


_BATCHED_KERNELS: dict[str, BatchedKernel] = {}


def register_batched_kernel(kind: str, kernel: BatchedKernel) -> None:
    """Register (or replace) the batched kernel for an IR primitive kind.

    Kinds with no registered kernel use the per-component fallback path.

    Args:
        kind: A :data:`~optiland.nonsequential.ir.scene_ir.PrimitiveKind`.
        kernel: The kernel.
    """
    _BATCHED_KERNELS[kind] = kernel


def batched_kernel(kind: str) -> BatchedKernel | None:
    """Return the batched kernel for ``kind``, or None (fallback path).

    Args:
        kind: An IR primitive kind.

    Returns:
        The registered kernel, or ``None``.
    """
    return _BATCHED_KERNELS.get(kind)


def _stack_values(values: Sequence[Any]) -> Any:
    """Stack scalar parameters (floats or 0-d tensors) to a (K,) array."""
    return be.array(list(values))


def _bare(cls: type) -> Any:
    """An instance of ``cls`` without running ``__init__``."""
    return cls.__new__(cls)


class _PairConic(ConicGeometry):
    """ConicGeometry with a per-pair curvature array."""

    def _curvature(self) -> Any:
        return self._c


class _PairFrustum(CylindricalFrustumGeometry):
    """CylindricalFrustumGeometry over non-degenerate per-pair parameters."""

    @staticmethod
    def _is_degenerate(h: Any) -> bool:
        return False


class _ConicKernel(BatchedKernel):
    """``conic`` primitives (ConicGeometry, ParaboloidGeometry)."""

    def group_key(self, geometry: ComponentGeometry) -> Hashable | None:
        if type(geometry) in (ConicGeometry, ParaboloidGeometry):
            return "conic"
        return None

    def stack(self, key: Hashable, geometries: Sequence[Any]) -> dict[str, Any]:
        return {
            "c": _stack_values([g._curvature() for g in geometries]),
            "conic": _stack_values([g.conic for g in geometries]),
            "aperture_radius": _stack_values([g.aperture_radius for g in geometries]),
        }

    def local_bound(self, geometry: Any) -> tuple[np.ndarray, float] | None:
        # On the sag sheet, z * (1 + S) = c r^2 with S >= 0, so every hit has
        # r <= aperture and z between 0 and c * aperture^2.
        c = as_float(geometry._curvature())
        ap = as_float(geometry.aperture_radius)
        h = c * ap * ap
        if not (np.isfinite(h) and np.isfinite(ap)):
            return None
        return np.array([0.0, 0.0, 0.5 * h]), float(np.hypot(ap, 0.5 * h))

    def pair_geometry(self, key: Hashable, params: dict[str, Any]) -> ComponentGeometry:
        geom = _bare(_PairConic)
        geom._c = params["c"]
        geom.radius = None
        geom.conic = params["conic"]
        geom.aperture_radius = params["aperture_radius"]
        return geom


class _PlaneKernel(BatchedKernel):
    """``plane`` primitives: infinite, circular and rectangular planes."""

    def group_key(self, geometry: ComponentGeometry) -> Hashable | None:
        if type(geometry) is PlaneGeometry:
            return "infinite"
        if type(geometry) is FinitePlaneGeometry:
            return "rect" if geometry.aperture_radius is None else "circ"
        return None

    def stack(self, key: Hashable, geometries: Sequence[Any]) -> dict[str, Any]:
        if key == "infinite":
            return {}
        if key == "circ":
            return {
                "aperture_radius": _stack_values(
                    [g.aperture_radius for g in geometries]
                )
            }
        return {
            "width": _stack_values([g.width for g in geometries]),
            "height": _stack_values([g.height for g in geometries]),
        }

    def local_bound(self, geometry: Any) -> tuple[np.ndarray, float] | None:
        if type(geometry) is PlaneGeometry:
            return None
        if geometry.aperture_radius is not None:
            radius = as_float(geometry.aperture_radius)
        else:
            radius = float(
                np.hypot(as_float(geometry.width), as_float(geometry.height)) / 2.0
            )
        return np.zeros(3), radius

    def pair_geometry(self, key: Hashable, params: dict[str, Any]) -> ComponentGeometry:
        if key == "infinite":
            return PlaneGeometry()
        geom = _bare(FinitePlaneGeometry)
        geom.aperture_radius = params.get("aperture_radius")
        geom.width = params.get("width")
        geom.height = params.get("height")
        return geom


class _SphereKernel(BatchedKernel):
    """``sphere`` primitives, with or without a transverse aperture."""

    def group_key(self, geometry: ComponentGeometry) -> Hashable | None:
        if type(geometry) is not SphereGeometry:
            return None
        return "full" if geometry.aperture_radius is None else "aperture"

    def stack(self, key: Hashable, geometries: Sequence[Any]) -> dict[str, Any]:
        params = {"radius": _stack_values([g.radius for g in geometries])}
        if key == "aperture":
            params["aperture_radius"] = _stack_values(
                [g.aperture_radius for g in geometries]
            )
        return params

    def local_bound(self, geometry: Any) -> tuple[np.ndarray, float] | None:
        return np.zeros(3), abs(as_float(geometry.radius))

    def pair_geometry(self, key: Hashable, params: dict[str, Any]) -> ComponentGeometry:
        geom = _bare(SphereGeometry)
        geom.radius = params["radius"]
        geom.aperture_radius = params.get("aperture_radius")
        return geom


class _AnnulusKernel(BatchedKernel):
    """``annulus`` primitives."""

    _NAMES = ("inner_radius", "outer_radius", "z_offset")

    def group_key(self, geometry: ComponentGeometry) -> Hashable | None:
        return "annulus" if type(geometry) is AnnularPlaneGeometry else None

    def stack(self, key: Hashable, geometries: Sequence[Any]) -> dict[str, Any]:
        return {
            n: _stack_values([getattr(g, n) for g in geometries]) for n in self._NAMES
        }

    def local_bound(self, geometry: Any) -> tuple[np.ndarray, float] | None:
        z = as_float(geometry.z_offset)
        return np.array([0.0, 0.0, z]), abs(as_float(geometry.outer_radius))

    def pair_geometry(self, key: Hashable, params: dict[str, Any]) -> ComponentGeometry:
        geom = _bare(AnnularPlaneGeometry)
        for name in self._NAMES:
            setattr(geom, name, params[name])
        return geom


class _FrustumKernel(BatchedKernel):
    """``frustum`` primitives with a non-zero axial height."""

    _NAMES = ("r_front", "r_back", "z_front", "z_back")

    def group_key(self, geometry: ComponentGeometry) -> Hashable | None:
        if type(geometry) is not CylindricalFrustumGeometry:
            return None
        h = geometry.z_back - geometry.z_front
        return None if geometry._is_degenerate(h) else "frustum"

    def stack(self, key: Hashable, geometries: Sequence[Any]) -> dict[str, Any]:
        return {
            n: _stack_values([getattr(g, n) for g in geometries]) for n in self._NAMES
        }

    def local_bound(self, geometry: Any) -> tuple[np.ndarray, float] | None:
        r_front, r_back, z_front, z_back = (
            as_float(getattr(geometry, n)) for n in self._NAMES
        )
        half = 0.5 * abs(z_back - z_front)
        r_max = max(abs(r_front), abs(r_back))
        centre = np.array([0.0, 0.0, 0.5 * (z_front + z_back)])
        return centre, float(np.hypot(r_max, half))

    def pair_geometry(self, key: Hashable, params: dict[str, Any]) -> ComponentGeometry:
        geom = _bare(_PairFrustum)
        for name in self._NAMES:
            setattr(geom, name, params[name])
        return geom


register_batched_kernel("conic", _ConicKernel())
register_batched_kernel("plane", _PlaneKernel())
register_batched_kernel("sphere", _SphereKernel())
register_batched_kernel("annulus", _AnnulusKernel())
register_batched_kernel("frustum", _FrustumKernel())


# Above this many (component x ray) cells the nearest-hit reduction sorts the
# hit pairs instead of filling a dense (components, rays) table.
_DENSE_REDUCE_LIMIT = 1 << 22
# A group whose bound test keeps at least this fraction of its pairs skips the
# test on the next few bounces and evaluates every pair.
_DENSE_FRACTION = 0.75
_DENSE_SKIP_BOUNCES = 4
# A dense group (no pair culled) of at most this many primitives runs each
# primitive with its own scalar parameters, which is faster than the
# per-pair parameter arrays when nothing is culled.
_SCALAR_DENSE_MAX = 4


def _take(arr: Any, idx: np.ndarray) -> Any:
    """Gather ``arr[idx]`` along axis 0 with a NumPy integer index."""
    if is_tensor(arr):
        import torch  # noqa: PLC0415

        return arr[torch.as_tensor(idx, device=arr.device)]
    return arr[idx]


def _tile(arr: Any, k: int) -> Any:
    """Stack ``k`` copies of ``arr`` along axis 0."""
    if k == 1:
        return arr
    if is_tensor(arr):
        return arr.repeat(k, *([1] * (arr.dim() - 1)))
    return np.tile(arr, (k,) + (1,) * (arr.ndim - 1))


def _repeat(arr: Any, count: int) -> Any:
    """Repeat each entry of ``arr`` ``count`` times along axis 0."""
    if is_tensor(arr):
        import torch  # noqa: PLC0415

        return torch.repeat_interleave(arr, count, dim=0)
    return np.repeat(arr, count, axis=0)


def _rotate(vectors: Any, rot: Any, transpose: bool) -> Any:
    """Per-pair ``v @ R`` (or ``v @ R.T``) for vectors (M, 3), R (M, 3, 3)."""
    if transpose:
        return (vectors[:, None, :] * rot).sum(axis=2)
    return (vectors[:, :, None] * rot).sum(axis=1)


class _RayFrame:
    """Per-bounce ray data shared by every group.

    Attributes:
        n: Rays in the bundle.
        pos_be: Global origins, (N, 3) backend array.
        dirs_be: Global directions, (N, 3) backend array.
        eps: Per-ray accept threshold, (N,) backend array.
        alive_idx: Bundle rows of the alive rays.
        all_alive: True when every row is alive.
        pos: Alive origins, (Na, 3) NumPy float64.
        dirs: Alive directions, (Na, 3) NumPy float64.
        ulp: Machine epsilon of the working dtype.
    """

    def __init__(self, rays: NSQRayBundle) -> None:
        self.n = rays.num_rays
        self.pos_be = be.stack([rays.x, rays.y, rays.z], axis=1)
        self.dirs_be = be.stack([rays.L, rays.M, rays.N], axis=1)
        # Same per-ray threshold BaseComponent.intersect derives.
        abs_g = be.abs(self.pos_be)
        eps = _tol.accept_t_min(
            be.maximum(be.maximum(abs_g[:, 0], abs_g[:, 1]), abs_g[:, 2])
        )
        if np.ndim(eps) == 0:  # a scalar threshold applies to every ray
            eps = be.ones(self.n) * eps
        self.eps = eps
        alive = np.asarray(to_numpy(rays.alive), dtype=bool)
        self.alive_idx = np.flatnonzero(alive)
        self.all_alive = self.alive_idx.size == self.n
        pos_host = to_numpy(self.pos_be)
        self.ulp = float(np.finfo(pos_host.dtype).eps)
        self.pos = np.asarray(pos_host, dtype=np.float64)
        self.dirs = np.asarray(to_numpy(self.dirs_be), dtype=np.float64)
        if not self.all_alive:
            self.pos = self.pos[self.alive_idx]
            self.dirs = self.dirs[self.alive_idx]
        self._augmented: tuple[float, np.ndarray, np.ndarray] | None = None

    def alive_rows(self, arr: Any) -> Any:
        """``arr`` restricted to the alive rows (no copy when all are alive)."""
        return arr if self.all_alive else _take(arr, self.alive_idx)

    def augmented(self, h_scale: float) -> tuple[np.ndarray, np.ndarray]:
        """Alive rays with a per-ray column appended, for the bound test.

        Args:
            h_scale: Factor on ``|p|^2`` in the origin column.

        Returns:
            ``([p, h_scale |p|^2], [d, p.d] / |d|)``, shapes (Na, 4).
        """
        if self._augmented is None or self._augmented[0] != h_scale:
            pp = (self.pos * self.pos).sum(axis=1)
            pd = (self.pos * self.dirs).sum(axis=1)
            inv_d = 1.0 / np.sqrt((self.dirs * self.dirs).sum(axis=1))
            pos_h = np.column_stack([self.pos, h_scale * pp])
            dirs_pd = np.column_stack([self.dirs, pd]) * inv_d[:, None]
            self._augmented = (h_scale, pos_h, dirs_pd)
        return self._augmented[1], self._augmented[2]


class _Group:
    """One batched group: primitives of one kind and variant."""

    def __init__(
        self,
        kernel: BatchedKernel,
        key: Hashable,
        prim_ids: list[int],
        geometries: list[Any],
        transforms: list[tuple[np.ndarray, np.ndarray]],
    ) -> None:
        self.kernel = kernel
        self.key = key
        self.prim_ids = np.asarray(prim_ids, dtype=np.int64)
        self.geometries = list(geometries)
        self.single = len(prim_ids) == 1
        # A one-primitive group runs the live geometry itself, so it needs
        # no stacked parameters.
        self.params = {} if self.single else kernel.stack(key, geometries)
        trans = np.stack([t for t, _ in transforms]).astype(np.float64)
        rot = np.stack([r for _, r in transforms]).astype(np.float64)
        self.identity = bool(np.all(rot == np.eye(3)))
        self.trans_be = be.array(trans)
        self.rot_be = None if self.identity else be.array(rot)
        # Per-primitive transforms for the one-primitive-at-a-time path.
        self.trans_each = [be.array(t) for t in trans]
        self.rot_each = [None if np.all(r == np.eye(3)) else be.array(r) for r in rot]

        centres = np.zeros((len(prim_ids), 3))
        radii = np.full(len(prim_ids), np.inf)
        for j, geometry in enumerate(geometries):
            bound = kernel.local_bound(geometry)
            if bound is None:
                continue
            centre_l, radius = bound
            centres[j] = rot[j] @ centre_l + trans[j]
            radii[j] = radius * (1.0 + _BOUND_PAD_REL) + _BOUND_PAD_ABS
        self.unbounded = bool(np.all(np.isinf(radii)))
        self.centres = centres
        self.radius = radii
        self.centre_norm2 = (centres * centres).sum(axis=1)
        self.centre_norm = np.sqrt(self.centre_norm2)
        # Bounces left on which the bound test is skipped (see candidates).
        self._skip_cull = 0

    def candidates(self, frame: _RayFrame) -> tuple[np.ndarray, np.ndarray] | None:
        """(ray, primitive) pairs whose ray can reach the bounding sphere.

        Culling only skips work: any superset of the true candidates gives
        the same result. When nearly every pair survived the test on the
        previous bounce, the test is skipped for a few bounces and every
        pair is evaluated.

        Args:
            frame: This bounce's ray data.

        Returns:
            ``(rows, local)``: bundle row and group-local primitive index of
            each candidate pair, ray-major. ``None`` means every alive ray is
            a candidate for every primitive (the dense, primitive-major
            layout :meth:`intersect` builds without a gather).
        """
        k = len(self.prim_ids)
        if self.unbounded:
            return None
        if self._skip_cull > 0:
            self._skip_cull -= 1
            return None
        # A ray (origin p, direction d) can reach the sphere (centre c,
        # radius r) iff its distance to c past the origin is at most r:
        #   |w|^2 - max(w.d, 0)^2 / |d|^2 <= r'^2,   w = c - p,
        # where r' = r + s (|p| + |c|) covers the working-dtype rounding of
        # the hit point and a relative slack covers the cancellation in the
        # expansion |w|^2 = |c|^2 - 2 p.c + |p|^2. Bounding the cross term,
        # (a + s|p|)^2 <= (1 + s) a^2 + (s + s^2) |p|^2 with a = r + s|c|,
        # makes the threshold a per-primitive plus a per-ray term, so the
        # (Na, K) work is two small matrix products and a few passes.
        # The per-ray terms ride along as an extra column of each product.
        s_pad = _DTYPE_ULPS * frame.ulp
        a = self.radius + s_pad * self.centre_norm
        g = self.centre_norm2 * (1.0 - _DIST2_SLACK) - (1.0 + s_pad) * a * a
        pos_h, dirs_pd = frame.augmented(1.0 - s_pad - s_pad * s_pad - _DIST2_SLACK)
        lhs = pos_h @ np.vstack([2.0 * self.centres.T, -np.ones((1, k))])
        wd = dirs_pd @ np.vstack([self.centres.T, -np.ones((1, k))])
        np.maximum(wd, 0.0, out=wd)
        wd *= wd
        lhs += wd
        inside = lhs >= g[None, :]
        flat = np.flatnonzero(inside)  # far cheaper than 2-D np.nonzero
        if flat.size >= _DENSE_FRACTION * inside.size:
            self._skip_cull = _DENSE_SKIP_BOUNCES
            return None
        ray_j, local = np.divmod(flat, k)
        return frame.alive_idx[ray_j], local

    def evaluate(self, frame: _RayFrame, hits: _Hits) -> None:
        """Intersect this bounce's rays with the group and record the hits.

        Args:
            frame: This bounce's ray data.
            hits: Collector for the hit pairs.
        """
        pairs = self.candidates(frame)
        k = len(self.prim_ids)
        if pairs is not None and pairs[0].size == 0:
            return
        if pairs is None and k <= _SCALAR_DENSE_MAX:
            rows = None if frame.all_alive else frame.alive_idx
            pos = frame.alive_rows(frame.pos_be)
            dirs = frame.alive_rows(frame.dirs_be)
            eps = frame.alive_rows(frame.eps)
            for j in range(k):
                out = self._evaluate_one(j, pos, dirs, eps)
                hits.add(rows, int(self.prim_ids[j]), out)
            return
        if pairs is not None and self.single:
            rows = pairs[0]
            pos = _take(frame.pos_be, rows)
            dirs = _take(frame.dirs_be, rows)
            out = self._evaluate_one(0, pos, dirs, _take(frame.eps, rows))
            hits.add(rows, int(self.prim_ids[0]), out)
            return
        out = self._evaluate_pairs(frame, pairs)
        if pairs is None:
            rows = _tile(frame.alive_idx, k)
            hits.add(rows, np.repeat(self.prim_ids, frame.alive_idx.size), out)
        else:
            hits.add(pairs[0], self.prim_ids[pairs[1]], out)

    def _evaluate_one(
        self, j: int, pos: Any, dirs: Any, eps: Any
    ) -> tuple[Any, Any, Any, Any]:
        """Run primitive ``j``'s live geometry on the given rays.

        Mirrors :meth:`BaseComponent._intersect_with_transform` step for step
        (the rays given are alive).

        Args:
            j: Group-local primitive index.
            pos: Global ray origins, shape (M, 3).
            dirs: Global ray directions, shape (M, 3).
            eps: Per-ray accept threshold, shape (M,).

        Returns:
            ``(t, normals, hit, n_geom)`` per ray, global frame.
        """
        rot = self.rot_each[j]
        offset = pos - self.trans_each[j]
        pos_l = offset if rot is None else offset @ rot
        dirs_l = dirs if rot is None else dirs @ rot
        out = self.geometries[j].ray_intersect(pos_l, dirs_l, eps=eps)
        t_hit, normals, hit, n_geom = _accept(out, eps)
        if rot is not None:
            normals = normals @ rot.T
            n_geom = n_geom @ rot.T
        return t_hit, normals, hit, n_geom

    def _evaluate_pairs(
        self,
        frame: _RayFrame,
        pairs: tuple[np.ndarray, np.ndarray] | None,
    ) -> tuple[Any, Any, Any, Any]:
        """Evaluate all of the group's pairs in one call of its kind.

        Args:
            frame: This bounce's ray data.
            pairs: :meth:`candidates` output; None for every alive ray
                against every primitive, primitive-major.

        Returns:
            ``(t, normals, hit, n_geom)`` per pair, global frame.
        """
        k = len(self.prim_ids)
        na = frame.alive_idx.size
        if pairs is None:
            local = None
            pos = _tile(frame.alive_rows(frame.pos_be), k)
            dirs = _tile(frame.alive_rows(frame.dirs_be), k)
            eps = _tile(frame.alive_rows(frame.eps), k)
        else:
            rows, local = pairs
            pos = _take(frame.pos_be, rows)
            dirs = _take(frame.dirs_be, rows)
            eps = _take(frame.eps, rows)

        def gather(v: Any) -> Any:
            return _repeat(v, na) if local is None else _take(v, local)

        params = {name: gather(v) for name, v in self.params.items()}
        geometry = self.kernel.pair_geometry(self.key, params)
        rot = None if self.identity else gather(self.rot_be)
        offset = pos - gather(self.trans_be)
        pos_l = offset if rot is None else _rotate(offset, rot, transpose=False)
        dirs_l = dirs if rot is None else _rotate(dirs, rot, transpose=False)
        out = geometry.ray_intersect(pos_l, dirs_l, eps=eps)
        t_hit, normals, hit, n_geom = _accept(out, eps)
        if rot is not None:
            normals = _rotate(normals, rot, transpose=True)
            n_geom = _rotate(n_geom, rot, transpose=True)
        return t_hit, normals, hit, n_geom


def _accept(out: tuple, eps: Any) -> tuple[Any, Any, Any, Any]:
    """Apply the self-intersection guard of ``BaseComponent.intersect``."""
    t_hit, normals, hit, n_geom = out
    inf_like = be.ones_like(t_hit) * be.inf
    t_hit = be.where(t_hit > eps, t_hit, inf_like)
    hit = hit & (t_hit > eps)
    return t_hit, normals, hit, n_geom


class _Hits:
    """Hit pairs collected over all groups and fallback components.

    A routine's output is either *full-row* (one entry per bundle row, in row
    order, from one component) or a list of (row, component) *pairs*.
    """

    def __init__(self, n: int) -> None:
        self.n = n
        self.size = 0
        # Full-row parts: (component, distance with misses at inf, offset).
        self.full: list[tuple[int, np.ndarray, int]] = []
        # Pair parts, hits only.
        self.rows: list[np.ndarray] = []
        self.comps: list[np.ndarray] = []
        self.t_host: list[np.ndarray] = []
        self.src: list[np.ndarray] = []
        self.t: list[Any] = []
        self.normals: list[Any] = []
        self.n_geom: list[Any] = []

    def add(self, rows: np.ndarray | None, comps: Any, out: tuple) -> None:
        """Record one routine's output.

        Args:
            rows: Bundle row of each output entry, or None for a full-row
                output (one entry per bundle row).
            comps: Component index of each entry (array), or one int for
                all of them.
            out: ``(t, normals, hit, n_geom)``.
        """
        t_hit, normals, hit, n_geom = out
        t_np = np.asarray(to_numpy(t_hit), dtype=np.float64)
        keep = np.asarray(to_numpy(hit), dtype=bool) & (t_np < np.inf)
        if rows is None:
            if keep.any():
                self.full.append((int(comps), np.where(keep, t_np, np.inf), self.size))
        else:
            idx = np.flatnonzero(keep)
            if idx.size:
                self.rows.append(rows[idx])
                self.comps.append(
                    np.full(idx.size, comps, dtype=np.int64)
                    if np.isscalar(comps)
                    else comps[idx]
                )
                self.t_host.append(t_np[idx])
                self.src.append(idx + self.size)
        self.t.append(t_hit)
        self.normals.append(normals)
        self.n_geom.append(n_geom)
        self.size += t_np.size

    def _pairs(self) -> tuple[np.ndarray, ...]:
        """All hits as flat (rows, comps, t, src) arrays."""
        rows, comps, t_np, src = (
            list(self.rows),
            list(self.comps),
            list(self.t_host),
            list(self.src),
        )
        cols = np.arange(self.n)
        for comp, t_full, offset in self.full:
            idx = np.flatnonzero(t_full < np.inf)
            rows.append(cols[idx])
            comps.append(np.full(idx.size, comp, dtype=np.int64))
            t_np.append(t_full[idx])
            src.append(idx + offset)
        return tuple(np.concatenate(v) for v in (rows, comps, t_np, src))

    def _reduce_sorted(self, comp_idx: np.ndarray, slot: np.ndarray) -> None:
        """Nearest hit per row by sorting all hits; for large scenes."""
        rows, comps, t_np, src = self._pairs()
        order = np.lexsort((comps, t_np, rows))
        sorted_rows = rows[order]
        first = np.ones(order.size, dtype=bool)
        first[1:] = sorted_rows[1:] != sorted_rows[:-1]
        win = order[first]
        comp_idx[rows[win]] = comps[win]
        slot[rows[win]] = src[win]

    def _reduce_dense(
        self, num_components: int, comp_idx: np.ndarray, slot: np.ndarray
    ) -> None:
        """Nearest hit per row through a (components, rows) distance table."""
        n = self.n
        table = np.full((num_components, n), np.inf)
        offset = np.full(num_components, -1, dtype=np.int64)
        for comp, t_full, start in self.full:
            table[comp] = t_full
            offset[comp] = start
        src_table = None
        if self.rows:
            rows = np.concatenate(self.rows)
            comps = np.concatenate(self.comps)
            table[comps, rows] = np.concatenate(self.t_host)
            src_table = np.zeros((num_components, n), dtype=np.int64)
            src_table[comps, rows] = np.concatenate(self.src)
        # Strict "<" from the lowest index keeps the first minimum, which is
        # the sequential loop's tie rule.
        best = np.zeros(n, dtype=np.int64)
        best_t = table[0].copy()
        for comp in range(1, num_components):
            better = table[comp] < best_t
            best[better] = comp
            np.minimum(best_t, table[comp], out=best_t)
        won = np.flatnonzero(best_t < np.inf)
        comp_won = best[won]
        comp_idx[won] = comp_won
        from_full = offset[comp_won] >= 0
        slot_won = offset[comp_won] + won
        if src_table is not None:
            slot_won = np.where(from_full, slot_won, src_table[comp_won, won])
        slot[won] = slot_won

    def nearest(self, num_components: int) -> tuple[Any, Any, np.ndarray, Any]:
        """Reduce all hits to each ray's nearest hit.

        Ties go to the lowest component index.

        Args:
            num_components: Total components in the scene.

        Returns:
            ``(t_min, hit_normals, component_indices, hit_n_geom)``.
        """
        n = self.n
        comp_idx = np.full(n, -1, dtype=np.int32)
        if not self.rows and not self.full:
            return be.ones(n) * be.inf, be.zeros((n, 3)), comp_idx, be.zeros((n, 3))
        slot = np.full(n, self.size, dtype=np.int64)
        if num_components * n <= _DENSE_REDUCE_LIMIT:
            self._reduce_dense(num_components, comp_idx, slot)
        else:
            self._reduce_sorted(comp_idx, slot)

        # Gather the winners into (N,) arrays through the slot map, whose
        # extra last entry holds the miss values (inf, zero normals).
        t_all = be.concatenate([*self.t, be.ones(1) * be.inf])
        n_all = be.concatenate([*self.normals, be.zeros((1, 3))], axis=0)
        ng_all = be.concatenate([*self.n_geom, be.zeros((1, 3))], axis=0)
        return _take(t_all, slot), _take(n_all, slot), comp_idx, _take(ng_all, slot)


class SceneIntersector:
    """Per-trace nearest-hit intersection over all scene components.

    Built once per trace (transforms and parameters do not change during a
    trace). See the module docstring for the algorithm.

    Attributes:
        components: The scene's components, in IR primitive order.
    """

    def __init__(
        self,
        components: Sequence[BaseComponent],
        kinds: Sequence[str | None],
        transforms: Sequence[tuple[np.ndarray, np.ndarray]],
    ) -> None:
        """Group the primitives and cache their transforms and parameters.

        Args:
            components: The scene's components.
            kinds: IR primitive kind of each component (``None`` forces the
                fallback path).
            transforms: Cached ``(translation, rotation)`` local-to-global
                transform of each component.
        """
        self.components = list(components)
        self._transforms = list(transforms)
        members: dict[tuple[str, Hashable], list[int]] = {}
        self._fallback: list[int] = []
        for i, comp in enumerate(self.components):
            kernel = batched_kernel(kinds[i]) if kinds[i] is not None else None
            key = None
            if kernel is not None and type(comp).intersect is BaseComponent.intersect:
                key = kernel.group_key(comp.geometry)
            if key is None:
                self._fallback.append(i)
            else:
                members.setdefault((kinds[i], key), []).append(i)
        self._groups = [
            _Group(
                batched_kernel(kind),
                key,
                ids,
                [self.components[i].geometry for i in ids],
                [self._transforms[i] for i in ids],
            )
            for (kind, key), ids in members.items()
        ]

    @property
    def fallback_indices(self) -> list[int]:
        """Component indices traced on the per-component fallback path."""
        return list(self._fallback)

    @classmethod
    def from_ir(
        cls, ir: SceneIR, components: Sequence[BaseComponent]
    ) -> SceneIntersector:
        """Build from a lowered scene: kinds and transforms come from the IR.

        Args:
            ir: The scene IR (``ir.primitives[i]`` lowered from
                ``components[i]``).
            components: ``scene.surfaces``.

        Returns:
            The intersector.
        """
        kinds = [p.kind for p in ir.primitives]
        transforms = [
            (np.asarray(p.to_world[:3, 3]), np.asarray(p.to_world[:3, :3]))
            for p in ir.primitives
        ]
        return cls(components, kinds, transforms)

    @classmethod
    def from_components(cls, components: Sequence[BaseComponent]) -> SceneIntersector:
        """Build directly from live components (no IR at hand).

        Args:
            components: Scene components.

        Returns:
            The intersector.
        """
        from optiland.nonsequential.ir.lower import _lower_geometry  # noqa: PLC0415

        kinds: list[str | None] = []
        for comp in components:
            try:
                kinds.append(_lower_geometry(comp.geometry)[0])
            except TypeError:
                kinds.append(None)
        transforms = [_get_transform(comp.cs) for comp in components]
        return cls(components, kinds, transforms)

    def intersect(self, rays: NSQRayBundle) -> tuple[Any, Any, np.ndarray, Any]:
        """Find each ray's nearest component hit.

        Args:
            rays: Current ray bundle.

        Returns:
            ``(t_min, hit_normals, component_indices, hit_n_geom)``, as the
            backends' ``intersect_scene`` returns them: ``t_min`` (N,) with
            ``inf`` for a miss, normals (N, 3) with zeros for a miss, NumPy
            int32 indices with -1 for a miss. Distances and normals stay
            attached to the autograd graph under Torch.
        """
        frame = _RayFrame(rays)
        hits = _Hits(frame.n)
        if frame.alive_idx.size:
            for group in self._groups:
                group.evaluate(frame, hits)

        for i in self._fallback:
            comp = self.components[i]
            if type(comp).intersect is BaseComponent.intersect:
                out = comp._intersect_with_transform(rays, *self._transforms[i])
            else:
                out = comp.intersect(rays)
            hits.add(None, i, out)

        return hits.nearest(len(self.components))
