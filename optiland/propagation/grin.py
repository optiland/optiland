"""Gradient-index (GRIN) propagation model.

Traces real rays through a medium whose refractive index varies with position.
The ray equation is integrated with a fixed-step fourth-order Runge-Kutta
scheme in Sharma's form (A. Sharma, D. V. Kumar and A. K. Ghatak, "Tracing rays
through graded-index media: a new method," Appl. Opt. 21, 984-987, 1982).

Jie Cai (zhazhajust), 2025
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import optiland.backend as be
from optiland.geometries.base import _aperture_aware_distance
from optiland.propagation.base import BasePropagationModel

if TYPE_CHECKING:
    from optiland._types import BEArray, ScalarOrArray
    from optiland.materials.base import BaseMaterial
    from optiland.rays.real_rays import RealRays
    from optiland.surfaces.standard_surface import Surface

_Vector = tuple["BEArray", "BEArray", "BEArray"]
_State = tuple["BEArray", "BEArray", "BEArray", "BEArray", "BEArray", "BEArray"]

# Newton iterations for the length of the last step. The straight-line guess is
# off by O(h²) and each iteration squares the error, so three reach round-off.
_LANDING_ITERATIONS = 3


class SupportsIndexGradient(Protocol):
    """A medium that can be traced by :class:`GRINPropagation`."""

    def index_and_gradient(
        self, x: BEArray, y: BEArray, z: BEArray, wavelength: ScalarOrArray
    ) -> tuple[BEArray, BEArray, BEArray, BEArray]:
        """Returns ``n`` and ``dn/dx``, ``dn/dy``, ``dn/dz`` in the medium frame."""


class GRINPropagation(BasePropagationModel):
    """Propagates rays through a gradient-index medium.

    The medium is the ``material_post`` of the surface where it starts, and its
    coordinates are that surface's local frame. Rays are integrated in steps of
    about ``step_size`` along the path until they cross the next surface, and
    a shortened last step lands them on it. This model accumulates the optical
    path itself and evaluates the index at each ray hit for refraction.

    Rays that do not reach the next surface within ``max_steps`` steps, or that
    leave the region where the index is valid, are vignetted.

    Args:
        step_size: Approximate geometric step length in mm.
        max_steps: Maximum number of integration steps per medium.
    """

    def __init__(self, step_size: float = 0.1, max_steps: int = 10_000):
        if step_size <= 0:
            raise ValueError("step_size must be positive.")
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        self.step_size = float(step_size)
        self.max_steps = int(max_steps)

    def propagate(self, rays: RealRays, t: float) -> None:
        """Raises NotImplementedError: GRIN propagation needs the next surface.

        Args:
            rays: The rays object to be propagated.
            t: The distance to propagate.
        """
        raise NotImplementedError(
            "GRIN propagation runs between two surfaces; a fixed distance is "
            "not supported. Use the medium between surfaces of an optic."
        )

    def paraxial_transfer(
        self, y: BEArray, u: BEArray, t: BEArray
    ) -> tuple[BEArray, BEArray]:
        """Raises NotImplementedError: paraxial GRIN tracing is not supported.

        Args:
            y: Ray heights.
            u: Ray slopes.
            t: The axial distance.
        """
        raise NotImplementedError(
            "Paraxial tracing through a GRIN medium is not supported. Place the "
            "aperture stop at or before the GRIN medium and use real-ray analyses."
        )

    def propagate_to_surface(self, rays: RealRays, surface: Surface) -> None:
        """Integrates rays through the medium onto ``surface``.

        Args:
            rays: The rays, in the local frame of ``surface``. Modified
                in-place.
            surface: The surface at the end of the medium.
        """
        self._trace(rays, surface, record=False)

    def boundary_index(
        self, rays: RealRays, surface: Surface, entrance: Surface
    ) -> BEArray:
        """Returns the medium index at the ray hits on ``surface``.

        Args:
            rays: The rays, in the local frame of ``surface``.
            surface: The surface the rays are on.
            entrance: The surface where the medium starts.

        Returns:
            The refractive index for each ray.
        """
        medium = _medium(entrance)
        to_medium = _frame_map(surface, entrance)
        x, y, z = _transform(to_medium, rays.x, rays.y, rays.z)
        return medium.index_and_gradient(x, y, z, rays.w)[0]

    def display_path(self, rays: RealRays, surface: Surface) -> BEArray:
        """Returns global points along the ray paths through the medium.

        Only the given rays are integrated; analysis traces never store paths.

        Args:
            rays: The rays leaving the previous surface, in global coordinates.
                Not modified.
            surface: The surface at the end of the medium.

        Returns:
            Points of shape ``(num_samples, num_rays, 3)``, NaN after a ray
            reaches ``surface`` or is vignetted.
        """
        from optiland.rays.real_rays import RealRays

        rays = RealRays(rays.x, rays.y, rays.z, rays.L, rays.M, rays.N, rays.i, rays.w)
        surface.geometry.localize(rays)
        samples = self._trace(rays, surface, record=True)
        x, y, z = (be.stack(component) for component in zip(*samples, strict=True))
        shape = x.shape
        flat = [be.ravel(c) for c in (x, y, z)]
        zero, one = be.zeros_like(flat[0]), be.ones_like(flat[0])
        points = RealRays(*flat, zero, zero, one, one, one)
        surface.geometry.globalize(points)
        return be.stack(
            [be.reshape(c, shape) for c in (points.x, points.y, points.z)], axis=-1
        )

    def _trace(
        self, rays: RealRays, surface: Surface, record: bool
    ) -> list[_Vector] | None:
        """Integrates rays onto ``surface``; optionally returns sampled points."""
        entrance = _entrance(surface)
        medium = _medium(entrance)
        to_surface = _frame_map(entrance, surface)
        to_medium = _frame_map(surface, entrance)

        x, y, z = _transform(to_medium, rays.x, rays.y, rays.z)
        L, M, N = _rotate(to_medium[0], rays.L, rays.M, rays.N)
        n = medium.index_and_gradient(x, y, z, rays.w)[0]
        state = (x, y, z, n * L, n * M, n * N)
        step = self.step_size / n
        opl = be.zeros_like(x)

        def residual(s: _State) -> BEArray:
            xs, ys, zs = _transform(to_surface, s[0], s[1], s[2])
            return zs - surface.geometry.sag(xs, ys)

        active = be.isfinite(n) & (n > 0)
        lost = ~active
        f_prev = residual(state)
        samples = [_transform(to_surface, *state[:3])] if record else None
        for _ in range(self.max_steps):
            if not be.any(active):
                break
            new_state, d_opl = _rk4_step(medium, state, step, rays.w)
            f_new = residual(new_state)
            valid = be.isfinite(f_new) & be.isfinite(d_opl)
            crossed = active & valid & (f_prev * f_new <= 0)
            lost = lost | (active & ~valid)
            advance = active & valid & ~crossed
            state = tuple(
                be.where(advance, new, old)
                for new, old in zip(new_state, state, strict=True)
            )
            opl = be.where(advance, opl + d_opl, opl)
            f_prev = be.where(advance, f_new, f_prev)
            active = advance
            if record:
                samples.append(_masked(advance, _transform(to_surface, *state[:3])))
        lost = lost | active

        rays.opd = rays.opd + opl + _land(rays, surface, state, step, ~lost)
        rays.clip(lost)

        if record:
            samples.append(_masked(~lost, (rays.x, rays.y, rays.z)))
        return samples

    def to_dict(self) -> dict:
        """Serializes the model and its integrator settings.

        Returns:
            The dictionary representation.
        """
        data = super().to_dict()
        data.update({"step_size": self.step_size, "max_steps": self.max_steps})
        return data

    @classmethod
    def from_dict(cls, d: dict, material: BaseMaterial = None) -> GRINPropagation:
        """Creates a GRINPropagation model from a dictionary.

        Args:
            d: The dictionary representation of the model.
            material: The parent material instance. Accepted for API
                consistency; the medium is read from the traced surfaces.

        Returns:
            An instance of the GRINPropagation model.
        """
        return cls(
            step_size=d.get("step_size", 0.1), max_steps=d.get("max_steps", 10_000)
        )


def _rk4_step(
    medium: SupportsIndexGradient, state: _State, h: BEArray, wavelength: BEArray
) -> tuple[_State, BEArray]:
    """One RK4 step of ``dr/dτ = T``, ``dT/dτ = n∇n``, ``dOPL/dτ = n²``."""

    def derivative(s: _State) -> tuple[_State, BEArray]:
        n, gx, gy, gz = medium.index_and_gradient(s[0], s[1], s[2], wavelength)
        return (s[3], s[4], s[5], n * gx, n * gy, n * gz), n * n

    def shifted(s: _State, k: _State, scale: float) -> _State:
        return tuple(a + scale * h * b for a, b in zip(s, k, strict=True))

    k1, q1 = derivative(state)
    k2, q2 = derivative(shifted(state, k1, 0.5))
    k3, q3 = derivative(shifted(state, k2, 0.5))
    k4, q4 = derivative(shifted(state, k3, 1.0))
    new_state = tuple(
        s + h / 6 * (a + 2 * b + 2 * c + d)
        for s, a, b, c, d in zip(state, k1, k2, k3, k4, strict=True)
    )
    return new_state, h / 6 * (q1 + 2 * q2 + 2 * q3 + q4)


def _place(
    rays: RealRays, state: _State, to_surface: tuple[BEArray, BEArray]
) -> BEArray:
    """Moves ``rays`` to ``state``, in the surface frame; returns the index there."""
    x, y, z, Tx, Ty, Tz = state
    n = be.sqrt(Tx**2 + Ty**2 + Tz**2)
    rays.x, rays.y, rays.z = _transform(to_surface, x, y, z)
    rays.L, rays.M, rays.N = _rotate(to_surface[0], Tx / n, Ty / n, Tz / n)
    rays.is_normalized = True
    return n


def _land(
    rays: RealRays, surface: Surface, state: _State, step: BEArray, crossed: BEArray
) -> BEArray:
    """Moves ``rays`` from their last state before ``surface`` onto it.

    Newton's method finds the shortened RK4 step that ends on the surface. The
    chord to the surface selects the intersection, so the root and aperture
    preferences of the geometry apply. Rays whose chord does not end within the
    crossing step follow the chord instead.

    Args:
        rays: The rays. Position and direction are overwritten, in the local
            frame of ``surface``.
        surface: The surface at the end of the medium.
        state: The last state before the surface, in the medium frame.
        step: The full step in ``τ``.
        crossed: Whether the ray crosses the surface in the next step.

    Returns:
        The optical path from ``state`` to the surface.
    """
    entrance = _entrance(surface)
    medium = _medium(entrance)
    to_surface = _frame_map(entrance, surface)

    n = _place(rays, state, to_surface)
    chord = _aperture_aware_distance(surface, rays)
    # The factor 2 leaves room for the bend of the path within the step.
    lands = crossed & (chord >= 0) & (chord <= 2 * step * n)
    zero = be.zeros_like(chord)
    h = be.where(lands, chord, zero) / n
    for _ in range(_LANDING_ITERATIONS):
        _place(rays, _rk4_step(medium, state, h, rays.w)[0], to_surface)
        h = be.where(lands, h - _surface_gap(rays, surface, lands) / n, h)

    landed, opl = _rk4_step(medium, state, h, rays.w)
    state = tuple(
        be.where(lands, new, old) for new, old in zip(landed, state, strict=True)
    )
    n = _place(rays, state, to_surface)
    chord = be.where(lands, zero, chord)
    rays.x = rays.x + chord * rays.L
    rays.y = rays.y + chord * rays.M
    rays.z = rays.z + chord * rays.N
    return be.where(lands, opl, chord * n)


def _surface_gap(rays: RealRays, surface: Surface, near: BEArray) -> BEArray:
    """Returns the signed distance past ``surface`` along rays that are close to it.

    The surface is replaced by its tangent plane at the ray's ``x`` and ``y``.
    Unlike ``geometry.distance``, this is defined on both sides of the surface
    and cannot select another intersection. It is zero for grazing rays.

    Args:
        rays: The rays, in the local frame of ``surface``. ``x`` and ``y`` are
            set to zero for rays not in ``near``.
        surface: The surface.
        near: The rays to evaluate.
    """
    # Sag and normal can be undefined at the other rays. Evaluate those at the
    # vertex: a masked NaN would still reach the Torch gradients.
    zero = be.zeros_like(rays.x)
    rays.x, rays.y = (be.where(near, c, zero) for c in (rays.x, rays.y))
    nx, ny, nz = surface.geometry.surface_normal(rays)
    cosine = rays.L * nx + rays.M * ny + rays.N * nz
    grazing = be.abs(cosine) < 1e-12
    height = (rays.z - surface.geometry.sag(rays.x, rays.y)) * nz
    return be.where(grazing, zero, height / be.where(grazing, zero + 1, cosine))


def _entrance(surface: Surface) -> Surface:
    """Returns the surface where the medium before ``surface`` starts."""
    previous = surface.previous_surface
    if getattr(previous, "geometry", None) is None:
        raise NotImplementedError(
            "GRIN media are supported only between two surfaces of an optic's "
            "forward sequence."
        )
    for face in (previous, surface):
        if getattr(face.interaction_model, "interaction_type", None) == "phase":
            raise NotImplementedError(
                "Phase surfaces bounding a GRIN medium are not supported."
            )
    return previous


def _medium(entrance: Surface) -> SupportsIndexGradient:
    """Returns the GRIN medium that starts at ``entrance``."""
    medium = entrance.material_post
    if not hasattr(medium, "index_and_gradient"):
        raise TypeError(
            f"GRINPropagation needs a medium with index_and_gradient(), such as "
            f"GradientMaterial; got {type(medium).__name__}."
        )
    return medium


def _frame_map(source: Surface, target: Surface) -> tuple[BEArray, BEArray]:
    """Returns ``(R, t)`` with ``p_target = R @ p_source + t`` for local frames."""
    from optiland.rays.real_rays import RealRays

    zero, one = [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]
    points = RealRays(
        [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0],
        zero, zero, one, one, one,
    )  # fmt: skip
    source.geometry.globalize(points)
    target.geometry.localize(points)
    origin = be.stack([points.x[0], points.y[0], points.z[0]])
    columns = [
        be.stack([points.x[i], points.y[i], points.z[i]]) - origin for i in (1, 2, 3)
    ]
    return be.stack(columns, axis=1), origin


def _rotate(R: BEArray, x: BEArray, y: BEArray, z: BEArray) -> _Vector:
    """Applies the 3x3 matrix ``R`` to vectors given by components."""
    return tuple(R[i, 0] * x + R[i, 1] * y + R[i, 2] * z for i in range(3))


def _transform(frame: tuple[BEArray, BEArray], x, y, z) -> _Vector:
    """Applies the rigid map ``(R, t)`` to points given by components."""
    R, t = frame
    return tuple(c + t[i] for i, c in enumerate(_rotate(R, x, y, z)))


def _masked(keep: BEArray, points: _Vector) -> _Vector:
    """Replaces points of rays not in ``keep`` with NaN."""
    return tuple(be.where(keep, c, be.full_like(c, be.nan)) for c in points)
