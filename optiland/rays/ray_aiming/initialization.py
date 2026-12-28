"""Ray Aiming Initialization Module

This module implements the initialization logic for determining the physical
aperture stop size (Stop Radius) before the main Ray Aiming iteration begins.
It uses a Strategy Pattern to handle different ways of calculating this radius.

Kramer Harrison, 2025
"""

from __future__ import annotations

import abc
import math
import warnings
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

import numpy as np

import optiland.backend as be
from optiland.aperture import FloatByStopAperture
from optiland.backend._torch import loaded_torch
from optiland.geometries._derivatives import derivative_requested
from optiland.rays import RealRays
from optiland.rays.ray_aiming._stop_trace import trace_to_stop
from optiland.rays.ray_aiming._warnings import (
    RayAimingWarning,
    aiming_warnings_silenced,
)
from optiland.rays.ray_aiming.pupil_map import to_float

if TYPE_CHECKING:
    from collections.abc import Iterator

    from optiland.optic import Optic

# Rays from the pupil center to the marginal ray that show how far the pupil is
# regular.
_FAN_RAYS = 33

# The aperture setting that each lens was last warned about. The filter of the
# warnings module cannot remove the repetitions: it forgets what it has shown
# whenever code enters ``warnings.catch_warnings``, as each trace of a plane does.
_WARNED: WeakKeyDictionary[Optic, tuple[str, float]] = WeakKeyDictionary()

# The center ray, the marginal ray and its height on the stop when the fan of a lens
# was last found regular. A change of the lens before the stop moves these rays, so
# the same numbers mean the same fan, and it is not traced again.
_REGULAR: WeakKeyDictionary[Optic, tuple[float, ...]] = WeakKeyDictionary()

# Set while a caller only reads the stop radius and must not warn about it.
_QUIET: ContextVar[bool] = ContextVar("optiland_quiet_stop_radius", default=False)


@contextmanager
def _quiet_stop_radius() -> Iterator[None]:
    """Compute stop radii without warnings.

    A lens warned about in this scope still gets its warning outside it.
    """
    token = _QUIET.set(True)
    try:
        yield
    finally:
        _QUIET.reset(token)


def _scalar(value: Any) -> Any:
    """Return ``value`` as a float, or as a scalar tensor if a derivative of it
    can be requested (torch), so that the derivative is not lost.
    """
    if derivative_requested(value):
        return value.reshape(-1)[0]
    return to_float(value)


class StopSizeStrategy(abc.ABC):
    """Abstract base class for stop size determination strategies."""

    def __init__(self, optic: Optic):
        self.optic = optic

    @abc.abstractmethod
    def calculate_stop_radius(self) -> float:
        """Calculate the radius of the stop surface.

        The radius is a float. On the torch backend it is a scalar tensor if
        a derivative of it can be requested.
        """
        pass


class FloatByStopStrategy(StopSizeStrategy):
    """Strategy for 'Float By Stop Size' aperture type.

    Returns the radius of the Stop Surface:

    - if the stop has its own radial or rectangular physical aperture with a
      finite outer limit, the radius of that aperture (an infinite outer
      limit means "no limit" and is treated like any other aperture below);
    - if the stop carries another kind of physical aperture (for example
      elliptical), the larger of half the user-defined stop diameter and the
      largest absolute value of the aperture extent, as
      ``OpticUpdater.update_paraxial()`` would store it (half the stop
      diameter alone if the extent is not finite);
    - otherwise half of the user-defined stop diameter (the aperture value).
    """

    def calculate_stop_radius(self) -> float:
        stop_index = self.optic.surfaces.stop_index
        surface = self.optic.surfaces[stop_index]

        # Check for explicit aperture object first. An infinite outer limit (e.g. the
        # outer radius of a Zemax obscuration) means "no limit", as in
        # update_paraxial(): such an aperture does not set the radius.
        aperture = surface.aperture
        if (
            aperture
            and hasattr(aperture, "r_max")
            and math.isfinite(to_float(aperture.r_max))
        ):
            return aperture.r_max
        elif (
            aperture
            and hasattr(aperture, "x_max")
            and math.isfinite(to_float(aperture.x_max))
            and math.isfinite(to_float(aperture.y_max))
        ):
            return (aperture.x_max + aperture.y_max) / 2.0

        # Half the stop diameter (the aperture value). Unlike
        # surface.semi_aperture it is always set and follows set_aperture().
        radius = _scalar(self.optic.aperture.value) / 2.0

        # Another kind of physical aperture (e.g. elliptical): use its extent
        # as update_paraxial() does, i.e. the larger of the two, but only if the
        # extent is finite.
        if surface.aperture:
            extent = [abs(to_float(e)) for e in surface.aperture.extent]
            if all(math.isfinite(e) for e in extent):
                radius = max(radius, max(extent))
        return radius


class ParaxialReferenceStrategy(StopSizeStrategy):
    """Strategy using paraxial ray trace to determine stop radius.

    Traces a Paraxial Marginal Ray from the center of the object to the
    Stop Surface.
    """

    def calculate_stop_radius(self) -> float:
        stop_index = self.optic.surfaces.stop_index
        para = self.optic.paraxial

        # Determine marginal ray height at the stop surface
        y_marginal, _ = para.marginal_ray()
        return _scalar(be.abs(y_marginal[stop_index]))


class RealReferenceStrategy(StopSizeStrategy):
    """Strategy using real ray trace to determine stop radius.

    Traces a Real Ray from the center of the object toward the edge of the
    Entrance Pupil. Fallbacks to ParaxialReferenceStrategy on failure.
    """

    def calculate_stop_radius(self) -> float:
        try:
            return self._trace_real_marginal_ray()
        except Exception as e:
            if not _QUIET.get():
                warnings.warn(
                    f"RealReferenceStrategy failed: {e}. "
                    "Falling back to ParaxialReferenceStrategy.",
                    stacklevel=2,
                )
            fallback = ParaxialReferenceStrategy(self.optic)
            return fallback.calculate_stop_radius()

    def _trace_real_marginal_ray(self) -> float:
        return self._stop_height(*self._marginal_launch(self._solve_reference()))

    def _solve_reference(self) -> tuple:
        """The entry frame and the launch state of the ray to the stop center.

        Returns:
            tuple: ``(frame, center)``, see :meth:`_entry_frame_floats` and
            :meth:`_solve_pupil_center`.
        """
        # The entrance pupil is the image of the stop, so a decentered stop has
        # a decentered entrance pupil. Offsetting by EPD/2 from the axis would
        # then launch a ray that never goes near the pupil, and the height it
        # lands at is a distance from the stop center that has nothing to do
        # with the stop radius (issue #654). Locate the pupil center first and
        # offset from there.
        frame = self._entry_frame_floats()
        obj_surf = self.optic.object_surface
        is_inf = bool(obj_surf and obj_surf.is_infinite)
        stop_index = self.optic.surfaces.stop_index
        return frame, self._solve_pupil_center(stop_index, is_inf, frame)

    def _marginal_launch(self, reference: tuple, fraction: float = 1.0) -> tuple:
        """Launch of the ray at a fraction of the entrance pupil radius.

        Args:
            reference: The result of :meth:`_solve_reference`.
            fraction: Distance from the pupil center in units of EPD / 2. The
                default is the marginal ray.

        Returns:
            tuple: The origin ``(x, y, z)`` and the direction ``(L, M, N)``.
        """
        frame, (cx, cy, cz, cL, cM, cN) = reference
        EPL = _scalar(self.optic.paraxial.entrance_pupil_axial_position())
        offset = _scalar(self.optic.paraxial.EPD()) / 2.0 * fraction

        obj_surf = self.optic.object_surface
        is_inf = bool(obj_surf and obj_surf.is_infinite)

        if frame is None:
            if is_inf:
                # Object-space rays run parallel to the axis, so the launch
                # height is the entrance-pupil coordinate and can be offset
                # directly.
                origin = (cx, cy + offset, cz)
                direction = (cL, cM, cN)
            else:
                # Offset the chief ray's pupil crossing, then re-aim at it
                # from the same object point.
                t = (EPL - cz) / cN
                target_x = cx + cL * t
                target_y = cy + cM * t + offset

                dx = target_x - cx
                dy = target_y - cy
                dz = EPL - cz
                mag = _scalar(be.sqrt(be.array(dx**2 + dy**2 + dz**2)))
                origin = (cx, cy, cz)
                direction = (dx / mag, dy / mag, dz / mag)
        else:
            # Frame-aware branch: the marginal probe is displaced from the
            # pupil-center reference along the entry frame's meridional
            # transverse axis v -- the generalization of the historical +y
            # offset -- so no global +z assumption remains.
            _anchor, axial, d0, _u0, v0 = frame
            if is_inf:
                origin = (
                    cx + offset * v0[0],
                    cy + offset * v0[1],
                    cz + offset * v0[2],
                )
                direction = (cL, cM, cN)
            else:
                # Push the chief launch to the pupil plane (the plane through
                # the apparent pupil point, perpendicular to the entry
                # direction), offset there along v, and re-aim.
                r_ep = tuple(_anchor[i] + (EPL - axial) * d0[i] for i in range(3))
                c_pos = (cx, cy, cz)
                c_dir = (cL, cM, cN)
                denom = sum(c_dir[i] * d0[i] for i in range(3))
                t = sum((r_ep[i] - c_pos[i]) * d0[i] for i in range(3)) / denom
                target = tuple(
                    c_pos[i] + t * c_dir[i] + offset * v0[i] for i in range(3)
                )
                delta = tuple(target[i] - c_pos[i] for i in range(3))
                mag = _scalar(be.sqrt(be.array(sum(d**2 for d in delta))))
                origin = c_pos
                direction = tuple(d / mag for d in delta)

        return origin, direction

    def _stop_height(self, origin: tuple, direction: tuple) -> float:
        """Distance from the stop center at which one ray hits the stop.

        Raises:
            ValueError: If the ray does not reach the stop.
        """
        x, y = self._trace_to_stop_plane(
            [be.array([value]) for value in (*origin, *direction)]
        )
        if be.any(be.isnan(x)):
            raise ValueError("Ray trace resulted in NaNs (TIR or missed surface).")
        return _scalar(be.sqrt(x[0] ** 2 + y[0] ** 2))

    def _trace_to_stop_plane(self, launch: list) -> tuple:
        """Trace rays to the stop and return their local x and y there.

        Args:
            launch: The arrays ``[x, y, z, L, M, N]`` of the rays.
        """
        x, y, z, L, M, N = launch
        stop_index = self.optic.surfaces.stop_index
        rays = RealRays(
            x=x,
            y=y,
            z=z,
            L=L,
            M=M,
            N=N,
            wavelength=be.array([self.optic.primary_wavelength] * len(x)),
            intensity=be.array([1.0] * len(x)),
        )

        # Trace from the first surface up to the stop surface
        trace_to_stop(self.optic, rays, 1, stop_index)

        # Localize rays to the stop surface's local frame so the radial height
        # is measured from the stop center, not the global origin. The pupil
        # center solve puts the chief ray on that origin, so the marginal ray's
        # local radius is its separation from the chief ray.
        stop_cs = self.optic.surfaces[stop_index].geometry.cs
        local_rays = RealRays(
            be.copy(rays.x),
            be.copy(rays.y),
            be.copy(rays.z),
            be.copy(rays.L),
            be.copy(rays.M),
            be.copy(rays.N),
            intensity=be.copy(rays.i),
            wavelength=rays.w,
        )
        stop_cs.localize(local_rays)
        return local_rays.x, local_rays.y

    def _entry_frame_floats(self) -> tuple | None:
        """The optic's entry frame with components as plain floats.

        ``None`` on the canonical global-z path, keeping the historical
        code branch (and its exact arithmetic) for legacy systems.
        """
        frame = self.optic.surfaces._entry_frame()
        if frame is None:
            return None
        anchor, axial, d0, u0, v0 = frame
        as_floats = tuple(
            tuple(to_float(component) for component in vector)
            for vector in (anchor, d0, u0, v0)
        )
        return as_floats[0], to_float(axial), as_floats[1], as_floats[2], as_floats[3]

    def _solve_pupil_center(
        self, stop_index: int, is_inf: bool, frame: tuple | None = None
    ) -> tuple:
        """Solve the launch state of the axial ray landing on the stop center.

        For a centered system this is the on-axis launch and the solve is a
        no-op, but for a decentered or tilted stop it is what locates the
        entrance pupil, which is the reference the marginal probe is offset
        from.

        Args:
            stop_index: Index of the stop surface.
            is_inf: Whether the object is at infinity.
            frame: Entry frame as plain floats (see
                :meth:`_entry_frame_floats`), or ``None`` on the canonical
                global-z path.

        Returns:
            tuple: ``(x, y, z, L, M, N)`` launch state of the axial ray that
            lands on the stop surface's local origin.

        Raises:
            ValueError: If the solve does not converge.
        """
        # Imported here: iterative.py pulls this module in at call time, so a
        # module-level import would be circular.
        from optiland.rays.ray_aiming.iterative import IterativeRayAimer

        wavelength = self.optic.primary_wavelength
        EPL = to_float(self.optic.paraxial.entrance_pupil_axial_position())

        if frame is None:
            # First-order seed: the pupil is the image of the stop, so the
            # stop's decenter maps to the pupil scaled by the pupil
            # magnification. Exact for a centered system ahead of the stop;
            # elsewhere the Newton polish below carries it the rest of the
            # way.
            m = self._pupil_magnification()
            stop_cs = self.optic.surfaces[stop_index].geometry.cs
            gx, gy, _gz = stop_cs.position_in_gcs
            ex = to_float(gx) * m
            ey = to_float(gy) * m

            if is_inf:
                # Launch well ahead of surface 1 for robust intersection.
                z_start = to_float(self.optic.surfaces[1].geometry.cs.z) - 100.0
                x0, y0, z0 = be.array([ex]), be.array([ey]), be.array([z_start])
                L0, M0, N0 = be.array([0.0]), be.array([0.0]), be.array([1.0])
            else:
                obj_z = to_float(self.optic.object_surface.geometry.cs.z)
                dz = EPL - obj_z
                mag = float(be.sqrt(be.array(ex**2 + ey**2 + dz**2)))
                # The launch z keeps the object distance in the graph.
                z0 = be.reshape(self.optic.object_surface.geometry.cs.z, (1,))
                x0, y0 = be.array([0.0]), be.array([0.0])
                L0 = be.array([ex / mag])
                M0 = be.array([ey / mag])
                N0 = be.array([dz / mag])
        else:
            # Frame-aware seeds: probe origins sit on the entry line, a
            # chosen axial distance before the first surface along -d0, and
            # launch along d0 (infinite) or from the object vertex toward
            # the apparent entrance-pupil point (finite). The supported
            # folded domain is piecewise-centered, so no decenter seed is
            # needed; the Newton polish absorbs any residual.
            anchor, axial, d0, _u0, _v0 = frame
            r_ep = tuple(anchor[i] + (EPL - axial) * d0[i] for i in range(3))
            if is_inf:
                origin = tuple(r_ep[i] - 100.0 * d0[i] for i in range(3))
                x0 = be.array([origin[0]])
                y0 = be.array([origin[1]])
                z0 = be.array([origin[2]])
                L0 = be.array([d0[0]])
                M0 = be.array([d0[1]])
                N0 = be.array([d0[2]])
            else:
                obj_cs = self.optic.object_surface.geometry.cs
                obj_pos = tuple(to_float(c) for c in obj_cs.position_in_gcs)
                delta = tuple(r_ep[i] - obj_pos[i] for i in range(3))
                mag = float(be.sqrt(be.array(sum(d**2 for d in delta))))
                x0 = be.array([obj_pos[0]])
                y0 = be.array([obj_pos[1]])
                z0 = be.array([obj_pos[2]])
                L0 = be.array([delta[0] / mag])
                M0 = be.array([delta[1] / mag])
                N0 = be.array([delta[2] / mag])

        zero = be.array([0.0])
        aimer = IterativeRayAimer(self.optic)
        x, y, z, L, M, N, converged, _, _report = aimer._solve_core(
            x0,
            y0,
            z0,
            L0,
            M0,
            N0,
            be.array([wavelength]),
            stop_index,
            is_inf,
            zero,
            zero,
        )
        if not bool(be.all(converged)):
            raise ValueError("Could not solve for the entrance pupil center.")

        return (
            _scalar(x),
            _scalar(y),
            _scalar(z),
            _scalar(L),
            _scalar(M),
            _scalar(N),
        )

    def _pupil_magnification(self) -> float:
        """Signed paraxial magnification from the stop plane to the pupil plane.

        Returns:
            float: ``(EPD / 2) / y_stop``, where ``y_stop`` is the paraxial
            marginal ray height at the stop.

        Raises:
            ValueError: If the paraxial marginal ray height at the stop is zero.
        """
        para = self.optic.paraxial
        y_marginal, _ = para.marginal_ray()
        y_stop = to_float(y_marginal[self.optic.surfaces.stop_index])
        if abs(y_stop) < 1e-12:
            raise ValueError("Paraxial marginal ray height at the stop is zero.")
        return float(para.EPD()) / 2.0 / y_stop


class _RegularReferenceStrategy(RealReferenceStrategy):
    """The real marginal ray, or the last regular ray before it.

    A large aperture can ask for a marginal ray that does not reach the stop, or
    that comes from behind a fold of the pupil, where the height on the stop
    turns back. Such a ray does not mark the edge of the pupil. The radius is
    then the height of the last ray before that point.
    """

    def _trace_real_marginal_ray(self) -> float:
        reference = self._solve_reference()
        marginal = self._marginal_launch(reference)
        try:
            radius = self._stop_height(*marginal)
        except ValueError:
            radius = None  # The fan finds the last ray that reaches the stop.
        else:
            values = (*reference[1], *marginal[0], *marginal[1], radius)
            state = tuple(to_float(value) for value in values)
            if _REGULAR.get(self.optic) == state:
                return radius

        fan = np.linspace(0.0, 1.0, _FAN_RAYS)
        last, _ = self._last_regular(reference, marginal, fan)
        if radius is not None and last == _FAN_RAYS - 1:
            _REGULAR[self.optic] = state
            return radius

        # The height can turn on either side of the last regular ray.
        fan = np.linspace(
            fan[max(last - 1, 0)], fan[min(last + 1, _FAN_RAYS - 1)], _FAN_RAYS
        )
        last, turns_back = self._last_regular(reference, marginal, fan)
        fraction = float(fan[last])
        if fraction == 0.0:
            raise ValueError("No ray near the pupil center reaches the stop.")
        radius = self._stop_height(*self._marginal_launch(reference, fraction))
        self._warn_reduced(fraction, to_float(radius), turns_back)
        return radius

    def _last_regular(
        self, reference: tuple, marginal: tuple, fractions: np.ndarray
    ) -> tuple[int, bool]:
        """Find the last ray of a fan before the first failure or reversal.

        Args:
            reference: The result of :meth:`_solve_reference`.
            marginal: Launch of the marginal ray.
            fractions: Pupil fractions of the rays, in rising order.

        Returns:
            tuple: The index of the ray, and whether the height on the stop
            turns back after it (False if the next ray fails or there is none).
        """
        frame, center = reference
        center = np.array([to_float(value) for value in center])
        edge = np.array([to_float(value) for part in marginal for value in part])
        axis = np.array([0.0, 0.0, 1.0] if frame is None else frame[2])
        # Per unit of length along the axis, the direction is linear in the
        # position on the pupil plane.
        for launch in (center, edge):
            launch[3:] /= abs(launch[3:] @ axis)
        fan = center[:, None] + (edge - center)[:, None] * fractions
        fan[3:] /= np.sqrt(np.sum(fan[3:] ** 2, axis=0))

        # Only the place of the last ray is needed here, no derivative.
        on_torch = be.get_backend() == "torch"
        with loaded_torch().no_grad() if on_torch else nullcontext():
            x, y = self._trace_to_stop_plane([be.array(row) for row in fan])
            height = np.hypot(be.to_numpy(x), be.to_numpy(y))
        rise = np.diff(height)
        irregular = np.flatnonzero(~(rise >= 0.0))
        if len(irregular) == 0:
            return len(fractions) - 1, False
        last = int(irregular[0])
        return last, bool(rise[last] < 0.0)

    def _warn_reduced(self, fraction: float, radius: float, turns_back: bool) -> None:
        """Warn that the pupil is smaller than requested.

        A lens gets one warning per aperture setting. An optimizer changes the
        lens in each step and would repeat the warning otherwise. Optimizers
        and tolerancing runs are silent.
        """
        aperture = self.optic.aperture
        setting = (aperture.ap_type, to_float(aperture.value))
        silent = _QUIET.get() or aiming_warnings_silenced()
        if silent or _WARNED.get(self.optic) == setting:
            return
        _WARNED[self.optic] = setting
        problem = (
            "land closer to the stop center again"
            if turns_back
            else "do not reach the stop"
        )
        warnings.warn(
            "The aperture asks for more than the lens passes on axis: rays beyond "
            f"{100 * fraction:.3g}% of the requested pupil {problem}. The stop "
            f"radius is set to {radius:.4g} mm. Reduce the aperture, or use "
            "float_by_stop_size.",
            RayAimingWarning,
            stacklevel=2,
        )


def get_stop_radius_strategy(optic: Optic, aiming_mode: str) -> StopSizeStrategy:
    """Factory function to select the appropriate stop size strategy.

    Args:
        optic: The optical system.
        aiming_mode: The ray aiming mode ('paraxial', 'iterative', 'robust').

    Returns:
        The instantiated strategy instance.
    """
    if optic.aperture and isinstance(optic.aperture, FloatByStopAperture):
        return FloatByStopStrategy(optic)

    if aiming_mode == "robust":
        return _RegularReferenceStrategy(optic)

    if aiming_mode == "iterative":
        return RealReferenceStrategy(optic)

    return ParaxialReferenceStrategy(optic)
