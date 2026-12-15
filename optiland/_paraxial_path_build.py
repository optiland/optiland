"""Builder for :class:`optiland.paraxial_path.ParaxialPath`.

Private implementation of :func:`optiland.paraxial_path.build_paraxial_path`.
The surface chain is walked once; :class:`_PathBuilder` carries the values
that travel through the loop and one small method handles each step (tilt
findings, reflection, leg advance, decenter and infinity findings).

Kramer Harrison, 2026
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import optiland.backend as be
from optiland._paraxial_path_classify import _classify_global_z
from optiland.paraxial_path import (
    _AXIS_TOL,
    DEGENERATE_ENTRY_AXIS,
    NONCOLLINEAR_VERTEX_CHAIN,
    NONOBJECT_INFINITY,
    OBLIQUE_POWERED_MIRROR,
    TILTED_REFRACTIVE_SURFACE,
    ParaxialPath,
    ParaxialPathDiagnostic,
    _dot,
    _float_converter,
    _host_math_available,
    _norm,
    _normalize,
    _surface_is_powered,
    _surface_is_refractive_boundary,
    angular_tolerance,
    position_tolerance,
    transverse_basis,
)

if TYPE_CHECKING:
    from optiland._types import BEArray

# (is_folded_or_off_axis, kind) -> (diagnostic code, message) for a tilted surface.
_TILT_FINDINGS = {
    (True, "mirror"): (
        OBLIQUE_POWERED_MIRROR,
        "powered mirror at oblique incidence is astigmatic; |axis . beam| must equal 1",
    ),
    (True, "powered"): (
        TILTED_REFRACTIVE_SURFACE,
        "tilted powered refractive surface introduces "
        "transverse first-order coupling; |axis . beam| "
        "must equal 1",
    ),
    (True, "plane"): (
        TILTED_REFRACTIVE_SURFACE,
        "tilted plane refractive interface steers "
        "the nominal axis (Snell refraction), which "
        "the scalar folded path does not model",
    ),
    (False, "powered"): (
        TILTED_REFRACTIVE_SURFACE,
        "tilted powered surface on a straight system; "
        "scalar first-order results treat it as normal "
        "to the axis",
    ),
    (False, "plane"): (
        TILTED_REFRACTIVE_SURFACE,
        "tilted plane refractive interface on a straight "
        "system; the real beam is steered (Snell), which "
        "scalar first-order results ignore",
    ),
}

_DECENTER_MESSAGES = {
    True: (
        "vertex lies off the physical beam leg "
        "(transverse decenter); the scalar folded "
        "model has no transverse first-order "
        "coupling to carry it"
    ),
    False: (
        "decentered surface on a straight "
        "system; scalar first-order results "
        "treat it as centered on the axis"
    ),
}


def _characteristic_scale(host_vertices: list[tuple]) -> float:
    """Largest finite vertex coordinate magnitude (at least 1.0)."""
    scale = 1.0
    for value in (v for vertex in host_vertices for v in vertex):
        if abs(value) != float("inf") and abs(value) > scale:
            scale = abs(value)
    return scale


class _PathBuilder:
    """State of one walk over a surface chain.

    With NumPy in float64 the walk does its arithmetic on host floats.
    Python floats and float64 NumPy scalars follow the same IEEE rules, and
    the operations are the same and in the same order, so all results are
    bit-identical. This avoids many small array operations for each surface.
    Other backends and precisions use backend arithmetic.
    """

    __slots__ = (
        "ang_tol",
        "advisories",
        "alignments",
        "axes",
        "axial",
        "any_mirror_off_axis",
        "degenerate_entry",
        "diagnostics",
        "direction",
        "entry",
        "entry_off_axis",
        "frames",
        "host_axes",
        "host_direction",
        "host_math",
        "host_vertices",
        "incoming",
        "is_folded_or_off_axis",
        "mirrors",
        "n",
        "orientation",
        "outgoing",
        "parity",
        "parity_after",
        "parity_before",
        "pos_tol",
        "positions_are_global_z",
        "surfaces",
        "to_float",
        "vertices",
    )

    def __init__(self, surfaces: list) -> None:
        """Read frames and classify the path.

        Args:
            surfaces: Ordered surfaces, object surface first.
        """
        self.surfaces = surfaces
        self.to_float = _float_converter()
        self.frames = [surf.geometry.cs.frame_in_gcs for surf in surfaces]
        self.mirrors = [
            bool(getattr(surf.interaction_model, "is_reflective", False))
            for surf in surfaces
        ]
        self.n = len(self.frames)
        self.vertices = tuple(self.frames[k][0] for k in range(self.n))
        self.axes = tuple(self.frames[k][1] for k in range(self.n))

        gz = _classify_global_z(surfaces, self.frames.__getitem__, self.mirrors)
        self.entry = gz.entry
        self.degenerate_entry = gz.degenerate_entry
        self.any_mirror_off_axis = gz.any_mirror_off_axis
        self.entry_off_axis = gz.entry_off_axis
        self.positions_are_global_z = gz.positions_are_global_z
        self.is_folded_or_off_axis = not self.positions_are_global_z

        self.ang_tol = angular_tolerance()
        self.diagnostics: list[ParaxialPathDiagnostic] = []
        self.advisories: list[ParaxialPathDiagnostic] = []
        self._check_entry_axis()

        self.host_math = _host_math_available()
        to_float = self.to_float
        self.host_vertices = [
            tuple(to_float(c) for c in vertex) for vertex in self.vertices
        ]
        self.pos_tol = position_tolerance(_characteristic_scale(self.host_vertices))

        self.direction = self.entry
        self.parity = 1.0
        self.incoming: list[tuple] = []
        self.outgoing: list[tuple] = []
        self.parity_before: list[float] = []
        self.parity_after: list[float] = []
        self.orientation: list[float] = []
        self.alignments: list[float] = []
        self.axial: list = []
        self._seed_axial()

    def _check_entry_axis(self) -> None:
        """Record a diagnostic when a folded path has no readable entry axis."""
        if not (
            self.is_folded_or_off_axis
            and self.degenerate_entry
            and self.any_mirror_off_axis
        ):
            return
        self.diagnostics.append(
            ParaxialPathDiagnostic(
                code=DEGENERATE_ENTRY_AXIS,
                surface_index=0,
                measured=None,
                tolerance=_AXIS_TOL,
                message=(
                    "the entry direction cannot be inferred (object vertex "
                    "coincides with the first surface vertex) and the system "
                    "is folded, so the +z fallback is not unambiguously valid"
                ),
            )
        )

    def _is_finite_vec(self, vector: tuple) -> bool:
        """Whether every component is finite.

        Same result as ``paraxial_path._is_finite_vec``, but converts each
        component with the cached host converter instead of building a
        backend array per component, which is much cheaper on the hot path.
        The converted value is already in backend precision, so the test is
        identical.
        """
        return all(math.isfinite(self.to_float(c)) for c in vector)

    def _seed_axial(self) -> None:
        """Anchor the axial coordinate on the object vertex."""
        to_float = self.to_float
        if self.n:
            first = self.vertices[0]
            self.axial.append(
                first[2]
                if self._is_finite_vec(first)
                else sum(first[k] * self.direction[k] for k in range(3))
            )
        if self.host_math:
            self.host_axes = [tuple(to_float(c) for c in axis) for axis in self.axes]
            self.host_direction = tuple(to_float(c) for c in self.direction)
            self.axial = [to_float(value) for value in self.axial]

    def walk(self) -> None:
        """Walk every surface, recording directions, parity and findings."""
        for k in range(self.n):
            self.incoming.append(self.direction)
            self.parity_before.append(self.parity)

            if self.host_math:
                axis_dot = _dot(self.host_axes[k], self.host_direction)
            else:
                axis_dot = self.to_float(_dot(self.axes[k], self.direction))
            sign = 1.0 if axis_dot >= 0.0 else -1.0
            self.orientation.append(self.parity * sign)
            self.alignments.append(axis_dot)

            self._note_tilt(k, axis_dot)
            if self.mirrors[k]:
                self._reflect(k)

            self.outgoing.append(self.direction)
            self.parity_after.append(self.parity)
            if k + 1 < self.n:
                self._advance(k)

    def _note_tilt(self, k: int, axis_dot: float) -> None:
        """Record a diagnostic (folded) or advisory (straight) for a tilt."""
        if k == 0 or not abs(abs(axis_dot) - 1.0) > self.ang_tol:
            return
        surf = self.surfaces[k]
        folded = self.is_folded_or_off_axis
        if _surface_is_powered(surf):
            kind = "mirror" if folded and self.mirrors[k] else "powered"
        elif not self.mirrors[k] and _surface_is_refractive_boundary(surf):
            kind = "plane"
        else:
            return
        code, message = _TILT_FINDINGS[(folded, kind)]
        target = self.diagnostics if folded else self.advisories
        target.append(
            ParaxialPathDiagnostic(
                code=code,
                surface_index=k,
                measured=axis_dot,
                tolerance=self.ang_tol,
                message=message,
            )
        )

    def _reflect(self, k: int) -> None:
        """Mirror the beam direction about surface ``k`` and flip the parity."""
        direction = self.direction
        axis = self.axes[k]
        projection = _dot(direction, axis)
        direction = tuple(direction[i] - 2 * projection * axis[i] for i in range(3))
        self.direction = _normalize(direction)
        self.parity = -self.parity
        if self.host_math:
            self.host_direction = tuple(self.to_float(c) for c in self.direction)

    def _advance(self, k: int) -> None:
        """Extend the axial coordinate along the leg from surface ``k``."""
        if self.host_math:
            nxt = self.host_vertices[k + 1]
            prev = self.host_vertices[k]
            step_direction = self.host_direction
        else:
            nxt = self.vertices[k + 1]
            prev = self.vertices[k]
            step_direction = self.direction
        step = sum((nxt[i] - prev[i]) * step_direction[i] for i in range(3))
        if self.host_math:
            leg_is_finite = math.isfinite(self.axial[-1]) and math.isfinite(step)
        else:
            leg_is_finite = bool(be.all(be.isfinite(self.axial[-1]))) and bool(
                be.all(be.isfinite(step))
            )
        if leg_is_finite:
            self._extend_leg(k, (prev, nxt, step_direction), step)
        else:
            self._reanchor(k, nxt)

    def _extend_leg(self, k: int, leg: tuple, step: float) -> None:
        """Accumulate a finite leg and flag a vertex off the beam leg."""
        prev, nxt, step_direction = leg
        self.axial.append(self.axial[-1] + self.parity * step)
        residual = tuple(
            (nxt[i] - prev[i]) - step * step_direction[i] for i in range(3)
        )
        if self.host_math:
            residual_norm = math.sqrt(_dot(residual, residual))
        else:
            residual_norm = self.to_float(_norm(residual))
        if residual_norm > self.pos_tol:
            folded = self.is_folded_or_off_axis
            target = self.diagnostics if folded else self.advisories
            target.append(
                ParaxialPathDiagnostic(
                    code=NONCOLLINEAR_VERTEX_CHAIN,
                    surface_index=k + 1,
                    measured=residual_norm,
                    tolerance=self.pos_tol,
                    message=_DECENTER_MESSAGES[folded],
                )
            )

    def _reanchor(self, k: int, nxt: tuple) -> None:
        """Re-anchor on global z after a leg to or from infinity.

        A leg to or from infinity carries no fold, so re-anchoring avoids
        accumulating an inf that would cancel into a nan.
        """
        self.axial.append(nxt[2])
        if self.is_folded_or_off_axis and not all(
            math.isfinite(self.to_float(c)) for c in nxt
        ):
            self.diagnostics.append(
                ParaxialPathDiagnostic(
                    code=NONOBJECT_INFINITY,
                    surface_index=k + 1,
                    measured=None,
                    tolerance=None,
                    message=(
                        "non-object surface at infinity on a folded "
                        "or off-axis path; the unfolded axial "
                        "coordinate cannot anchor it"
                    ),
                )
            )

    def _axial_positions(self) -> BEArray:
        """Axial positions: exact global z on legacy paths, else the walk."""
        # Legacy read: while every leg runs along +/-z entered along +z, the
        # axial coordinate is exactly the global z of each vertex -- returned
        # bit-for-bit unchanged (the walk would agree to round-off, but the
        # canonical path must be exact).
        if self.positions_are_global_z:
            return be.array([origin[2] for origin, _ in self.frames])
        if not self.axial:
            return be.array([])
        if self.host_math:
            return be.array([[value] for value in self.axial])
        return be.array(self.axial)

    def _legacy_aiming_compatible(self) -> bool:
        """Whether legacy aiming applies: global-z path anchored on the origin."""
        anchor_on_origin = False
        if self.n >= 2:
            ax = abs(self.host_vertices[1][0])
            ay = abs(self.host_vertices[1][1])
            anchor_on_origin = ax <= self.pos_tol and ay <= self.pos_tol
        return self.positions_are_global_z and (self.n < 2 or anchor_on_origin)

    def assemble(self) -> ParaxialPath:
        """Assemble the :class:`ParaxialPath` from the finished walk."""
        axial_positions = self._axial_positions()
        entry_u, entry_v = transverse_basis(self.entry)
        return ParaxialPath(
            axial_positions=axial_positions,
            vertices_gcs=self.vertices,
            local_z_axes_gcs=self.axes,
            incoming_directions_gcs=tuple(self.incoming),
            outgoing_directions_gcs=tuple(self.outgoing),
            parity_before=tuple(self.parity_before),
            parity_after=tuple(self.parity_after),
            orientation_sign=tuple(self.orientation),
            entry_direction=self.entry,
            entry_u=entry_u,
            entry_v=entry_v,
            all_legs_parallel_global_z=(
                not self.entry_off_axis and not self.any_mirror_off_axis
            ),
            positions_are_global_z=self.positions_are_global_z,
            legacy_aiming_compatible=self._legacy_aiming_compatible(),
            is_folded_or_off_axis=self.is_folded_or_off_axis,
            diagnostics=tuple(self.diagnostics),
            advisories=tuple(self.advisories),
            axis_alignments=tuple(self.alignments),
        )


def build(surfaces: list) -> ParaxialPath:
    """Walk the surface chain once and assemble the shared path metadata.

    Args:
        surfaces: Ordered sequence of Surface objects (object surface first).

    Returns:
        The assembled :class:`ParaxialPath`.
    """
    builder = _PathBuilder(surfaces)
    builder.walk()
    return builder.assemble()
