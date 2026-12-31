"""Polarized Rays

This module contains the `PolarizedRays` class, which represents a class for
polarized rays in three-dimensional space. The class inherits from the
`RealRays` class.

Kramer Harrison, 2024
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.rays.polarization_state import PolarizationState
from optiland.rays.real_rays import RealRays
from optiland.utils import machine_eps

if TYPE_CHECKING:
    from optiland._types import BEArray, ScalarOrArray


class PolarizedRays(RealRays):
    """Represents a class for polarized rays in three-dimensional space.

    Inherits from the `RealRays` class.

    Attributes:
        x (ndarray): The x-coordinates of the rays.
        y (ndarray): The y-coordinates of the rays.
        z (ndarray): The z-coordinates of the rays.
        L (ndarray): The x-components of the direction vectors of the rays.
        M (ndarray): The y-components of the direction vectors of the rays.
        N (ndarray): The z-components of the direction vectors of the rays.
        i (ndarray): The intensity of the rays.
        w (ndarray): The wavelength of the rays.
        opd (ndarray): The optical path length of the rays.
        p (be.ndarray): Shape (N, 3, 3) transport matrices mapping Cartesian
            launch fields into the current output frame. Includes Jones
            amplitude effects, but excludes launch power and scalar losses.

    Note:
        Private ``_i0`` is retained scalar power: launch intensity multiplied
        by accumulated scalar attenuation, zeroed by clipping. It is not an
        immutable launch-intensity snapshot. Use ``attenuate`` and ``clip``
        rather than writing it or ``i`` to apply persistent loss. Evaluating
        another polarization state updates ``i`` without modifying ``_i0``.

    Methods:
        get_output_field(E: be.ndarray) -> be.ndarray:
            Compute the output electric field given the input electric field.
        update_intensity(state: PolarizationState):
            Update the ray intensity based on the polarization state.
        update(jones_matrix: be.ndarray = None):
            Update the polarization matrices after interaction with a surface.
        _get_3d_electric_field(state: PolarizationState) -> be.ndarray:
            Get the 3D electric fields given the polarization state and
            initial rays.

    """

    def __init__(self, x, y, z, L, M, N, intensity, wavelength):
        super().__init__(x, y, z, L, M, N, intensity, wavelength)

        self.p = be.tile(be.eye(3), (be.size(self.x), 1, 1))
        # Incident power including accumulated polarization-independent losses.
        self._i0 = be.copy(self.i)
        self._L0 = be.copy(L)
        self._M0 = be.copy(M)
        self._N0 = be.copy(N)

    def _rotate_field_rows(self, first: int, second: int, angle: ScalarOrArray) -> None:
        """Rotate the output field, retaining the fixed initial-field basis."""
        cosine = be.cos(be.array(angle))
        sine = be.sin(be.array(angle))
        one, zero = be.ones_like(cosine), be.zeros_like(cosine)
        rows = [[one if i == j else zero for j in range(3)] for i in range(3)]
        rows[first][first] = rows[second][second] = cosine
        rows[first][second], rows[second][first] = -sine, sine
        rotation = be.stack([be.stack(row, axis=-1) for row in rows], axis=-2)
        self.p = be.matmul(rotation, self.p)

    def rotate_x(self, rx: ScalarOrArray) -> None:
        """Rotate ray coordinates and output electric fields about x."""
        super().rotate_x(rx)
        self._rotate_field_rows(1, 2, rx)

    def rotate_y(self, ry: ScalarOrArray) -> None:
        """Rotate ray coordinates and output electric fields about y."""
        super().rotate_y(ry)
        self._rotate_field_rows(2, 0, ry)

    def rotate_z(self, rz: ScalarOrArray) -> None:
        """Rotate ray coordinates and output electric fields about z."""
        super().rotate_z(rz)
        self._rotate_field_rows(0, 1, rz)

    def get_output_field(self, E: be.ndarray) -> be.ndarray:
        """Transport a Cartesian launch field into the current ray frame.

        Args:
            E (be.ndarray): Input Cartesian fields, shape (N, 3), expressed in
                the fixed launch frame, using the active backend.

        Returns:
            be.ndarray: Shape (N, 3) fields including Jones effects but without
            launch-intensity or scalar-attenuation scaling. Rays with zero
            retained scalar power return zero. Use ``get_exit_fields`` for
            power-scaled fields for a source polarization state.

        """
        # Mask operands before multiplication, not a NaN field afterwards. A
        # clipped ray may later miss geometry and acquire an invalid matrix;
        # it carries no field. Keep invalid matrices on powered rays visible.
        extinct = self._i0 == 0
        matrix = be.where(extinct[:, None, None], be.zeros_like(self.p), self.p)
        field = be.where(extinct[:, None], be.zeros_like(E), E)
        return be.mult_p_E(matrix, field)

    def attenuate(self, factor: ScalarOrArray) -> None:
        """Apply scalar intensity loss to current and retained ray power.

        Args:
            factor: Scalar or shape (N,) intensity factor, as in
                ``RealRays.attenuate``. Exit-field amplitudes subsequently
                include its square root; the transport matrix is unchanged.

        A state blocked by a polarizer can have zero current intensity while
        retaining power for another state. This operation preserves that
        distinction; only zero retained scalar power permanently stays dark.
        """
        # Use the incident scalar power, not intensity for the last evaluated
        # polarization: changing the input state may legitimately transmit light.
        factor = be.where(self._i0 == 0, be.zeros_like(self._i0), factor)
        super().attenuate(factor)
        self._i0 = self._i0 * factor

    def clip(self, condition: BEArray) -> None:
        """Keep rejected rays dark for all later source-state evaluations.

        Args:
            condition: Scalar or shape (N,) mask; nonzero entries extinguish
                both current intensity and retained scalar power.
        """
        super().clip(condition)
        self._i0 = be.where(be.array(condition) != 0, be.zeros_like(self._i0), self._i0)

    def _compute_unscaled_exit_fields(
        self, state: PolarizationState | None
    ) -> list[be.ndarray]:
        """Compute the unscaled exit electric field(s) for the rays.

        Args:
            state (PolarizationState | None): The polarization state.

        Returns:
            list[be.ndarray]: A list of unscaled 3D electric field arrays.
        """
        if state is not None and state.is_polarized:
            E0 = self._get_3d_electric_field(state)
            E1 = self.get_output_field(E0)
            return [E1]
        else:
            state_x = PolarizationState(
                is_polarized=True,
                Ex=1.0,
                Ey=0.0,
                phase_x=0.0,
                phase_y=0.0,
            )
            E0_x = self._get_3d_electric_field(state_x)
            E1_x = self.get_output_field(E0_x)

            state_y = PolarizationState(
                is_polarized=True,
                Ex=0.0,
                Ey=1.0,
                phase_x=0.0,
                phase_y=0.0,
            )
            E0_y = self._get_3d_electric_field(state_y)
            E1_y = self.get_output_field(E0_y)

            return [E1_x, E1_y]

    def get_exit_fields(self, state: PolarizationState | None) -> list[be.ndarray]:
        """Compute output fields including launch power and scalar losses.

        Args:
            state (PolarizationState | None): Incident state in each ray's
                transverse launch basis. None denotes unpolarized light.

        Returns:
            list[be.ndarray]: A list of shape (N, 3) fields in the current
            output frame. For polarized
            light, the list contains a single array. For unpolarized light, the
            list contains two orthogonal, incoherently superimposed arrays, each
            scaled down by 1/sqrt(2). Launch intensity and all retained scalar
            losses scale amplitudes by their square root. Sum the squared
            field norms to obtain the intensity for this source state; do not
            apply the scalar losses again. This method does not change ``i``.
        """
        fields = self._compute_unscaled_exit_fields(state)
        # Extinct fields are already zero. Avoid sqrt(0)'s infinite derivative
        # on that branch so live-field gradients do not acquire NaNs.
        power = be.where(self._i0 == 0, be.ones_like(self._i0), self._i0)
        scale_factor = be.unsqueeze_last(be.sqrt(power / len(fields)))
        return [E1 * scale_factor for E1 in fields]

    def update_intensity(self, state: PolarizationState):
        """Update ray intensity based on polarization state.

        Args:
            state (PolarizationState): The polarization state of the ray.

        Recomputes ``i`` from the transport matrix and retained scalar power.
        Repeated calls do not compound loss. Assigning ``i`` directly changes
        only the current evaluation and is overwritten by this method.

        """
        fields = self._compute_unscaled_exit_fields(state)
        intensity = be.zeros_like(self.i)
        for E1 in fields:
            intensity = intensity + be.sum(be.abs(E1) ** 2, axis=1)
        self.i = intensity * self._i0 / len(fields)

    @staticmethod
    def get_local_basis(
        k0: be.ndarray, k1: be.ndarray, normal: be.ndarray | None = None
    ) -> tuple[be.ndarray, be.ndarray, be.ndarray, be.ndarray]:
        """Get the local s, p0, p1 vectors and transforming matrices.

        Args:
            k0: (N, 3) array of pre-interaction ray directions.
            k1: (N, 3) array of post-interaction ray directions.
            normal: (N, 3) array of surface normals. A ray that is not bent, as
                between media of equal index, does not define the plane of
                incidence by itself; with the normal, s is perpendicular to that
                plane for such a ray too. Without it, s of an unbent ray is an
                arbitrary direction normal to the ray.

        Returns:
            tuple: (s, p0, p1, o_in, o_out) where s, p0, p1 are (N, 3) vectors
            and o_in, o_out are the projection matrices.
        """
        # find s-component
        s = be.cross(k0, k1)
        mag = be.linalg.norm(s, axis=1)

        # Below this the difference between k0 and k1 is mostly round-off, and so
        # is the direction of their cross product.
        tolerance = machine_eps(k0) ** 0.5

        if normal is not None:
            # k1 = a k0 + b n, so k0 x k1 = b (k0 x n) has the direction of k0 x n.
            s_normal = be.cross(k0, normal)
            unbent = mag < tolerance * be.linalg.norm(s_normal, axis=1)
            s = be.where(be.unsqueeze_last(unbent), s_normal, s)
            mag = be.linalg.norm(s, axis=1)

        # handle case when k0 is parallel to k1 and no plane is known
        mask = mag < tolerance
        if be.any(mask):
            x = be.broadcast_to(be.array([1.0, 0.0, 0.0]), k0[mask].shape)
            p_fallback = be.cross(k0[mask], x)

            p_norms = be.linalg.norm(p_fallback, axis=1)
            y = be.broadcast_to(be.array([0.0, 1.0, 0.0]), k0[mask].shape)
            p_fallback = be.where(
                be.unsqueeze_last(p_norms == 0), be.cross(k0[mask], y), p_fallback
            )

            s[mask] = be.cross(p_fallback, k0[mask])
            mag = be.linalg.norm(s, axis=1)

        s = s / be.unsqueeze_last(mag)

        # find p-component pre and post surface
        p0 = be.cross(k0, s)
        p1 = be.cross(k1, s)

        # othogonal transformation matrices
        o_in = be.stack((s, p0, k0), axis=1)
        o_out = be.stack((s, p1, k1), axis=2)

        return s, p0, p1, o_in, o_out

    def update(
        self,
        jones_matrix: BEArray | None = None,
        normal: tuple[BEArray, BEArray, BEArray] | None = None,
        reflect: bool = False,
    ):
        """Update polarization matrices after interaction with surface.

        Args:
            jones_matrix (be.ndarray, optional): Jones matrix representing the
                interaction with the surface. If not provided, the surface
                transports the field without loss: a transmitted field keeps
                its s and p components, and a reflected field is that of an
                ideal mirror.
            normal (tuple, optional): The x, y and z components of the surface
                normals. Pass them when the Jones matrix refers to the plane of
                incidence; see ``get_local_basis``.
            reflect (bool, optional): Whether the surface reflects the rays. Only
                used without a Jones matrix. Defaults to False.

        """
        # merge k-vector components into matrix for speed
        k0 = be.stack([self.L0, self.M0, self.N0]).T
        k1 = be.stack([self.L, self.M, self.N]).T

        if normal is not None:
            normal = be.stack([n * be.ones_like(self.L) for n in normal]).T

        s, p0, p1, o_in, o_out = self.get_local_basis(k0, k1, normal)

        # compute polarization matrix for surface
        if jones_matrix is None:
            if reflect:
                # The field along an ideal mirror is reversed: r_s = -1. As p
                # turns with the ray, r_p = +1, the limit of the Fresnel
                # coefficients for a perfect conductor. Equal signs would turn
                # the field near normal incidence by an angle that depends on
                # the plane of incidence.
                o_in = o_in * be.array([[-1.0], [1.0], [-1.0]])
            p = be.matmul(o_out, o_in)
        else:
            p = be.batched_chain_matmul3(o_out, jones_matrix, o_in)

        # update polarization matrices of rays
        self.p = be.matmul(p, self.p)

    def _get_3d_electric_field(self, state: PolarizationState) -> be.ndarray:
        """Get 3D electric fields given polarization state and initial rays.

        Args:
            state (PolarizationState): The polarization state of the rays.

        Returns:
            be.ndarray: The 3D electric fields.

        """
        k = be.stack([self._L0, self._M0, self._N0]).T

        # TODO - efficiently handle case when k parallel to x-axis
        x = be.broadcast_to(be.array([1.0, 0.0, 0.0]), k.shape)
        p = be.cross(k, x)

        norms = be.linalg.norm(p, axis=1)
        if be.any(norms == 0):
            raise ValueError("k-vector parallel to x-axis is not currently supported.")

        p = p / be.unsqueeze_last(norms)

        s = be.cross(p, k)

        E = (
            state.Ex * be.exp(1j * state.phase_x) * s
            + state.Ey * be.exp(1j * state.phase_y) * p
        )

        return E
