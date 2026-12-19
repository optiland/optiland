"""Optimization-problem builder for a starting point."""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.optimization import OptimizationProblem

if TYPE_CHECKING:
    from optiland.optic import Optic


def _is_curved(optic: Optic, surface_number: int) -> bool:
    radius = float(be.to_numpy(optic.surfaces[surface_number].geometry.radius))
    return bool(be.isfinite(radius))


def _is_glass_gap(optic: Optic, surface_number: int) -> bool:
    """Whether the gap after ``surface_number`` is filled with glass."""
    material = optic.surfaces[surface_number].material_post
    wavelength = optic.wavelengths.primary_wavelength.value
    index = float(be.to_numpy(material.n(wavelength)).ravel()[0])
    return index > 1.0 + 1e-6


def build_problem(
    optic: Optic,
    efl: float,
    max_ttl: float | None = None,
    min_bfd: float | None = None,
    num_rays: int = 5,
    min_center_thickness: float | None = None,
    min_edge_thickness: float | None = None,
) -> OptimizationProblem:
    """Build the default optimization problem for a starting point.

    Variables are every curved radius and every thickness except the object
    and image surfaces. Glasses stay fixed. Operands are the EFL (target),
    RMS spot size over all fields and wavelengths (target 0), TTL (upper
    bound), BFD (lower bound, the last gap) and glass center and edge
    thickness (lower bounds).

    Args:
        optic: The lens to optimize.
        efl: Target effective focal length in mm.
        max_ttl: Upper bound on total track in mm, if any.
        min_bfd: Lower bound on back focal distance in mm, if any.
        num_rays: Hexapolar rings for the RMS spot operands.
        min_center_thickness: Minimum glass center thickness in mm. Default
            2 % of ``efl``.
        min_edge_thickness: Minimum glass edge thickness in mm. Default 1 %
            of ``efl``.

    Returns:
        The configured problem.
    """
    min_ct = 0.02 * efl if min_center_thickness is None else min_center_thickness
    min_et = 0.01 * efl if min_edge_thickness is None else min_edge_thickness
    last = optic.surfaces.num_surfaces - 1  # image surface
    problem = OptimizationProblem()
    data = {"optic": optic}

    for s in range(1, last):
        if _is_curved(optic, s):
            problem.add_variable(optic, "radius", surface_number=s)
        problem.add_variable(optic, "thickness", surface_number=s, min_val=0.0)

    problem.add_operand("f2", target=efl, weight=1.0, input_data=data)
    for hx, hy in optic.fields.get_field_coords():
        for wl in optic.wavelengths.get_wavelengths():
            problem.add_operand(
                "rms_spot_size",
                target=0.0,
                weight=1.0,
                input_data={
                    "optic": optic,
                    "surface_number": -1,
                    "Hx": hx,
                    "Hy": hy,
                    "num_rays": num_rays,
                    "wavelength": wl,
                    "distribution": "hexapolar",
                },
            )
    if max_ttl is not None:
        problem.add_operand("total_track", max_val=max_ttl, weight=1.0, input_data=data)
    if min_bfd is not None:
        problem.add_operand(
            "center_thickness",
            min_val=min_bfd,
            weight=1.0,
            input_data={"optic": optic, "surface_number": last - 1},
        )
    for s in range(1, last):
        if _is_glass_gap(optic, s):
            gap = {"optic": optic, "surface_number": s}
            problem.add_operand("center_thickness", min_val=min_ct, input_data=gap)
            problem.add_operand("edge_thickness", min_val=min_et, input_data=gap)
    return problem
