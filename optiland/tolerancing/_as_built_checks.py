"""What the as-built model can describe.

``AsBuiltMeritBlock`` calls these checks when it is created, because an error
inside an evaluation would only show as failed rows. Each error names the item
that is not supported.

Kramer Harrison, 2026
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland.interactions.refractive_reflective_model import (
    RefractiveReflectiveModel,
)
from optiland.interactions.thin_lens_interaction_model import ThinLensInteractionModel
from optiland.optimization.failure import ConfigurationError
from optiland.propagation.homogeneous import HomogeneousPropagation
from optiland.tolerancing.multiconfig import STANDARD_PICKUPS, MultiConfigTolerancing
from optiland.tolerancing.registry import ToleranceType, tolerance_registry
from optiland.tolerancing.tolerance import Tolerance

if TYPE_CHECKING:
    from collections.abc import Sequence

    from optiland._types import BEArray
    from optiland.optic import Optic
    from optiland.optimization.variable import Variable
    from optiland.tolerancing.core import Tolerancing

# Compensator variables whose effect a tolerance type describes under another
# name. Only the direction of the effect is used, not its size, so the unit of
# the variable does not matter.
_COMPENSATOR_TYPES = {
    "decenter": "surface_decenter",
    "tilt": "surface_tilt",
    "reciprocal_radius": "radius",
}


_INTERACTIONS = (RefractiveReflectiveModel, ThinLensInteractionModel)


def to_numpy(values: BEArray) -> np.ndarray:
    """Return a detached NumPy copy of a backend array."""
    return be.to_numpy(values.detach() if hasattr(values, "detach") else values)


def supported_tolerances(tolerancing: Tolerancing) -> list[Tolerance]:
    """Return the tolerances of a problem.

    Raises:
        ConfigurationError: If there are none, or if the problem has another
            kind of perturbation or compensator.
    """
    if isinstance(tolerancing, MultiConfigTolerancing):
        raise ConfigurationError(
            "Multi-configuration tolerancing is not supported by the as-built merit."
        )
    if tolerancing.quick_focus is not None:
        raise ConfigurationError(
            "The 'quick_focus' compensator is not supported: it focuses one field "
            "for the smallest spot, not all fields for the smallest wavefront "
            "error. Use the thickness in front of the image as the compensator."
        )
    if not tolerancing.perturbations:
        raise ConfigurationError("The tolerancing problem has no tolerances.")
    for item in tolerancing.perturbations:
        if not isinstance(item, Tolerance):
            raise ConfigurationError(
                f"Perturbation {item.label!r} is not supported: it has no limits "
                "around the nominal design. Use add_tolerance()."
            )
    return list(tolerancing.perturbations)


def compensator_type(optic: Optic, variable: Variable) -> ToleranceType:
    """Return the tolerance type that has the effect of a compensator.

    Raises:
        ConfigurationError: If there is none, or the variable belongs to
            another optic.
    """
    name = _COMPENSATOR_TYPES.get(variable.type, variable.type)
    if variable.optic is not optic or name not in tolerance_registry:
        raise ConfigurationError(f"Compensator '{variable}' is not supported.")
    if variable.min_val is not None or variable.max_val is not None:
        warnings.warn(
            f"The as-built merit ignores the bounds of compensator '{variable}'.",
            stacklevel=4,
        )
    try:
        return tolerance_registry.get(name)(optic, **variable.kwargs)
    except (TypeError, ValueError) as error:
        raise ConfigurationError(
            f"Compensator '{variable}' is not supported: {error}"
        ) from None


def check_optic(optic: Optic, types: Sequence[ToleranceType]) -> None:
    """Check that nothing but the compensators reacts to a deviation.

    Args:
        optic: The optic.
        types: The tolerances and the compensators.

    Raises:
        ConfigurationError: If a solve or a pickup would react, or if the
            optic has a surface or a material that the model does not describe.
    """
    if np.isfinite(_number(optic.surfaces[-1].geometry.radius)):
        raise ConfigurationError(
            "A curved image surface is not supported by the as-built merit."
        )
    if len(optic.solves.solves):
        raise ConfigurationError(
            "Solves are not supported by the as-built merit: they would correct "
            "deviations in a trial. Remove them, and use a compensator if the "
            "adjustment is real."
        )
    count = optic.surfaces.num_surfaces
    changed = {(k % count, name) for kind in types for k, name in kind.pickup_targets()}
    for pickup in optic.pickups.pickups:
        ends = {pickup.source_surface_idx % count, pickup.target_surface_idx % count}
        linked = {
            k
            for k, name in changed
            # an attribute path can name any of them in another way
            if k in ends
            and (name == pickup.attr_type or pickup.attr_type not in STANDARD_PICKUPS)
        }
        if linked:
            raise ConfigurationError(
                f"The {pickup.attr_type!r} pickup from surface "
                f"{pickup.source_surface_idx} to surface {pickup.target_surface_idx} "
                "is not supported: a tolerance or compensator changes surface "
                f"{min(linked)}, and the pickup would link the errors of two "
                "surfaces."
            )
    for number, surface in enumerate(optic.surfaces):
        if surface.geometry.cs.reference_cs is not None:
            raise ConfigurationError(
                f"Surface {number} is placed relative to another coordinate system, "
                "which is not supported by the as-built merit."
            )
        if number and type(surface.interaction_model) not in _INTERACTIONS:
            raise ConfigurationError(
                f"The diffractive or phase surface {number} is not supported by the "
                "as-built merit."
            )
        model = surface.material_post.propagation_model
        if not isinstance(model, HomogeneousPropagation):
            raise ConfigurationError(
                f"The gradient-index material after surface {number} is not "
                "supported by the as-built merit."
            )


def _number(value: BEArray | float) -> float:
    """Return a scalar of the backend as a float."""
    return float(np.ravel(to_numpy(be.array(value)))[0])


def looks_the_same_from_both_sides(optic: Optic) -> bool:
    """Return whether half a turn about the z axis leaves the lens as it is.

    Then a field point and its mirror image have the same nominal wavefront.
    """
    # points at several distances, in no plane of symmetry
    radius = 0.5 * abs(_number(optic.paraxial.EPD()))
    x = radius * be.array([0.9, 0.3, -0.5, 0.2, -0.05])
    y = radius * be.array([0.2, 0.7, 0.6, -0.1, 0.07])
    for surface in optic.surfaces:
        cs = surface.geometry.cs
        if any(abs(_number(v)) > 1e-12 for v in (cs.x, cs.y, cs.rx, cs.ry)):
            return False
        sides = [to_numpy(surface.geometry.sag(s * x, s * y)) for s in (1, -1)]
        # a small surface ends before the outer points: no sag on either side
        if not np.allclose(*sides, rtol=0, atol=1e-7, equal_nan=True):
            return False
    return True
