"""FirstOrderSection — first-order / paraxial properties.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland.prescription._formatting import safe_eval
from optiland.prescription.document import KeyValueBlock, Section
from optiland.prescription.sections.base import BaseSection

if TYPE_CHECKING:
    from optiland._types import ScalarOrArray
    from optiland.optic.optic import Optic


def _back_focal_length(optic: Optic) -> ScalarOrArray:
    """Distance from the last surface before the image to the back focal point.

    ``Paraxial.F2`` is measured from the image surface, so it changes when only
    the image surface moves.

    Args:
        optic: The optical system to describe.

    Returns:
        The signed distance along the unfolded axis.
    """
    # A ray that enters parallel to the axis at height 1 leaves the last surface
    # at height A with slope C.
    matrix = optic.paraxial.ray_transfer_matrix(1, optic.surfaces.num_surfaces - 2)
    return -matrix[0, 0] / matrix[1, 0]


class FirstOrderSection(BaseSection):
    """Produces the 'First-Order Properties' section."""

    def build(self, optic: Optic) -> Section:
        """Build the First-Order Properties section.

        The front and back focal lengths are measured from the first surface and
        from the last surface before the image. The planes and pupils of object
        space are measured from the first surface, those of image space from the
        image surface.

        Args:
            optic: The optical system to describe.

        Returns:
            Section containing a KeyValueBlock of paraxial properties.
        """
        p = optic.paraxial
        rows = [
            ("Effective Focal Length (EFL)", safe_eval(lambda: p.f2())),
            ("Front Focal Length (FFL)", safe_eval(lambda: p.F1())),
            ("Back Focal Length (BFL)", safe_eval(lambda: _back_focal_length(optic))),
            ("Front Principal Plane (P1)", safe_eval(lambda: p.P1())),
            ("Back Principal Plane (P2)", safe_eval(lambda: p.P2())),
            ("Front Nodal Plane (N1)", safe_eval(lambda: p.N1())),
            ("Back Nodal Plane (N2)", safe_eval(lambda: p.N2())),
            ("Image-Space F/#", safe_eval(lambda: p.FNO())),
            ("Entrance Pupil Diameter", safe_eval(lambda: p.EPD())),
            ("Entrance Pupil Location", safe_eval(lambda: p.EPL())),
            ("Exit Pupil Diameter", safe_eval(lambda: p.XPD())),
            ("Exit Pupil Location", safe_eval(lambda: p.XPL())),
            ("Transverse Magnification", safe_eval(lambda: p.magnification())),
            ("Lagrange Invariant", safe_eval(lambda: p.invariant())),
        ]
        return Section(
            title="First-Order Properties",
            blocks=[KeyValueBlock(rows=rows)],
        )
