"""The order of the tilts of a Zemax coordinate break.

With order flag (``PARM 6``) 0, a break tilts about X, then the new Y, then the new
Z: the matrix ``Rx @ Ry @ Rz``. With any other value it tilts about Z, then the new
Y, then the new X: ``Rz @ Ry @ Rx``, which is what ``CoordinateSystem`` does with its
own angles. In SciPy's notation these are the sequences ``"XYZ"`` and ``"xyz"``.
"""

from __future__ import annotations

import warnings

from scipy.spatial.transform import Rotation


def reorder_tilts(
    tilts_deg: tuple[float, float, float], from_order: str, to_order: str
) -> tuple[float, float, float]:
    """Give the angles of the same rotation in another Euler sequence.

    Args:
        tilts_deg: Angles about x, y and z, in degrees.
        from_order: SciPy sequence of ``tilts_deg``, ``"XYZ"`` or ``"xyz"``.
        to_order: SciPy sequence of the result, ``"XYZ"`` or ``"xyz"``.

    Returns:
        Angles about x, y and z in degrees. With at most one tilt that is not zero
        the two sequences agree, and the angles are returned as they are.
    """
    if sum(tilt != 0.0 for tilt in tilts_deg) <= 1:
        return tilts_deg
    with warnings.catch_warnings():
        # At gimbal lock SciPy picks one of the pairs of angles that give the
        # same rotation, which is all that is needed here.
        warnings.filterwarnings("ignore", message="Gimbal lock")
        angles = Rotation.from_euler(from_order, tilts_deg, degrees=True).as_euler(
            to_order, degrees=True
        )
    return tuple(float(angle) for angle in angles)
