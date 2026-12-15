"""Small planar display meshes with explicit aperture boundaries and holes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

import optiland.backend as be
from optiland.geometries.plane import Plane
from optiland.geometries.standard import StandardGeometry
from optiland.physical_apertures import (
    EllipticalAperture,
    OffsetRadialAperture,
    RadialAperture,
    RectangularAperture,
)
from optiland.visualization.system.utils import transform_3d

if TYPE_CHECKING:
    from optiland.visualization.system.surface import Surface3D


def _is_planar(geometry: object) -> bool:
    """Whether *geometry* is a plane or a standard surface of infinite radius."""
    if type(geometry) is Plane:
        return True
    if type(geometry) is not StandardGeometry:
        return False
    return bool(np.isinf(be.to_numpy(geometry.radius)).all())


def _rectangular_cells(aperture: RectangularAperture) -> tuple[np.ndarray, np.ndarray]:
    """Return the corner coordinates and the single quad of a rectangle."""
    left, right, bottom, top = map(float, aperture.extent)
    coordinates = np.array(
        [(left, bottom, 0), (right, bottom, 0), (right, top, 0), (left, top, 0)]
    )
    return coordinates, np.array([[0, 1, 2, 3]], dtype=np.int64)


def _outline_extents(
    view: Surface3D, aperture: object
) -> tuple[float, float, float, np.ndarray] | None:
    """Return ``(a, b, inner_radius, center)`` of a supported round boundary."""
    center = np.zeros(2)
    inner_radius = 0.0
    if aperture is None:
        a = b = float(view.extent)
    elif type(aperture) in (RadialAperture, OffsetRadialAperture):
        a = b = float(aperture.r_max)
        inner_radius = float(aperture.r_min)
        if type(aperture) is OffsetRadialAperture:
            center[:] = float(aperture.offset_x), float(aperture.offset_y)
    elif type(aperture) is EllipticalAperture:
        if aperture.offset_x != 0 or aperture.offset_y != 0:
            return None
        a, b = float(aperture.a), float(aperture.b)
    else:
        return None
    return a, b, inner_radius, center


def _outline_is_valid(a: float, b: float, inner_radius: float, center) -> bool:
    """Whether the outline is finite, positive and leaves a valid inner hole."""
    if not np.isfinite([a, b, inner_radius, *center]).all() or min(a, b) <= 0:
        return False
    return 0 <= inner_radius < min(a, b)


def _circular_cells(
    a: float, b: float, inner_radius: float, center: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return coordinates and cells of a 256-sided disk or annulus."""
    theta = np.arange(256) * (2 * np.pi / 256)
    unit = np.column_stack((np.cos(theta), np.sin(theta)))
    outer = unit * (a, b) + center
    indices = np.arange(256, dtype=np.int64)
    following = (indices + 1) % 256
    if inner_radius:
        xy = np.vstack((outer, unit * inner_radius + center))
        connectivity = np.column_stack(
            (indices, following, following + 256, indices + 256)
        )
    else:
        xy = np.vstack((outer, center))
        connectivity = np.column_stack(
            (np.full(256, 256, dtype=np.int64), indices, following)
        )
    return np.column_stack((xy, np.zeros(len(xy)))), connectivity


def _planar_cells(view: Surface3D) -> tuple[np.ndarray, np.ndarray] | None:
    """Return mesh coordinates and cells for the aperture, or ``None``."""
    aperture = view.surf.aperture
    if type(aperture) is RectangularAperture:
        return _rectangular_cells(aperture)
    outline = _outline_extents(view, aperture)
    if outline is None or not _outline_is_valid(*outline):
        return None
    return _circular_cells(*outline)


def _planar_actor(
    view: Surface3D, coordinates: np.ndarray, connectivity: np.ndarray
) -> vtk.vtkActor:
    """Build the posed actor for planar cells."""
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(coordinates.astype(np.float32), deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(
        numpy_to_vtkIdTypeArray(
            np.arange(len(connectivity) + 1, dtype=np.int64) * connectivity.shape[1],
            deep=True,
        ),
        numpy_to_vtkIdTypeArray(connectivity.ravel(), deep=True),
    )
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetPolys(cells)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(polydata)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    view._configure_material(actor)
    return transform_3d(actor, view.surf)


def compact_planar_face(view: Surface3D) -> vtk.vtkActor | None:
    """Return a planar actor, or None when the existing mesh must be retained.

    A plane needs its boundary and planar cells, not a 256-by-256 sag grid.
    Curved/custom geometries and composite apertures retain their normal meshes.
    Circular boundaries use the existing revolution's 256 angular intervals.
    """
    if not _is_planar(view.surf.geometry):
        return None
    cells = _planar_cells(view)
    if cells is None or not np.isfinite(cells[0]).all():
        return None
    return _planar_actor(view, *cells)
