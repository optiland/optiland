"""Prepare owned layout geometry in the calculation process.

Existing plotters run against an isolated, noninteractive Matplotlib figure or
render-free VTK collector. Only copied numerical arrays and plain metadata leave
the process: no figure, artist, actor, render context, or Optic is transported.
"""

from __future__ import annotations

import numpy as np

import optiland.backend as be
from optiland_gui.services.job_records import check_cancelled
from optiland_gui.services.layout_rays import trace_layout_rays
from optiland_gui.utils.plot_theme import style_figure


def _surface_indices(component, indices):
    if hasattr(component, "surfaces"):
        return tuple(indices[id(surface.surf)] for surface in component.surfaces)
    surface = getattr(component, "surf", component)
    index = indices.get(id(surface))
    return () if index is None else (index,)


def _ray_primitives(paths: list[dict]) -> list[dict]:
    """Return one line primitive per traced ray path."""
    primitives = []
    for path in paths:
        item = {
            "kind": "line",
            "xy": path["xyz"][:, [2, 1]],
            "role": "ray",
            "surfaces": (),
            "chief": path["chief"],
            "color_index": path["color_index"],
            "linewidth": 1.0,
            "linestyle": path.get("linestyle", "-"),
            "label": "Chief ray" if path["chief"] else "_nolegend_",
        }
        if path.get("color") is not None:
            item["color"] = path["color"]
        primitives.append(item)
    return primitives


def _surface_views_2d(system) -> dict:
    """Map surface identity to the 2D view that draws it."""
    from optiland.visualization.system.lens import Lens2D
    from optiland.visualization.system.surface import Surface2D

    views = {}
    for component in system.components:
        if isinstance(component, Lens2D):
            views.update((id(item.surf), item) for item in component.surfaces)
        elif isinstance(component, Surface2D):
            views[id(component.surf)] = component
    return views


def _line_primitives(axes, artists: dict, indices: dict) -> list[dict]:
    """Copy the plotted outline lines with their surface ownership."""
    primitives = []
    for line in axes.lines:
        component = artists.get(line)
        role = "aperture" if id(component) in indices else "surface"
        primitives.append(
            {
                "kind": "line",
                "xy": line.get_xydata().copy(),
                "role": role,
                "surfaces": _surface_indices(component, indices),
                "linewidth": line.get_linewidth(),
                "linestyle": line.get_linestyle(),
                "label": line.get_label(),
            }
        )
    return primitives


def _polygon_primitives(axes, artists: dict, indices: dict) -> list[dict]:
    """Copy the plotted lens polygons with their surface ownership."""
    primitives = []
    for patch in axes.patches:
        component = artists.get(patch)
        if not hasattr(patch, "get_xy"):
            raise ValueError("This component needs a numerical 2D layout adapter.")
        owned = _surface_indices(component, indices)
        pairs = getattr(component, "artist_surfaces", {})
        if patch in pairs:
            owned = tuple(indices[id(surface)] for surface in pairs[patch])
        primitives.append(
            {
                "kind": "polygon",
                "xy": patch.get_xy().copy(),
                "role": "lens",
                "surfaces": owned,
                "linewidth": patch.get_linewidth(),
            }
        )
    return primitives


def _lens_boundaries(system, indices: dict) -> dict:
    """Return the sag boundary (z, y) of every lens surface by surface index."""
    from optiland.visualization.system.lens import Lens2D

    boundaries = {}
    for component in system.components:
        if isinstance(component, Lens2D):
            sags = component._compute_sag()
            for surface, (_x, y, z) in zip(component.surfaces, sags, strict=True):
                boundaries[indices[id(surface.surf)]] = (
                    be.to_numpy(z).copy(),
                    be.to_numpy(y).copy(),
                )
    return boundaries


def _reference_markers(optic, rays, boundaries: dict, views: dict) -> dict:
    """Return reference outlines of surfaces without a lens boundary.

    Reference markers are available only on demand for editor highlighting.
    They are never added to the ordinary physical layout or ray path.
    """
    from optiland.visualization.system.surface import Surface2D
    from optiland.visualization.system.utils import transform

    references = {}
    for index, surface in enumerate(optic.surfaces):
        if index in boundaries or getattr(surface, "is_infinite", False):
            continue
        item = views.get(id(surface))
        if item is None:
            item = Surface2D(surface, rays.r_extent[index])
        projection = "XY" if item._is_face_on("YZ") else "YZ"
        x, y, z = item._compute_sag(projection)
        _, y, z = transform(x, y, z, surface, is_global=False)
        references[index] = (be.to_numpy(z).copy(), be.to_numpy(y).copy())
    return references


def _annotation_payload(axes) -> list[dict]:
    """Copy the arrow annotations of the layout axes."""
    from matplotlib.text import Annotation

    return [
        {
            "xy": tuple(text.xy),
            "xytext": tuple(text.get_position()),
            "arrowprops": dict(text.arrowprops),
        }
        for text in axes.texts
        if isinstance(text, Annotation) and text.arrowprops
    ]


def prepare_2d(snapshot, parameters, progress, cancelled):
    """Return themed-independent 2D primitives and surface/body ownership."""
    from matplotlib.figure import Figure

    progress("Restoring optical snapshot")
    axes = style_figure(Figure()).add_subplot()
    return layout_2d(snapshot.restore(), parameters, progress, cancelled, axes)


def layout_2d(optic, parameters, progress, cancelled, axes):
    """Return the 2D primitives of an optic that the caller owns.

    Args:
        optic: The lens.
        parameters: ``num_rays``, ``distribution`` and optionally ``color_mode``.
        progress: Progress callback of the lane.
        cancelled: Set when the result is no longer wanted.
        axes: Empty axes, or an ``OutlineRecorder``, that collects the outlines.
    """
    from optiland.visualization.system.rays import Rays2D
    from optiland.visualization.system.system import OpticalSystem

    indices = {id(surface): i for i, surface in enumerate(optic.surfaces)}
    rays = Rays2D(optic)
    progress("Tracing layout rays")
    paths = trace_layout_rays(
        rays,
        parameters["num_rays"],
        parameters["distribution"],
        progress,
        cancelled,
        color_mode=parameters.get("color_mode", "field"),
    )
    check_cancelled(cancelled)
    progress("Preparing optical outlines")
    system = OpticalSystem(optic, rays, projection="2d")
    artists = system.plot(axes)
    primitives = _ray_primitives(paths)
    surface_views = _surface_views_2d(system)
    primitives += _line_primitives(axes, artists, indices)
    primitives += _polygon_primitives(axes, artists, indices)
    boundaries = _lens_boundaries(system, indices)
    references = _reference_markers(optic, rays, boundaries, surface_views)
    annotations = _annotation_payload(axes)
    check_cancelled(cancelled)
    return {
        "name": optic.name,
        "primitives": primitives,
        "boundaries": boundaries,
        "references": references,
        "annotations": annotations,
        "extent": be.to_numpy(rays.r_extent).copy(),
        "extent_sources": {
            indices[identity]: item.extent_source
            for identity, item in surface_views.items()
            if hasattr(item, "extent_source")
        },
    }


class _ActorCollector:
    """Collect CPU-side actors without constructing a renderer or render window."""

    def __init__(self):
        self.actors = []

    def AddActor(self, actor):  # noqa: N802
        self.actors.append(actor)


class _Scene3D:
    """Accumulate owned ``(actor, role, surfaces)`` groups for the 3D layout."""

    def __init__(self, optic, rays, progress):
        self.optic = optic
        self.rays = rays
        self.progress = progress
        self.indices = {id(surface): i for i, surface in enumerate(optic.surfaces)}
        self.collector = _ActorCollector()
        self.groups = []
        self.surface_views = {}
        self.surface_faces = {}
        self.ray_color_overrides: set = set()

    def add_rays(self, paths) -> None:
        """Add each traced path as ordinary VTK ray actors."""
        for path in paths:
            before = len(self.collector.actors)
            self.rays._plot_single_line(
                self.collector, *path["xyz"].T, path["color_index"], path["field"]
            )
            if path.get("color") is not None:
                for actor in self.collector.actors[before:]:
                    actor.GetProperty().SetColor(*path["color"])
                    self.ray_color_overrides.add(actor)
        self.groups.extend((actor, "ray", ()) for actor in self.collector.actors)

    def add_components(self, system) -> None:
        """Add the actors of every optical component with their ownership."""
        from optiland.visualization.system.lens import Lens3D
        from optiland.visualization.system.surface import Surface3D
        from optiland_gui.services.planar_layout_mesh import compact_planar_face

        for index, component in enumerate(system.components):
            self.progress("Preparing 3D components", index, len(system.components))
            self.collector.actors = []
            if isinstance(component, Surface3D):
                face = compact_planar_face(component) or component.get_surface()
                self.collector.AddActor(face)
                self.surface_faces[self.indices[id(component.surf)]] = face
            else:
                component.plot(self.collector)
            body = isinstance(component, Lens3D)
            self._add_component_actors(component, body)
            if body:
                for surface in component.surfaces:
                    self.surface_views[self.indices[id(surface.surf)]] = surface
            elif isinstance(component, Surface3D):
                self.surface_views[self.indices[id(component.surf)]] = component

    def _add_component_actors(self, component, body: bool) -> None:
        """Group the collected actors of one component by owned surfaces."""
        component_surfaces = _surface_indices(component, self.indices)
        for actor in self.collector.actors:
            owned = getattr(component, "artist_surfaces", {}).get(actor)
            surfaces = (
                tuple(self.indices[id(surface)] for surface in owned)
                if owned
                else component_surfaces
            )
            self.groups.append((actor, "lens" if body else "surface", surfaces))
            if body:
                self.groups.append((_highlight_edges(actor), "body_edge", surfaces))

    def add_overlays(self) -> None:
        """Add face and boundary overlays prepared once beside the scene.

        Selection changes only visibility/material properties; no GUI-side sag
        or mesh work.
        """
        from optiland.visualization.system.surface import Surface3D
        from optiland_gui.services.planar_layout_mesh import compact_planar_face

        surfaces = self.optic.surfaces
        for index, surface in enumerate(surfaces):
            if getattr(surface, "is_infinite", False):
                continue
            self.progress("Preparing surface outlines", index, len(surfaces))
            view = self.surface_views.get(index)
            if view is None:
                extent = float(self.rays.r_extent[index])
                if not np.isfinite(extent) or extent <= 0:
                    extent = 0.1
                view = Surface3D(surface, extent)
            face = self.surface_faces.get(index)
            if face is None:
                face = compact_planar_face(view) or view.get_surface()
            self.groups.append((face, "face_highlight", (index,)))
            edges = _highlight_edges(face, boundary_only=True)
            self.groups.append((edges, "surface_edge", (index,)))


def _polydata_arrays(data) -> dict:
    """Copy the points, cells and normals of VTK polydata into NumPy arrays."""
    from vtk.util.numpy_support import vtk_to_numpy

    cells = {}
    for name, source in (
        ("polys", data.GetPolys()),
        ("lines", data.GetLines()),
        ("verts", data.GetVerts()),
        ("strips", data.GetStrips()),
    ):
        if source.GetNumberOfCells():
            cells[name] = (
                vtk_to_numpy(source.GetOffsetsArray()).copy(),
                vtk_to_numpy(source.GetConnectivityArray()).copy(),
            )
    normals = data.GetPointData().GetNormals()
    return {
        "points": vtk_to_numpy(data.GetPoints().GetData()).copy(),
        "cells": cells,
        "normals": None if normals is None else vtk_to_numpy(normals).copy(),
    }


def _mesh_record(
    actor,
    role: str,
    surfaces: tuple,
    rays,
    geometry_cache: dict,
    *,
    color_override: bool = False,
):
    """Return the plain mesh payload of one actor, or ``None`` if it is empty."""
    mapper = actor.GetMapper()
    mapper.Update()
    data = mapper.GetInput()
    if data is None or data.GetPoints() is None:
        return None
    geometry_key = data.GetAddressAsString("")
    if geometry_key not in geometry_cache:
        geometry_cache[geometry_key] = _polydata_arrays(data)
    matrix = actor.GetMatrix()
    prop = actor.GetProperty()
    color = tuple(prop.GetColor())
    color_index = min(
        range(len(rays._rgb_colors)),
        key=lambda i: np.linalg.norm(np.asarray(rays._rgb_colors[i]) - color),
    )
    return {
        **geometry_cache[geometry_key],
        "matrix": np.array(
            [[matrix.GetElement(i, j) for j in range(4)] for i in range(4)]
        ),
        "color": color,
        "color_index": color_index,
        "color_override": color_override,
        "opacity": prop.GetOpacity(),
        "ambient": prop.GetAmbient(),
        "diffuse": prop.GetDiffuse(),
        "specular": prop.GetSpecular(),
        "power": prop.GetSpecularPower(),
        "linewidth": prop.GetLineWidth(),
        "role": role,
        "surfaces": surfaces,
    }


def prepare_3d(snapshot, parameters, progress, cancelled):
    """Return VTK polydata arrays without any native rendering context."""
    from optiland.visualization.system.rays import Rays3D
    from optiland.visualization.system.system import OpticalSystem

    progress("Restoring optical snapshot")
    optic = snapshot.restore()
    rays = Rays3D(optic)
    scene = _Scene3D(optic, rays, progress)
    progress("Tracing 3D rays")
    # Keep the existing 24 rim rays and include the chief with ordinary VTK
    # ray styling and depth. There is no foreground/overlay actor.
    scene.add_rays(
        trace_layout_rays(
            rays,
            25,
            "ring",
            progress,
            cancelled,
            color_mode=parameters.get("color_mode", "field"),
        )
    )
    system = OpticalSystem(optic, rays, projection="3d")
    system._identify_components()
    scene.add_components(system)
    scene.add_overlays()
    meshes = []
    geometry_cache = {}
    for index, (actor, role, surfaces) in enumerate(scene.groups):
        progress("Preparing display arrays", index, len(scene.groups))
        mesh = _mesh_record(
            actor,
            role,
            surfaces,
            rays,
            geometry_cache,
            color_override=actor in scene.ray_color_overrides,
        )
        if mesh is not None:
            meshes.append(mesh)
    check_cancelled(cancelled)
    return {"name": optic.name, "meshes": _batch_ray_meshes(meshes)}


def _highlight_edges(actor, *, boundary_only=False):
    """Extract retained outline geometry in the worker, preserving world pose."""
    import vtk

    actor.GetMapper().Update()
    edges = vtk.vtkFeatureEdges()
    edges.SetInputData(actor.GetMapper().GetInput())
    edges.BoundaryEdgesOn()
    edges.NonManifoldEdgesOff()
    edges.ManifoldEdgesOff()
    edges.SetFeatureEdges(not boundary_only)
    edges.SetFeatureAngle(35)
    edges.ColoringOff()
    edges.Update()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(edges.GetOutput())
    outline = vtk.vtkActor()
    outline.SetMapper(mapper)
    outline.SetUserMatrix(actor.GetMatrix())
    outline.GetProperty().SetAmbient(1)
    outline.GetProperty().SetDiffuse(0)
    return outline


def _batch_ray_meshes(meshes):
    """Pack equal-style ray segments without changing vertices or connectivity.

    The public renderer can produce one actor per segment. Sending one polydata
    per style avoids hundreds of GUI-side actor allocations and draw calls.
    Optical body ownership and surface meshes remain separate.
    """
    groups = {}
    result = []
    for mesh in meshes:
        if mesh["role"] != "ray" or set(mesh["cells"]) != {"lines"}:
            result.append(mesh)
            continue
        key = tuple(
            mesh.get(name)
            for name in (
                "color",
                "color_index",
                "color_override",
                "opacity",
                "ambient",
                "diffuse",
                "specular",
                "power",
                "linewidth",
            )
        ) + (mesh["matrix"].tobytes(),)
        if key not in groups:
            groups[key] = []
            result.append(groups[key])
        groups[key].append(mesh)
    batched = []
    for item in result:
        if isinstance(item, dict):
            batched.append(item)
            continue
        points, offsets, connectivity = [], [np.array([0], dtype=np.int64)], []
        point_count = cell_size = 0
        for mesh in item:
            mesh_offsets, mesh_cells = mesh["cells"]["lines"]
            points.append(mesh["points"])
            offsets.append(mesh_offsets[1:] + cell_size)
            connectivity.append(mesh_cells + point_count)
            point_count += len(mesh["points"])
            cell_size += len(mesh_cells)
        batched.append(
            {
                **item[0],
                "points": np.concatenate(points),
                "cells": {
                    "lines": (np.concatenate(offsets), np.concatenate(connectivity))
                },
            }
        )
    return batched


def prepare_sag(snapshot, parameters, progress, cancelled):
    """Compute sag grid/profile arrays while keeping the embedded figure GUI-owned."""
    progress("Computing surface sag")
    optic = snapshot.restore()
    surface = optic.surfaces[parameters["surface_index"]]
    extent = parameters["max_extent"]
    coordinates = be.linspace(-extent, extent, 50)
    x, y = be.meshgrid(coordinates, coordinates)
    sag = surface.geometry.sag(x, y)
    profile_x = surface.geometry.sag(
        coordinates, be.full_like(coordinates, parameters["y_cross_section"])
    )
    profile_y = surface.geometry.sag(
        be.full_like(coordinates, parameters["x_cross_section"]), coordinates
    )
    check_cancelled(cancelled)
    return {
        "coordinates": be.to_numpy(coordinates).copy(),
        "sag": be.to_numpy(sag).copy(),
        "profile_x": be.to_numpy(profile_x).copy(),
        "profile_y": be.to_numpy(profile_y).copy(),
        "parameters": parameters,
    }
