"""Install prepared numerical layout data exclusively on the GUI thread."""

from __future__ import annotations

import matplotlib
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon

from optiland.visualization.themes import get_active_theme
from optiland_gui import gui_plot_utils
from optiland_gui.theme.tokens import MODES, resolve_tokens

#: Marks the chief of a bundle of one ray. Without it the layout has no rays.
_LONE_RAY = "lone-ray"


def present_2d(viewer, data, context, restyle=False, *, reset=False):
    """Reconstruct the 2D canvas and retain surface identities for highlighting."""
    gui_plot_utils.apply_gui_matplotlib_styles(viewer.current_theme)
    theme = get_active_theme().parameters
    viewer._is_plotting = True
    try:
        preserve = _preserves_view(viewer, context, restyle, reset)
        xlim, ylim = viewer.ax.get_xlim(), viewer.ax.get_ylim()
        _reset_2d_canvas(viewer)
        body_artists, surface_artists = _add_2d_primitives(viewer, data, context, theme)
        _add_2d_annotations(viewer, data, theme)
        _decorate_2d_axes(viewer, data)
        if preserve:
            viewer.ax.set_xlim(xlim)
            viewer.ax.set_ylim(ylim)
            viewer.ax.set_aspect("auto")
        else:
            viewer.ax.set_aspect("equal", adjustable="box")
        _install_2d_highlights(viewer, data, context, (body_artists, surface_artists))
        viewer.canvas.draw_idle()
        viewer._scene_document_id = context["document_id"]
    finally:
        viewer._is_plotting = False


def _view_change_requested(viewer, restyle):
    """Whether the current request or the user asks to keep the axis limits."""
    if restyle:
        return True
    return bool(
        viewer.preserve_zoom
        or viewer._preserve_next
        or viewer._user_initiated_view_change
    )


def _preserves_view(viewer, context, restyle, reset):
    """Whether the new scene keeps the limits of the document already shown."""
    same_document = (
        getattr(viewer, "_scene_document_id", None) == context["document_id"]
    )
    if not same_document or reset:
        return False
    return _view_change_requested(viewer, restyle)


def _reset_2d_canvas(viewer):
    """Clear the axes and restore the theme background before redrawing."""
    viewer.toolbar.finish_navigation()
    if hasattr(viewer, "clear_2d_highlights"):
        viewer.clear_2d_highlights()
    viewer.ax.clear()
    if hasattr(viewer, "connect_limit_callbacks"):
        viewer.connect_limit_callbacks()
    background = matplotlib.rcParams["figure.facecolor"]
    viewer.figure.set_facecolor(background)
    viewer.ax.set_facecolor(background)


def _add_2d_primitives(viewer, data, context, theme):
    """Draw polygons and lines, returning the body and surface artist maps."""
    body_artists, surface_artists = {}, {}
    chiefs = viewer._chief_ray_artists = []
    identities = context["surface_identities"]
    for item in data["primitives"]:
        owned = tuple(identities[i] for i in item["surfaces"])
        if item["kind"] == "polygon":
            body_artists[_add_2d_polygon(viewer, item, theme)] = owned
            continue
        line, color = _add_2d_line(viewer, item, theme)
        role = item["role"]
        if role == "surface" and len(owned) == 1:
            surface_artists[line] = owned[0]
        elif role == "ray" and item["chief"]:
            chiefs.append((line, color, item["linewidth"], line.get_zorder()))
    if all(item["chief"] for item in data["primitives"] if item["role"] == "ray"):
        for line, *_ in chiefs:
            line.set_gid(_LONE_RAY)
    return body_artists, surface_artists


def _add_2d_polygon(viewer, item, theme):
    """Add one lens body polygon and return its patch."""
    patch = Polygon(
        item["xy"],
        closed=True,
        facecolor=theme.get("lens.color", (0.8, 0.8, 0.8, 0.6)),
        edgecolor=theme.get("axes.edgecolor", "gray"),
        linewidth=item["linewidth"],
    )
    viewer.ax.add_patch(patch)
    return patch


def _line_color(role, item, theme):
    """Theme color of a line primitive from its role."""
    if role == "ray":
        if item.get("color") is not None:
            return item["color"]
        cycle = theme.get("ray_cycle", ["C0", "C1", "C2"])
        return cycle[item["color_index"] % len(cycle)]
    if role == "aperture":
        return "black"
    return theme.get("axes.edgecolor", "gray")


def _add_2d_line(viewer, item, theme):
    """Plot one line primitive and return the line with its color."""
    color = _line_color(item["role"], item, theme)
    (line,) = viewer.ax.plot(
        item["xy"][:, 0],
        item["xy"][:, 1],
        color=color,
        linewidth=item["linewidth"],
        linestyle=item["linestyle"],
        label=item["label"],
    )
    return line, color


def _add_2d_annotations(viewer, data, theme):
    """Draw the prepared annotation arrows."""
    for annotation in data["annotations"]:
        viewer.ax.annotate(
            "",
            xy=annotation["xy"],
            xytext=annotation["xytext"],
            arrowprops={
                **annotation["arrowprops"],
                "facecolor": theme.get("axes.edgecolor", "gray"),
            },
        )


def _decorate_2d_axes(viewer, data):
    """Set the title, labels, grid and autoscale of the 2D axes."""
    # The dock title already says "System Viewer": name the plot only when
    # the optic actually has a name.
    viewer.ax.set_title(f"{data['name']}" if data.get("name") else "")
    viewer.ax.set_xlabel("Z-axis (mm)")
    viewer.ax.set_ylabel("Y-axis (mm)")
    viewer.ax.grid(True, linestyle="--", alpha=0.7)
    viewer.ax.autoscale_view()


def _install_2d_highlights(viewer, data, context, artists):
    """Hand retained artists to the highlight controller when it exists.

    Args:
        viewer: The 2D viewer.
        data: Prepared layout with boundary and reference coordinates.
        context: Document context holding the surface identities.
        artists: ``(body_artists, surface_artists)`` maps.
    """
    # The interaction feature provides this seam; its absence requires no
    # calculation fallback or dependence on the combined feature branch.
    if not hasattr(viewer, "install_2d_highlight_bindings"):
        return
    identities = context["surface_identities"]
    body_artists, surface_artists = artists
    viewer.install_2d_highlight_bindings(
        body_artists,
        surface_artists,
        {identities[i]: xy for i, xy in data["boundaries"].items()},
        {identities[i]: xy for i, xy in data["references"].items()},
    )


#: Tween length bounds in milliseconds; the actual length follows the refresh rate.
PREVIEW_TWEEN_MIN_MS = 120
PREVIEW_TWEEN_MAX_MS = 250
#: Fraction of the axis span added around the fitted view.
PREVIEW_MARGIN = 0.06


class _PreviewState:
    """Artists and geometry the live preview keeps between frames."""

    def __init__(self, ax, theme, signature):
        self.ax = ax
        self.theme = theme
        self.signature = signature
        self.polygons = []  # (artist, current xy)
        self.lines = []
        self.ghost = []
        self.bounds = None  # fitted view target (x0, x1, y0, y1)
        self.keep = False
        self.anim = None
        self.start = None
        self.end = None
        self.start_view = None
        self.end_view = None


def _signature(data):
    return tuple((item["kind"], item.get("role")) for item in data["primitives"])


def _extent(arrays):
    """Return ``(x0, x1, y0, y1)`` of finite points over *arrays*, or ``None``."""
    import numpy as np

    boxes = []
    for xy in arrays:
        xy = np.asarray(xy, dtype=float)
        xy = xy[np.isfinite(xy).all(axis=1)] if xy.size else xy
        if len(xy):
            boxes.append((*xy.min(axis=0), *xy.max(axis=0)))
    if not boxes:
        return None
    x0, y0, x1, y1 = (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )
    return x0, x1, y0, y1


def _with_margin(box):
    x0, x1, y0, y1 = box
    mx = max(x1 - x0, 1e-9) * PREVIEW_MARGIN
    my = max(y1 - y0, 1e-9) * PREVIEW_MARGIN
    return x0 - mx, x1 + mx, y0 - my, y1 + my


def _union(a, b):
    return min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])


def _contains(outer, inner):
    return (
        inner[0] >= outer[0]
        and inner[1] <= outer[1]
        and inner[2] >= outer[2]
        and inner[3] <= outer[3]
    )


def _frame_arrays(data, ghost):
    import numpy as np

    arrays = [np.asarray(item["xy"], dtype=float) for item in data["primitives"]]
    arrays += [
        np.asarray(item["xy"], dtype=float)
        for item in ghost["primitives"]
        if item["kind"] == "polygon"
    ]
    return arrays


def _resample(xy, count):
    """Resample a polyline to *count* vertices by normalized index position."""
    import numpy as np

    n = len(xy)
    if n == count:
        return xy
    src = np.linspace(0.0, 1.0, n)
    dst = np.linspace(0.0, 1.0, count)
    return np.column_stack([np.interp(dst, src, xy[:, k]) for k in range(2)])


def _set_view(viewer, ax, box):
    # The viewer reads limit changes as user navigation unless told otherwise.
    viewer._is_plotting = True
    try:
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[2], box[3])
    finally:
        viewer._is_plotting = False


def reset_preview_state(viewer):
    """Forget retained preview artists; the next frame rebuilds the canvas."""
    state = getattr(viewer, "_preview_state", None)
    if state is not None and state.anim is not None:
        state.anim.stop()
    viewer._preview_state = None
    viewer._preview_bounds = None


def _tween_duration(viewer):
    service = getattr(getattr(viewer, "connector", None), "_optimization_service", None)
    options = getattr(service, "preview_options", None) or {}
    try:
        interval = 1000.0 / max(float(options.get("frequency", 3)), 0.1)
    except (TypeError, ValueError):
        interval = 330.0
    return int(min(max(0.9 * interval, PREVIEW_TWEEN_MIN_MS), PREVIEW_TWEEN_MAX_MS))


def _apply_tween(viewer, state, t):
    """Write the geometry at eased progress *t* in ``[0, 1]`` to the artists."""
    if state.ax is not viewer.ax or viewer._preview_state is not state:
        return
    for slot, (artist, _xy) in enumerate(state.polygons):
        a, b = state.start["polygons"][slot], state.end["polygons"][slot]
        xy = b if a is None or t >= 1.0 else a + (b - a) * t
        artist.set_xy(xy)
        state.polygons[slot] = (artist, xy)
    for slot, (artist, _xy) in enumerate(state.lines):
        a, b = state.start["lines"][slot], state.end["lines"][slot]
        xy = b if a is None or t >= 1.0 else a + (b - a) * t
        artist.set_data(xy[:, 0], xy[:, 1])
        state.lines[slot] = (artist, xy)
    if state.end_view is not None and state.start_view is not None:
        a, b = state.start_view, state.end_view
        box = (
            b if t >= 1.0 else tuple(p + (q - p) * t for p, q in zip(a, b, strict=True))
        )
        _set_view(viewer, state.ax, box)
    viewer.canvas.draw_idle()


def _start_tween(viewer, state, animate):
    from PySide6.QtCore import QEasingCurve, QVariantAnimation

    if state.anim is not None:
        state.anim.stop()
    if not animate:
        _apply_tween(viewer, state, 1.0)
        return
    if state.anim is None:
        anim = QVariantAnimation(viewer)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.valueChanged.connect(
            lambda value, s=state: _apply_tween(viewer, s, float(value))
        )
        anim.finished.connect(lambda s=state: _apply_tween(viewer, s, 1.0))
        state.anim = anim
    state.anim.setDuration(_tween_duration(viewer))
    state.anim.start()


def _build_preview(viewer, data, context, ghost, keep):
    reset_preview_state(viewer)
    present_2d(viewer, data, context, reset=not keep)
    import numpy as np

    ax = viewer.ax
    theme = get_active_theme().parameters
    state = _PreviewState(ax, viewer.current_theme, _signature(data))
    state.keep = keep
    lines = list(ax.lines)
    patches = list(ax.patches)
    li = pi = 0
    for item in data["primitives"]:
        xy = np.asarray(item["xy"], dtype=float)
        if item["kind"] == "polygon":
            state.polygons.append((patches[pi], xy))
            pi += 1
        else:
            state.lines.append((lines[li], xy))
            li += 1
    edge = theme.get("axes.edgecolor", "gray")
    for item in ghost["primitives"]:
        if item["kind"] == "polygon":
            state.ghost.append(
                ax.add_patch(
                    Polygon(
                        item["xy"],
                        closed=True,
                        fill=False,
                        edgecolor=edge,
                        linestyle="--",
                        linewidth=1.1,
                        alpha=0.75,
                        zorder=1.5,
                    )
                )
            )
    if not keep:
        box = _extent(_frame_arrays(data, ghost))
        if box is not None:
            state.bounds = _with_margin(box)
            _set_view(viewer, ax, state.bounds)
            ax.set_aspect("equal", adjustable="box")
        viewer._preview_bounds = state.bounds
    viewer._preview_state = state
    viewer.canvas.draw_idle()


def _retarget_preview(viewer, state, data, ghost, keep, animate):
    import numpy as np

    polys, lines = [], []
    for item in data["primitives"]:
        xy = np.asarray(item["xy"], dtype=float)
        (polys if item["kind"] == "polygon" else lines).append(xy)
    start = {"polygons": [], "lines": []}
    for (_artist, cur), target in zip(state.polygons, polys, strict=True):
        start["polygons"].append(cur.copy() if cur.shape == target.shape else None)
    for (_artist, cur), target in zip(state.lines, lines, strict=True):
        if cur.shape == target.shape:
            start["lines"].append(cur.copy())
        elif len(cur) >= 2 and len(target) >= 2 and np.isfinite(cur).all():
            # A ray that vignettes changes vertex count: glide from a resampled
            # copy of its old path instead of snapping.
            start["lines"].append(_resample(cur, len(target)))
        else:
            start["lines"].append(None)
    state.start = start
    state.end = {"polygons": polys, "lines": lines}
    state.start_view = state.end_view = None
    if not keep and not state.keep and state.bounds is not None:
        frame = _extent(_frame_arrays(data, ghost))
        if frame is not None and not _contains(state.bounds, frame):
            # Grow only, with a margin so the view settles instead of creeping.
            state.bounds = _union(state.bounds, _with_margin(frame))
            viewer._preview_bounds = state.bounds
        xl, yl = state.ax.get_xlim(), state.ax.get_ylim()
        current = (xl[0], xl[1], yl[0], yl[1])
        if any(abs(p - q) > 1e-12 for p, q in zip(current, state.bounds, strict=True)):
            # Also finishes a limit glide an earlier frame left in flight.
            state.start_view, state.end_view = current, state.bounds
    _start_tween(viewer, state, animate)


def present_2d_preview(viewer, data, context, ghost, *, animate=True):
    """Show an optimizer candidate over a dashed ghost of the starting design.

    Artists persist between frames. A new frame with the same primitives glides
    from the geometry currently on screen (also mid-glide) to the new geometry
    with an ease-out curve of about 120 to 250 ms. A frame whose primitives
    differ, or a theme change, rebuilds the canvas instead.

    The view is fitted once to the ghost and first frame with a margin, then
    only grows, smoothly, when geometry leaves it. With *Preserve Zoom* or after
    a manual zoom/pan the limits are never touched.

    Args:
        viewer: The 2D viewer.
        data: Prepared candidate layout from ``prepare_2d``.
        context: ``document_id`` and ``surface_identities`` of the document.
        ghost: Prepared layout of the starting design.
        animate: Glide between frames; ``False`` jumps straight to the frame.
    """
    keep = bool(viewer.preserve_zoom or viewer._user_initiated_view_change)
    state = getattr(viewer, "_preview_state", None)
    if _preview_needs_rebuild(viewer, state, data):
        _build_preview(viewer, data, context, ghost, keep)
        return
    _retarget_preview(viewer, state, data, ghost, keep, animate)


def _preview_needs_rebuild(viewer, state, data):
    """Whether the retained preview artists cannot be retargeted to ``data``."""
    if state is None or state.ax is not viewer.ax:
        return True
    if state.theme != viewer.current_theme:
        return True
    if state.signature != _signature(data):
        return True
    return len(state.polygons) + len(state.lines) != len(data["primitives"])


def style_chief_rays(viewer):
    """Change retained 2D ray appearance without recalculation or axis changes."""
    show = viewer.show_chief_checkbox.isChecked()
    highlight = viewer.chief_ray_checkbox.isChecked()
    # Keep the chief distinct from the theme's selection/hover accents and
    # green rays, including under red-green color-vision deficiencies.
    mode = viewer.current_theme if viewer.current_theme in MODES else "dark"
    blue = resolve_tokens(mode)["text-primary"]
    for line, color, width, order in viewer._chief_ray_artists:
        line.set_visible(show or line.get_gid() == _LONE_RAY)
        line.set_color(blue if highlight else color)
        line.set_linewidth(1.8 if highlight else width)
        line.set_zorder(5 if highlight else order)
    viewer.canvas.draw_idle()


def present_3d(viewer, data, context, restyle=False):
    """Install bulk polydata and preserve the user's existing camera."""
    gui_plot_utils.apply_gui_matplotlib_styles(viewer.current_theme)
    theme = get_active_theme().parameters
    viewer.clear_3d_highlights()
    if not viewer._initialized:
        viewer.iren.Initialize()
        viewer._initialized = True
    mode = viewer.current_theme if viewer.current_theme in MODES else "dark"
    fallback = resolve_tokens(mode)["plot-bg"]
    viewer.renderer.SetBackground(*to_rgb(theme.get("axes.facecolor", fallback)))
    if restyle and hasattr(viewer, "_scene_actor_specs"):
        for actor, mesh in viewer._scene_actor_specs:
            _style_3d_actor(actor, mesh, theme)
        viewer.install_3d_highlights(viewer._scene_actor_specs, context)
        viewer.vtkWidget.GetRenderWindow().Render()
        return
    actors = []
    geometry_cache = {}
    for mesh in data["meshes"]:
        # Pickle preserves these shared array identities: a standalone surface
        # and its overlay need independent actors/materials, one retained mesh.
        geometry_key = id(mesh["points"]), id(mesh["cells"]), id(mesh.get("normals"))
        if geometry_key not in geometry_cache:
            geometry_cache[geometry_key] = _build_polydata(mesh)
        actors.append(_build_3d_actor(mesh, geometry_cache[geometry_key], theme))
    _install_3d_scene(viewer, actors, data, context)


def _build_polydata(mesh):
    """Create the vtkPolyData of one prepared mesh."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(mesh["points"], deep=True))
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    if mesh.get("normals") is not None:
        polydata.GetPointData().SetNormals(numpy_to_vtk(mesh["normals"], deep=True))
    for name, (offsets, connectivity) in mesh["cells"].items():
        cells = vtk.vtkCellArray()
        cells.SetData(
            numpy_to_vtkIdTypeArray(offsets, deep=True),
            numpy_to_vtkIdTypeArray(connectivity, deep=True),
        )
        {
            "polys": polydata.SetPolys,
            "lines": polydata.SetLines,
            "verts": polydata.SetVerts,
            "strips": polydata.SetStrips,
        }[name](cells)
    return polydata


def _build_3d_actor(mesh, polydata, theme):
    """Create and style the actor that shows ``polydata`` for ``mesh``."""
    import vtk

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(polydata)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    matrix = vtk.vtkMatrix4x4()
    matrix.DeepCopy(mesh["matrix"].ravel())
    actor.SetUserMatrix(matrix)
    if mesh["role"] in ("face_highlight", "body_edge", "surface_edge"):
        actor.UseBoundsOff()
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-1, -1)
        mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-1, -1)
    _style_3d_actor(actor, mesh, theme)
    return actor


def _install_3d_scene(viewer, actors, data, context):
    """Replace the renderer's props with ``actors`` and refresh the camera."""
    viewer._scene_actor_specs = list(zip(actors, data["meshes"], strict=True))
    viewer.renderer.RemoveAllViewProps()
    for actor in actors:
        viewer.renderer.AddActor(actor)
    viewer.install_3d_highlights(viewer._scene_actor_specs, context)
    if (
        not viewer._has_scene
        or getattr(viewer, "_scene_document_id", None) != context["document_id"]
    ):
        viewer.renderer.ResetCamera()
    viewer._has_scene = True
    viewer._scene_document_id = context["document_id"]
    viewer.renderer.ResetCameraClippingRange()
    viewer.vtkWidget.GetRenderWindow().Render()


def _style_3d_actor(actor, mesh, theme):
    prop = actor.GetProperty()
    if mesh["role"] == "ray":
        if mesh.get("color_override"):
            color = mesh["color"]
        else:
            cycle = theme.get("ray_cycle")
            color = (
                to_rgb(cycle[mesh["color_index"] % len(cycle)])
                if cycle
                else mesh["color"]
            )
    else:
        color = to_rgb(theme.get("lens.color", "white"))
    prop.SetColor(color)
    prop.SetOpacity(mesh["opacity"])
    prop.SetAmbient(mesh["ambient"])
    prop.SetDiffuse(mesh["diffuse"])
    prop.SetSpecular(mesh["specular"])
    prop.SetSpecularPower(mesh["power"])
    prop.SetLineWidth(mesh["linewidth"])
    actor.SetVisibility(
        mesh["role"] not in ("face_highlight", "body_edge", "surface_edge")
    )


def present_sag(viewer, data, context, restyle=False):
    """Plot already computed sag values without calling surface geometry."""
    import numpy as np
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    gui_plot_utils.apply_gui_matplotlib_styles(viewer.current_theme)
    viewer.toolbar.update()
    viewer.figure.clear()
    axes = viewer.figure.add_subplot(111)
    divider = make_axes_locatable(axes)
    bottom = divider.append_axes("bottom", size="25%", pad=0.25, sharex=axes)
    right = divider.append_axes("right", size="25%", pad=0.25, sharey=axes)
    color_axes = divider.append_axes("top", size="5%", pad=0.25)
    x, y = np.meshgrid(data["coordinates"], data["coordinates"])
    contours = axes.contourf(x, y, data["sag"], levels=50)
    viewer.figure.colorbar(contours, cax=color_axes, orientation="horizontal")
    parameters = data["parameters"]
    axes.axhline(parameters["y_cross_section"], color="red", linestyle="--")
    axes.axvline(parameters["x_cross_section"], color="blue", linestyle="--")
    axes.set_aspect("equal")
    axes.set_title(
        f"Surface S{parameters['surface_index']} | "
        f"View: ±{parameters['max_extent']:.2f} mm",
        pad=65,
    )
    axes.set_ylabel("Y-coordinate (mm)")
    bottom.plot(data["coordinates"], data["profile_x"], color="red")
    right.plot(data["profile_y"], data["coordinates"], color="blue")
    bottom.set_xlabel("X-coordinate (mm)")
    bottom.set_ylabel("Sag (z)")
    right.set_xlabel("Sag (z)")
    viewer.canvas.draw_idle()
