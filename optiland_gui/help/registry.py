"""Help registry: one :class:`HelpEntry` per documented control.

Entries are keyed by stable dotted strings (``lde.radius``,
``sysprops.aperture.epd``, ``analysis.spot_diagram``, ``operand.rms_spot_size``,
``rail.design``, ``action.undo``). Bodies are one or two plain sentences in
sentence case with units stated. ``docs`` paths are relative to
:data:`DOCS_BASE`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

DOCS_BASE = "https://docs.optiland.org/"


@dataclass(frozen=True)
class HelpEntry:
    """Help text for one control.

    Attributes:
        title: Short heading shown in bold.
        body: One or two plain sentences.
        units: Unit of the value, if it has one.
        formula: Optional formula shown in monospace.
        docs: Docs path relative to :data:`DOCS_BASE`.
    """

    title: str
    body: str
    units: str | None = None
    formula: str | None = None
    docs: str | None = None

    @property
    def docs_url(self) -> str | None:
        """Absolute docs URL, or ``None``."""
        return None if not self.docs else DOCS_BASE + self.docs.lstrip("/")


def slug(text: str) -> str:
    """Return *text* as a lowercase, underscore-separated key part."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _e(title: str, body: str, units: str | None = None, **kw: str) -> HelpEntry:
    return HelpEntry(title, body, units, kw.get("formula"), kw.get("docs"))


_ENTRIES: dict[str, HelpEntry] = {
    # ---- Lens Editor columns -------------------------------------------
    "lde.type": _e(
        "Surface type",
        "Geometry of the surface, such as standard, even asphere or toroidal.",
        docs="gui_quickstart.html",
    ),
    "lde.comment": _e(
        "Comment",
        "Free text label for the surface. It does not affect the optical model.",
    ),
    "lde.radius": _e(
        "Radius",
        "Radius of curvature at the vertex. Positive "
        "means the center of curvature lies to the right.",
        "mm",
        formula="c = 1 / R",
        docs="gui_quickstart.html",
    ),
    "lde.thickness": _e(
        "Thickness",
        "Axial distance from this surface to the "
        "next, measured along the optical axis.",
        "mm",
    ),
    "lde.material": _e(
        "Material",
        "Medium after the surface: a glass name, a fixed index or air.",
        docs="gui_quickstart.html",
    ),
    "lde.conic": _e(
        "Conic",
        "Conic constant. 0 is a sphere, -1 a parabola, "
        "below -1 a hyperbola, between -1 and 0 an ellipse.",
        "dimensionless",
    ),
    "lde.semi_diameter": _e(
        "Semi-diameter",
        "Clear radius of the surface. "
        "Rays outside it are not vignetted by the surface "
        "unless an aperture is set.",
        "mm",
    ),
    "lde.link": _e(
        "Linked value",
        "Follows another surface, or is solved so that a marginal or chief ray has "
        "the height or angle you set. Right-click a radius, thickness or conic to "
        "add, edit or remove a link.",
    ),
    "lde.focal_length": _e(
        "Focal length",
        "Focal length of the paraxial lens. "
        "It replaces the radius for this surface type.",
        "mm",
    ),
    "lde.radius_yz": _e("Radius YZ", "Radius of curvature in the YZ plane.", "mm"),
    "lde.radius_y": _e(
        "Radius Y", "Radius of curvature in the YZ plane of the biconic surface.", "mm"
    ),
    "lde.conic_yz": _e("Conic YZ", "Conic constant in the YZ plane.", "dimensionless"),
    "lde.conic_y": _e(
        "Conic Y",
        "Conic constant in the YZ plane of the biconic surface.",
        "dimensionless",
    ),
    "lde.n_a": _e("Not applicable", "This surface type has no conic constant."),
    # ---- System Properties -----------------------------------------------
    "sysprops.aperture.type": _e(
        "Aperture type",
        "How the system's light "
        "acceptance is defined. The other values "
        "follow from it.",
    ),
    "sysprops.aperture.value": _e(
        "Aperture value", "Size of the aperture in the unit of the chosen type."
    ),
    "sysprops.aperture.epd": _e(
        "Entrance pupil diameter",
        "Diameter of the entrance pupil.",
        "mm",
        docs="gui_quickstart.html",
    ),
    "sysprops.aperture.imagefno": _e(
        "Image F-number",
        "Ratio of the effective focal length to the entrance pupil diameter.",
        "dimensionless",
        formula="F/# = EFL / EPD",
    ),
    "sysprops.aperture.objectna": _e(
        "Object numerical aperture",
        "Sine of the "
        "marginal ray half-angle in object space, "
        "times the index. Use it for finite "
        "conjugates.",
        "dimensionless",
    ),
    "sysprops.aperture.float_by_stop_size": _e(
        "Float by stop size",
        "The stop "
        "surface's semi-diameter sets the "
        "aperture, so it follows the "
        "surface data.",
        "mm",
    ),
    "sysprops.derived.epd": _e(
        "EPD", "Entrance pupil diameter that follows from the aperture.", "mm"
    ),
    "sysprops.derived.fno": _e(
        "Image F/#", "Working F-number in image space.", "dimensionless"
    ),
    "sysprops.derived.na_image": _e(
        "Image NA", "Numerical aperture in image space.", "dimensionless"
    ),
    "sysprops.derived.na_object": _e(
        "Object NA", "Numerical aperture in object space.", "dimensionless"
    ),
    "sysprops.derived.efl": _e("EFL", "Effective focal length of the system.", "mm"),
    "sysprops.derived.xpd": _e("Exit pupil", "Diameter of the exit pupil.", "mm"),
    "sysprops.fields.type": _e(
        "Field type",
        "What the field values measure: "
        "angles in object space or heights at the "
        "object or image.",
    ),
    "sysprops.fields.table": _e(
        "Fields",
        "Field points the analyses sample. "
        "Y is the vertical value, X the horizontal one, "
        "and weight sets the field's share in "
        "optimization.",
    ),
    "sysprops.fields.add": _e("Add field", "Adds a field point to the table."),
    "sysprops.fields.remove": _e("Remove field", "Removes the selected field points."),
    "sysprops.fields.angle": _e(
        "Angle", "Field given as the chief-ray angle in object space.", "degrees"
    ),
    "sysprops.fields.object_height": _e(
        "Object height",
        "Field given as the height of the point on the object surface.",
        "mm",
    ),
    "sysprops.fields.paraxial_image_height": _e(
        "Paraxial image height",
        "Field given as the ideal image height from paraxial optics.",
        "mm",
    ),
    "sysprops.fields.real_image_height": _e(
        "Real image height",
        "Field given "
        "as the chief-ray height on the "
        "image surface, including "
        "distortion.",
        "mm",
    ),
    "sysprops.wavelengths.table": _e(
        "Wavelengths",
        "Wavelengths the system is "
        "evaluated at. The primary wavelength is "
        "used for first-order data.",
        "µm",
    ),
    "sysprops.wavelengths.add": _e("Add wavelength", "Adds a wavelength to the table."),
    "sysprops.wavelengths.remove": _e(
        "Remove wavelength",
        "Removes the selected wavelengths. The primary one cannot be removed.",
    ),
    "sysprops.wavelengths.primary": _e(
        "Set primary", "Makes the selected wavelength the primary one."
    ),
    "sysprops.polarization.mode": _e(
        "Polarization mode",
        "Ignore skips "
        "polarization, unpolarized traces natural "
        "light, polarized uses the Jones vector "
        "below.",
    ),
    "sysprops.polarization.ex": _e(
        "Ex amplitude",
        "Amplitude of the x component of the electric field.",
        "dimensionless",
    ),
    "sysprops.polarization.ey": _e(
        "Ey amplitude",
        "Amplitude of the y component of the electric field.",
        "dimensionless",
    ),
    "sysprops.polarization.phase_x": _e(
        "Phase of Ex", "Phase of the x component.", "degrees"
    ),
    "sysprops.polarization.phase_y": _e(
        "Phase of Ey", "Phase of the y component.", "degrees"
    ),
    # ---- Requirements ------------------------------------------------------
    "requirements.panel": _e(
        "Requirements",
        "Limits that the lens must meet, checked again after every change. "
        "They are saved with the lens.",
    ),
    "requirements.row": _e(
        "Requirement",
        "The thick side of the gauge is allowed and the tick is the limit. "
        "A disc meets the limit, a diamond misses it and an arrowhead is off "
        "the scale.",
    ),
    "requirements.form": _e(
        "Edit requirement",
        "Press Enter to accept the values or Escape to leave them unchanged.",
    ),
    "requirements.add": _e(
        "Add requirement",
        "Choose what to limit, such as spot size, MTF or distortion, and set "
        "the lowest or highest value allowed.",
    ),
    "requirements.start": _e(
        "Start from this lens",
        "Uses the focal length, F-number and field of the open lens as the first "
        "requirements. Add image quality limits next.",
    ),
    # ---- Live Tune -----------------------------------------------------------
    "tune.panel": _e(
        "Live Tune",
        "Drag a parameter and see the layout, the spots and the key values "
        "follow. Releasing the slider changes the lens as one undo step.",
    ),
    "tune.slider": _e(
        "Slider",
        "The mark is the starting value. Hold Shift to move ten times finer, "
        "double-click the handle to return to the start.",
    ),
    "tune.hold_focus": _e(
        "Hold focus",
        "Moves the image surface so that it keeps its distance from the "
        "paraxial focus.",
    ),
    "tune.hold_efl": _e(
        "Hold focal length",
        "Changes one more radius so that the focal length stays the same.",
    ),
    # ---- Rail ---------------------------------------------------------------
    "rail.home": _e(
        "Home", "Recent files, the sample gallery and getting started links."
    ),
    "rail.dash": _e(
        "Dash",
        "Overview of the system with key metrics and the change since your baseline.",
    ),
    "rail.design": _e(
        "Design", "Edit surfaces and system properties, and see the layout."
    ),
    "rail.configurations": _e(
        "Configurations",
        "Zoom positions, scan angles or conjugates of one lens, in one table.",
    ),
    "rail.analysis": _e(
        "Analysis", "Run spot, wavefront, PSF, MTF and aberration analyses."
    ),
    "rail.optimization": _e(
        "Optimization", "Set variables and operands, then optimize the merit function."
    ),
    "rail.materials": _e(
        "Materials", "Browse glass catalogs and the glass map, and swap materials."
    ),
    "rail.tolerancing": _e(
        "Tolerancing", "Estimate sensitivity and yield from manufacturing tolerances."
    ),
    "rail.scripts": _e(
        "Scripts", "Write and run Python scripts against the open system."
    ),
    "rail.layout": _e("Layout", "Save, restore and reset the panel layout."),
    "rail.settings": _e("Settings", "Theme, density, defaults and other preferences."),
    # ---- Actions (context bar and menus) ------------------------------------
    "action.dash_refresh": _e(
        "Refresh", "Recomputes the Dash metrics for the current system."
    ),
    "action.dash_reset_baseline": _e(
        "Reset baseline",
        "Uses the current system as the reference for change indicators.",
    ),
    "action.configuration_add": _e(
        "Add configuration", "Adds a copy of the open configuration at the end."
    ),
    "action.configuration_duplicate": _e(
        "Duplicate", "Copies the open configuration and puts the copy beside it."
    ),
    "action.configuration_delete": _e(
        "Delete", "Deletes the open configuration and opens its neighbour."
    ),
    "action.configuration_parameter": _e(
        "Add parameter", "Lets one more value differ between the configurations."
    ),
    "action.configuration_next": _e(
        "Next configuration", "Opens the next configuration in the editor."
    ),
    "action.configuration_previous": _e(
        "Previous configuration", "Opens the previous configuration in the editor."
    ),
    "configurations.strip": _e(
        "Configurations",
        "Click a name to open that configuration. All draws them stacked and "
        "changes nothing.",
    ),
    "configurations.table": _e(
        "Configuration table",
        "One column per configuration. Click a header to open it, double-click "
        "to rename, right-click for more.",
    ),
    "configurations.align": _e(
        "Align at",
        "The surface at which the stacked layouts have the same z position.",
    ),
    "configurations.zoom": _e(
        "Set up zoom",
        "Makes positions in which the checked gaps can differ and be optimized, "
        "with one focal length target to set per position.",
    ),
    "configurations.bounds": _e(
        "Bounds",
        "Limits of a free value in one configuration. An empty field is no limit.",
    ),
    "configurations.weight": _e(
        "Weight",
        "Multiplies the weight of the operands. Weight 2 counts four times in the "
        "merit, because the merit adds squares.",
    ),
    "action.surface_add": _e("Add surface", "Appends a surface after the last one."),
    "action.surface_insert_before": _e(
        "Insert surface", "Inserts a surface before the selected one."
    ),
    "action.surface_remove": _e("Remove surface", "Deletes the selected surface."),
    "action.undo": _e("Undo", "Reverts the last change to the system."),
    "action.redo": _e("Redo", "Re-applies the change you undid."),
    "action.analysis_picker": _e("Analysis", "Chooses which analysis to run."),
    "action.analysis_run": _e(
        "Run analysis", "Runs the chosen analysis on the current system."
    ),
    "action.analysis_run_all": _e("Run all", "Runs every open analysis window."),
    "action.analysis_stop": _e("Stop", "Cancels the running analysis."),
    "action.optimization_run": _e(
        "Run optimization",
        "Starts the optimizer on the current variables and operands.",
    ),
    "action.optimization_stop": _e(
        "Stop", "Stops the optimizer after the current iteration."
    ),
    "action.optimization_reset": _e(
        "Reset", "Restores the system to its state before optimization."
    ),
    "action.materials_library": _e("Library", "Opens the glass library."),
    "action.materials_import": _e("Import", "Adds glasses from a catalog file."),
    "action.materials_keep_power": _e(
        "Keep power", "Keeps the surface's optical power fixed when you swap the glass."
    ),
    "action.tolerancing_sensitivity": _e(
        "Sensitivity", "Perturbs each tolerance and shows its effect on the criteria."
    ),
    "action.tolerancing_monte_carlo": _e(
        "Monte Carlo", "Draws random perturbed systems and reports the yield."
    ),
    "action.tolerancing_stop": _e("Stop", "Cancels the running tolerance analysis."),
    "action.tolerancing_export": _e(
        "Export", "Saves the tolerancing results to a file."
    ),
    "action.script_new": _e("New script", "Starts an empty script."),
    "action.script_open": _e("Open script", "Opens a Python file in the editor."),
    "action.script_save": _e("Save script", "Saves the script to its file."),
    "action.script_run": _e("Run script", "Runs the script in the terminal namespace."),
}

# ---- Analyses (display names mirror optiland_gui.registry) ------------------
_ANALYSES: dict[str, str] = {
    "Spot Diagram": "Ray intercepts on the image surface per field and "
    "wavelength. RMS and geometric radii are in µm.",
    "Ray Fan": "Transverse ray error against pupil coordinate for each field.",
    "Best-Fit Ray Fan": "Ray fan after removing the best-fit focus shift.",
    "Through-Focus Spot": "Spot diagrams at several focus offsets.",
    "Encircled Energy": "Fraction of the energy inside a circle of growing "
    "radius around the centroid.",
    "RMS Spot Size vs Field": "RMS spot radius as a function of field.",
    "OPD": "Optical path difference across the pupil, in waves.",
    "OPD Fan": "Optical path difference along the pupil axes, in waves.",
    "Zernike OPD": "Zernike polynomial fit to the wavefront error.",
    "RMS Wavefront vs Field": "RMS wavefront error as a function of field, in waves.",
    "FFT PSF": "Point spread function from an FFT of the pupil function.",
    "Huygens PSF": "Point spread function by Huygens wavelet summation. It "
    "handles large aberrations and tilted image planes.",
    "MMDFT PSF": "Point spread function from a matrix-multiply DFT with "
    "independent sampling of pupil and image.",
    "Geometric MTF": "Modulation transfer function from the ray spot distribution.",
    "FFT MTF": "Modulation transfer function from the FFT of the PSF.",
    "YYbar": "Marginal and chief ray heights at each surface.",
    "Pupil Aberration": "Pupil position and size change across the field.",
    "Angle vs Height (Pupil)": "Ray incidence angle against pupil height.",
    "Angle vs Height (Field)": "Chief-ray incidence angle against field height.",
    "Field Curvature": "Tangential and sagittal focus shift across the field.",
    "Distortion": "Image height error relative to the ideal, in percent.",
    "Grid Distortion": "How a square grid of object points maps onto the image.",
}
for _name, _body in _ANALYSES.items():
    _ENTRIES[f"analysis.{slug(_name)}"] = HelpEntry(
        _name, _body, docs="gui_quickstart.html"
    )

# ---- Common operands (others fall back to the docstring) --------------------
_OPERANDS: dict[str, tuple[str, str | None]] = {
    "rms_spot_size": ("RMS spot size of a field and wavelength.", "mm"),
    "real_y_intercept": ("Real ray Y height at a surface.", "mm"),
    "real_x_intercept": ("Real ray X height at a surface.", "mm"),
    "f1": ("Front focal length of the system.", "mm"),
    "f2": ("Back focal length of the system.", "mm"),
    "rms_wavefront": ("RMS wavefront error of a field and wavelength.", "waves"),
    "distortion": ("Signed f-tan distortion of a field and wavelength.", "%"),
    "OPD_difference": ("Optical path difference against a reference ray.", "waves"),
    "AOI": ("Angle of incidence of a ray on a surface.", "radians"),
    "EPD": ("Entrance pupil diameter.", "mm"),
    "XPD": ("Exit pupil diameter.", "mm"),
    "total_track": ("Distance from the first to the last surface.", "mm"),
    "edge_thickness": ("Thickness of the lens at its edge.", "mm"),
    "center_thickness": ("Thickness of the lens on the axis.", "mm"),
    "magnification": ("Paraxial magnification.", "dimensionless"),
    "mtf": ("Modulation transfer function at a spatial frequency.", "dimensionless"),
}
for _name, (_body, _units) in _OPERANDS.items():
    _ENTRIES[f"operand.{_name}"] = HelpEntry(_name, _body, _units)


def all_keys() -> list[str]:
    """Return every registered key, sorted."""
    return sorted(_ENTRIES)


def analysis_key(display_name: str) -> str:
    """Return the help key for an analysis display name."""
    return f"analysis.{slug(display_name)}"


def lde_key(header: str) -> str:
    """Return the help key for a Lens Editor column header."""
    return f"lde.{slug(header)}"


def get_help(key: str | None) -> HelpEntry | None:
    """Return the entry for *key*, or ``None``.

    Keys under ``operand.`` that are not hand-written fall back to the first
    docstring line of the registered operand function.

    Args:
        key: Dotted help key.

    Returns:
        The entry, or ``None`` when nothing is registered.
    """
    if not key:
        return None
    entry = _ENTRIES.get(key)
    if entry is None and key.startswith("operand."):
        return _operand_fallback(key.split(".", 1)[1])
    return entry


def _operand_fallback(name: str) -> HelpEntry | None:
    from optiland.optimization.operand import operand_registry

    func = operand_registry.get(name)
    if func is None:
        return None
    doc = (getattr(func, "__doc__", None) or "").strip()
    first = doc.splitlines()[0].strip() if doc else ""
    return HelpEntry(name, first or "No description available.")
