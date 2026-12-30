"""Forms of the Requirements panel: start a spec, edit a goal or a limit."""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland.design import LensSpec, Requirement, metric_registry
from optiland_gui.services import requirements_model as model
from optiland_gui.services.requirements_text import unit_symbol
from optiland_gui.widgets.spec_form import FieldError, SpecForm

if TYPE_CHECKING:
    from optiland.design import Metric

_BOUNDS = (("At most", "max"), ("At least", "min"), ("Between", "range"))
_WAVELENGTHS = (("Primary", "primary"), ("Every wavelength", "all"))
#: Metrics where a large value is good, so that a new limit starts as a minimum.
_LARGE_IS_GOOD = {
    "mtf",
    "bfd_mm",
    "min_relative_illumination",
    "min_center_thickness_mm",
    "min_edge_thickness_mm",
}


class StartForm(SpecForm):
    """Asks for the goals that could not be read from the lens."""

    def __init__(self, goals: dict[str, float | None]) -> None:
        """Create the form.

        Args:
            goals: Measured ``efl``, ``fno`` and ``hfov``, None where unknown.
        """
        super().__init__("What should this lens be?", "Start")
        self._add_edit("efl", "Focal length", "mm", goals.get("efl"))
        self._add_edit("fno", "F-number", "", goals.get("fno"))
        self._add_edit("hfov", "Half field of view", "°", goals.get("hfov"))

    def build(self) -> LensSpec:
        """Return a spec with the three goals."""
        efl = self._number("efl", above=0)
        fno = self._number("fno", above=0)
        return LensSpec(efl, fno, self._angle("hfov"))


class GoalForm(SpecForm):
    """Edits the focal length, the F-number or the field."""

    def __init__(self, spec: LensSpec, row: model.SpecRow) -> None:
        """Create the form.

        Args:
            spec: The spec to change.
            row: The goal to edit.
        """
        super().__init__(row.title, "Save")
        self._spec, self._key = spec, row.key
        unit = unit_symbol(row.metric.unit)
        if row.goal is None:
            self.value_edit = self._add_edit("value", "At least", unit, spec.hfov)
        else:
            target, tolerance = row.goal
            self.value_edit = self._add_edit("value", "Target", unit, target)
            self._add_edit("tolerance", "Tolerance (±)", "%", 100 * tolerance)

    def build(self) -> LensSpec:
        """Return the spec with the new goal."""
        if "tolerance" not in self.edits:
            return model.put_goal(self._spec, self._key, self._angle("value"))
        value = self._number("value", above=0)
        tolerance = self._number("tolerance")
        if tolerance < 0:
            raise FieldError("tolerance", "Enter 0 or more.")
        return model.put_goal(self._spec, self._key, value, tolerance / 100)


class RequirementForm(SpecForm):
    """Adds or edits a limit on any other metric."""

    def __init__(self, spec: LensSpec, row: model.SpecRow | None = None) -> None:
        """Create the form.

        Args:
            spec: The spec to change.
            row: The requirement to edit, or None to add one.
        """
        adding = row is None
        super().__init__(
            "New requirement" if adding else row.title, "Add" if adding else "Save"
        )
        self._spec, self._row = spec, row
        metrics = model.addable_metrics(spec)
        if not adding and row.metric not in metrics:
            metrics.insert(0, row.metric)
        self.metric_box = self._add_box(
            "metric", "Requirement", [(m.label, m.name) for m in metrics]
        )
        self.bound_box = self._add_box("bound", "Limit", _BOUNDS)
        self.value_edit = self._add_edit("value", "Value")
        self._add_edit("second", "Highest")
        self.frequency_edit = self._add_edit("frequency", "Frequency", "cycles/mm")
        self.wavelength_box = self._add_box("wavelength", "Wavelength", _WAVELENGTHS)
        if adding:
            self._suggest()
        else:
            self._fill(row.requirement)
        self.metric_box.currentIndexChanged.connect(self._on_metric)
        self.bound_box.currentIndexChanged.connect(self._sync)
        self._sync()

    def _fill(self, requirement: Requirement) -> None:
        self.metric_box.setCurrentIndex(self.metric_box.findData(requirement.metric))
        low, high = requirement.min, requirement.max
        bound = "max" if low is None else "min" if high is None else "range"
        self.bound_box.setCurrentIndex(self.bound_box.findData(bound))
        self.value_edit.setText(f"{high if low is None else low:.10g}")
        if bound == "range":
            self.edits["second"].setText(f"{high:.10g}")
        options = {**metric_registry.get(requirement.metric).options}
        options |= requirement.options
        if "frequency" in options:
            self.frequency_edit.setText(f"{options['frequency']:.10g}")
        index = self.wavelength_box.findData(options.get("wavelength", "primary"))
        self.wavelength_box.setCurrentIndex(index)

    def _suggest(self) -> None:
        """Start from the common side, and from the frequency used last."""
        bound = "min" if self.metric_box.currentData() in _LARGE_IS_GOOD else "max"
        self.bound_box.setCurrentIndex(self.bound_box.findData(bound))
        used = [r.options["frequency"] for r in self._spec.requirements
                if "frequency" in r.options]  # fmt: skip
        if used and not self.frequency_edit.text():
            self.frequency_edit.setText(f"{used[-1]:.10g}")

    def _on_metric(self) -> None:
        self._suggest()
        self._sync()

    def _sync(self) -> None:
        """Show the unit and the options of the chosen metric."""
        metric = metric_registry.get(self.metric_box.currentData())
        two_sided = self.bound_box.currentData() == "range"
        unit = unit_symbol(metric.unit)
        for name in ("value", "second"):
            self._fields[name].unit.setText(unit)
            self._fields[name].set_error("")
        self._fields["value"].caption.setText("Lowest" if two_sided else "Value")
        self._unused = {"frequency", "wavelength"} - set(metric.options)
        if not two_sided:
            self._unused.add("second")
        self._place()

    def build(self) -> LensSpec:
        """Return the spec with the requirement added or replaced."""
        metric = metric_registry.get(self.metric_box.currentData())
        bound = self.bound_box.currentData()
        limits = {"min" if bound == "range" else bound: self._number("value")}
        if bound == "range":
            limits["max"] = self._number("second")
            if limits["max"] < limits["min"]:
                raise FieldError("second", "Enter at least the lower limit.")
        requirement = Requirement(metric.name, options=self._options(metric), **limits)
        key = None if self._row is None else self._row.key
        return model.put_requirement(self._spec, key, requirement)

    def _options(self, metric: Metric) -> dict:
        """The options in the form, and those it does not show."""
        options = {}
        if self._row is not None and self._row.metric == metric:
            options.update(self._row.requirement.options)
        if "frequency" in metric.options:
            options["frequency"] = self._number("frequency", above=0)
        if "wavelength" in metric.options:
            choice = self.wavelength_box.currentData()
            if choice != metric.options["wavelength"] or "wavelength" in options:
                options["wavelength"] = choice
        return options
