"""What a lens must achieve: :class:`LensSpec` and :class:`Requirement`.

All names here are *Experimental*.
"""

from __future__ import annotations

import json
import math
import operator
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

from optiland.design._metrics import REQUIRED, metric_registry
from optiland.design._report import evaluate_spec
from optiland.design._spec_problem import (
    spec_problem,
    warn_without_operand,
    without_operand,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland.design._metrics import Metric
    from optiland.design._report import SpecReport
    from optiland.optic import Optic
    from optiland.optimization import OptimizationProblem

_SCHEMA = 1


def _finite(name: str, value: Any) -> float:
    """``value`` as a float.

    Raises:
        ValueError: If it is not a finite number.
    """
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return number


def _wavelength_choice(name: str, value: Any) -> str:
    if value not in ("primary", "all"):
        raise ValueError(f"{name} must be 'primary' or 'all', got {value!r}.")
    return value


def _positive_number(name: str, value: Any) -> float:
    number = _finite(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}.")
    return number


def _count(minimum: int) -> Callable[[str, Any], int]:
    def check(name: str, value: Any) -> int:
        try:
            number = operator.index(value)
        except TypeError:
            number = None
        if number is None or number < minimum:
            raise ValueError(
                f"{name} must be an integer of at least {minimum}, got {value!r}."
            )
        return number

    return check


_OPTION_CHECKS: dict[str, Callable[[str, Any], Any]] = {
    "wavelength": _wavelength_choice,
    "frequency": _positive_number,
    # One ring has no spread at its own focus, whatever the aberration.
    "num_rays": _count(2),
    "num_rings": _count(2),
    # One field or point is the axis alone, which would hide the edge.
    "num_points": _count(2),
    "num_fields": _count(2),
}


def _check_options(metric: Metric, options: Mapping[str, Any]) -> dict[str, Any]:
    """The options given for a metric, with numbers as plain Python types.

    Raises:
        ValueError: If an option is unknown or missing, or its value is not
            allowed.
    """
    valid = ", ".join(metric.options) or "none"
    unknown = sorted(set(options) - set(metric.options))
    if unknown:
        raise ValueError(
            f"Unknown option(s) {', '.join(unknown)} for metric "
            f"'{metric.name}'. Valid options: {valid}."
        )
    missing = [
        name
        for name, default in metric.options.items()
        if default is REQUIRED and name not in options
    ]
    if missing:
        raise ValueError(
            f"Metric '{metric.name}' needs the option(s) {', '.join(missing)}. "
            f"Valid options: {valid}."
        )
    return {
        name: _OPTION_CHECKS[name](name, value) if name in _OPTION_CHECKS else value
        for name, value in options.items()
    }


@dataclass(frozen=True)
class Requirement:
    """A bound on one metric of a lens. *Experimental*.

    Attributes:
        metric: Name in :data:`optiland.design.metric_registry`.
        min: Lowest allowed value, in the unit of the metric.
        max: Highest allowed value, in the unit of the metric.
        options: Options of the metric, such as ``{"frequency": 50}`` for
            ``mtf`` (cycles/mm).

    Raises:
        ValueError: If the metric or an option is unknown, a required option
            is missing, no limit is given, a limit is not finite, or ``min``
            exceeds ``max``.
    """

    metric: str
    min: float | None = None
    max: float | None = None
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the metric, its options and the limits."""
        metric = metric_registry.get(self.metric)
        object.__setattr__(self, "options", _check_options(metric, self.options))
        if self.min is None and self.max is None:
            raise ValueError(f"Requirement on '{self.metric}' needs min or max.")
        for name in ("min", "max"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _finite(name, value))
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(
                f"Requirement on '{self.metric}': min {self.min} exceeds max "
                f"{self.max}."
            )


@dataclass
class LensSpec:
    """The requirements of a lens for an object at infinity. *Experimental*.

    The focal length must be positive in Optiland's sign convention, which
    leaves out systems with an odd number of mirrors. Set ``min_bfd`` to refuse
    a lens with a virtual image.

    Attributes:
        efl: Effective focal length in mm, > 0.
        fno: Image-space F-number at infinity, > 0.
        hfov: Half field of view in degrees, between 0 and 90.
        max_ttl: Upper bound on total track in mm, if any.
        min_bfd: Lower bound on back focal distance in mm, if any.
        efl_tol: Allowed relative error of the focal length.
        fno_tol: Allowed relative error of the F-number.
        requirements: Further requirements, usually added with
            :meth:`require`.

    Raises:
        ValueError: If a value is out of range, or a requirement repeats a
            metric that the values above already bound.

    Example::

        spec = LensSpec(efl=50, fno=5, hfov=20, max_ttl=80)
        spec.require("mtf", min=0.3, frequency=50)
        report = spec.evaluate(lens)
        print(report)
    """

    efl: float
    fno: float
    hfov: float
    max_ttl: float | None = None
    min_bfd: float | None = None
    efl_tol: float = 0.01
    fno_tol: float = 0.02
    requirements: list[Requirement] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate the values and the requirements."""
        for name in ("efl", "fno", "hfov", "efl_tol", "fno_tol"):
            setattr(self, name, _finite(name, getattr(self, name)))
        for name in ("max_ttl", "min_bfd"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, _finite(name, value))
        if self.efl <= 0 or self.fno <= 0:
            raise ValueError("efl and fno must be > 0.")
        if not 0 < self.hfov < 90:
            raise ValueError(f"hfov must be between 0 and 90 deg, got {self.hfov}.")
        if self.efl_tol < 0 or self.fno_tol < 0:
            raise ValueError("efl_tol and fno_tol must not be negative.")
        self.requirements = list(self.requirements)
        for requirement in self.requirements:
            self._check_not_first_order(requirement)

    def require(
        self,
        metric: str,
        *,
        min: float | None = None,
        max: float | None = None,
        **options: Any,
    ) -> LensSpec:
        """Add a requirement.

        Args:
            metric: Name in :data:`optiland.design.metric_registry`.
            min: Lowest allowed value, in the unit of the metric.
            max: Highest allowed value, in the unit of the metric.
            **options: Options of the metric.

        Returns:
            This spec, so that calls chain.

        Raises:
            ValueError: As :class:`Requirement`, or if the constructor already
                bounds this metric.
        """
        requirement = Requirement(metric, min, max, options)
        self._check_not_first_order(requirement)
        self.requirements.append(requirement)
        return self

    def all_requirements(self) -> list[Requirement]:
        """The first-order requirements, then the user's.

        Returns:
            Focal length, F-number and field (and track and back focal
            distance if given), followed by :attr:`requirements`.
        """
        return self._first_order() + list(self.requirements)

    def evaluate(self, optic: Optic) -> SpecReport:
        """Judge a lens against every requirement.

        The optic is not changed. MTF is monochromatic: ``wavelength="all"``
        means every wavelength must pass on its own.

        Args:
            optic: The lens to judge, with its own fields and wavelengths.

        Returns:
            One result per entry of :meth:`all_requirements`.
        """
        return evaluate_spec(self, optic)

    def problem(self, optic: Optic) -> OptimizationProblem:
        """Build an optimization problem that aims at this spec.

        Variables are every curved radius and every gap; glasses stay fixed.
        The operands are the focal length, the RMS spot at every field and
        wavelength, the lengths and the glass thicknesses, plus one bounded
        operand per value of each requirement. A bounded operand is zero
        inside its bounds, which lie 5 % of the limit inside the limit (of half
        the range, for two limits), and 0.1 % for ``max_ttl`` and ``min_bfd``.
        Bounds are soft, so a solution aimed at the
        limit itself would end just outside. The weight is one over the scale
        of the relative margin of :class:`SpecReport`, so that a residual is a
        relative shortfall.

        The requirements on glass thickness replace the default minimum
        thicknesses of 2 % (center) and 1 % (edge) of the focal length. A
        maximum alone keeps the default minimum.

        The operands stand in for the metrics:

        - ``mtf`` uses the sampled MTF, which is not reliable for a vignetted
          pupil.
        - ``rms_spot_um`` counts the rays that an aperture clips, which the
          metric leaves out.
        - ``max_distortion_pct`` bounds the distortion at the fields of the
          lens along y. An object at a finite distance has no such operand.

        Judge the result with :meth:`evaluate`. The F-number and the field are
        set by the aperture and the fields of the lens, so nothing optimizes
        them.

        Args:
            optic: The lens to optimize. Solving the problem changes it. A
                requirement on edge thickness refreshes its derived
                semi-apertures.

        Returns:
            The problem, for :func:`optiland.optimization.minimize`. The bound
            method can be given to :func:`optiland.optimization.multi_start`.

        Raises:
            ValueError: If a chief ray that a distortion operand needs fails
                to trace.

        Warns:
            UserWarning: Once per requirement that has no operand.
        """
        warn_without_operand(without_operand(self, optic))
        return spec_problem(self, optic)

    def to_dict(self) -> dict[str, Any]:
        """The spec as JSON-serializable data.

        Returns:
            A dictionary with ``schema``, the constructor values and the
            user's requirements.
        """
        return {"schema": _SCHEMA} | asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LensSpec:
        """Build a spec from the output of :meth:`to_dict`.

        Args:
            data: The spec data.

        Returns:
            The spec.

        Raises:
            ValueError: If this version does not read the schema, a key is
                unknown or missing, or a value is invalid.
        """
        if not isinstance(data, Mapping):
            raise ValueError("A spec must be a mapping.")
        values = dict(data)
        schema = values.pop("schema", _SCHEMA)
        if isinstance(schema, bool) or schema != _SCHEMA:
            raise ValueError(
                f"Spec schema {schema!r} is not supported; this version of "
                f"Optiland reads schema {_SCHEMA}."
            )
        _check_keys(values, cls, ("efl", "fno", "hfov"))
        requirements = []
        entries = values.pop("requirements", [])
        if not isinstance(entries, list):
            raise ValueError(f"requirements must be a list, got {entries!r}.")
        for entry in entries:
            _check_keys(entry, Requirement, ("metric",))
            if not isinstance(entry["metric"], str):
                raise ValueError(f"metric must be a name, got {entry['metric']!r}.")
            if not isinstance(entry.get("options", {}), Mapping):
                raise ValueError(f"options must be a mapping, got {entry!r}.")
            requirements.append(Requirement(**entry))
        return cls(**values, requirements=requirements)

    def save(self, path: str | Path) -> None:
        """Write the spec to a JSON file.

        Args:
            path: File to write.
        """
        text = json.dumps(self.to_dict(), indent=2, allow_nan=False)
        Path(path).write_text(text + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> LensSpec:
        """Read a spec written by :meth:`save`.

        Args:
            path: File to read.

        Returns:
            The spec.

        Raises:
            OSError: If the file cannot be read.
            ValueError: If it is not a valid spec.
        """
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def _first_order(self) -> list[Requirement]:
        requirements = [
            Requirement(
                "efl_mm",
                self.efl * (1 - self.efl_tol),
                self.efl * (1 + self.efl_tol),
            ),
            Requirement(
                "fno", self.fno * (1 - self.fno_tol), self.fno * (1 + self.fno_tol)
            ),
            # Without it, a lens evaluated at a small field would pass.
            Requirement("hfov_deg", min=self.hfov * (1 - 1e-6)),
        ]
        if self.max_ttl is not None:
            requirements.append(Requirement("ttl_mm", max=self.max_ttl))
        if self.min_bfd is not None:
            requirements.append(Requirement("bfd_mm", min=self.min_bfd))
        return requirements

    def _check_not_first_order(self, requirement: Requirement) -> None:
        if requirement.metric in {r.metric for r in self._first_order()}:
            raise ValueError(
                f"'{requirement.metric}' is already set by a LensSpec argument; "
                "change that argument instead."
            )


def _check_keys(data: Any, cls: type, required: tuple[str, ...]) -> None:
    if not isinstance(data, Mapping):
        raise ValueError(f"{cls.__name__} data must be a mapping, got {data!r}.")
    unknown = sorted(set(data) - {f.name for f in fields(cls)})
    missing = [name for name in required if data.get(name) is None]
    if unknown or missing:
        raise ValueError(
            f"{cls.__name__} data: unknown keys {unknown}, missing keys {missing}."
        )
