"""Lens metrics and their registry.

Each metric is one :class:`Metric` entry in :data:`metric_registry`. Its
``measure`` function reads an optic and returns one :class:`Sample` per
field, wavelength, azimuth or surface that it looked at.

A metric must never make a lens look better than it is. A field whose rays
fail to trace, or that sends no ray to the image, gives a NaN sample, which
a report turns into an error.

``measure`` traces rays, so it changes the recorded ray data of the optic it
is given. :meth:`optiland.design.LensSpec.evaluate` passes a copy.

All names here are *Experimental*.
"""

from __future__ import annotations

import copy
import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland._suggest import did_you_mean
from optiland.analysis.distortion import Distortion
from optiland.analysis.lateral_color import LateralColor
from optiland.analysis.relative_illumination import RelativeIllumination
from optiland.design._problem import _is_glass_gap
from optiland.mtf import FFTMTF
from optiland.optimization.operand.operand import operand_registry

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from optiland.optic import Optic

# Rings of the pupil bundle that looks for failed rays. Its outer ring lies on
# the pupil rim, where total internal reflection and missed surfaces start.
_CHECK_RINGS = 12

# How the MTF metric notices, and cures, a pupil sampled too coarsely.
_MIN_CENTRAL_ENERGY = 0.5
_MTF_REFINEMENTS = 2

_FAILED = "rays fail to trace (total internal reflection or a missed surface)"
_DARK = "no ray reaches the image"


class _Required:
    """Type of :data:`REQUIRED`."""

    def __repr__(self) -> str:
        return "REQUIRED"


REQUIRED = _Required()
"""Marks a metric option that has no default."""


@dataclass(frozen=True)
class Sample:
    """One measured value of a metric.

    Attributes:
        value: The value in the unit of the metric. NaN if it could not be
            measured.
        field: Normalized field coordinates ``(Hx, Hy)``, if the value belongs
            to one field.
        wavelength: Wavelength in um, if the value belongs to one wavelength.
        detail: What else identifies the value, for example ``"tangential"``
            or ``"surface 3"``, or why the value is NaN.
    """

    value: float
    field: tuple[float, float] | None = None
    wavelength: float | None = None
    detail: str | None = None


@dataclass(frozen=True)
class Metric:
    """A quantity of a lens that a requirement can bound.

    Attributes:
        name: Registry key. It carries the unit where there is one.
        unit: Unit of the value, ``""`` if dimensionless.
        description: One sentence on what is measured.
        measure: ``measure(optic, **options)``, returning a list of
            :class:`Sample`.
        options: Option names and their defaults. :data:`REQUIRED` marks an
            option without a default.
        label: Name in plain words, used in printed reports. Defaults to
            ``name``.
        operands: Builds the optimization operands of a requirement on this
            metric. None means the metric is only judged, not optimized.
    """

    name: str
    unit: str
    description: str
    measure: Callable[..., list[Sample]]
    options: Mapping[str, Any]
    operands: Callable[..., list[Any]] | None = None
    label: str = ""

    def __post_init__(self) -> None:
        """Fall back to the name if there is no label."""
        if not self.label:
            object.__setattr__(self, "label", self.name)


class MetricRegistry:
    """The metrics that a requirement can name, in registration order."""

    def __init__(self) -> None:
        """Initialize an empty registry."""
        self._metrics: dict[str, Metric] = {}

    def register(self, metric: Metric) -> None:
        """Add a metric.

        Args:
            metric: The metric to add.

        Raises:
            ValueError: If a metric with this name is already registered.
        """
        if metric.name in self._metrics:
            raise ValueError(f"Metric '{metric.name}' is already registered.")
        self._metrics[metric.name] = metric

    def get(self, name: str) -> Metric:
        """Look up a metric.

        Args:
            name: Registry key.

        Returns:
            The metric.

        Raises:
            ValueError: If no metric has this name.
        """
        if name not in self._metrics:
            raise ValueError(
                f"Unknown metric '{name}'.{did_you_mean(name, self._metrics)} "
                f"Known metrics: {', '.join(self._metrics)}."
            )
        return self._metrics[name]

    def __iter__(self) -> Iterator[Metric]:
        """Iterate over the metrics."""
        return iter(self._metrics.values())

    def __contains__(self, name: object) -> bool:
        """Whether a metric with this name is registered."""
        return name in self._metrics


metric_registry = MetricRegistry()
"""The registry that :class:`optiland.design.LensSpec` reads."""


# Set only while one evaluation runs, so nothing outlives a change of the optic.
_shared: ContextVar[dict[Any, Any] | None] = ContextVar("metric_cache", default=None)


@contextmanager
def shared_calculations() -> Iterator[None]:
    """Let the metrics measured inside the block share expensive results.

    The optic must not change inside the block.
    """
    token = _shared.set({})
    try:
        yield
    finally:
        _shared.reset(token)


def _cached(key: tuple[Any, ...], build: Callable[[], Any]) -> Any:
    """``build()``, once per key inside :func:`shared_calculations`."""
    cache = _shared.get()
    if cache is None:
        return build()
    if key not in cache:
        try:
            cache[key] = (build(), None)
        except (ValueError, ArithmeticError) as error:
            cache[key] = (None, error)
    result, error = cache[key]
    if error is not None:
        raise error
    return result


def _number(value: Any) -> float:
    return float(np.asarray(be.to_numpy(value)).ravel()[0])


def _array(values: Any) -> np.ndarray:
    return np.asarray(be.to_numpy(values), dtype=float)


def _wavelengths(optic: Optic, choice: str) -> list[float]:
    if choice == "all":
        return [float(w) for w in optic.wavelengths.get_wavelengths()]
    return [float(optic.primary_wavelength)]


def _fields(optic: Optic) -> list[tuple[float, float]]:
    return [(float(x), float(y)) for x, y in optic.fields.get_field_coords()]


def _inspect_rays(
    optic: Optic, field: tuple[float, float], wavelength: float
) -> tuple[bool, bool]:
    """Trace a pupil bundle.

    Returns:
        Whether a ray that carries light fails to trace, and whether any ray
        reaches the image. A ray that an aperture clips carries no light, so
        vignetting alone is not a failure. Every surface is looked at, because
        an aperture behind the failure also clips the failed ray.
    """
    optic.trace(*field, wavelength, _CHECK_RINGS, "hexapolar")
    surfaces = optic.surfaces
    data = (surfaces.x, surfaces.y, surfaces.z, surfaces.L, surfaces.M, surfaces.N)
    finite = np.all([np.isfinite(_array(v)) for v in data], axis=0)
    intensity = _array(surfaces.intensity)
    failed = np.any(~finite & (intensity != 0))
    lit = np.any(finite[-1] & (intensity[-1] > 0))
    return bool(failed), bool(lit)


def _ray_problem(
    optic: Optic, field: tuple[float, float], wavelength: float
) -> str | None:
    """Why an image quality value at this field would be wrong, or None."""

    def inspect() -> str | None:
        failed, lit = _inspect_rays(optic, field, wavelength)
        if failed:
            return _FAILED
        return None if lit else _DARK

    return _cached(("rays", id(optic), field, wavelength), inspect)


def _single(value: Any) -> list[Sample]:
    return [Sample(_number(value))]


def _efl(optic: Optic) -> list[Sample]:
    return _single(optic.paraxial.f2())


def _fno(optic: Optic) -> list[Sample]:
    return _single(optic.paraxial.FNO())


def _hfov(optic: Optic) -> list[Sample]:
    if not optic.object_surface.is_infinite:
        raise ValueError("hfov_deg is defined only for an object at infinity.")
    field = max(_fields(optic), key=lambda f: math.hypot(*f))
    wavelength = float(optic.primary_wavelength)
    # An angle is not spoiled by rim rays that fail, only by a dark field.
    _, lit = _inspect_rays(optic, field, wavelength)
    if not lit:
        return [Sample(math.nan, field, wavelength, _DARK)]
    rays = optic.trace_generic(*field, 0.0, 0.0, wavelength)
    if not np.isfinite(_array(rays.y)).all():
        return [Sample(math.nan, field, wavelength, "the chief ray fails to trace")]
    # acos(N) loses the digits of a small angle, above all in float32.
    surfaces = optic.surfaces
    x, y, z = (_number(v[0]) for v in (surfaces.L, surfaces.M, surfaces.N))
    angle = math.degrees(math.atan2(math.hypot(x, y), z))
    return [Sample(angle, field, wavelength)]


def _ttl(optic: Optic) -> list[Sample]:
    return _single(operand_registry.get("total_track")(optic))


def _bfd(optic: Optic) -> list[Sample]:
    last_gap = optic.surfaces.num_surfaces - 2
    return _single(operand_registry.get("center_thickness")(optic, last_gap))


def _per_field(
    optic: Optic, choice: str, value: Callable[[tuple[float, float], float], float]
) -> list[Sample]:
    samples = []
    for wavelength in _wavelengths(optic, choice):
        for field in _fields(optic):
            problem = _ray_problem(optic, field, wavelength)
            number = math.nan if problem else value(field, wavelength)
            samples.append(Sample(number, field, wavelength, problem))
    return samples


def _rms_spot(
    optic: Optic, wavelength: str = "primary", num_rings: int = 6
) -> list[Sample]:
    # The rms_spot_size operand also counts the rays that an aperture clips.
    def value(field: tuple[float, float], wave: float) -> float:
        optic.trace(*field, wave, num_rings, "hexapolar")
        surfaces = optic.surfaces
        lit = _array(surfaces.intensity[-1]) > 0
        x, y = _array(surfaces.x[-1])[lit], _array(surfaces.y[-1])[lit]
        if not x.size:
            return math.nan
        return 1000.0 * math.sqrt(np.var(x) + np.var(y))

    return _per_field(optic, wavelength, value)


def _rms_wavefront(
    optic: Optic, wavelength: str = "primary", num_rays: int = 6
) -> list[Sample]:
    operand = operand_registry.get("rms_wavefront")

    def value(field: tuple[float, float], wave: float) -> float:
        return _number(operand(optic, *field, num_rays, wave))

    return _per_field(optic, wavelength, value)


def _spills(psf: np.ndarray) -> bool:
    """Whether a point spread function is too wide for its window.

    The pupil is then sampled too coarsely, the pattern wraps around, and the
    MTF is wrong. Energy that is spread evenly puts 75 % outside the central
    half of the window. The MTF is still right to 0.01 at 60 %.
    """
    quarter = len(psf) // 4
    inner = psf[quarter:-quarter, quarter:-quarter]
    return bool(inner.sum() < _MIN_CENTRAL_ENERGY * psf.sum())


def _resolved_fft_mtf(optic: Optic, wavelength: float, num_rays: int) -> Any:
    """The FFT MTF of all fields, sampled finely enough for a blurred lens.

    Raises:
        ValueError: If the blur is too large for the finest sampling tried.
    """
    source = FFTMTF(optic, wavelength=wavelength, num_rays=num_rays)
    for refinement in range(_MTF_REFINEMENTS + 1):
        if refinement:
            source = FFTMTF(
                optic,
                wavelength=wavelength,
                num_rays=2 * source.num_rays,
                grid_size=2 * source.grid_size,
            )
        if not any(_spills(_array(psf)) for psf in source.psf):
            return source
    raise ValueError("the image is too blurred to calculate an MTF")


def _mtf_at(source: Any, frequency: float, steps: Any, line: np.ndarray) -> float:
    """The MTF at exactly this frequency, from a line spread function.

    ``source.mtf`` holds it only at multiples of one frequency step. A contrast
    curve has kinks where it touches zero, so interpolating it is not safe.
    """
    step = float(_array(steps)[1])
    if frequency >= step * (source.num_rays - 1):
        return 0.0  # Above the cutoff.
    position = np.arange(len(line)) - len(line) // 2
    phase = 2 * np.pi * frequency / step * position / len(line)
    return float(min(1.0, abs(np.exp(-1j * phase) @ line) / line.sum()))


def _azimuth_names(field: tuple[float, float]) -> tuple[str, str]:
    """What frequencies along image y and along image x are called at a field."""
    x, y = field
    if x == 0:
        return "tangential", "sagittal"
    if y == 0:
        return "sagittal", "tangential"
    return "along y", "along x"


def _mtf(
    optic: Optic,
    frequency: float,
    wavelength: str = "primary",
    num_rays: int = 128,
) -> list[Sample]:
    samples = []
    fields = _fields(optic)
    for wave in _wavelengths(optic, wavelength):
        problems = [_ray_problem(optic, field, wave) for field in fields]
        if any(problems):
            samples += [
                Sample(math.nan, field, wave, problem)
                for field, problem in zip(fields, problems, strict=True)
                if problem
            ]
            continue
        source = _cached(
            ("fftmtf", id(optic), wave, num_rays),
            lambda wave=wave: _resolved_fft_mtf(optic, wave, num_rays),
        )
        for k, field in enumerate(fields):
            psf = _array(source.psf[k])
            along_y, along_x = _azimuth_names(field)
            for azimuth, steps, line in (
                (along_y, source.freq_tang[k], psf.sum(axis=1)),
                (along_x, source.freq_sag[k], psf.sum(axis=0)),
            ):
                value = _mtf_at(source, frequency, steps, line)
                samples.append(Sample(value, field, wave, azimuth))
    return samples


def _max_distortion(
    optic: Optic, wavelength: str = "primary", num_points: int = 32
) -> list[Sample]:
    waves = _wavelengths(optic, wavelength)
    curves = Distortion(optic, waves, num_points).data
    heights = np.linspace(1e-10, 1, num_points)
    samples = []
    for wave, curve in zip(waves, curves, strict=True):
        magnitude = np.abs(_array(curve))
        # argmax returns the first NaN, so a failed chief ray is not skipped.
        worst = int(np.argmax(magnitude))
        detail = None if np.isfinite(magnitude[worst]) else "chief ray fails to trace"
        field = (0.0, float(heights[worst]))
        samples.append(Sample(float(magnitude[worst]), field, wave, detail))
    return samples


def _relative_illumination(optic: Optic, num_fields: int = 16) -> list[Sample]:
    try:
        analysis = RelativeIllumination(optic, num_fields=num_fields)
    except NotImplementedError as error:
        raise ValueError(str(error)) from error
    wave = float(analysis.wavelengths[0].value)
    values = _array(analysis.data["relative_illumination"][0])
    reliable = _array(analysis.data["reliable"][0]).astype(bool)
    samples = []
    for hy, value, ok in zip(
        _array(analysis.data["Hy"]), values, reliable, strict=True
    ):
        field = (0.0, float(hy))
        # The analysis counts a failed ray as lost light. That lowers the peak
        # it normalizes by if it happens on axis, which flatters other fields.
        failed, _ = _inspect_rays(optic, field, wave)
        detail = None if ok else "unreliable: caustic in direction space"
        detail = _FAILED if failed else detail
        number = math.nan if detail else float(value)
        samples.append(Sample(number, field, wave, detail))
    return samples


def _lateral_color(optic: Optic, num_points: int = 16) -> list[Sample]:
    if len(set(_wavelengths(optic, "all"))) < 2:
        raise ValueError("lateral color needs at least two wavelengths.")
    data = LateralColor(optic, num_points=num_points).data
    heights = np.stack([_array(v) for v in data["lateral_color"]])
    spread = 1000.0 * (heights.max(axis=0) - heights.min(axis=0))
    return [
        Sample(
            float(value),
            (0.0, float(hy)),
            detail=None if np.isfinite(value) else "chief ray is vignetted or fails",
        )
        for hy, value in zip(_array(data["Hy"]), spread, strict=True)
    ]


def _glass_gaps(optic: Optic, operand_name: str) -> list[Sample]:
    operand = operand_registry.get(operand_name)
    return [
        Sample(_number(operand(optic, s)), detail=f"surface {s}")
        for s in range(1, optic.surfaces.num_surfaces - 1)
        if _is_glass_gap(optic, s)
    ]


def _center_thickness(optic: Optic) -> list[Sample]:
    return _glass_gaps(optic, "center_thickness")


def _edge_thickness(optic: Optic) -> list[Sample]:
    # Edge thickness needs semi-apertures. Refresh the derived ones on a copy,
    # because missing or stale values would change the caller's lens or result.
    work = copy.deepcopy(optic)
    work.updater.update_paraxial()
    return _glass_gaps(work, "edge_thickness")


_PRIMARY = {"wavelength": "primary"}

for _metric in (
    Metric("efl_mm", "mm", "Effective focal length.", _efl, {}, label="Focal length"),
    Metric(
        "fno",
        "",
        "Image-space F-number of the unclipped aperture.",
        _fno,
        {},
        label="F-number",
    ),
    Metric(
        "hfov_deg",
        "deg",
        "Object-space angle of the chief ray at the largest field, for an "
        "object at infinity.",
        _hfov,
        {},
        label="Half field of view",
    ),
    Metric(
        "ttl_mm",
        "mm",
        "Track length, first optical surface to image.",
        _ttl,
        {},
        label="Total track length",
    ),
    Metric(
        "bfd_mm",
        "mm",
        "Last gap before the image.",
        _bfd,
        {},
        label="Back focal distance",
    ),
    Metric(
        "rms_spot_um",
        "um",
        "RMS spot radius of the rays that reach the image, at every field.",
        _rms_spot,
        _PRIMARY | {"num_rings": 6},
        label="RMS spot radius",
    ),
    Metric(
        "rms_wfe_waves",
        "waves",
        "RMS wavefront error at every field, against a sphere around the chief ray.",
        _rms_wavefront,
        _PRIMARY | {"num_rays": 6},
        label="RMS wavefront error",
    ),
    Metric(
        "mtf",
        "",
        "Monochromatic FFT MTF at one frequency in cycles/mm, tangential and "
        "sagittal, at every field.",
        _mtf,
        {"frequency": REQUIRED} | _PRIMARY | {"num_rays": 128},
        label="MTF",
    ),
    Metric(
        "max_distortion_pct",
        "%",
        "Largest absolute distortion for fields along +y.",
        _max_distortion,
        _PRIMARY | {"num_points": 32},
        label="Maximum distortion",
    ),
    Metric(
        "min_relative_illumination",
        "",
        "Smallest relative illumination for fields along +y.",
        _relative_illumination,
        {"num_fields": 16},
        label="Minimum relative illumination",
    ),
    Metric(
        "lateral_color_um",
        "um",
        "Largest chief-ray height spread between wavelengths, for fields along +y.",
        _lateral_color,
        {"num_points": 16},
        label="Lateral color",
    ),
    Metric(
        "min_center_thickness_mm",
        "mm",
        "Center thickness of each glass gap.",
        _center_thickness,
        {},
        label="Minimum center thickness",
    ),
    Metric(
        "min_edge_thickness_mm",
        "mm",
        "Edge thickness of each glass gap.",
        _edge_thickness,
        {},
        label="Minimum edge thickness",
    ),
):
    metric_registry.register(_metric)
