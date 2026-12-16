"""Core types for thin-film optimization operands."""

from __future__ import annotations

import abc
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy.interpolate import interp1d

from .thin_film import ThinFilmOperand

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland.thin_film import ThinFilmStack

TargetType = Literal["equal", "below", "over"]


def _to_float(value: Any) -> float:
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def _linear_interp(
    axis: np.ndarray, values: np.ndarray, x_new: float | np.ndarray
) -> Any:
    """Linearly interpolate (with extrapolation) ``values`` defined on ``axis``.

    Args:
        axis: Sample positions.
        values: Values at the sample positions.
        x_new: Position(s) at which to evaluate.

    Returns:
        The interpolated value(s) at ``x_new``.
    """
    interp_func = interp1d(
        axis,
        values,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
    )
    return interp_func(x_new)


def _interpolate_on_axis(
    axis_values: list[float] | np.ndarray,
    value_array: np.ndarray,
    current: float | None,
    names: tuple[str, str],
) -> float:
    """Interpolate target values along a wavelength or AOI axis.

    Args:
        axis_values: Sample positions of the target values.
        value_array: Target values at the sample positions.
        current: Position at which to evaluate; required.
        names: Argument name and axis label used in error messages, e.g.
            ``("current_wl", "wavelength")``.

    Returns:
        float: The interpolated target value.

    Raises:
        ValueError: If ``current`` is None or the array lengths differ.
    """
    arg_name, axis_label = names
    if current is None:
        raise ValueError(f"{arg_name} must be provided for {axis_label} interpolation")
    axis_array = np.array(axis_values)
    if len(value_array) != len(axis_array):
        raise ValueError(f"Value and {axis_label} arrays must have same length")
    return float(_linear_interp(axis_array, value_array, current))


class ThinFilmOperandRegistry:
    """Registry for thin-film operand metric functions."""

    def __init__(self):
        self._registry: dict[str, Callable[..., float]] = {}

    def register(
        self, name: str, func: Callable[..., float], overwrite: bool = False
    ) -> None:
        if name in self._registry and not overwrite:
            raise ValueError(f'Operand "{name}" is already registered.')
        self._registry[name] = func

    def get(self, name: str) -> Callable[..., float] | None:
        return self._registry.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._registry


thin_film_operand_registry = ThinFilmOperandRegistry()
for _name, _func in {
    "R": ThinFilmOperand.reflectance,
    "T": ThinFilmOperand.transmittance,
    "A": ThinFilmOperand.absorptance,
    "reflectance": ThinFilmOperand.reflectance,
    "transmittance": ThinFilmOperand.transmittance,
    "absorptance": ThinFilmOperand.absorptance,
}.items():
    thin_film_operand_registry.register(_name, _func)


@dataclass(slots=True)
class ThinFilmEvaluationContext:
    """Bundles a thin-film stack for evaluation by a registered operand."""

    stack: ThinFilmStack


@dataclass
class OptimizationTarget:
    """Legacy spectral/angular target definition retained as public API."""

    property: str
    wavelength_nm: float | list[float]
    target_type: TargetType
    value: float | list[float]
    weight: float
    aoi_deg: float | list[float]
    polarization: str
    tolerance: float

    def interpolate_target_value(
        self,
        current_wl: float | None = None,
        current_aoi: float | None = None,
    ) -> float:
        if isinstance(self.value, int | float):
            return float(self.value)

        value_array = np.array(self.value)

        if isinstance(self.wavelength_nm, list | np.ndarray):
            return _interpolate_on_axis(
                self.wavelength_nm,
                value_array,
                current_wl,
                ("current_wl", "wavelength"),
            )

        if isinstance(self.aoi_deg, list | np.ndarray):
            return _interpolate_on_axis(
                self.aoi_deg,
                value_array,
                current_aoi,
                ("current_aoi", "AOI"),
            )

        return float(value_array[0])


class ThinFilmBaseOperand(abc.ABC):
    """Base class for merit-function operands."""

    weight: float

    @abc.abstractmethod
    def delta(self, context: ThinFilmEvaluationContext) -> float:
        """Compute the scalar residual for this operand."""

    def fun(self, context: ThinFilmEvaluationContext) -> float:
        return math.sqrt(float(self.weight)) * self.delta(context)

    @abc.abstractmethod
    def performance_data(self, context: ThinFilmEvaluationContext) -> dict[str, Any]:
        """Return performance metrics dict for reporting."""

    def plot(self, ax, plot_type: str, x_values: np.ndarray, **kwargs) -> None:
        return None


class SpectralOptimizationOperand(OptimizationTarget, ThinFilmBaseOperand):
    """Concrete operand for R/T/A spectral and angular targets."""

    @property
    def display_name(self) -> str:
        return self.property

    def _metric_function(self) -> Callable[..., float]:
        metric_function = thin_film_operand_registry.get(self.property)
        if metric_function is None:
            raise ValueError(f"Unknown operand type: {self.property}")
        return metric_function

    def _sample_points(self) -> list[tuple[float, float, float]]:
        points: list[tuple[float, float, float]] = []

        if isinstance(self.wavelength_nm, list | np.ndarray):
            aoi_deg = (
                float(self.aoi_deg)
                if not isinstance(self.aoi_deg, list | np.ndarray)
                else float(self.aoi_deg[0])
            )
            for wl in np.array(self.wavelength_nm):
                points.append(
                    (
                        float(wl),
                        aoi_deg,
                        self.interpolate_target_value(current_wl=float(wl)),
                    )
                )
            return points

        wavelength_nm = float(self.wavelength_nm)
        if isinstance(self.aoi_deg, list | np.ndarray):
            for aoi in np.array(self.aoi_deg):
                points.append(
                    (
                        wavelength_nm,
                        float(aoi),
                        self.interpolate_target_value(current_aoi=float(aoi)),
                    )
                )
            return points

        points.append(
            (
                wavelength_nm,
                float(self.aoi_deg),
                self.interpolate_target_value(),
            )
        )
        return points

    def _residual(self, current_value: float, target_value: float) -> float:
        if self.target_type == "equal":
            return current_value - target_value
        if self.target_type == "below":
            return max(0.0, current_value - target_value)
        if self.target_type == "over":
            return max(0.0, target_value - current_value)
        raise ValueError(f"Unknown target_type: {self.target_type}")

    def current_values(self, context: ThinFilmEvaluationContext) -> list[float]:
        metric_function = self._metric_function()
        values = []
        for wavelength_nm, aoi_deg, _target_value in self._sample_points():
            values.append(
                _to_float(
                    metric_function(
                        context.stack,
                        wavelength_nm,
                        aoi_deg,
                        self.polarization,
                    )
                )
            )
        return values

    def residuals(self, context: ThinFilmEvaluationContext) -> list[float]:
        residuals = []
        for current_value, (_wl, _aoi, target_value) in zip(
            self.current_values(context), self._sample_points(), strict=False
        ):
            residuals.append(self._residual(current_value, target_value))
        return residuals

    def delta(self, context: ThinFilmEvaluationContext) -> float:
        residuals = self.residuals(context)
        if not residuals:
            return 0.0
        return float(np.sqrt(np.mean(np.square(residuals))))

    def performance_data(self, context: ThinFilmEvaluationContext) -> dict[str, Any]:
        sample_points = self._sample_points()
        current_values = self.current_values(context)
        target_values = [target_value for _wl, _aoi, target_value in sample_points]

        if len(sample_points) == 1:
            wavelength_nm, aoi_deg, target_value = sample_points[0]
            current_value = current_values[0]
            return {
                "property": self.property,
                "wavelength_nm": wavelength_nm,
                "aoi_deg": aoi_deg,
                "target_type": self.target_type,
                "target_value": target_value,
                "current_value": current_value,
                "difference": current_value - target_value,
                "weight": self.weight,
            }

        wavelengths = [wavelength_nm for wavelength_nm, _aoi, _target in sample_points]
        angles = [aoi_deg for _wl, aoi_deg, _target in sample_points]
        wavelength_value: float | list[float]
        aoi_value: float | list[float]

        if isinstance(self.wavelength_nm, list | np.ndarray):
            wavelength_value = wavelengths
            aoi_value = angles[0]
        else:
            wavelength_value = wavelengths[0]
            aoi_value = angles

        return {
            "property": self.property,
            "wavelength_nm": wavelength_value,
            "aoi_deg": aoi_value,
            "target_type": self.target_type,
            "target_values": target_values,
            "current_values": current_values,
            "differences": [
                current - target
                for current, target in zip(current_values, target_values, strict=False)
            ],
            "weight": self.weight,
        }

    def plot(self, ax, plot_type: str, x_values: np.ndarray, **kwargs) -> None:
        if plot_type == "wavelength":
            self._plot_along_axis(
                ax,
                x_values,
                (
                    self.wavelength_nm,
                    self.aoi_deg,
                    kwargs.get("wavelength_range_nm"),
                    "nm",
                ),
            )
        elif plot_type == "angle":
            self._plot_along_axis(
                ax,
                x_values,
                (
                    self.aoi_deg,
                    self.wavelength_nm,
                    kwargs.get("angle_range_deg"),
                    "°",
                ),
            )

    def _plot_along_axis(
        self,
        ax: Any,
        x_values: np.ndarray,
        axis: tuple[Any, Any, tuple[float, float] | None, str],
    ) -> None:
        """Draw this operand's target against one swept axis.

        Args:
            ax: Matplotlib axes to draw on.
            x_values: Positions of the swept axis.
            axis: Tuple ``(swept, other, axis_range, unit)`` with the operand's
                value on the swept axis, its value on the other axis, the plotted
                range of the swept axis, and the unit label suffix.
        """
        swept, other, axis_range, unit = axis
        color_map = {"R": "red", "T": "blue", "A": "green"}
        target_styles = {"equal": "-", "below": "--", "over": ":"}
        color = color_map.get(self.property, "black")
        style = target_styles.get(self.target_type, "-")

        if isinstance(swept, list | np.ndarray):
            if isinstance(self.value, list | np.ndarray):
                y_target = _linear_interp(
                    np.array(swept), np.array(self.value), x_values
                )
            else:
                y_target = np.full_like(x_values, self.value)

            ax.plot(
                x_values,
                y_target,
                linestyle=style,
                color=color,
                label=f"{self.property} {self.target_type}",
            )
            return

        if (
            axis_range is not None
            and axis_range[0] <= swept <= axis_range[1]
            and not isinstance(other, list | np.ndarray)
        ):
            ax.axvline(
                swept,
                color=color,
                linestyle=style,
                label=f"{self.property} @ {swept}{unit}",
            )


@dataclass
class ThinFilmCustomOperand(ThinFilmBaseOperand):
    """User-defined scalar operand registered in the thin-film registry."""

    operand_type: str
    weight: float = 1.0
    target: float | None = None
    min_val: float | None = None
    max_val: float | None = None
    input_data: dict[str, Any] | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        if self.target is not None and (
            self.min_val is not None or self.max_val is not None
        ):
            raise ValueError(
                "Custom operand cannot accept both equality and inequality targets"
            )

    @property
    def display_name(self) -> str:
        return self.label or self.operand_type

    def value(self, context: ThinFilmEvaluationContext) -> float:
        metric_function = thin_film_operand_registry.get(self.operand_type)
        if metric_function is None:
            raise ValueError(f"Unknown operand type: {self.operand_type}")

        input_data = dict(self.input_data or {})
        input_data.setdefault("stack", context.stack)
        return _to_float(metric_function(**input_data))

    def delta(self, context: ThinFilmEvaluationContext) -> float:
        current_value = self.value(context)
        if self.target is not None:
            return current_value - self.target

        lower_penalty = (
            max(0.0, self.min_val - current_value) if self.min_val is not None else 0.0
        )
        upper_penalty = (
            max(0.0, current_value - self.max_val) if self.max_val is not None else 0.0
        )
        return lower_penalty + upper_penalty

    def performance_data(self, context: ThinFilmEvaluationContext) -> dict[str, Any]:
        current_value = self.value(context)
        return {
            "property": self.display_name,
            "operand_type": self.operand_type,
            "target_value": self.target,
            "min_value": self.min_val,
            "max_value": self.max_val,
            "current_value": current_value,
            "difference": self.delta(context),
            "weight": self.weight,
        }

    def plot(self, ax, plot_type: str, x_values: np.ndarray, **kwargs) -> None:
        """Draw horizontal reference lines for min_val / max_val / target.

        Since a custom operand is a scalar metric without an intrinsic
        wavelength or angle axis, its constraint bounds are shown as horizontal
        lines so they can be read against whichever quantity is on the y-axis.
        """
        color = "darkorange"
        base = self.display_name
        if self.target is not None:
            ax.axhline(
                self.target,
                linestyle="-",
                color=color,
                label=f"{base} = {self.target:.3f}",
            )
        if self.min_val is not None:
            ax.axhline(
                self.min_val,
                linestyle="--",
                color=color,
                label=f"{base} \u2265 {self.min_val:.3f}",
            )
        if self.max_val is not None:
            ax.axhline(
                self.max_val,
                linestyle=":",
                color=color,
                label=f"{base} \u2264 {self.max_val:.3f}",
            )


class ThinFilmOperandManager:
    """Manages operand instances for the thin-film optimizer."""

    def __init__(self):
        self.operands: list[ThinFilmBaseOperand] = []

    def add(self, operand: ThinFilmBaseOperand) -> None:
        self.operands.append(operand)

    def clear(self) -> None:
        self.operands = []

    def __iter__(self):
        return iter(self.operands)

    def __len__(self) -> int:
        return len(self.operands)

    def __getitem__(self, index: int) -> ThinFilmBaseOperand:
        return self.operands[index]
