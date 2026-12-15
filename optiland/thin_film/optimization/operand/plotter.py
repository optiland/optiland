"""Plotting utilities for thin-film optimization operands."""

from __future__ import annotations

import numpy as np


class ThinFilmOperandPlotter:
    """Dedicated plotter for thin-film optimization operands."""

    def __init__(self, operands):
        self.operands = list(operands)

    def _collect_range(
        self, attr: str, default: tuple[float, float]
    ) -> tuple[float, float]:
        """Return the padded range spanned by an operand attribute.

        Args:
            attr: Operand attribute name, e.g. ``"wavelength_nm"``.
            default: Range returned when no operand defines the attribute.

        Returns:
            tuple[float, float]: Lower and upper bound with a 10% margin.
        """
        values = []
        for operand in self.operands:
            value = getattr(operand, attr, None)
            if value is None:
                continue
            if isinstance(value, list | np.ndarray):
                values.extend(value)
            else:
                values.append(value)

        if not values:
            return default

        margin = (max(values) - min(values)) * 0.1
        return (min(values) - margin, max(values) + margin)

    def _wavelength_range(self) -> tuple[float, float]:
        return self._collect_range("wavelength_nm", (400.0, 800.0))

    def _angle_range(self) -> tuple[float, float]:
        return self._collect_range("aoi_deg", (0.0, 80.0))

    def plot(
        self,
        ax,
        plot_type: str = "wavelength",
        wavelength_range_nm: tuple[float, float] | None = None,
        angle_range_deg: tuple[float, float] | None = None,
        num_points: int = 100,
    ) -> None:
        if not self.operands:
            return

        if plot_type == "wavelength":
            wavelength_range_nm = wavelength_range_nm or self._wavelength_range()
            x_values = np.linspace(
                wavelength_range_nm[0], wavelength_range_nm[1], num_points
            )
            for operand in self.operands:
                operand.plot(
                    ax,
                    plot_type,
                    x_values,
                    wavelength_range_nm=wavelength_range_nm,
                )
        elif plot_type == "angle":
            angle_range_deg = angle_range_deg or self._angle_range()
            x_values = np.linspace(angle_range_deg[0], angle_range_deg[1], num_points)
            for operand in self.operands:
                operand.plot(
                    ax,
                    plot_type,
                    x_values,
                    angle_range_deg=angle_range_deg,
                )
        else:
            raise ValueError(
                f"Invalid plot_type '{plot_type}'. Must be 'wavelength' or 'angle'."
            )

        handles, labels = ax.get_legend_handles_labels()
        if handles and labels:
            ax.legend()
