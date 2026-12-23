"""Thermal Focus Shift Analysis

This module provides a thermal focus shift analysis for optical systems:
paraxial defocus and effective focal length change as a function of
temperature, relative to the system at the reference temperature.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt

import optiland.backend as be
from optiland.environment import optic_at_temperature

from .base import BaseAnalysis

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from optiland.optic import Optic


class ThermalFocusShift(BaseAnalysis):
    """Thermal focus shift: paraxial defocus and focal length change vs temperature.

    For each temperature, a thermally perturbed copy of the optic is built with
    :func:`~optiland.environment.optic_at_temperature` and compared against a
    baseline copy at ``reference_temperature`` (default ``20.0`` °C).

    - **Defocus** (mm): distance from the thermally shifted image surface to
      the paraxial focus, minus the same quantity at ``reference_temperature``.
      Positive values mean the paraxial focus lies behind (+z) the image
      surface.
    - **Focal length change** (mm): ``hot.paraxial.f2() - base.paraxial.f2()``.

    Args:
        optic (Optic): The optic object to analyze. The input optic is never
            modified.
        temperatures (Sequence[float] | None, optional): Temperatures in °C to
            evaluate. If ``None``, defaults to ``be.linspace(-20, 60, 9)``.
        wavelength (float | str, optional): Wavelength in µm to evaluate, or
            ``"primary"`` to use the optic's primary wavelength. Defaults to
            ``"primary"``.
        **thermal_kwargs: Additional keyword arguments forwarded to
            :func:`~optiland.environment.optic_at_temperature` (such as
            ``pressure``, ``reference_temperature``, ``mount_cte``,
            ``medium_cte``, and ``surface_cte``).

    Attributes:
        optic (Optic): The optic object being analyzed.
        temperatures (be.ndarray): Evaluated temperatures in °C.
        thermal_kwargs (dict): Keyword arguments forwarded to
            ``optic_at_temperature``.
        data (dict): Generated data with keys:

            - ``"temperatures"``: 1D backend array of temperatures (°C).
            - ``"defocus"``: 1D backend array of paraxial defocus (mm).
            - ``"focal_length_change"``: 1D backend array of effective focal
              length change (mm).
    """

    def __init__(
        self,
        optic: Optic,
        temperatures: Sequence[float] | None = None,
        wavelength: float | str = "primary",
        **thermal_kwargs,
    ):
        if temperatures is None:
            self.temperatures = be.linspace(-20, 60, 9)
        else:
            self.temperatures = be.asarray(temperatures)
        self.thermal_kwargs = thermal_kwargs

        if isinstance(wavelength, str):
            if wavelength != "primary":
                raise ValueError(
                    "wavelength must be 'primary' or a float in µm, "
                    f"got {wavelength!r}."
                )
            self._target_wavelength: float | None = None
            super().__init__(optic, wavelengths="primary")
        else:
            self._target_wavelength = float(wavelength)
            super().__init__(optic, wavelengths=[self._target_wavelength])

    def _eval_at_temperature(self, temperature: float):
        """Evaluate paraxial focus offset and focal length at ``temperature``.

        Args:
            temperature (float): Temperature in °C.

        Returns:
            tuple: ``(focus_offset, f2)`` as backend scalars in mm, where
                ``focus_offset`` is the ``image_solve()`` thickness delta.
        """
        copy_optic = optic_at_temperature(
            self.optic, temperature, **self.thermal_kwargs
        )
        if self._target_wavelength is not None:
            copy_optic.wavelengths.add(value=self._target_wavelength, is_primary=True)

        f2 = be.ravel(be.asarray(copy_optic.paraxial.f2()))[0]
        t0 = be.ravel(be.asarray(copy_optic.surfaces[-2].thickness))[0]
        copy_optic.updater.image_solve()
        t1 = be.ravel(be.asarray(copy_optic.surfaces[-2].thickness))[0]
        return t1 - t0, f2

    def _generate_data(self) -> dict:
        """Generate defocus and focal length change across ``self.temperatures``.

        Returns:
            dict: Dictionary containing ``"temperatures"`` (°C),
                ``"defocus"`` (mm), and ``"focal_length_change"`` (mm).
        """
        reference_temperature = float(
            self.thermal_kwargs.get("reference_temperature", 20.0)
        )
        d_base, f2_base = self._eval_at_temperature(reference_temperature)

        defocus_list = []
        efl_change_list = []
        for temp in self.temperatures:
            d_hot, f2_hot = self._eval_at_temperature(float(temp))
            defocus_list.append(d_hot - d_base)
            efl_change_list.append(f2_hot - f2_base)

        return {
            "temperatures": self.temperatures,
            "defocus": be.stack(defocus_list),
            "focal_length_change": be.stack(efl_change_list),
        }

    def view(
        self,
        fig_to_plot_on: Figure | None = None,
        figsize: tuple[float, float] = (8, 5.5),
        *,
        show: bool = True,
    ) -> tuple[Figure, Axes]:
        """Display a plot of defocus and focal length change vs temperature.

        Args:
            fig_to_plot_on (Figure | None, optional): Existing figure to plot
                on. If ``None``, a new figure is created. Defaults to ``None``.
            figsize (tuple[float, float], optional): Figure size in inches.
                Defaults to ``(8, 5.5)``.
            show (bool, optional): If ``True``, calls ``plt.show()``. Set to
                ``False`` for headless use. Defaults to ``True``.

        Returns:
            tuple[Figure, Axes]: The figure and the primary (left) axes.
        """
        is_gui_embedding = fig_to_plot_on is not None

        if is_gui_embedding:
            current_fig = fig_to_plot_on
            current_fig.clear()
            ax = current_fig.add_subplot(111)
        else:
            current_fig, ax = plt.subplots(figsize=figsize)

        temps_np = be.to_numpy(self.data["temperatures"])
        defocus_np = be.to_numpy(self.data["defocus"])
        efl_np = be.to_numpy(self.data["focal_length_change"])
        ref_temp = float(self.thermal_kwargs.get("reference_temperature", 20.0))

        ax.plot(temps_np, defocus_np, "C0-o", label="Defocus", zorder=10)
        ax.axvline(
            x=ref_temp,
            color="k",
            linestyle="--",
            linewidth=0.8,
            label=f"Reference ({ref_temp:g} °C)",
        )
        ax.set_xlabel("Temperature (°C)")
        ax.set_ylabel("Defocus (mm)", color="C0")
        ax.tick_params(axis="y", labelcolor="C0")
        ax.grid(True)

        ax_right = ax.twinx()
        ax_right.plot(
            temps_np,
            efl_np,
            "C1--s",
            label="Focal Length Change",
            zorder=10,
        )
        ax_right.set_ylabel("Focal Length Change (mm)", color="C1")
        ax_right.tick_params(axis="y", labelcolor="C1")

        lines_left, labels_left = ax.get_legend_handles_labels()
        lines_right, labels_right = ax_right.get_legend_handles_labels()
        ax.legend(lines_left + lines_right, labels_left + labels_right, loc="best")
        ax.set_title("Thermal Focus Shift")
        current_fig.tight_layout()

        if is_gui_embedding and hasattr(current_fig, "canvas"):
            current_fig.canvas.draw_idle()
        if show and not is_gui_embedding:
            plt.show()
        return current_fig, ax
