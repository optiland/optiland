"""What Live Tune shows beside the sliders: key values and spots."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.dash_panel import SpotPlot
from optiland_gui.widgets.metric_tile import (
    DeltaChip,
    MetricSpec,
    delta_info,
    format_value,
)
from optiland_gui.widgets.requirements_header import text_label

METRICS = (
    MetricSpec(
        "rms", "RMS spot", "µm", 2, "lower", "Largest RMS spot radius of all fields"
    ),
    MetricSpec("efl", "Focal length", "mm", 3),
    MetricSpec("ttl", "Total track", "mm", 3),
    MetricSpec("fno", "F-number", "", 3),
    MetricSpec("merit", "Merit", "", 5, "lower"),
    MetricSpec("met", "Requirements", "", 0, "higher", "How many are met"),
)
_COLUMNS = 3


def frame_values(frame: dict[str, Any] | None) -> dict[str, float | None]:
    """Return the value of every metric of a frame.

    Args:
        frame: Result of ``prepare_frame``, or None.
    """
    if frame is None:
        return {metric.key: None for metric in METRICS}
    spots = [field["rms"] for field in frame["spots"] or []]
    met = frame["requirements"]
    return {
        **{key: frame["first_order"][key] for key in ("efl", "fno", "ttl")},
        # A field without rays has no spot, so there is no largest one either.
        "rms": max(spots) if spots and all(map(math.isfinite, spots)) else None,
        "merit": frame["merit"],
        "met": None if met is None else met[0],
    }


class _Metric(QWidget):
    """Caption, value and change of one metric."""

    def __init__(self, spec: MetricSpec) -> None:
        super().__init__()
        self.setObjectName("TunePlain")
        self.spec = spec
        unit = f", {spec.unit}" if spec.unit else ""
        self.caption = text_label("TuneCaption", spec.label + unit)
        self.caption.setToolTip(spec.description)
        self.value = text_label("TuneMetric")
        self.chip = DeltaChip()
        line = QHBoxLayout()
        line.setSpacing(5)
        line.addWidget(self.value)
        line.addWidget(self.chip)
        line.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.caption)
        layout.addLayout(line)

    def show_value(self, value: float | None, start: float | None, text: str) -> None:
        self.value.setText(text)
        delta = delta_info(value, start, self.spec.better)
        changed = delta is not None and delta.verdict != "flat"
        if changed and self.spec.key == "met":  # a share of a count says little
            delta = replace(delta, text=f"{delta.arrow} {abs(value - start):.0f}")
        self.chip.set_delta(delta if changed else None)
        self.chip.setVisible(changed)
        self.value.setToolTip(
            f"Started at {format_value(start, self.spec.digits)} {self.spec.unit}"
        )


class TuneReadout(QWidget):
    """Compares the lens being tuned with the lens it started from."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create the readout without values.

        Args:
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self.setObjectName("TunePlain")
        self.metrics = {metric.key: _Metric(metric) for metric in METRICS}
        self.spots = SpotPlot()
        self.spots.setMinimumHeight(96)
        # Shrink before the panel has to scroll.
        ignored = QSizePolicy.Policy.Ignored
        self.spots.setSizePolicy(QSizePolicy.Policy.Expanding, ignored)
        self._grid = QGridLayout()
        self._grid.setHorizontalSpacing(10)
        self._grid.setVerticalSpacing(3)
        for column in range(_COLUMNS):
            self._grid.setColumnStretch(column, 1)
            self._grid.setColumnMinimumWidth(column, 100)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(5)
        layout.addLayout(self._grid)
        layout.addWidget(self.spots, 1)
        self._arrange(list(self.metrics))

    def _arrange(self, keys: list[str]) -> None:
        """Place the metrics that are in use; the others leave no gap."""
        shown = [self.metrics[key] for key in keys]
        for metric in self.metrics.values():
            self._grid.removeWidget(metric)
            metric.setVisible(metric in shown)
        for index, metric in enumerate(shown):
            self._grid.addWidget(metric, index // _COLUMNS, index % _COLUMNS)

    def show_frames(
        self, frame: dict[str, Any] | None, start: dict[str, Any] | None
    ) -> None:
        """Show a frame and how it differs from the first one.

        Args:
            frame: The current frame, or None.
            start: The frame of the starting lens, or None.
        """
        values, starts = frame_values(frame), frame_values(start)
        for key, metric in self.metrics.items():
            text = format_value(values[key], metric.spec.digits)
            if key == "met" and values[key] is not None:
                text = f"{values[key]} of {frame['requirements'][1]}"
            metric.show_value(values[key], starts[key], text)
        optional = ("merit", "met")
        self._arrange(
            [
                key
                for key in self.metrics
                if key not in optional or (values[key], starts[key]) != (None, None)
            ]
        )
        spots = None if frame is None else frame["spots"]
        first = None if start is None else start["spots"]
        self.spots.set_data({"fields": spots, "start": first} if spots else None)

    def set_theme(self, theme: str) -> None:
        """Switch to the colors of ``"dark"`` or ``"light"``."""
        self.spots.set_theme(theme)
        for metric in self.metrics.values():
            metric.chip.set_theme(theme)
