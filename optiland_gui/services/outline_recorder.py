"""Collects layout outlines without building Matplotlib axes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from matplotlib.lines import Line2D
from matplotlib.text import Annotation

if TYPE_CHECKING:
    from matplotlib.patches import Patch


class OutlineRecorder:
    """Stands in for the axes that the 2D layout plotters draw on.

    Real axes compute ticks and data limits for every artist, which takes most
    of the time of a small layout and is thrown away: the GUI reads only the
    coordinates and draws them on its own canvas.

    Attributes:
        lines: Lines in the order they were plotted.
        patches: Patches in the order they were added.
        texts: Annotations in the order they were added.
    """

    def __init__(self) -> None:
        """Create an empty recorder."""
        self.lines: list[Line2D] = []
        self.patches: list[Patch] = []
        self.texts: list[Annotation] = []

    def plot(self, x: Any, y: Any, **style: Any) -> list[Line2D]:
        """Record one line and return it in a list, as ``Axes.plot`` does.

        Args:
            x: Horizontal coordinates.
            y: Vertical coordinates.
            **style: Line properties.
        """
        line = Line2D(x, y, **{"label": f"_child{len(self.lines)}", **style})
        self.lines.append(line)
        return [line]

    def add_patch(self, patch: Patch) -> Patch:
        """Record a patch and return it.

        Args:
            patch: The patch.
        """
        self.patches.append(patch)
        return patch

    def annotate(self, text: str, xy: tuple[float, float], **options: Any) -> None:
        """Record an annotation.

        Args:
            text: Its text.
            xy: The annotated point.
            **options: Arguments of ``matplotlib.text.Annotation``.
        """
        self.texts.append(Annotation(text, xy, **options))
