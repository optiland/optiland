"""Worker jobs that show all configurations of a lens side by side.

``evaluate`` fills the results of the configuration table, and
``prepare_stack`` draws the layouts of several configurations in one scene. Both
take the lens of the active configuration and the table, and build the other
lenses themselves. A configuration that fails never hides the others.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland_gui.configurations import goals
from optiland_gui.configurations.model import ConfigurationSet

from ._configuration_problem import configuration_lens
from .dash_tasks import merit_summary, spot_summary
from .job_records import CalculationCancelled, OpticSnapshot, check_cancelled
from .layout_tasks import prepare_2d
from .model_initialization import update_keeping_folded_apertures

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import Event

    from optiland.optic import Optic
    from optiland_gui.configurations.model import Configuration

logger = logging.getLogger(__name__)

#: Where the layouts of a stack have the same z.
ALIGN_FIRST = "first"
ALIGN_IMAGE = "image"
#: Free space between two layouts, as a fraction of the tallest one.
STACK_GAP = 0.15


# ----------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------


def _worst_spot(optic: Optic) -> float:
    # Unlike max(), this is NaN when any field cannot be traced.
    return np.max([field["rms"] for field in spot_summary(optic)["fields"]])


#: The results of the table that need no goals.
METRICS: dict[str, Callable[[Any], Any]] = {
    "efl": lambda optic: optic.paraxial.f2(),
    "fno": lambda optic: optic.paraxial.FNO(),
    "rms_spot": _worst_spot,
    "total_track": lambda optic: optic.total_track,
}


def evaluate(
    snapshot: OpticSnapshot,
    parameters: dict,
    progress: Callable[..., None],
    cancelled: Event,
) -> dict:
    """Compute the results of every configuration.

    Args:
        snapshot: The lens of the active configuration.
        parameters: ``configurations``, the table as a dict, ``operands`` and
            ``operand_metadata`` of the optimization setup.
        progress: Worker progress reporter. After each configuration, its
            ``details`` hold ``configuration`` and ``results``.
        cancelled: Cancellation flag, checked between results.

    Returns:
        For each configuration id a dict with the entries of :data:`METRICS`
        and ``merit``. Each is ``{"value": float}`` or ``{"error": reason}``;
        spot radii are in micrometres. A merit without goals has the value None.
    """
    configurations = ConfigurationSet.from_dict(parameters["configurations"])
    # The active configuration is the one that the user edits.
    order = sorted(
        configurations.configurations, key=lambda c: c.id != configurations.active_id
    )
    results = {}
    for index, configuration in enumerate(order):
        check_cancelled(cancelled)
        results[configuration.id] = _evaluate_one(
            snapshot, configurations, configuration, parameters, cancelled
        )
        progress(
            "Evaluating configurations",
            index + 1,
            len(order),
            details={
                "configuration": configuration.id,
                "results": results[configuration.id],
            },
        )
    return results


def _evaluate_one(
    snapshot: OpticSnapshot,
    configurations: ConfigurationSet,
    configuration: Configuration,
    parameters: dict,
    cancelled: Event,
) -> dict[str, dict]:
    """Return every result of one configuration, as a value or a reason."""

    def merit(optic: Optic) -> float | None:
        seen = (goals.resolve(o, configuration) for o in parameters["operands"])
        plain = [goal for goal in seen if goal is not None]
        summary = merit_summary(optic, plain, parameters["operand_metadata"])
        return None if summary is None else math.sqrt(summary["merit"])

    metrics = {**METRICS, "merit": merit}
    try:
        optic = configuration_lens(snapshot, configurations, configuration.id)
        update_keeping_folded_apertures(optic)
    except Exception as error:
        logger.debug("A configuration cannot be built.", exc_info=True)
        return {name: {"error": str(error)} for name in metrics}
    results = {}
    for name, metric in metrics.items():
        check_cancelled(cancelled)
        results[name] = _measure(metric, optic)
    return results


def _measure(metric: Callable[[Any], Any], optic: Optic) -> dict:
    try:
        value = metric(optic)
        if value is None:
            return {"value": None}
        number = float(np.asarray(be.to_numpy(value)).ravel()[0])
    except Exception as error:
        logger.debug("A result cannot be computed.", exc_info=True)
        return {"error": str(error) or type(error).__name__}
    if not math.isfinite(number):
        return {"error": "Not all rays reach the image, or the value is infinite."}
    return {"value": number}


# ----------------------------------------------------------------------
# Stacked layouts
# ----------------------------------------------------------------------


def prepare_stack(
    snapshot: OpticSnapshot,
    parameters: dict,
    progress: Callable[..., None],
    cancelled: Event,
) -> dict:
    """Draw several configurations below each other.

    Args:
        snapshot: The lens of the active configuration.
        parameters: ``configurations``, the table as a dict; ``ids``, the
            configurations to draw from top to bottom; optionally ``align``,
            :data:`ALIGN_FIRST` or :data:`ALIGN_IMAGE`; and the ray settings of
            :func:`~optiland_gui.services.layout_tasks.prepare_2d`.
        progress: Worker progress reporter.
        cancelled: Cancellation flag.

    Returns:
        The scene of :func:`stack_layouts`, with ``errors``, the reason by id
        for each configuration that cannot be drawn.

    Raises:
        ValueError: If none of the configurations can be drawn.
    """
    configurations = ConfigurationSet.from_dict(parameters["configurations"])
    surface = -1 if parameters.get("align") == ALIGN_IMAGE else 1
    layouts, errors = [], {}
    for index, configuration_id in enumerate(parameters["ids"]):
        check_cancelled(cancelled)
        name = configurations.configuration(configuration_id).name
        progress(f"Drawing {name}", index, len(parameters["ids"]))
        try:
            lens = configuration_lens(snapshot, configurations, configuration_id)
            update_keeping_folded_apertures(lens)
            data = prepare_2d(
                OpticSnapshot.capture(lens), parameters, _no_progress, cancelled
            )
            positions = np.asarray(be.to_numpy(lens.surfaces.positions)).ravel()
        except CalculationCancelled:
            raise
        except Exception as error:
            logger.debug("A configuration cannot be drawn.", exc_info=True)
            errors[configuration_id] = str(error)
            continue
        origin = float(positions[surface])
        layouts.append({**data, "id": configuration_id, "label": name, "z": origin})
    if not layouts:
        raise ValueError("; ".join(errors.values()) or "No configuration to draw.")
    return {**stack_layouts(layouts), "errors": errors}


def _no_progress(*args: Any, **kwargs: Any) -> None:
    """Ignore the steps of a single layout."""


def stack_layouts(layouts: list[dict]) -> dict:
    """Move prepared layouts into one scene, the first at the top.

    All layouts keep their scale. The first one keeps its height, so the scene
    of a single configuration is its ordinary layout.

    Args:
        layouts: Results of ``prepare_2d`` with the additional entries ``id``,
            ``label`` and ``z``, the position that is the same in all of them.

    Returns:
        A scene as ``prepare_2d`` returns it, which the layout presenter draws.
        Each primitive also has the ``configuration`` that it belongs to. The
        outlines of a surface, which highlight it, cover all layouts and are
        separated by NaN. ``layouts`` lists for each configuration ``id``,
        ``label``, the shift ``z`` and ``y`` of its axis, and its ``bounds`` as
        ``(z min, z max, y min, y max)`` in the scene. ``edges`` gives the lowest
        and highest point of each surface outline by surface number.
    """
    boxes = [_bounds(layout) for layout in layouts]
    gap = STACK_GAP * max(box[3] - box[2] for box in boxes)
    primitives, annotations, placed = [], [], []
    boundaries: dict[int, list] = {}
    references: dict[int, list] = {}
    bottom = None
    for layout, box in zip(layouts, boxes, strict=True):
        z = layouts[0]["z"] - layout["z"]
        y = 0.0 if bottom is None else bottom - gap - box[3]
        bottom = box[2] + y
        shift = np.array([z, y])
        edges: dict[int, tuple] = {}
        primitives += [
            {**item, "xy": item["xy"] + shift, "configuration": layout["id"]}
            for item in layout["primitives"]
        ]
        annotations += [_move_arrow(item, shift) for item in layout["annotations"]]
        for outlines, name in ((boundaries, "boundaries"), (references, "references")):
            for surface, (oz, oy) in layout[name].items():
                points = np.column_stack([np.ravel(oz), np.ravel(oy)]) + shift
                outlines.setdefault(surface, []).append(points)
                if np.isfinite(points[:, 1]).any():
                    lowest, highest = np.nanargmin(points, 0), np.nanargmax(points, 0)
                    edges[surface] = (points[lowest[1]], points[highest[1]])
        placed.append(
            {
                "id": layout["id"],
                "label": layout["label"],
                "z": z,
                "y": y,
                "bounds": (box[0] + z, box[1] + z, box[2] + y, box[3] + y),
                "edges": edges,
            }
        )
    return {
        "name": layouts[0]["name"],
        "primitives": primitives,
        "boundaries": {i: _join(parts) for i, parts in boundaries.items()},
        # The presenter draws one outline for each surface. A lens boundary in
        # one layout can be a reference in another, so both must be complete.
        "references": {i: _join(parts) for i, parts in references.items()},
        "annotations": annotations,
        "extent": np.nanmax([layout["extent"] for layout in layouts], axis=0),
        "extent_sources": layouts[0]["extent_sources"],
        "layouts": placed,
    }


def _bounds(layout: dict) -> tuple[float, float, float, float]:
    """Return ``(z min, z max, y min, y max)`` of all that a layout draws."""
    points = [np.asarray(item["xy"], dtype=float) for item in layout["primitives"]]
    points += [
        np.array([item["xy"], item["xytext"]], dtype=float)
        for item in layout["annotations"]
    ]
    every = np.concatenate(points) if points else np.zeros((1, 2))
    every = every[np.isfinite(every).all(axis=1)]
    if not len(every):
        return 0.0, 0.0, 0.0, 0.0
    (z0, y0), (z1, y1) = every.min(axis=0), every.max(axis=0)
    return float(z0), float(z1), float(y0), float(y1)


def _move_arrow(item: dict, shift: np.ndarray) -> dict:
    """Return a moved copy of an annotation arrow."""
    moved = {name: tuple(np.asarray(item[name]) + shift) for name in ("xy", "xytext")}
    return {**item, **moved}


def _join(parts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Join outlines into one ``(z, y)`` pair that a line draws with breaks."""
    pieces = [parts[0]]
    for part in parts[1:]:
        pieces += [np.full((1, 2), np.nan), part]
    joined = np.concatenate(pieces)
    return joined[:, 0], joined[:, 1]
