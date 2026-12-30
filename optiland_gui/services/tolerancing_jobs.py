"""Process-only tolerancing handlers run in the calculation worker.

Every handler has the signature of a calculation job,
``handler(snapshot, parameters, progress, cancelled)``. ``parameters["setup"]``
is ``ToleranceSetup.to_dict()``. Results are plain dicts keyed by row,
criterion and compensator uid, never by label.
"""

from __future__ import annotations

import logging
import math
import multiprocessing
import os
import secrets
import sys
import time
import warnings
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.iso10110 import DrawingSpec
from optiland.tolerancing import (
    InverseSensitivity,
    SensitivityAnalysis,  # noqa: F401 (re-exported)
    Tolerancing,
)
from optiland.tolerancing.iso10110_bridge import tolerances_from_drawing
from optiland.tolerancing.monte_carlo import MonteCarlo
from optiland.tolerancing.presets import add_default_tolerances
from optiland.tolerancing.tolerance import Tolerance  # noqa: F401 (re-exported)

from ._tolerancing_problem import (  # noqa: F401 (re-exported)
    PROGRESS_INTERVAL,
    QUICK_FOCUS_KEY,
    _Problem,
    _Throttle,
    _UidTolerance,
)
from ._tolerancing_sensitivity import (  # noqa: F401 (re-exported)
    SENSITIVITY_BATCH,
    _batches,
    _compensate_with,
    _SensitivityRun,
)
from .job_records import check_cancelled
from .tolerancing_model import ToleranceSetup, build_tolerancing  # noqa: F401 (re-exported)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from threading import Event

    from .job_records import OpticSnapshot

logger = logging.getLogger(__name__)

#: Upper bound of the worker processes of one Monte Carlo run.
MAX_WORKERS = 8


_LIMIT_KEYS = ("limit", "minus", "plus", "distribution")
_FORM_TYPES = ("fringes", "irregularity")


def _worker_count(requested: int) -> int:
    """Clamp a requested worker count; torch runs serially."""
    if be.get_backend() != "numpy":
        return 1
    ceiling = max(1, min((os.cpu_count() or 2) - 1, MAX_WORKERS))
    return max(1, min(int(requested), ceiling))


@contextmanager
def _pool_safe_streams() -> Iterator[None]:
    """Keep Monte Carlo pool processes away from the worker's job pipes.

    The calculation worker reads jobs from stdin on a thread and writes framed
    messages to stdout. On Windows a child that receives those pipes as its
    standard handles makes the pending read return nothing, which the worker
    takes as the GUI going away. The handles are pointed at the null device
    while the pool starts; the worker's own file descriptors are unaffected.
    Elsewhere the pool is spawned, because a forked child would deadlock on the
    lock of the stdin that is being read.
    """
    if sys.platform != "win32":
        method = multiprocessing.get_start_method(allow_none=True)
        multiprocessing.set_start_method("spawn", force=True)
        try:
            yield
        finally:
            multiprocessing.set_start_method(method, force=True)
        return

    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetStdHandle.argtypes = [wintypes.DWORD]
    kernel.GetStdHandle.restype = wintypes.HANDLE
    kernel.SetStdHandle.argtypes = [wintypes.DWORD, wintypes.HANDLE]
    standard = (wintypes.DWORD(-10).value, wintypes.DWORD(-11).value)  # in, out
    with open(os.devnull, "r+b") as null:
        saved = [kernel.GetStdHandle(which) for which in standard]
        for which in standard:
            kernel.SetStdHandle(which, msvcrt.get_osfhandle(null.fileno()))
        try:
            yield
        finally:
            for which, handle in zip(standard, saved, strict=True):
                kernel.SetStdHandle(which, handle)


def monte_carlo(
    snapshot: OpticSnapshot,
    parameters: dict,
    progress: Callable[..., None],
    cancelled: Event,
) -> dict:
    """Run Monte Carlo trials, streaming rows in batches.

    A seed is drawn when the setup has none. An error part way, for example
    from a compensator, returns the finished trials with ``complete`` False.

    Returns:
        ``meta``, ``nominal`` (compensated, per criterion uid), ``records``
        sorted by trial index, ``seed``, ``total``,
        ``workers``, ``n_failed``, ``elapsed``, ``complete`` and ``error``.
    """
    started = time.monotonic()
    check_cancelled(cancelled)
    progress("Preparing Monte Carlo")
    problem = _Problem(snapshot, parameters)
    settings = problem.setup.mc
    total = int(settings.trials)
    seed = secrets.randbits(32) if settings.seed is None else int(settings.seed)
    workers = _worker_count(settings.workers)
    analysis = MonteCarlo(problem.tolerancing)
    nominal = problem.nominal()
    records: list[dict] = []
    pending: list[dict] = []
    throttle = _Throttle()

    def publish(force: bool = False) -> None:
        if pending and throttle.ready(force):
            progress(
                "Running Monte Carlo",
                len(records),
                total,
                details={"rows": pending.copy()},
            )
            pending.clear()

    def callback(index: int, count: int, row: dict) -> None:
        check_cancelled(cancelled)
        record = problem.record(index, row)
        records.append(record)
        pending.append(record)
        publish()

    progress(
        "Running Monte Carlo",
        0,
        total,
        details={
            "meta": {**problem.meta(), "seed": seed, "workers": workers},
            "nominal": nominal,
        },
    )
    error = ""
    try:
        # callbacks of parallel trials arrive out of order
        with _pool_safe_streams() if workers > 1 else nullcontext():
            analysis.run(total, seed=seed, workers=workers, callback=callback)
    except Exception as exc:
        check_cancelled(cancelled)
        if not records:
            raise
        logger.debug("Monte Carlo stopped early.", exc_info=True)
        error = str(exc) or type(exc).__name__
    publish(force=True)
    records.sort(key=lambda record: record["index"])
    return {
        "meta": problem.meta(),
        "nominal": nominal,
        "records": records,
        "seed": seed,
        "total": total,
        "workers": workers,
        "n_failed": sum(record["failed"] for record in records),
        "elapsed": time.monotonic() - started,
        "complete": not error,
        "error": error,
    }


def sensitivity(
    snapshot: OpticSnapshot,
    parameters: dict,
    progress: Callable[..., None],
    cancelled: Event,
) -> dict:
    """Evaluate every tolerance at both limits.

    The core analysis runs once per batch of at most six tolerances and six
    criteria. All batches share one problem, so criterion
    targets and compensators are those of the whole setup.

    Returns:
        ``meta``, ``rows`` (``uid``, ``side``, ``value``, ``criteria``,
        ``compensators``), ``nominal`` and ``rss`` per criterion uid,
        ``seconds_per_trial`` and ``elapsed``.
    """
    started = time.monotonic()
    check_cancelled(cancelled)
    progress("Preparing sensitivity analysis")
    problem = _Problem(snapshot, parameters)
    tolerancing = problem.tolerancing
    perturbations, operands = tolerancing.perturbations, tolerancing.operands
    if not operands:
        raise ValueError("No criteria to evaluate.")
    if not perturbations:
        raise ValueError("No valid tolerances to analyse.")
    _compensate_with(tolerancing, operands)

    criterion_batches = _batches(list(range(len(operands))))
    tolerance_batches = _batches(perturbations)
    total = 2 * len(perturbations) * len(criterion_batches)
    run = _SensitivityRun(problem, progress, cancelled, total)
    nominal_trials = 0
    trials_started = time.monotonic()

    for indices in criterion_batches:
        for batch in tolerance_batches:
            run.analyse(indices, batch)
            nominal_trials += 1

    seconds = (time.monotonic() - trials_started) / (total + nominal_trials)
    return {
        "meta": problem.meta(),
        "rows": list(run.rows.values()),
        "nominal": run.nominal,
        "rss": {uid: math.sqrt(value) for uid, value in run.squares.items()},
        "seconds_per_trial": seconds,
        "elapsed": time.monotonic() - started,
    }


def inverse(
    snapshot: OpticSnapshot,
    parameters: dict,
    progress: Callable[..., None],
    cancelled: Event,
) -> dict:
    """Find the limits that keep every budgeted criterion within its budget.

    Returns:
        ``meta``, ``limits`` (row uid to ``minus``, ``plus``, ``capped_minus``,
        ``capped_plus``, ``limiting_minus``, ``limiting_plus``) and ``elapsed``.
        The limiting values are criterion uids, ``"ray failure"``, or None
        when capped.

    Raises:
        ValueError: If no enabled criterion has a budget.
    """
    started = time.monotonic()
    check_cancelled(cancelled)
    progress("Preparing inverse sensitivity")
    problem = _Problem(snapshot, parameters)
    budgets = {c.uid: c.budget for c in problem.setup.criteria}
    max_change = {
        index: budgets[uid]
        for index, uid in enumerate(problem.criterion_uids)
        if budgets[uid] is not None
    }
    if not max_change:
        raise ValueError("Inverse limits need a criterion with a budget.")
    analysis = InverseSensitivity(problem.tolerancing, max_change)
    throttle = _Throttle()

    def callback(index: int, total: int, row: dict) -> None:
        check_cancelled(cancelled)
        if throttle.ready(index + 1 == total):
            progress(
                "Searching limits",
                index + 1,
                total,
                details={"uid": row["tolerance"], "side": row["side"]},
            )

    analysis.run(callback=callback)

    def criterion(name: Any) -> str | None:
        if not isinstance(name, str):
            return None
        if name not in analysis.operand_names:
            return name  # a reason that is not a criterion, such as "ray failure"
        return problem.criterion_uids[analysis.operand_names.index(name)]

    limits = {}
    for row in analysis.get_results().to_dict("records"):
        limits[row["tolerance"]] = {
            "minus": float(row["inverse_minus"]),
            "plus": float(row["inverse_plus"]),
            "capped_minus": bool(row["capped_minus"]),
            "capped_plus": bool(row["capped_plus"]),
            "limiting_minus": criterion(row["limiting_minus"]),
            "limiting_plus": criterion(row["limiting_plus"]),
        }
    return {
        "meta": problem.meta(),
        "limits": limits,
        "elapsed": time.monotonic() - started,
    }


def reproduce(
    snapshot: OpticSnapshot,
    parameters: dict,
    progress: Callable[..., None],
    cancelled: Event,
) -> dict:
    """Rebuild the perturbed and compensated system of one trial.

    ``parameters`` holds either ``index``, ``seed`` and ``total`` (a Monte
    Carlo trial) or ``row_uid`` and ``side`` (a sensitivity row).

    Returns:
        ``optic`` (dict), ``criteria`` and ``compensators`` of the trial, and
        the identifying ``index``, ``row_uid`` and ``side``.

    Raises:
        ValueError: If the trial or row does not exist.
    """
    check_cancelled(cancelled)
    progress("Reproducing trial")
    problem = _Problem(snapshot, parameters)
    tolerancing = problem.tolerancing
    index = parameters.get("index")
    row_uid, side = parameters.get("row_uid"), parameters.get("side")
    try:
        tolerancing.reset()
        if index is not None:
            total = int(parameters["total"])
            if not 0 <= index < total:
                raise ValueError(f"Trial {index} is out of range.")
            sequence = np.random.SeedSequence(int(parameters["seed"]))
            rng = np.random.default_rng(sequence.spawn(total)[index])
            # identical to the core trial loop
            for perturbation in tolerancing.ordered_perturbations():
                perturbation.apply(rng)
        else:
            if row_uid not in problem.row_uids or side not in ("minus", "plus"):
                raise ValueError("That tolerance is not part of the run.")
            tolerance = tolerancing.perturbations[problem.row_uids.index(row_uid)]
            tolerance.apply_value(getattr(tolerance, side))
        compensated = tolerancing.apply_compensators()
        values = tolerancing.evaluate()
        return {
            "optic": problem.optic.to_dict(),
            "criteria": problem.criteria_values(values),
            "compensators": problem.compensator_values(compensated),
            "index": index,
            "row_uid": row_uid,
            "side": side,
        }
    finally:
        tolerancing.reset()


def _record_additions(tolerancing: Tolerancing, rows: list[dict]) -> None:
    """Append every ``add_tolerance`` call of ``tolerancing`` to ``rows``."""
    add = tolerancing.add_tolerance

    def recording(name: str, *args: Any, **kwargs: Any) -> Any:
        tolerance = add(name, *args, **kwargs)
        rows.append(
            {
                "type": name,
                "target": {
                    key: value
                    for key, value in kwargs.items()
                    if key not in _LIMIT_KEYS and value is not None
                },
                "minus": tolerance.minus,
                "plus": tolerance.plus,
                "distribution": kwargs.get("distribution", "normal"),
            }
        )
        return tolerance

    tolerancing.add_tolerance = recording


def _core_limits(entry: Any) -> Any:
    """Keep only what the core takes of a table entry; drop display hints."""
    if isinstance(entry, dict):
        return {k: v for k, v in entry.items() if k in _LIMIT_KEYS}
    return entry


def expand_table(
    snapshot: OpticSnapshot,
    parameters: dict,
    progress: Callable[..., None],
    cancelled: Event,
) -> dict:
    """Place the values of a grade table on the lens.

    ``parameters["table"]`` is a table or its ``values`` mapping, in core
    units. Display hints such as ``display_unit`` are ignored; percentages are
    rescaled by the caller.

    Returns:
        ``rows`` (``type``, ``target``, ``minus``, ``plus``,
        ``distribution``) and ``skipped`` messages.
    """
    check_cancelled(cancelled)
    progress("Expanding tolerance table")
    optic = snapshot.restore()
    table = parameters["table"]
    values = table.get("values", table)
    test_wavelength = parameters.get("test_wavelength")
    rows: list[dict] = []
    skipped: list[str] = []
    for name, entry in values.items():
        check_cancelled(cancelled)
        placed: list[dict] = []
        tolerancing = Tolerancing(optic)
        _record_additions(tolerancing, placed)
        try:
            add_default_tolerances(tolerancing, {name: _core_limits(entry)})
        except Exception as exc:
            logger.debug("Skipped a table entry.", exc_info=True)
            skipped.append(f"{name}: {exc}")
            continue
        if name in _FORM_TYPES and test_wavelength:
            for row in placed:
                row["target"]["test_wavelength"] = test_wavelength
        rows.extend(placed)
    return {"rows": rows, "skipped": skipped}


def drawing_import(
    snapshot: OpticSnapshot,
    parameters: dict,
    progress: Callable[..., None],
    cancelled: Event,
) -> dict:
    """Read the tolerances of ISO 10110 drawing specification files.

    ``parameters["paths"]`` are files written by ``DrawingSpec.save_yaml``
    (JSON with the same keys also loads).

    Returns:
        ``rows`` (as ``expand_table``, plus ``source_name``) and ``skipped``
        messages from the bridge.
    """
    check_cancelled(cancelled)
    optic = snapshot.restore()
    rows: list[dict] = []
    skipped: list[str] = []
    paths = parameters["paths"]
    for number, path in enumerate(paths):
        check_cancelled(cancelled)
        progress("Reading drawings", number, len(paths))
        name = Path(path).name
        placed: list[dict] = []
        tolerancing = Tolerancing(optic)
        _record_additions(tolerancing, placed)
        try:
            drawing = DrawingSpec.load_yaml(path, optic)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                tolerances_from_drawing(tolerancing, drawing)
        except Exception as exc:
            logger.debug("Skipped a drawing.", exc_info=True)
            skipped.append(f"{name}: {exc}")
            continue
        skipped.extend(
            f"{name}: {warning.message}"
            for warning in caught
            if issubclass(warning.category, UserWarning)
        )
        rows.extend({**row, "source_name": name} for row in placed)
    return {"rows": rows, "skipped": skipped}
