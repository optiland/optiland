"""Tests for the order in which a trace tries its paths.

A trace can run in the compiled trace plan, in parts, or in the loop over
``Surface.trace``, with or without host copies. The other test modules check
that each fast path gives the bits of the loop. These tests check which path
is tried when, what happens when a path steps aside, and which records it
finds. They replace the fast paths by stubs, so they do not depend on the
domain of a path.

Kramer Harrison, 2026
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland._host_values as host_values
import optiland.backend as be
import optiland.surfaces._chunked_trace as chunked
import optiland.surfaces._trace_plan as trace_plan
from optiland.rays import RealRays
from optiland.samples.objectives import CookeTriplet
from optiland.surfaces import ObjectSurface, Surface

PUPIL = (0.0, 0.4, -0.3)


def _rays():
    """Three rays parallel to the axis, on the current backend."""
    n = len(PUPIL)
    return RealRays(
        np.zeros(n),
        np.asarray(PUPIL),
        np.zeros(n),
        np.zeros(n),
        np.zeros(n),
        np.ones(n),
        np.ones(n),
        np.full(n, 0.55),
    )


def _recorded(surfaces):
    """Whether each surface holds a record, in order."""
    return [be.size(surface.y) > 0 for surface in surfaces]


class _Paths:
    """The paths that the traces tried, in order.

    Attributes:
        tried: "plan", "parts", "copies" and "loop". "loop" stands for one
            run of the loop, not for one surface. A second run is logged too.
        records: For "plan" and "parts", whether each surface that the path
            got held a record when the path was called.
        first_surface: The surface that started the last run of the loop.
        answers: What the stubs of the plan and of the parts return.
    """

    def __init__(self):
        self.tried = []
        self.records = {}
        self.first_surface = None
        self.answers = {"plan": False, "parts": False}

    def stub(self, name):
        """A replacement for a fast path that changes nothing."""

        def path(surfaces, *_):
            self.tried.append(name)
            self.records[name] = _recorded(surfaces)
            return self.answers[name]

        return path


@pytest.fixture
def paths(monkeypatch):
    """Stubs for the fast paths, and spies on the host copies and the loop."""
    log = _Paths()
    monkeypatch.setattr(trace_plan, "trace_with_plan", log.stub("plan"))
    monkeypatch.setattr(chunked, "trace_in_parts", log.stub("parts"))

    copy = host_values._copy

    def copy_spy(*args):
        log.tried.append("copies")
        return copy(*args)

    monkeypatch.setattr(host_values, "_copy", copy_spy)
    for cls in (Surface, ObjectSurface):
        monkeypatch.setattr(cls, "trace", _loop_spy(cls.trace, log))
    return log


def _loop_spy(original, log):
    """A spy on ``Surface.trace`` that logs "loop" once per run of the loop."""

    def spy(surface, *args, **kwargs):
        if log.tried[-1:] != ["loop"] or surface is log.first_surface:
            log.tried.append("loop")
            log.first_surface = surface
        return original(surface, *args, **kwargs)

    return spy


@pytest.fixture
def copies_from_cpu(monkeypatch):
    """Let the host-value scope copy CPU tensors, as from a CUDA device."""
    monkeypatch.setattr(host_values, "_DEVICE_TYPES", frozenset({"cuda", "cpu"}))


def _trace_generic(optic):
    """Trace three pupil points on the axis."""
    zeros = be.zeros(len(PUPIL))
    return optic.trace_generic(zeros, zeros, zeros, be.array(PUPIL), 0.55)


def _snapshot(optic):
    """Record a snapshot of the trace of three pupil points on the axis."""
    zeros = be.zeros(len(PUPIL))
    _, snapshot = optic.ray_tracer._trace(zeros, zeros, zeros, be.array(PUPIL), 0.55)
    return snapshot


@pytest.mark.parametrize(
    ("answers", "tried"),
    [
        ({"plan": True}, ["plan"]),
        ({"parts": True}, ["plan", "parts"]),
        ({}, ["plan", "parts", "loop"]),
    ],
)
@pytest.mark.parametrize("entry", ["surfaces.trace", "trace_generic"])
def test_full_trace_stops_at_the_first_path_that_traces(
    set_test_backend, paths, answers, tried, entry
):
    """A full trace tries the plan, the parts and the loop, in this order."""
    optic = CookeTriplet()
    # Ray aiming can trace rays of its own; warm it up before the log starts.
    _trace_generic(optic)
    paths.tried.clear()
    paths.answers.update(answers)
    if entry == "surfaces.trace":
        optic.surfaces.trace(_rays())
    else:
        _trace_generic(optic)
    assert paths.tried == tried


def test_records_of_the_previous_trace_at_each_path(set_test_backend, paths):
    """The plan gets the surfaces as they are, the parts with reset records."""
    optic = CookeTriplet()
    optic.surfaces.trace(_rays())
    assert all(_recorded(optic.surfaces.surfaces))
    optic.surfaces.trace(_rays())
    count = len(optic.surfaces.surfaces)
    assert paths.records == {"plan": [True] * count, "parts": [False] * count}


@pytest.mark.parametrize("answers", [{"plan": True}, {"parts": True}, {}])
def test_skipped_surfaces_are_reset_before_each_path(
    set_test_backend, paths, answers, monkeypatch
):
    """No path gets the skipped surfaces, and their records are cleared first."""
    optic = CookeTriplet()
    surfaces = optic.surfaces.surfaces
    optic.surfaces.trace(_rays())
    paths.answers.update(answers)
    skipped = []
    plan = trace_plan.trace_with_plan

    def spy(*args):
        skipped.append(_recorded(surfaces[:3]))
        return plan(*args)

    monkeypatch.setattr(trace_plan, "trace_with_plan", spy)
    optic.surfaces.trace(_rays(), skip=3)
    assert len(paths.records["plan"]) == len(surfaces) - 3
    assert skipped == [[False] * 3]
    assert not any(_recorded(surfaces[:3]))


@pytest.mark.parametrize(
    ("answers", "tried"), [({"plan": True}, ["plan"]), ({}, ["plan", "loop"])]
)
def test_resumed_trace_tries_the_plan_and_the_loop(
    set_test_backend, paths, copies_from_cpu, answers, tried
):
    """A resumed trace never runs in parts and takes no host copies."""
    optic = CookeTriplet()
    snapshot = _snapshot(optic)
    paths.tried.clear()
    paths.answers.update(answers)
    optic.ray_tracer._trace_from(3, snapshot)
    assert paths.tried == tried


def test_resumed_trace_keeps_the_records(set_test_backend, paths):
    """No record is reset before the loop of a resumed trace."""
    optic = CookeTriplet()
    surfaces = optic.surfaces.surfaces
    snapshot = _snapshot(optic)
    before = [surface.y for surface in surfaces]
    # The stub reports success without a trace, so a changed record can only
    # come from the resume itself.
    paths.answers["plan"] = True
    optic.ray_tracer._trace_from(3, snapshot)
    assert paths.records["plan"] == [True] * (len(surfaces) - 3)
    assert all(a is b.y for a, b in zip(before, surfaces, strict=True))
    paths.answers["plan"] = False
    optic.ray_tracer._trace_from(3, snapshot)
    assert all(a is b.y for a, b in zip(before[:3], surfaces[:3], strict=True))


def test_recording_a_snapshot_runs_only_the_loop(set_test_backend, paths):
    """The snapshot needs the rays before each surface, so no path is tried."""
    optic = CookeTriplet()
    _snapshot(optic)
    paths.tried.clear()
    _snapshot(optic)
    assert paths.tried == ["loop"]


def test_host_copies_wrap_the_loop_of_a_full_trace(
    set_test_backend, paths, copies_from_cpu
):
    """The copies are taken after the fast paths, and only for tensors."""
    CookeTriplet().surfaces.trace(_rays())
    copies = ["copies"] if be.get_backend() == "torch" else []
    assert paths.tried == ["plan", "parts", *copies, "loop"]


def test_no_host_copies_when_a_fast_path_traces(
    set_test_backend, paths, copies_from_cpu
):
    """The scope opens only for the loop."""
    paths.answers["parts"] = True
    CookeTriplet().surfaces.trace(_rays())
    assert paths.tried == ["plan", "parts"]


def test_an_error_in_the_loop_reaches_the_caller(set_test_backend, paths, monkeypatch):
    """The loop is the last path, so its error is raised and not retried."""
    optic = CookeTriplet()

    def fail(*_, **__):
        raise ValueError("no intersection")

    monkeypatch.setattr(optic.surfaces.surfaces[2].geometry, "distance", fail)
    with pytest.raises(ValueError, match="no intersection"):
        optic.surfaces.trace(_rays())
    assert paths.tried == ["plan", "parts", "loop"]
