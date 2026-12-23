"""Tests for the optimize and explore tools of the MCP server.

Most run on the plain-Python layer. The ones that need the ``mcp`` package
import it with ``pytest.importorskip``.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import warnings

import pytest

import optiland.backend as be
from optiland.design import LensSpec
from optiland.fileio import save_optiland_file
from optiland.mcp import _search
from optiland.mcp.design_tools import DesignSession
from optiland.optic import Optic
from optiland.optimization import CancelToken
from optiland.samples.objectives import CookeTriplet

from .design.conftest import fake_protolens, make_candidate  # noqa: F401
from .utils import assert_allclose

pytestmark = pytest.mark.filterwarnings("ignore:Gradient tracking")

# The Cooke triplet sample has a focal length of 50 mm and an EPD of 10 mm.
LONGER = {
    "efl": 52,
    "fno": 5.2,
    "hfov": 20,
    "requirements": [{"metric": "rms_spot_um", "max": 25}],
}
IMPOSSIBLE = {
    "efl": 50,
    "fno": 5,
    "hfov": 20,
    "max_ttl": 5,
    "requirements": [{"metric": "rms_spot_um", "max": 0.001}],
}


def _dumps(result):
    return json.dumps(result, allow_nan=False)


def triplet():
    """A Cooke triplet with two fields and one wavelength, to be quick."""
    lens = CookeTriplet()
    del lens.fields.fields[1]
    lens.wavelengths.wavelengths[:] = [lens.wavelengths.primary_wavelength]
    return lens


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def handle(set_test_backend, session, tmp_path):
    save_optiland_file(triplet(), tmp_path / "triplet.json")
    return session.load_lens(path="triplet.json")["handle"]


@pytest.fixture
def generated(fake_protolens, monkeypatch):  # noqa: F811
    """A fake protolens that returns quick triplets, and short solves."""
    fake_protolens.result = lambda fno, hfov, efl, options: [
        make_candidate(triplet(), 3) for _ in range(options["n"])
    ]
    monkeypatch.setattr(_search, "EVALUATIONS_PER_SOLVE", 15)
    return fake_protolens


# the loop


def test_design_loop(session, handle, capsys):
    before = session.describe_lens(handle)
    first = session.evaluate_spec(handle, LONGER)
    assert first["passed"] is False

    result = session.optimize(handle, LONGER, max_evaluations=200)
    _dumps(result)
    assert result["passed"] is True
    assert result["merit_after"] < result["merit_before"]
    assert "meets the spec" in result["message"]

    second = session.evaluate_spec(result["handle"], LONGER)
    assert second == result["report"]
    session.save_lens(result["handle"], "better.json")
    loaded = session.load_lens(path="better.json")["handle"]
    third = session.evaluate_spec(loaded, LONGER)
    assert third["passed"] is True
    for a, b in zip(second["results"], third["results"], strict=True):
        assert a["status"] == b["status"]
        assert_allclose(a["value"], b["value"])

    assert session.describe_lens(handle) == before
    assert session.evaluate_spec(handle, LONGER) == first
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("spot", [25, 10])
def test_python_command_line_and_mcp_agree(tmp_path, spot):
    pytest.importorskip("mcp")
    from optiland.fileio import load_optiland_file
    from optiland.mcp.server import create_server

    lens_file, spec_file = tmp_path / "lens.json", tmp_path / "spec.json"
    save_optiland_file(CookeTriplet(), lens_file)
    spec = LensSpec(efl=50, fno=5, hfov=20).require("rms_spot_um", max=spot)
    spec.require("mtf", min=0.01, frequency=30).save(spec_file)

    python = spec.evaluate(load_optiland_file(lens_file)).to_dict()

    line = [sys.executable, "-m", "optiland", "evaluate"]
    done = subprocess.run(
        [*line, str(lens_file), str(spec_file), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    command_line = json.loads(done.stdout)

    async def ask(server):
        await server.call_tool("load_lens", {"path": "lens.json"})
        arguments = {"handle": "lens-1", "spec": spec.to_dict()}
        return await server.call_tool("evaluate_spec", arguments)

    mcp = asyncio.run(ask(create_server(tmp_path))).structured_content

    assert python["passed"] is (spot == 25)
    assert done.returncode == (0 if python["passed"] else 1)
    assert mcp == json.loads(_dumps(python))
    assert {name: command_line[name] for name in python} == mcp


# optimize


def test_optimize_reports_a_failure_as_a_failure(session, handle):
    result = session.optimize(handle, IMPOSSIBLE, max_evaluations=30)
    _dumps(result)
    assert result["passed"] is False
    assert result["report"]["passed"] is False
    assert "does not meet the spec" in result["message"]
    assert "RMS spot radius (rms_spot_um)" in result["message"]
    assert "Total track" in result["message"]
    assert "at most 5 mm" in result["message"]


def test_optimize_says_when_the_evaluations_ran_out(session, handle):
    result = session.optimize(handle, LONGER, max_evaluations=20)
    assert result["stopped_by"] == "evaluations"
    assert result["evaluations"] >= 20
    assert "limit of 20 evaluations" in result["message"]
    more = session.optimize(result["handle"], LONGER, max_evaluations=20)
    assert more["merit_after"] <= result["merit_after"]


def test_optimize_that_finds_nothing_better_returns_the_same_lens(session, handle):
    result = session.optimize(handle, LONGER, max_evaluations=1)
    assert result["handle"] != handle
    assert result["merit_after"] == result["merit_before"]
    assert "no better lens" in result["message"].lower()
    assert session.describe_lens(result["handle"]) == session.describe_lens(handle)


def test_optimize_keeps_the_best_lens_when_time_is_up(monkeypatch, session, handle):
    ticks = iter([False] * 2)
    monkeypatch.setattr(
        _search.SearchToken, "out_of_time", property(lambda self: next(ticks, True))
    )
    result = session.optimize(handle, LONGER)
    _dumps(result)
    assert result["stopped_by"] == "time"
    assert "time limit" in result["message"]
    assert result["merit_after"] < result["merit_before"]
    assert result["evaluations"] < 400


def test_optimize_names_what_it_only_judges(session, handle):
    spec = LONGER | {
        "requirements": [{"metric": "min_relative_illumination", "min": 0.1}]
    }
    result = session.optimize(handle, spec, max_evaluations=20)
    assert any("illumination" in note for note in result["notes"])


def test_optimize_says_what_it_cannot_change(session, handle):
    spec = {"efl": 50, "fno": 2, "hfov": 30}
    result = session.optimize(handle, spec, max_evaluations=20)
    assert "aperture and fields" in result["message"]


@pytest.mark.parametrize("number", [0, 2001, -1, 1.5, True])
def test_optimize_limits_the_evaluations(session, handle, number):
    with pytest.raises(ValueError, match="1 to 2000"):
        session.optimize(handle, LONGER, max_evaluations=number)


def test_optimize_refuses_a_step_that_takes_too_long(monkeypatch, session, handle):
    monkeypatch.setattr(_search, "SECONDS", 1e-6)
    monkeypatch.setattr(
        _search.SearchToken, "out_of_time", property(lambda self: False)
    )
    with pytest.raises(ValueError, match="fewer requirements"):
        session.optimize(handle, LONGER)
    assert len(session._lenses) == 1


def test_optimize_refuses_a_broken_lens(session, tmp_path, handle):
    save_optiland_file(Optic(), tmp_path / "empty.json")
    empty = session.load_lens(path="empty.json")["handle"]
    with pytest.raises(ValueError, match="check_lens"):
        session.optimize(empty, LONGER)


def test_optimize_refuses_a_mirror_system(set_test_backend, session):
    telescope = session.load_lens(sample="HubbleTelescope")["handle"]
    with pytest.raises(ValueError, match="mirror"):
        session.optimize(telescope, {"efl": 57600, "fno": 24, "hfov": 0.08})


def test_optimize_refuses_a_lens_that_cannot_be_traced(session, handle):
    bad = session.edit_surface(handle, 1, {"radius": 2})["handle"]
    with pytest.raises(ValueError, match="cannot be optimized"):
        session.optimize(bad, LONGER)
    assert len(session._lenses) == 2


def test_a_search_needs_room_before_it_starts(monkeypatch, session, handle):
    def fail(*args, **kwargs):
        raise AssertionError("the search started")

    monkeypatch.setattr("optiland.mcp.design_tools.optimize_lens", fail)
    monkeypatch.setattr("optiland.mcp.design_tools.explore_spec", fail)
    for _ in range(61):
        session.edit_surface(handle, 1, {"radius": 30})
    with pytest.raises(ValueError, match="close_lens"):
        session.explore(LONGER, n=3)
    for _ in range(2):
        session.edit_surface(handle, 1, {"radius": 30})
    with pytest.raises(ValueError, match="close_lens"):
        session.optimize(handle, LONGER)


# explore


def test_explore_ranks_and_keeps_every_candidate(generated, session, capsys):
    spec = LensSpec(efl=50, fno=5, hfov=20).require("rms_spot_um", max=25)
    result = session.explore(spec.to_dict(), n=2, seed=4)
    _dumps(result)
    assert generated.calls[0]["n"] == 2
    assert generated.calls[0]["seed"] == 4
    assert [c["rank"] for c in result["candidates"]] == [1, 2]
    assert [c["source"] for c in result["candidates"]] == ["protolens"] * 2
    assert result["passed"] is True
    assert result["stopped_by"] is None
    assert "2 of 2 candidates meet the spec" in result["message"]
    for candidate in result["candidates"]:
        again = session.evaluate_spec(candidate["handle"], spec.to_dict())
        assert again == candidate["report"]
        assert candidate["passed"] is candidate["report"]["passed"]
    assert capsys.readouterr().out == ""


def test_explore_that_finds_nothing_says_what_is_missing(generated, session):
    result = session.explore(IMPOSSIBLE, n=1)
    _dumps(result)
    assert result["passed"] is False
    assert [c["passed"] for c in result["candidates"]] == [False]
    assert "No candidate meets the spec" in result["message"]
    assert "RMS spot radius (rms_spot_um)" in result["message"]


def test_explore_returns_what_it_has_when_time_is_up(monkeypatch, generated, session):
    timed_out = []
    monkeypatch.setattr(
        _search.SearchToken, "out_of_time", property(lambda self: bool(timed_out))
    )
    make = generated.result

    def slow(*args):
        timed_out.append(True)
        return make(*args)

    generated.result = slow
    result = session.explore(IMPOSSIBLE, n=2)
    assert result["stopped_by"] == "time"
    assert "time limit" in result["message"]
    assert len(result["candidates"]) == 2


def test_explore_passes_on_the_notes_of_the_generator(generated, session):
    generated.result = lambda *args: [make_candidate(triplet(), 3, out_of_domain=True)]
    result = session.explore(IMPOSSIBLE, n=1)
    assert any("outside the domain" in note for note in result["notes"])


def test_explore_without_protolens(monkeypatch, session):
    monkeypatch.setitem(sys.modules, "protolens", None)
    with pytest.raises(ValueError, match=r'pip install "optiland\[design\]"') as error:
        session.explore(LONGER)
    assert "Traceback" not in str(error.value)


@pytest.mark.parametrize("message", ["no design", "cannot download the weights"])
def test_explore_explains_a_failed_generator(generated, session, message):
    def fail(*args):
        error = generated.StartingPointError if "design" in message else RuntimeError
        raise error(message)

    generated.result = fail
    with pytest.raises(ValueError, match=message):
        session.explore(LONGER)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"n": 0}, "1 to 8"),
        ({"n": 9}, "1 to 8"),
        ({"n": True}, "1 to 8"),
        ({"seed": -1}, "seed"),
        ({"seed": 1.5}, "seed"),
        ({"spec": {"efl": 50}}, "fno"),
    ],
)
def test_explore_refuses_bad_input(generated, session, arguments, message):
    with pytest.raises(ValueError, match=message):
        session.explore(**{"spec": LONGER} | arguments)
    assert generated.calls == []


# cancelling


def test_a_cancelled_search_keeps_no_lens(generated, session, tmp_path):
    save_optiland_file(triplet(), tmp_path / "triplet.json")
    handle = session.load_lens(path="triplet.json")["handle"]
    session.cancel_token.cancel()
    with pytest.raises(ValueError, match="cancelled"):
        session.optimize(handle, LONGER)
    with pytest.raises(ValueError, match="cancelled"):
        session.explore(LONGER, n=1)
    assert list(session._lenses) == [handle]
    assert generated.calls == []


def test_a_cancel_while_the_lens_is_judged_keeps_no_lens(monkeypatch, session, handle):
    session.cancel_token = CancelToken()
    evaluate = LensSpec.evaluate

    def cancelled(spec, lens):
        session.cancel_token.cancel()
        return evaluate(spec, lens)

    monkeypatch.setattr(LensSpec, "evaluate", cancelled)
    before = set(session._lenses)
    with pytest.raises(ValueError, match="cancelled"):
        session.optimize(handle, {"efl": 50, "fno": 5, "hfov": 20}, 20)
    assert set(session._lenses) == before


def test_mtf_samplings_are_limited(session, handle):
    requirements = [
        {"metric": "mtf", "min": 0.1, "options": {"frequency": 20, "num_rays": n}}
        for n in (64, 96, 128)
    ]
    spec = {"efl": 50, "fno": 5, "hfov": 20, "requirements": requirements}
    with pytest.raises(ValueError, match="at most 2 different values of num_rays"):
        session.evaluate_spec(handle, spec)
    spec["requirements"] = requirements[:2]
    assert len(session.evaluate_spec(handle, spec)["results"]) == 5


def test_a_huge_integer_is_refused_with_a_reason(session, handle):
    with pytest.raises(ValueError, match="too large"):
        session.edit_surface(handle, 1, {"radius": 10**400})
    with pytest.raises(ValueError, match="finite"):
        session.evaluate_spec(handle, {"efl": 10**400, "fno": 5, "hfov": 20})


def test_token_stops_for_the_client_and_for_the_clock():
    client = CancelToken()
    token = _search.SearchToken(client, 1000)
    assert not token.cancelled
    client.cancel()
    assert token.cancelled
    assert not token.out_of_time
    assert _search.SearchToken(CancelToken(), 0).cancelled


def test_a_cancelled_request_stops_the_search(monkeypatch, tmp_path):
    """Cancelling the request sets the token, and frees the server's lock."""
    pytest.importorskip("mcp")
    from optiland.mcp.server import create_server

    started, stopped = threading.Event(), threading.Event()

    def optimize(self, handle, spec, max_evaluations=400):
        started.set()
        for _ in range(1000):
            if self.cancel_token.cancelled:
                stopped.set()
                raise ValueError("cancelled")
            threading.Event().wait(0.01)
        return {}

    monkeypatch.setattr(DesignSession, "optimize", optimize)
    server = create_server(tmp_path)

    async def run():
        arguments = {"handle": "lens-1", "spec": {}}
        call = asyncio.create_task(server.call_tool("optimize", arguments))
        await asyncio.to_thread(started.wait, 10)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        return await server.call_tool("load_lens", {"sample": "CookeTriplet"})

    assert "lens-1" in str(asyncio.run(run()))
    assert stopped.is_set()


# the server


def test_server_runs_both_searches(generated, tmp_path, capsys):
    """Through the server: errors are readable, and stdout stays clean."""
    pytest.importorskip("mcp")
    from mcp.server.mcpserver.exceptions import ToolError

    from optiland.mcp.server import create_server

    make = generated.result

    def noisy(*args):
        print("generator chatter")
        return make(*args)

    generated.result = noisy
    save_optiland_file(triplet(), tmp_path / "triplet.json")
    server = create_server(tmp_path)

    async def run():
        await server.call_tool("load_lens", {"path": "triplet.json"})
        arguments = {"handle": "lens-1", "spec": LONGER, "max_evaluations": 20}
        optimized = await server.call_tool("optimize", arguments)
        explored = await server.call_tool("explore", {"spec": LONGER, "n": 1})
        with pytest.raises(ToolError, match="Unknown handle"):
            await server.call_tool("optimize", {"handle": "x", "spec": LONGER})
        return optimized.structured_content, explored.structured_content

    optimized, explored = asyncio.run(run())
    assert optimized["handle"] == "lens-2"
    assert explored["candidates"][0]["handle"] == "lens-3"
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "generator chatter" in captured.err


def test_searches_leave_the_warning_filters_alone(session, handle):
    before = list(warnings.filters)
    session.optimize(handle, LONGER, max_evaluations=1)
    assert warnings.filters == before
    assert be.get_backend() in ("numpy", "torch")
