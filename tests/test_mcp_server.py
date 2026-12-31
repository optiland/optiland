"""Tests for the experimental MCP server, calling its tools in-process."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys

import pytest

pytest.importorskip("mcp")

from optiland.fileio import save_optiland_file  # noqa: E402
from optiland.mcp.design_tools import DesignSession  # noqa: E402
from optiland.mcp.server import create_server  # noqa: E402
from optiland.mcp.tools import LensSession  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402

from .utils import assert_allclose  # noqa: E402


def _dumps(result):
    return json.dumps(result, allow_nan=False)


@pytest.fixture
def session(tmp_path):
    return LensSession(tmp_path)


@pytest.fixture
def handle(set_test_backend, session):
    return session.load_lens(sample="CookeTriplet")["handle"]


def test_describe_check_and_first_order(session, handle):
    description = session.describe_lens(handle)
    _dumps(description)
    assert description["wavelengths"]

    report = session.check_lens(handle)
    _dumps(report)
    assert report["ok"]

    properties = session.first_order(handle)
    _dumps(properties)
    assert_allclose(properties["EFL"], CookeTriplet().paraxial.f2())


def test_check_reports_findings_for_an_incomplete_lens(session, tmp_path):
    save_optiland_file(Optic(), tmp_path / "empty.json")
    handle = session.load_lens(path="empty.json")["handle"]
    report = session.check_lens(handle)
    _dumps(report)
    assert not report["ok"]
    codes = {item["code"] for item in report["diagnostics"]}
    assert "OPT001" in codes
    assert all(item["fix"] for item in report["diagnostics"])


@pytest.mark.parametrize(
    ("kind", "name"),
    [("spot", "SpotDiagram"), ("rayfan", "RayFan"), ("distortion", "Distortion")],
)
def test_analyze(session, handle, kind, name):
    result = session.analyze(handle, kind, num_rings=2, num_points=5)
    _dumps(result)
    assert result["analysis"] == name


def test_analyze_spot_points_are_opt_in(session, handle):
    summary = session.analyze(handle, "spot", num_rings=2)
    full = session.analyze(handle, "spot", num_rings=2, include_points=True)
    assert "x" not in summary["results"]["spots"][0][0]
    assert "x" in full["results"]["spots"][0][0]


def test_analyze_rejects_bad_arguments(session, handle):
    with pytest.raises(ValueError, match="kind"):
        session.analyze(handle, "psf")
    with pytest.raises(ValueError, match="num_rings"):
        session.analyze(handle, "spot", num_rings=1000)
    with pytest.raises(ValueError, match="num_points"):
        session.analyze(handle, "rayfan", num_points=10**6)
    with pytest.raises(ValueError, match="Unknown handle"):
        session.first_order("lens-99")


def test_load_from_file(set_test_backend, session, tmp_path):
    save_optiland_file(CookeTriplet(), tmp_path / "lens.json")
    assert session.load_lens(path="lens.json")["handle"] == "lens-1"
    loaded = session.load_lens(path=str(tmp_path / "lens.json"))
    assert loaded["handle"] == "lens-2"


@pytest.mark.parametrize("kwargs", [{}, {"path": "a.json", "sample": "CookeTriplet"}])
def test_load_needs_exactly_one_source(session, kwargs):
    with pytest.raises(ValueError, match="exactly one"):
        session.load_lens(**kwargs)


@pytest.mark.parametrize("name", ["NotASample", "__class__", "optic"])
def test_load_rejects_unknown_sample(session, name):
    with pytest.raises(ValueError, match="Unknown sample"):
        session.load_lens(sample=name)


def test_load_rejects_paths_outside_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    save_optiland_file(CookeTriplet(), tmp_path / "outside.json")
    session = LensSession(root)
    for path in (
        "../outside.json",
        str(tmp_path / "outside.json"),
        "//server/share/lens.json",
    ):
        with pytest.raises(ValueError, match="outside the root"):
            session.load_lens(path=path)


def test_load_rejects_other_file_types(session, tmp_path):
    (tmp_path / "lens.py").write_text("raise SystemExit")
    with pytest.raises(ValueError, match="Unsupported file type"):
        session.load_lens(path="lens.py")


def test_server_registers_and_calls_tools(tmp_path):
    server = create_server(tmp_path)
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    assert list(tools) == [
        "load_lens",
        "describe_lens",
        "check_lens",
        "first_order",
        "analyze",
        "edit_surface",
        "insert_surface",
        "remove_surface",
        "edit_system",
        "render",
        "save_lens",
        "close_lens",
        "evaluate_spec",
        "optimize",
        "explore",
        "list_metrics",
    ]
    assert tools["analyze"].input_schema["required"] == ["handle", "kind"]
    assert tools["save_lens"].input_schema["required"] == ["handle", "path"]
    read_only = {n for n, t in tools.items() if t.annotations.read_only_hint}
    assert set(tools) - read_only == {"save_lens"}
    open_world = {n for n, t in tools.items() if t.annotations.open_world_hint}
    assert open_world == {"explore"}
    assert tools["optimize"].input_schema["required"] == ["handle", "spec"]
    assert tools["explore"].input_schema["required"] == ["spec"]
    result = asyncio.run(server.call_tool("load_lens", {"sample": "CookeTriplet"}))
    assert "lens-1" in str(result)


def test_render_is_returned_as_an_image(tmp_path, capsys):
    server = create_server(tmp_path)
    asyncio.run(server.call_tool("load_lens", {"sample": "CookeTriplet"}))
    result = asyncio.run(
        server.call_tool("render", {"handle": "lens-1", "kind": "layout"})
    )
    (content,) = result.content
    assert content.type == "image"
    assert content.mime_type == "image/png"
    assert result.structured_content is None
    assert capsys.readouterr().out == ""


def test_printed_output_goes_to_stderr(monkeypatch, tmp_path, capsys):
    def list_metrics(self):
        print("library chatter")
        return {}

    monkeypatch.setattr(DesignSession, "list_metrics", list_metrics)
    server = create_server(tmp_path)
    asyncio.run(server.call_tool("list_metrics", {}))
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "library chatter" in captured.err


async def _design_loop(client, handle):
    """Evaluate, edit, render and save; any stray stdout would break the reply."""
    spec = {"efl": 50, "fno": 5, "hfov": 20}

    async def call(name, arguments):
        result = await client.call_tool(name, arguments)
        assert not result.is_error, result.content[0].text
        return result

    await call("list_metrics", {})
    edit = {"handle": handle, "surface": 6, "changes": {"thickness": 60}}
    worse = (await call("edit_surface", edit)).structured_content["handle"]
    report = await call("evaluate_spec", {"handle": worse, "spec": spec})
    assert report.structured_content["results"]
    search = {"handle": worse, "spec": spec, "max_evaluations": 20}
    better = (await call("optimize", search)).structured_content
    assert better["merit_after"] < better["merit_before"]
    for kind in ("layout", "spot", "rayfan", "mtf"):
        image = await call("render", {"handle": worse, "kind": kind})
        assert image.content[0].type == "image"
    await call("save_lens", {"handle": worse, "path": "out.json"})
    await call("close_lens", {"handle": worse})
    bad = await client.call_tool(
        "edit_surface",
        {"handle": handle, "surface": 1, "changes": {"material": "NSF11"}},
    )
    assert bad.is_error
    assert "N-SF11" in bad.content[0].text


def test_stdio_round_trip(tmp_path):
    """Drive ``python -m optiland.mcp`` as a client would, over stdio."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "optiland.mcp", "--root", str(tmp_path)],
    )

    async def run():
        async with (
            stdio_client(params) as (read, write),
            ClientSession(read, write) as client,
        ):
            await client.initialize()
            loaded = await client.call_tool("load_lens", {"sample": "CookeTriplet"})
            handle = loaded.structured_content["handle"]
            spot = await client.call_tool("analyze", {"handle": handle, "kind": "spot"})
            outside = await client.call_tool("load_lens", {"path": "../lens.json"})
            await _design_loop(client, handle)
            return spot, outside

    spot, outside = asyncio.run(run())
    assert (tmp_path / "out.json").is_file()
    assert not spot.is_error
    assert spot.structured_content["analysis"] == "SpotDiagram"
    assert outside.is_error
    assert "outside the root" in outside.content[0].text


def test_core_does_not_import_the_server():
    code = (
        "import sys, optiland; "
        "assert 'optiland.mcp' not in sys.modules; "
        "assert 'mcp' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
