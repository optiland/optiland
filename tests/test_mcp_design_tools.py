"""Tests for the MCP design tools, on the plain-Python layer.

The session does not need the ``mcp`` package.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys

import matplotlib.pyplot as plt
import pytest

import optiland.backend as be
from optiland.design import LensSpec, metric_registry
from optiland.fileio import load_optiland_file, save_optiland_file
from optiland.mcp.design_tools import DesignSession
from optiland.samples.objectives import CookeTriplet

from .utils import assert_allclose

SPEC = {"schema": 1, "efl": 50, "fno": 5, "hfov": 20}


def _dumps(result):
    return json.dumps(result, allow_nan=False)


@pytest.fixture
def root(tmp_path):
    path = tmp_path / "root"
    path.mkdir()
    return path


@pytest.fixture
def session(root):
    return DesignSession(root)


@pytest.fixture
def handle(set_test_backend, session):
    return session.load_lens(sample="CookeTriplet")["handle"]


def _state(session, handle):
    return session.describe_lens(handle)


def _with_lens(session, root, lens, name="in.json"):
    save_optiland_file(lens, root / name)
    return session.load_lens(path=name)["handle"]


def _value(number):
    return float(be.to_numpy(number).ravel()[0])


# edit_surface


@pytest.mark.parametrize(
    "changes",
    [
        {"radius": 30},
        {"thickness": 4.5},
        {"conic": -0.5},
        {"material": "N-BK7"},
        {"radius": 30, "thickness": 4.5, "conic": -0.5, "material": "air"},
    ],
)
def test_edit_returns_a_new_lens_and_keeps_the_old(session, handle, changes):
    before = _state(session, handle)
    result = session.edit_surface(handle, 1, changes)
    _dumps(result)
    assert result["handle"] != handle
    assert _state(session, handle) == before
    assert _state(session, result["handle"]) != before
    row = result["surface"]
    assert row["surface"] == 1
    for name, value in changes.items():
        if name == "material":
            assert row[name] == value
        else:
            assert_allclose(row[name], value)


@pytest.mark.parametrize("planar", ["Infinity", "-Infinity"])
def test_edit_to_a_flat_surface_and_back(session, handle, planar):
    flat = session.edit_surface(handle, 1, {"radius": planar})
    assert flat["surface"]["radius"] == "Infinity"
    _dumps(flat)
    curved = session.edit_surface(flat["handle"], 1, {"radius": 40})
    assert_allclose(curved["surface"]["radius"], 40)


def test_edit_a_plane_geometry(set_test_backend, session, root):
    lens = CookeTriplet()
    handle = _with_lens(session, root, lens)
    image = len(lens.surfaces) - 1
    with pytest.raises(ValueError, match="radius"):
        session.edit_surface(handle, image, {"conic": -1})
    result = session.edit_surface(handle, image, {"radius": -100, "conic": -1})
    assert_allclose(result["surface"]["radius"], -100)
    assert_allclose(result["surface"]["conic"], -1)


def test_edit_updates_pickups_and_solves(set_test_backend, session, root):
    lens = CookeTriplet()
    lens.pickups.add(1, "radius", 6, scale=-1)
    lens.solves.add("marginal_ray_height", 7, height=0)
    handle = _with_lens(session, root, lens)

    edited = session.edit_surface(handle, 1, {"radius": 25})["handle"]
    rows = _state(session, edited)["surface_group"]["surfaces"]
    assert_allclose(rows[6]["geometry"]["radius"], -25)
    new = session._get(edited)
    y, _ = new.paraxial.marginal_ray()
    assert_allclose(y[-1], 0, atol=1e-4)
    assert len(new.pickups) == 1
    assert len(new.solves) == 1


@pytest.mark.parametrize(
    ("surface", "changes"), [(6, {"radius": 99}), (6, {"thickness": 30})]
)
def test_edit_refuses_a_value_that_a_pickup_or_solve_sets(
    set_test_backend, session, root, surface, changes
):
    lens = CookeTriplet()
    lens.pickups.add(1, "radius", 6, scale=-1)
    lens.solves.add("marginal_ray_height", 7, height=0)
    handle = _with_lens(session, root, lens)
    with pytest.raises(ValueError, match="pickup or solve"):
        session.edit_surface(handle, surface, changes)


def test_edit_object_thickness(session, handle):
    result = session.edit_surface(handle, 0, {"thickness": 500})
    assert_allclose(result["surface"]["thickness"], 500)
    back = session.edit_surface(result["handle"], 0, {"thickness": "Infinity"})
    assert back["surface"]["thickness"] == "Infinity"
    _dumps(back)


@pytest.mark.parametrize(
    ("surface", "changes", "message"),
    [
        (0, {"radius": 10}, "object"),
        (0, {"conic": 1}, "object"),
        (0, {"material": "N-BK7"}, "object"),
        (0, {"thickness": "-Infinity"}, "thickness"),
        (7, {"thickness": 1}, "image"),
        (7, {"material": "N-BK7"}, "image"),
        (8, {"radius": 10}, "0 .* to 7"),
        (-1, {"radius": 10}, "0 .* to 7"),
        (True, {"radius": 10}, "integer"),
        (1, {}, "radius, thickness, conic, material"),
        (1, {"semi_aperture": 3}, "radius, thickness, conic, material"),
        (1, {"radius": float("nan")}, "finite"),
        (1, {"radius": float("inf")}, "Infinity"),
        (1, {"radius": "NaN"}, "finite"),
        (1, {"radius": "50"}, "number"),
        (1, {"radius": True}, "number"),
        (1, {"radius": None}, "number"),
        (1, {"radius": 0}, "Infinity"),
        (1, {"thickness": "Infinity"}, "finite"),
        (1, {"conic": "Infinity"}, "finite"),
        (1, {"material": 1.5}, "name"),
        (1, {"material": "mirror"}, "mirror"),
        (1, {"material": "NSF11"}, "N-SF11"),
        (1, {"material": "F2"}, "catalog"),
        (1, {"material": {"glass": "F2"}}, "name"),
    ],
)
def test_edit_refuses_bad_input(session, handle, surface, changes, message):
    before = _state(session, handle)
    with pytest.raises(ValueError, match=message):
        session.edit_surface(handle, surface, changes)
    assert _state(session, handle) == before
    assert session.load_lens(sample="CookeTriplet")["handle"] == "lens-2"


def test_edit_material_with_a_catalog(session, handle):
    glass = {"name": "F2", "catalog": "schott"}
    result = session.edit_surface(handle, 1, {"material": glass})
    assert result["surface"]["material"] == "F2"


def test_edit_refuses_a_mirror_material(set_test_backend, session):
    handle = session.load_lens(sample="HubbleTelescope")["handle"]
    lens = session._get(handle)
    mirror = next(
        i for i, s in enumerate(lens.surfaces) if s.interaction_model.is_reflective
    )
    with pytest.raises(ValueError, match="mirror"):
        session.edit_surface(handle, mirror, {"material": "N-BK7"})


def test_material_errors_do_not_mention_match_policy(session, handle):
    with pytest.raises(ValueError, match="one of") as error:
        session.edit_surface(handle, 1, {"material": "PMMA"})
    assert "match_policy" not in str(error.value)


@pytest.mark.parametrize(
    "material",
    [
        "CaF2",
        {"name": "CaF2", "catalog": "CaF2"},
        "F2",
        {"name": "F2", "catalog": "nowhere"},
        "BK7",
        "NSF11",
        "N-BK8",
        "PMMA",
        "silica",
        "Fused Silica",
        "water",
        "FK51",
    ],
)
def test_every_suggested_material_is_accepted(session, material):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    with pytest.raises(ValueError, match="one of: ") as error:
        session.edit_surface(handle, 1, {"material": material})
    listed = str(error.value).split("one of: ")[1].rstrip(".")
    suggestions = [json.loads(item) for item in listed.split("; ")]
    for suggestion in suggestions:
        session.edit_surface(handle, 1, {"material": suggestion})


def test_a_material_with_no_close_match(session):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    with pytest.raises(ValueError, match="No close match"):
        session.edit_surface(handle, 1, {"material": "qqqqzzzz"})


def test_edit_refuses_a_shape_it_would_not_change(set_test_backend, session, root):
    lens = CookeTriplet()
    lens.surfaces.add(
        index=7, surface_type="biconic", radius_x=80, radius_y=90, thickness=1
    )
    handle = _with_lens(session, root, lens)
    with pytest.raises(ValueError, match="Biconic"):
        session.edit_surface(handle, 7, {"radius": 50})


# close_lens and the limit


def test_close_lens_and_handles_are_not_reused(session, handle):
    other = session.load_lens(sample="CookeTriplet")["handle"]
    result = session.close_lens(handle)
    _dumps(result)
    assert result == {"closed": handle, "open_lenses": 1}
    with pytest.raises(ValueError, match=f"Open handles: {other}"):
        session.first_order(handle)
    with pytest.raises(ValueError, match="Unknown handle"):
        session.close_lens(handle)
    assert session.load_lens(sample="CookeTriplet")["handle"] == "lens-3"


def test_at_most_64_lenses(session):
    for _ in range(64):
        session.load_lens(sample="CookeTriplet")
    for call in (
        lambda: session.load_lens(sample="CookeTriplet"),
        lambda: session.edit_surface("lens-1", 1, {"radius": 30}),
    ):
        with pytest.raises(ValueError, match="close_lens"):
            call()
    session.close_lens("lens-5")
    assert session.edit_surface("lens-1", 1, {"radius": 30})["handle"] == "lens-65"


# save_lens


def test_saved_lens_loads_and_evaluates_the_same(session, root, handle):
    edited = session.edit_surface(handle, 1, {"radius": 24})["handle"]
    result = session.save_lens(edited, "out.json")
    _dumps(result)
    assert os.path.samefile(result["path"], root / "out.json")
    loaded = session.load_lens(path="out.json")["handle"]
    first = session.evaluate_spec(edited, SPEC)
    second = session.evaluate_spec(loaded, SPEC)
    assert first["passed"] == second["passed"]
    for a, b in zip(first["results"], second["results"], strict=True):
        assert_allclose(a["value"], b["value"])
    assert sorted(p.name for p in root.iterdir()) == ["out.json"]


def test_save_does_not_overwrite_unless_asked(session, root, handle):
    (root / "out.json").write_text("keep")
    with pytest.raises(ValueError, match="overwrite"):
        session.save_lens(handle, "out.json")
    assert (root / "out.json").read_text() == "keep"
    session.save_lens(handle, "out.json", overwrite=True)
    assert load_optiland_file(root / "out.json")


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("../out.json", "outside the root"),
        ("sub/../../out.json", "outside the root"),
        ("//server/share/out.json", "outside the root"),
        ("out.zmx", r"\.json"),
        ("out.json.py", r"\.json"),
        ("out", r"\.json"),
        ("", r"\.json|outside"),
        ("missing/out.json", "folder"),
        ("notes.txt:out.json", "':'"),
        ("folder.json", "folder"),
    ],
)
def test_save_refuses_bad_paths(session, root, handle, path, message):
    (root / "folder.json").mkdir()
    (root / "notes.txt").write_text("keep")
    with pytest.raises(ValueError, match=message):
        session.save_lens(handle, path, overwrite=True)
    assert sorted(p.name for p in root.iterdir()) == ["folder.json", "notes.txt"]
    assert sorted(p.name for p in root.parent.iterdir()) == ["root"]


def test_save_refuses_an_absolute_path_outside(session, root, handle):
    with pytest.raises(ValueError, match="outside the root"):
        session.save_lens(handle, str(root.parent / "out.json"))
    assert not (root.parent / "out.json").exists()


def _link_folder(link, target):
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            pytest.skip("cannot create links")
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            check=True,
            capture_output=True,
        )


def test_save_refuses_a_link_that_leaves_the_root(session, root, handle):
    outside = root.parent / "outside"
    outside.mkdir()
    _link_folder(root / "link", outside)
    with pytest.raises(ValueError, match="outside the root"):
        session.save_lens(handle, "link/out.json")
    assert not list(outside.iterdir())


def test_save_refuses_a_file_link_that_leaves_the_root(session, root, handle):
    target = root.parent / "outside.json"
    try:
        os.symlink(target, root / "out.json")
    except OSError:
        pytest.skip("cannot create file links")
    with pytest.raises(ValueError, match="outside the root"):
        session.save_lens(handle, "out.json", overwrite=True)
    assert not target.exists()


@pytest.mark.parametrize("error", [TypeError, OSError])
def test_save_leaves_no_partial_file(monkeypatch, session, root, handle, error):
    def fail(obj, path):
        with open(path, "w") as file:
            file.write("{")
        raise error("disk full")

    (root / "out.json").write_text("keep")
    monkeypatch.setattr("optiland.mcp.design_tools.save_optiland_file", fail)
    with pytest.raises(ValueError, match="disk full"):
        session.save_lens(handle, "out.json", overwrite=True)
    assert (root / "out.json").read_text() == "keep"
    assert [p.name for p in root.iterdir()] == ["out.json"]


# render


@pytest.mark.parametrize("kind", ["layout", "spot", "rayfan", "mtf"])
def test_render(monkeypatch, session, handle, kind, capsys):
    def no_show(*args, **kwargs):
        raise AssertionError("plt.show called")

    monkeypatch.setattr(plt, "show", no_show)
    mine = plt.figure()
    # Other tests in the same process may have left figures open.
    figures = plt.get_fignums()
    before = _state(session, handle)
    try:
        image = session.render(handle, kind)
        assert plt.get_fignums() == figures
    finally:
        plt.close(mine)
    assert image[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", image[16:24])
    assert 300 <= width <= 2000
    assert 200 <= height <= 2000
    assert len(image) < 700_000
    assert _state(session, handle) == before
    assert capsys.readouterr().out == ""


def test_render_closes_figures_after_an_error(monkeypatch, session, handle):
    def fail(*args, **kwargs):
        plt.figure()
        raise ValueError("boom")

    monkeypatch.setattr("optiland.mcp.design_tools.RayFan.view", fail)
    figures = plt.get_fignums()
    with pytest.raises(ValueError, match="boom"):
        session.render(handle, "rayfan")
    assert plt.get_fignums() == figures


def test_render_bounds_a_tall_figure(set_test_backend, session, root):
    lens = CookeTriplet()
    for angle in (2, 4, 6, 8, 10, 12, 16, 18):
        lens.fields.add(y=angle)
    handle = _with_lens(session, root, lens)
    image = session.render(handle, "rayfan")
    width, height = struct.unpack(">II", image[16:24])
    assert max(width, height) <= 2000


def test_render_refuses_bad_input(session, root, handle):
    with pytest.raises(ValueError, match="layout"):
        session.render(handle, "psf")
    from optiland.optic import Optic

    empty = _with_lens(session, root, Optic())
    with pytest.raises(ValueError, match="check_lens"):
        session.render(empty, "layout")


# evaluate_spec and list_metrics


def test_evaluate_spec(session, handle):
    before = _state(session, handle)
    spec = LensSpec(efl=50, fno=5, hfov=20).require("mtf", min=0.99, frequency=50)
    report = session.evaluate_spec(handle, spec.to_dict())
    _dumps(report)
    assert report["passed"] is False
    assert report["results"][-1]["metric"] == "mtf"
    assert _state(session, handle) == before


def test_evaluate_a_broken_lens_gives_errors(session, root):
    from optiland.optic import Optic

    empty = _with_lens(session, root, Optic())
    report = session.evaluate_spec(empty, SPEC)
    _dumps(report)
    assert {r["status"] for r in report["results"]} == {"error"}


def _requiring(metric, **rest):
    return SPEC | {"requirements": [{"metric": metric, **rest}]}


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"efl": 50}, "fno"),
        (SPEC | {"f_number": 2}, "f_number"),
        (SPEC | {"schema": 2}, "schema"),
        (SPEC | {"requirements": 3}, "requirements"),
        (SPEC | {"requirements": [3]}, "mapping"),
        (_requiring("mft", min=1), "mtf"),
        (_requiring("mtf", min=0.3), "frequency"),
        (_requiring("mtf", min=0.3, options="x"), "options"),
        (
            _requiring("mtf", min=0.3, options={"frequency": 50, "num_rays": 10**6}),
            "num_rays",
        ),
        (_requiring("rms_spot_um", max=9, options={"num_rings": 1000}), "num_rings"),
        (SPEC | {"requirements": [{"metric": "efl_mm", "min": 1}]}, "efl_mm"),
        (SPEC | {"requirements": [{"metric": "ttl_mm", "max": 1}] * 65}, "64"),
    ],
)
def test_evaluate_refuses_a_bad_spec(session, handle, spec, message):
    with pytest.raises(ValueError, match=message):
        session.evaluate_spec(handle, spec)


def test_list_metrics(session):
    result = session.list_metrics()
    _dumps(result)
    by_name = {m["name"]: m for m in result["metrics"]}
    assert set(by_name) == {m.name for m in metric_registry}
    assert by_name["mtf"]["options"]["frequency"] == "required"
    assert by_name["rms_spot_um"]["unit"] == "um"
    assert by_name["rms_spot_um"]["label"] == "RMS spot radius"
    assert all(m["description"] for m in result["metrics"])


def test_session_does_not_need_the_mcp_package():
    code = "import sys, optiland.mcp.design_tools; assert 'mcp' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
