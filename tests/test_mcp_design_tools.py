"""Tests for the MCP design tools, on the plain-Python layer.

The session does not need the ``mcp`` package.
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import warnings

import matplotlib.pyplot as plt
import pytest

import optiland.backend as be
from optiland.design import LensSpec, metric_registry
from optiland.fileio import load_optiland_file, save_optiland_file
from optiland.mcp._edit import surface_row
from optiland.mcp._system import system_row
from optiland.mcp.design_tools import DesignSession
from optiland.optic import Optic
from optiland.rays import PolarizationState
from optiland.samples.objectives import CookeTriplet, WideAngle170FOV
from optiland.samples.telescopes import HubbleTelescope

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


# insert_surface, remove_surface and the stop


def _gaps(lens):
    return [
        _value(lens.surfaces.get_thickness(i)) for i in range(len(lens.surfaces) - 1)
    ]


def _stops(lens):
    return [i for i, surface in enumerate(lens.surfaces) if surface.is_stop]


def _medium(lens, index):
    return surface_row(lens, index)["material"]


def _assert_media(lens):
    for front, back in zip(lens.surfaces[:-1], lens.surfaces[1:], strict=True):
        assert back.material_pre is front.material_post


@pytest.mark.parametrize("place", [1, 2, 3, 7])
def test_insert_surface(session, handle, place):
    before = _state(session, handle)
    old = session._get(handle)
    values = {"thickness": 1.5, "material": "N-BK7"}
    result = session.insert_surface(handle, place, values)
    _dumps(result)
    new = session._get(result["handle"])
    row = result["surface"]
    assert result["handle"] != handle
    assert _state(session, handle) == before
    assert (row["surface"], row["radius"], row["conic"]) == (place, "Infinity", 0)
    assert (row["material"], row["stop"]) == ("N-BK7", False)
    assert_allclose(row["thickness"], 1.5)
    assert (result["surfaces"], len(new.surfaces)) == (9, 9)
    assert result["stop"] == (5 if place <= 4 else 4)
    assert result["dropped"] == []
    assert_allclose(_gaps(new), _gaps(old)[:place] + [1.5] + _gaps(old)[place:])
    _assert_media(new)
    assert _medium(new, place - 1) == _medium(old, place - 1)
    assert _medium(new, place + 1) == _medium(old, place)


def test_insert_a_curved_surface(session, handle):
    values = {"radius": 40, "conic": -0.5, "thickness": 1, "material": "air"}
    row = session.insert_surface(handle, 3, values)["surface"]
    assert_allclose([row["radius"], row["conic"]], [40, -0.5])


def test_insert_the_stop(session, handle):
    values = {"thickness": 1, "material": "air", "stop": True}
    result = session.insert_surface(handle, 5, values)
    assert (result["stop"], result["surface"]["stop"]) == (5, True)
    assert _stops(session._get(result["handle"])) == [5]
    kept = session.insert_surface(handle, 5, values | {"stop": False})
    assert (kept["stop"], kept["surface"]["stop"]) == (4, False)
    assert _stops(session._get(kept["handle"])) == [4]


def test_edit_moves_the_stop(session, handle):
    before = _state(session, handle)
    result = session.edit_surface(handle, 5, {"stop": True})
    _dumps(result)
    assert result["surface"]["stop"] is True
    assert _stops(session._get(result["handle"])) == [5]
    assert _state(session, handle) == before
    with pytest.raises(ValueError, match="on another surface"):
        session.edit_surface(handle, 4, {"stop": False})
    assert session.edit_surface(handle, 4, {"stop": True})["surface"]["stop"] is True


@pytest.mark.parametrize("surface", [0, 1, 7])
def test_edit_stop_false_changes_nothing(session, handle, surface):
    result = session.edit_surface(handle, surface, {"stop": False})
    assert result["handle"] != handle
    assert result["surface"]["stop"] is False
    assert _state(session, result["handle"]) == _state(session, handle)


@pytest.mark.parametrize(("place", "stop"), [(1, 3), (5, 4)])
def test_remove_surface(session, handle, place, stop):
    before = _state(session, handle)
    old = session._get(handle)
    row = surface_row(old, place)
    result = session.remove_surface(handle, place)
    _dumps(result)
    new = session._get(result["handle"])
    assert result["handle"] != handle
    assert _state(session, handle) == before
    assert result["surface"] == row
    assert (result["surfaces"], len(new.surfaces)) == (7, 7)
    assert result["stop"] == stop
    assert _stops(new) == [stop]
    assert result["dropped"] == []
    assert_allclose(_gaps(new), _gaps(old)[:place] + _gaps(old)[place + 1 :])
    _assert_media(new)
    assert _medium(new, place - 1) == _medium(old, place - 1)


@pytest.mark.parametrize(
    ("surface", "message"),
    [(4, "edit_surface"), (0, "object and the image"), (7, "object and the image")],
)
def test_remove_refuses_the_stop_object_and_image(session, handle, surface, message):
    lenses = set(session._lenses)
    with pytest.raises(ValueError, match=message):
        session.remove_surface(handle, surface)
    assert set(session._lenses) == lenses


def _linked(session, root):
    """A triplet with two pickups and two height solves, in the session."""
    lens = CookeTriplet()
    heights = lens.paraxial.marginal_ray()[0]
    lens.pickups.add(1, "radius", 6, scale=-1)
    lens.pickups.add(2, "radius", 3)
    for surface in (5, 7):
        lens.solves.add("marginal_ray_height", surface, _value(heights[surface]))
    return _with_lens(session, root, lens)


def _links(lens):
    pickups = [
        (p.source_surface_idx, p.target_surface_idx) for p in lens.pickups.pickups
    ]
    return pickups, [s.surface_idx for s in lens.solves.solves]


def _without_warnings(call, *args):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return call(*args)


def test_insert_keeps_pickups_and_solves(set_test_backend, session, root):
    handle = _linked(session, root)
    values = {"thickness": 1, "material": "air"}
    result = _without_warnings(session.insert_surface, handle, 2, values)
    assert result["dropped"] == []
    assert _links(session._get(result["handle"])) == ([(1, 7), (3, 4)], [6, 8])


@pytest.mark.parametrize(
    ("surface", "dropped", "pickups", "solves"),
    [
        (2, ["radius pickup from surface 2 to surface 3"], [(1, 5)], [4, 6]),
        (3, ["radius pickup from surface 2 to surface 3"], [(1, 5)], [4, 6]),
        (5, ["MarginalRayHeightThicknessSolve on surface 5"], [(1, 5), (2, 3)], [6]),
        (6, ["radius pickup from surface 1 to surface 6"], [(2, 3)], [5, 6]),
    ],
)
def test_remove_says_what_it_dropped(
    set_test_backend, session, root, surface, dropped, pickups, solves
):
    handle = _linked(session, root)
    result = _without_warnings(session.remove_surface, handle, surface)
    _dumps(result)
    assert result["dropped"] == dropped
    assert _links(session._get(result["handle"])) == (pickups, solves)


def test_remove_keeps_a_quick_focus(session, handle):
    session._get(handle).solves.add("quick_focus")
    result = _without_warnings(session.remove_surface, handle, 2)
    assert result["dropped"] == []
    assert len(session._get(result["handle"]).solves) == 1


@pytest.mark.parametrize(
    ("solve", "place"),
    [
        (("quick_focus",), 7),
        (("marginal_ray_height", 7, 0), 7),
        (("marginal_ray_height", 3, 4.0), 3),
    ],
)
def test_insert_before_a_solved_gap(set_test_backend, session, root, solve, place):
    lens = CookeTriplet()
    lens.solves.add(*solve)
    handle = _with_lens(session, root, lens)
    values = {"thickness": 2, "material": "N-BK7"}
    result = session.insert_surface(handle, place, values)
    new = session._get(result["handle"])
    solved = result["surface"]["thickness"]
    assert abs(solved - 2) > 0.1
    assert_allclose(solved, _value(new.surfaces.get_thickness(place)))
    front = _value(new.surfaces.get_thickness(place - 1))
    edit = {"thickness": front / 2}
    edited = session.edit_surface(result["handle"], place - 1, edit)
    assert_allclose(edited["surface"]["thickness"], front / 2)


def _from_file(session, root, lens, thicknesses):
    """Load a lens from a file whose stored thicknesses are replaced or left out."""
    save_optiland_file(lens, root / "old.json")
    data = json.loads((root / "old.json").read_text())
    for index, surface in enumerate(data["surface_group"]["surfaces"]):
        if thicknesses is None:
            del surface["thickness"]
        elif index in thicknesses:
            surface["thickness"] = thicknesses[index]
    (root / "old.json").write_text(json.dumps(data))
    return session.load_lens(path="old.json")["handle"]


@pytest.mark.parametrize("stored", [None, {4: 99.0, 5: None}], ids=["none", "stale"])
def test_old_files_keep_their_gaps(set_test_backend, session, root, stored):
    gaps = _gaps(CookeTriplet())
    handle = _from_file(session, root, CookeTriplet(), stored)
    inserted = session.insert_surface(handle, 3, {"thickness": 1, "material": "air"})
    removed = session.remove_surface(handle, 2)
    edited = session.edit_surface(handle, 2, {"thickness": 6.1})
    for result, expected in (
        (inserted, gaps[:3] + [1] + gaps[3:]),
        (removed, gaps[:2] + gaps[3:]),
        (edited, gaps[:2] + [6.1] + gaps[3:]),
    ):
        assert_allclose(_gaps(session._get(result["handle"])), expected)


@pytest.mark.parametrize("stored", [None, {2: None, 3: 1.0}], ids=["none", "stale"])
def test_edit_keeps_negative_gaps(set_test_backend, session, root, stored):
    gaps = _gaps(HubbleTelescope())
    assert gaps[2] < 0
    handle = _from_file(session, root, HubbleTelescope(), stored)
    edited = session.edit_surface(handle, 3, {"thickness": 6000})["handle"]
    assert_allclose(_gaps(session._get(edited)), gaps[:3] + [6000])


_PLATE = {"thickness": 1, "material": "air"}


@pytest.mark.parametrize(
    ("surface", "values", "message"),
    [
        (0, _PLATE, "from 1 to 7"),
        (8, _PLATE, "does not exist"),
        (-1, _PLATE, "does not exist"),
        (True, _PLATE, "integer"),
        (1, {"material": "air"}, "needs thickness and material"),
        (1, {"thickness": 1}, "needs thickness and material"),
        (1, _PLATE | {"semi_aperture": 3}, "semi_aperture"),
        (1, _PLATE | {"material": "mirror"}, "into a mirror"),
        (1, _PLATE | {"conic": -1}, "no effect"),
        (1, _PLATE | {"radius": "Infinity", "conic": -1}, "no effect"),
        (1, _PLATE | {"stop": 1}, "true or false"),
        (1, _PLATE | {"thickness": "Infinity"}, "finite"),
    ],
)
def test_insert_refuses_bad_input(session, handle, surface, values, message):
    before = _state(session, handle), set(session._lenses)
    with pytest.raises(ValueError, match=message):
        session.insert_surface(handle, surface, values)
    assert (_state(session, handle), set(session._lenses)) == before


def test_insert_takes_a_conic_of_0_on_a_flat_surface(session, handle):
    row = session.insert_surface(handle, 3, _PLATE | {"conic": 0})["surface"]
    assert (row["radius"], row["conic"]) == ("Infinity", 0)


@pytest.mark.parametrize("tool", ["insert_surface", "remove_surface"])
def test_keeps_nothing_when_the_update_fails(monkeypatch, session, handle, tool):
    def fail(self):
        raise ZeroDivisionError("no focus")

    monkeypatch.setattr("optiland.optic.optic_updater.OpticUpdater.update", fail)
    before = _state(session, handle), set(session._lenses)
    arguments = (2, _PLATE) if tool == "insert_surface" else (2,)
    with pytest.raises(ValueError, match="no focus"):
        getattr(session, tool)(handle, *arguments)
    assert (_state(session, handle), set(session._lenses)) == before


@pytest.mark.parametrize(
    ("surface", "message"),
    [(-1, "does not exist"), (8, "does not exist"), (True, "integer")],
)
def test_remove_refuses_bad_input(session, handle, surface, message):
    before = _state(session, handle), set(session._lenses)
    with pytest.raises(ValueError, match=message):
        session.remove_surface(handle, surface)
    assert (_state(session, handle), set(session._lenses)) == before


@pytest.mark.parametrize(
    ("surface", "changes", "message"),
    [
        (0, {"stop": True}, "cannot be the stop"),
        (7, {"stop": True}, "cannot be the stop"),
        (1, {"stop": 1}, "true or false"),
    ],
)
def test_edit_refuses_a_bad_stop(session, handle, surface, changes, message):
    before = _state(session, handle), set(session._lenses)
    with pytest.raises(ValueError, match=message):
        session.edit_surface(handle, surface, changes)
    assert (_state(session, handle), set(session._lenses)) == before


def _one_mirror():
    """Plain surfaces 1 (stop), 2, 4 and 5 around the mirror 3; 6 is the image."""
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(index=1, thickness=10, is_stop=True)
    lens.surfaces.add(index=2, thickness=10)
    lens.surfaces.add(index=3, radius=-100, thickness=-10, material="mirror")
    lens.surfaces.add(index=4, thickness=-10)
    lens.surfaces.add(index=5, thickness=-10)
    lens.surfaces.add(index=6)
    return lens


@pytest.mark.parametrize("place", [3, 4])
def test_insert_refuses_next_to_a_mirror(set_test_backend, session, place):
    handle = session._add(_one_mirror())
    with pytest.raises(ValueError, match="next to a mirror"):
        session.insert_surface(handle, place, _PLATE)
    assert list(session._lenses) == [handle]


@pytest.mark.parametrize(("place", "thickness"), [(1, 1), (2, 1), (5, -3)])
def test_insert_away_from_a_mirror(set_test_backend, session, place, thickness):
    handle = session._add(_one_mirror())
    gaps = _gaps(session._get(handle))
    values = {"thickness": thickness, "material": "air"}
    new = session._get(session.insert_surface(handle, place, values)["handle"])
    assert_allclose(_gaps(new), gaps[:place] + [thickness] + gaps[place:])


@pytest.mark.parametrize("surface", [2, 3, 4])
def test_remove_refuses_next_to_a_mirror(set_test_backend, session, surface):
    handle = session._add(_one_mirror())
    with pytest.raises(ValueError, match="next to a mirror"):
        session.remove_surface(handle, surface)
    assert list(session._lenses) == [handle]


def test_remove_away_from_a_mirror(set_test_backend, session):
    handle = session._add(_one_mirror())
    gaps = _gaps(session._get(handle))
    result = session.remove_surface(handle, 5)
    assert_allclose(_gaps(session._get(result["handle"])), gaps[:5] + gaps[6:])


def test_refuses_a_lens_placed_by_coordinates(set_test_backend, session):
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, z=-be.inf)
    lens.surfaces.add(index=1, radius=50, z=0, is_stop=True, material="N-BK7")
    lens.surfaces.add(index=2, radius=-50, z=5)
    lens.surfaces.add(index=3, z=50)
    handle = session._add(lens)
    with pytest.raises(ValueError, match="by coordinates"):
        session.insert_surface(handle, 2, _PLATE)
    with pytest.raises(ValueError, match="by coordinates"):
        session.remove_surface(handle, 2)
    assert list(session._lenses) == [handle]


def test_a_lens_without_a_stop(session, handle):
    for surface in session._get(handle).surfaces:
        surface.is_stop = False
    inserted = session.insert_surface(handle, 2, _PLATE)
    removed = session.remove_surface(handle, 3)
    for result in (inserted, removed):
        _dumps(result)
        assert result["stop"] is None
    kept = session.edit_surface(handle, 3, {"stop": False})
    assert _stops(session._get(kept["handle"])) == []
    given = session.edit_surface(handle, 3, {"stop": True})
    assert _stops(session._get(given["handle"])) == [3]


# edit_system


SETTINGS = {
    "aperture": {"type": "imageFNO", "value": 6.0},
    "fields": {"type": "angle", "points": [0.0, [3.0, 4.0]]},
    "wavelengths": {"values": [0.5, 0.6], "primary": 1},
    "ray_aiming": "robust",
}
COOKE = {
    "aperture": {"type": "EPD", "value": 10.0},
    "fields": {"type": "angle", "points": [0.0, 14.0, 20.0]},
    "wavelengths": {"values": [0.48, 0.55, 0.65], "primary": 1},
    "ray_aiming": "paraxial",
}


@pytest.mark.parametrize("names", [*([name] for name in SETTINGS), list(SETTINGS)])
def test_system_settings_replace_the_old_on_a_new_lens(session, handle, names):
    before = _state(session, handle)
    given = {name: SETTINGS[name] for name in names}
    result = session.edit_system(handle, **given)
    _dumps(result)
    new = result.pop("handle")
    assert new != handle
    assert result == COOKE | given | {"dropped": []}
    assert _state(session, handle) == before
    assert _state(session, new) != before


def _edited(session, handle, **settings):
    return session._get(session.edit_system(handle, **settings)["handle"])


def _finite(session, handle):
    return session.edit_surface(handle, 0, {"thickness": 200})["handle"]


def test_system_image_f_number(session, handle):
    new = session.edit_system(handle, aperture={"type": "imageFNO", "value": 6})
    assert_allclose(session.first_order(new["handle"])["FNO"], 6)


def test_system_stop_size(session, handle):
    lens = _edited(session, handle, aperture={"type": "float_by_stop_size", "value": 8})
    y, _ = lens.paraxial.marginal_ray()
    assert_allclose(y[lens.surfaces.stop_index], 4)


def test_system_object_na(session, handle):
    aperture = {"type": "objectNA", "value": 0.05}
    lens = _edited(session, _finite(session, handle), aperture=aperture)
    _, u = lens.paraxial.marginal_ray()
    assert_allclose(u[0], 0.05 / (1 - 0.05**2) ** 0.5)


@pytest.mark.parametrize("kind", ["paraxial_image_height", "real_image_height"])
def test_system_image_height_fields(session, handle, kind):
    fields = {"type": kind, "points": [[3, 6]]}
    result = session.edit_system(handle, fields=fields)
    assert result["fields"] == {"type": kind, "points": [[3.0, 6.0]]}
    lens = session._get(result["handle"])
    hx, hy = lens.fields.get_field_coords()[0]
    chief = lens.trace_generic(hx, hy, 0, 0, wavelength=lens.primary_wavelength)
    assert abs(abs(_value(chief.x)) - 3) < 0.1
    assert abs(abs(_value(chief.y)) - 6) < 0.2


def test_system_object_height_fields(session, handle):
    finite = _finite(session, handle)
    # The limits of field angles, 90 and 180, do not hold for heights.
    result = session.edit_system(finite, **_fields("object_height", 90, 100, 200))
    assert result["fields"] == {"type": "object_height", "points": [90, 100, 200]}
    lens = session._get(result["handle"])
    for height in (90, 100, 200):
        lens.trace_generic(0, height / 200, 0, 0, wavelength=lens.primary_wavelength)
        assert_allclose(lens.surfaces.y[0], height)


def test_system_primary_wavelength(session, handle):
    wavelengths = {"values": [0.5, 0.6], "primary": 1}
    lens = _edited(session, handle, wavelengths=wavelengths)
    assert lens.primary_wavelength == 0.6


def test_system_ray_aiming_is_used(set_test_backend, session):
    handle = session.load_lens(sample="ReverseTelephoto")["handle"]
    new = session.edit_system(handle, ray_aiming="robust")["handle"]
    old, robust = (session.analyze(h, "spot") for h in (handle, new))
    assert old != robust


def test_system_ray_aiming_keeps_its_other_settings(session, handle):
    tracer = session._get(handle).ray_tracer
    tracer.set_aiming("iterative", max_iter=7, tol=1e-5, cache=True)
    lens = _edited(session, handle, ray_aiming="robust")
    assert lens.ray_tracer.ray_aiming_config == {
        "mode": "robust",
        "max_iter": 7,
        "tol": 1e-5,
        "cache": True,
    }


@pytest.mark.parametrize(
    "settings",
    [
        {"fields": {"type": "angle", "points": [0, 5]}},
        {"wavelengths": {"values": [0.55], "primary": 0}},
    ],
)
def test_system_finds_derived_semi_apertures_again(session, handle, settings):
    old = session._get(handle)
    old.updater.update_paraxial()
    old.surfaces[2].set_semi_aperture(12.0)
    new = _edited(session, handle, **settings)
    assert new.surfaces[1].semi_aperture is None
    assert _value(new.surfaces[2].semi_aperture) == 12
    new.updater.update_paraxial()
    if "fields" in settings:
        first = [_value(lens.surfaces[1].semi_aperture) for lens in (old, new)]
        assert first[1] < first[0]


@pytest.mark.parametrize(
    ("settings", "thickness"),
    [
        ({"aperture": {"type": "EPD", "value": 5}}, 32.415),
        ({"wavelengths": {"values": [0.48], "primary": 0}}, 37.403),
    ],
)
def test_system_applies_solves(session, handle, settings, thickness):
    old = session._get(handle)
    old.solves.add("marginal_ray_height", 7, height=0.5)
    old.updater.update()
    new = _edited(session, handle, **settings)
    solved = _value(new.surfaces.get_thickness(6))
    assert_allclose(solved, thickness, atol=1e-3)
    assert abs(solved - _value(old.surfaces.get_thickness(6))) > 5e-3


def test_system_keeps_what_it_does_not_take(session, handle):
    old = session._get(handle)
    old.updater.set_thickness(200, 0)
    old.set_aperture("objectNA", 0.05)
    old.fields.set_type("object_height")
    old.fields.set_telecentric(True)
    old.updater.set_apodization("GaussianApodization", sigma=0.5)
    old.updater.set_polarization(PolarizationState(is_polarized=False))
    new = _edited(session, handle, aperture={"type": "objectNA", "value": 0.04})
    assert new.fields.telecentric
    assert new.apodization.to_dict() == old.apodization.to_dict()
    assert new.polarization.is_polarized is False


@pytest.mark.parametrize(
    ("group", "attribute", "value", "text"),
    [
        ("fields", "vx", 0.2, "vignetting factors of the old fields"),
        ("fields", "vy", 0.2, "vignetting factors of the old fields"),
        ("fields", "weight", 2.0, "weights of the old fields"),
        ("wavelengths", "weight", 2.0, "weights of the old wavelengths"),
    ],
)
def test_system_says_what_it_dropped(session, handle, group, attribute, value, text):
    setattr(getattr(session._get(handle), group)[2], attribute, value)
    assert session.edit_system(handle, **{group: SETTINGS[group]})["dropped"] == [text]
    assert session.edit_system(handle, ray_aiming="robust")["dropped"] == []


def test_system_answer_can_be_sent_back(session, handle):
    old = session._get(handle)
    old.wavelengths.remove(2)
    old.wavelengths.add(656.0, unit="nm")
    first = session.edit_system(
        handle, fields={"type": "angle", "points": [[0, 14], [-2, 3]]}
    )
    assert first["fields"]["points"] == [14.0, [-2.0, 3.0]]
    assert_allclose(first["wavelengths"]["values"], [0.48, 0.55, 0.656])
    new = first.pop("handle")
    del first["dropped"]
    again = session.edit_system(new, **first)
    assert again == first | {"handle": again["handle"], "dropped": []}


def test_system_is_kept_in_a_saved_file(session, handle):
    result = session.edit_system(handle, **SETTINGS)
    session.save_lens(result.pop("handle"), "out.json")
    loaded = session.load_lens(path="out.json")["handle"]
    assert system_row(session._get(loaded)) | {"dropped": []} == result


def _refused(session, handle, message, **settings):
    before = _state(session, handle), set(session._lenses)
    with pytest.raises(ValueError, match=message):
        session.edit_system(handle, **settings)
    assert (_state(session, handle), set(session._lenses)) == before


def _aperture(kind, value):
    return {"aperture": {"type": kind, "value": value}}


def _fields(kind, *points):
    return {"fields": {"type": kind, "points": list(points)}}


def _waves(values, primary=0):
    return {"wavelengths": {"values": values, "primary": primary}}


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({}, "one or more"),
        ({"aperture": 5}, "keys type, value"),
        ({"aperture": {"type": "EPD"}}, "keys type, value"),
        ({"fields": {"type": "angle", "points": [0], "vx": 1}}, "keys type, points"),
        ({"wavelengths": {"values": [0.5]}}, "keys values, primary"),
        (_aperture("FNO", 5), "float_by_stop_size"),
        (_aperture(["EPD"], 5), "float_by_stop_size"),
        (_aperture("EPD", 0), "above 0"),
        (_aperture("EPD", -5), "above 0"),
        (_aperture("EPD", "Infinity"), "finite number"),
        (_aperture("EPD", float("inf")), "finite number"),
        (_aperture("EPD", True), "finite number"),
        (_aperture("EPD", 10**400), "too large"),
        (_fields("height", 0), "field type must be"),
        (_fields("angle"), "1 to 64"),
        (_fields("angle", *[1] * 65), "1 to 64"),
        ({"fields": {"type": "angle", "points": 5}}, "1 to 64"),
        (_fields("angle", [1]), "y value or"),
        (_fields("angle", [1, 2, 3]), "y value or"),
        (_fields("angle", {"x": 0, "y": 14}), "y value or"),
        (_fields("angle", "5"), "finite number"),
        (_fields("angle", float("nan")), "finite number"),
        (_fields("angle", 90), "SINGULAR_ANGLE_TANGENT"),
        (_fields("angle", 89.9999999), "SINGULAR_ANGLE_TANGENT"),
        (_fields("angle", [90, 45]), "SINGULAR_ANGLE_TANGENT"),
        (_fields("angle", [-90, 0]), "SINGULAR_ANGLE_TANGENT"),
        (_fields("angle", [100, 80]), "below 180"),
        (_fields("angle", [-100, 80]), "below 180"),
        (_fields("angle", [100, -80]), "below 180"),
        (_fields("angle", [-100, -80]), "below 180"),
        (_fields("angle", 180), "below 180"),
        (_fields("angle", -180), "below 180"),
        (_fields("angle", 400), "below 180"),
        (_fields("angle", [180, 0]), "below 180"),
        (_fields("object_height", 5), "infinity"),
        (_waves([]), "1 to 64"),
        (_waves([0.5] * 65), "1 to 64"),
        (_waves([0]), "in um"),
        (_waves([-0.5]), "in um"),
        (_waves([588]), "in um, such as 0.588"),
        (_waves([200]), "in um"),
        (_waves([0.5], 1), "index"),
        (_waves([0.5], -1), "index"),
        (_waves([0.5, 0.6], True), "index"),
        (_waves([0.5], 0.0), "index"),
        ({"ray_aiming": "real"}, "iterative"),
        (_aperture("objectNA", 0.05), "infinity"),
    ],
)
def test_system_refuses_bad_input(session, handle, settings, message):
    _refused(session, handle, message, **settings)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (_fields("angle", 5), "telecentric"),
        (_aperture("EPD", 5), "telecentric"),
        (_aperture("imageFNO", 5), "telecentric"),
        (_fields("angle", 95), "telecentric"),
    ],
)
def test_system_refuses_what_a_telecentric_lens_cannot_have(
    session, handle, settings, message
):
    finite = _finite(session, handle)
    session._get(finite).fields.set_telecentric(True)
    _refused(session, finite, message, **settings)


@pytest.mark.parametrize("point", [95, 179, [100, 70], [-100, -70]])
def test_system_takes_wide_angles_at_infinity(session, handle, point):
    result = session.edit_system(handle, **_fields("angle", point))
    assert result["fields"]["points"] == [point]


def test_system_takes_wide_angles_that_trace(set_test_backend, session, root):
    handle = _with_lens(session, root, WideAngle170FOV())
    fields = _fields("angle", [64, 64], [50, 80])
    first = session.edit_system(handle, ray_aiming="robust", **fields)
    assert first["fields"] == fields["fields"]
    new = first.pop("handle")
    del first["dropped"]
    again = session.edit_system(new, **first)
    assert again == first | {"handle": again["handle"], "dropped": []}
    lens = session._get(again["handle"])
    for hx, hy in lens.fields.get_field_coords():
        rays = lens.trace(hx, hy, lens.primary_wavelength, 4, "hexapolar")
        for values in (rays.x, rays.y, rays.z):
            assert be.all(be.isfinite(values))


@pytest.mark.parametrize(
    "settings",
    [
        _fields("angle", 91),
        _fields("angle", 95),
        _fields("angle", -95),
        _fields("angle", [100, 70]),
        _fields("angle", [-100, 70]),
        _fields("angle", [70, -100]),
        _fields("angle", 0, 95),
        _aperture("EPD", 5) | _fields("angle", 95),
    ],
)
def test_system_refuses_wide_angles_at_a_finite_object(session, handle, settings):
    _refused(session, _finite(session, handle), "below 90", **settings)


def test_system_takes_two_wide_components_at_a_finite_object(session, handle):
    finite = _finite(session, handle)
    lens = _edited(session, finite, **_fields("angle", [65, 65]))
    hx, hy = lens.fields.get_field_coords()[0]
    lens.trace_generic(hx, hy, 0, 0, wavelength=lens.primary_wavelength)
    distance = lens.paraxial.EPL() - lens.surfaces.positions[0]
    height = -math.tan(math.radians(65)) * _value(distance)
    assert_allclose(lens.surfaces.x[0], height)
    assert_allclose(lens.surfaces.y[0], height)


def test_system_takes_89_degrees_at_a_finite_object(session, handle):
    result = session.edit_system(_finite(session, handle), **_fields("angle", 89))
    assert result["fields"]["points"] == [89.0]


def test_system_does_not_judge_fields_that_were_not_given(session, handle):
    wide = session.edit_system(handle, **_fields("angle", 95))["handle"]
    result = session.edit_system(_finite(session, wide), ray_aiming="robust")
    assert result["fields"]["points"] == [95.0]


def test_system_refusal_of_a_wide_angle_uses_no_handle(session, handle):
    finite = _finite(session, handle)
    _refused(session, finite, "below 180", **_fields("angle", 400))
    _refused(session, finite, "below 90", **_fields("angle", 95))
    assert session.edit_system(finite, ray_aiming="robust")["handle"] == "lens-3"


def test_system_takes_a_wide_angle_without_an_object(set_test_backend, session, root):
    from optiland.optic import Optic

    empty = _with_lens(session, root, Optic())
    result = session.edit_system(empty, **_fields("angle", 95))
    assert result["fields"]["points"] == [95.0]


def test_system_takes_what_a_telecentric_lens_can_have(session, handle):
    finite = _finite(session, handle)
    session._get(finite).fields.set_telecentric(True)
    session.edit_system(finite, ray_aiming="robust")
    session.edit_system(finite, **_aperture("float_by_stop_size", 5))


def test_system_judges_object_na_against_new_wavelengths(session, handle):
    finite = _finite(session, handle)
    for others in ({}, _waves([0.55])):
        _refused(session, finite, "NA", **_aperture("objectNA", 1.2), **others)
    session._get(finite).set_aperture("objectNA", 1.2)
    _refused(session, finite, "NA", **_waves([0.55]))
    session.edit_system(finite, ray_aiming="robust")
    session.edit_system(finite, **_aperture("objectNA", 0.05), **_waves([0.55]))
    # An object at infinity is refused whether or not there is a wavelength.
    lens = session._get(handle)
    lens.set_aperture("objectNA", 0.05)
    _refused(session, handle, "infinity", **_waves([0.55]))
    while len(lens.wavelengths):
        lens.wavelengths.remove(0)
    _refused(session, handle, "infinity", **_aperture("objectNA", 0.05))


def test_system_keeps_nothing_when_the_update_fails(monkeypatch, session, handle):
    def fail(self):
        raise ZeroDivisionError("no focus")

    monkeypatch.setattr("optiland.optic.optic_updater.OpticUpdater.update", fail)
    _refused(session, handle, "no focus", ray_aiming="robust")


def test_system_completes_a_lens_step_by_step(session, handle):
    lens = session._get(handle)
    lens.aperture = None
    lens.fields.field_definition = None
    for wavelength in lens.wavelengths:
        wavelength.is_primary = False
    assert session.edit_system(handle, ray_aiming="robust")["fields"] is None
    first = session.edit_system(handle, **_fields("angle", 0, 5))
    assert first["aperture"] is None
    assert first["wavelengths"] is None
    second = session.edit_system(first["handle"], **_aperture("EPD", 5))
    assert second["aperture"] == {"type": "EPD", "value": 5.0}
    done = session.edit_system(second["handle"], **_waves([0.55]))
    assert done["wavelengths"] == {"values": [0.55], "primary": 0}
    # Without a primary wavelength a finite object takes 'objectNA' unjudged.
    finite = _finite(session, handle)
    session.edit_system(finite, **_aperture("objectNA", 0.05))


@pytest.mark.parametrize("group", ["fields", "wavelengths"])
def test_system_reads_an_empty_group_as_null(session, handle, group):
    items = getattr(session._get(handle), group)
    while len(items):
        items.remove(0)
    assert session.edit_system(handle, ray_aiming="robust")[group] is None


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
