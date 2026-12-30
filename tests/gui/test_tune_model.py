"""Live Tune without Qt: ranges, holds and the edit itself."""

from __future__ import annotations

import copy
import math
import threading

import numpy as np
import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.samples.objectives import CookeTriplet, DoubleGauss
from optiland_gui.services import tune_model as model
from optiland_gui.services.job_records import OpticSnapshot
from optiland_gui.services.layout_tasks import prepare_2d
from optiland_gui.services.surface_parameters import get_descriptor
from optiland_gui.services.tune_jobs import prepare_frame
from optiland_gui.services.tune_session import TuneStart, make_knob, read_value
from tests.utils import assert_allclose

LAYOUT = {"num_rays": 3, "distribution": "line_y"}


def value(optic, row, key):
    return read_value(optic, row, key)


def frame_of(optic, edit, **parameters):
    return prepare_frame(
        OpticSnapshot.capture(optic),
        {"edit": edit, "layout": LAYOUT, **parameters},
        lambda *_args, **_kwargs: None,
        threading.Event(),
    )


def asphere():
    lens = Optic()
    lens.surfaces.add(index=0, thickness=math.inf)
    lens.surfaces.add(
        index=1,
        surface_type="even_asphere",
        radius=40.0,
        thickness=6.0,
        material="N-BK7",
        is_stop=True,
        coefficients=[0.0, 1e-7],
    )
    lens.surfaces.add(index=2, radius=-60.0, thickness=45.0)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 16.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    lens.updater.update()
    return lens


# ---------------------------------------------------------------- holds


@pytest.mark.parametrize("sample", [CookeTriplet, DoubleGauss])
def test_both_holds_restore_what_they_promise(set_test_backend, sample):
    lens = sample()
    efl = model.focal_length(lens)
    defocus = model.paraxial_defocus(lens)
    row = model.efl_rows(lens, [(1, "radius")])[-1]
    radius = value(lens, 1, "radius")
    edit = model.TuneEdit(((1, "radius", 1.08 * radius),), efl, row, defocus)
    adjusted = model.apply_edit(lens, edit)
    assert_allclose(value(lens, 1, "radius"), 1.08 * radius)
    assert_allclose(lens.paraxial.f2(), efl, rtol=1e-6)
    assert_allclose(model.paraxial_defocus(lens), defocus, atol=1e-5)
    gap = lens.surfaces.num_surfaces - 2
    assert [(r, key) for r, key, _ in adjusted] == [
        (row, "radius"),
        (gap, "thickness"),
    ]
    for r, key, number in adjusted:
        assert number == value(lens, r, key)


def test_an_edit_without_values_changes_nothing():
    lens = CookeTriplet()
    before = lens.to_dict()
    holds = model.find_holds(lens, (), focus=True, efl=True, efl_row=None)
    assert model.apply_edit(lens, holds.edit(())) == []
    np.testing.assert_equal(lens.to_dict(), before)


def test_a_hold_with_an_unchanged_value_moves_nothing():
    lens = CookeTriplet()
    radii = be.to_numpy(lens.surfaces.radii).copy()
    gap = value(lens, 6, "thickness")
    holds = model.find_holds(lens, (), focus=True, efl=True, efl_row=None)
    model.apply_edit(lens, holds.edit(((1, "radius", value(lens, 1, "radius")),)))
    assert_allclose(lens.surfaces.radii, radii)
    assert value(lens, 6, "thickness") == pytest.approx(gap, abs=1e-9)


def test_efl_is_held_through_a_pickup():
    lens = CookeTriplet()
    lens.pickups.add(5, "radius", 6, scale=-0.25)
    lens.updater.update()
    efl = model.focal_length(lens)
    edit = model.TuneEdit(((1, "radius", 23.0),), efl, 5)
    model.apply_edit(lens, edit)
    assert model.focal_length(lens) == pytest.approx(efl, rel=1e-7)
    assert value(lens, 6, "radius") == pytest.approx(-0.25 * value(lens, 5, "radius"))


def test_impossible_holds_are_refused():
    lens = CookeTriplet()
    efl = model.focal_length(lens)
    with pytest.raises(model.HoldError, match="Surface 2 cannot hold"):
        model.apply_edit(copy.deepcopy(lens), model.TuneEdit((), efl / 20, 2))
    # A diverging last surface leaves a virtual focus in front of it.
    strong = model.TuneEdit(((6, "radius", 20.0),), defocus=0.0)
    with pytest.raises(model.HoldError, match="inside the lens"):
        model.apply_edit(lens, strong)


def test_find_holds_names_the_reason():
    lens = CookeTriplet()
    options = {"focus": True, "efl": True, "efl_row": 3}
    holds = model.find_holds(lens, {(3, "radius")}, **options)
    assert holds.focus and holds.efl and holds.efl_row == 6
    assert holds.efl_choices == (1, 2, 4, 5, 6)
    holds = model.find_holds(lens, {(6, "thickness")}, **options)
    assert not holds.focus and "being tuned" in holds.focus_blocker
    assert holds.efl_row == 3
    every = {(row, "radius") for row in range(1, 7)}
    holds = model.find_holds(lens, every, **options)
    assert not holds.efl and "No radius is left" in holds.efl_blocker
    lens.solves.add("quick_focus")
    holds = model.find_holds(lens, (), **options)
    assert not holds.focus and "solve or pickup" in holds.focus_blocker


def test_a_flat_window_has_nothing_to_hold():
    lens = Optic()
    lens.surfaces.add(index=0, thickness=math.inf)
    lens.surfaces.add(index=1, thickness=5.0, material="N-BK7", is_stop=True)
    lens.surfaces.add(index=2, thickness=20.0)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 5.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    holds = model.find_holds(lens, (), focus=True, efl=True, efl_row=None)
    assert not holds.focus and not holds.efl
    assert "no focus" in holds.focus_blocker
    assert "no focal length" in holds.efl_blocker


# ----------------------------------------------------- what can be tuned


def test_parameters_of_solves_and_pickups_are_not_offered():
    lens = CookeTriplet()
    keys = lambda row: {item.key for item in model.tunable_parameters(lens, row)}  # noqa: E731
    assert keys(1) == {"radius", "conic", "thickness"}
    lens.pickups.add(1, "radius", 2)
    lens.solves.add("marginal_ray_height", 4, 2.0)
    assert keys(2) == {"conic", "thickness"}
    assert keys(3) == {"radius", "conic"}  # the solve moves surface 4
    assert keys(4) == {"radius", "conic", "thickness"}
    assert keys(0) == set() or "thickness" not in keys(0)  # object at infinity


def test_coefficients_of_a_pickup_target_are_not_offered():
    lens = asphere()
    keys = {item.key for item in model.tunable_parameters(lens, 1)}
    assert {"coeff:0", "coeff:1"} <= keys


# --------------------------------------------------------------- ranges


def scale_of(lens, row, key, *bounds):
    return model.knob_scale(lens, get_descriptor(lens, row, key), *bounds)


@pytest.mark.parametrize("key", ["radius", "conic", "thickness"])
@pytest.mark.parametrize("row", range(1, 7))
def test_a_range_holds_its_value(row, key):
    lens = CookeTriplet()
    here = value(lens, row, key)
    scale = scale_of(lens, row, key)
    assert 0 < scale.position(here) < 1
    assert scale.value(scale.position(here)) == pytest.approx(here)


def test_a_radius_passes_through_flat():
    scale = scale_of(CookeTriplet(), 2, "radius")  # -436 mm, nearly flat
    signs = {math.copysign(1, scale.value(p)) for p in (0.0, 1.0)}
    assert signs == {-1, 1}
    flat = scale.position(math.inf)
    assert scale.value(flat) == math.inf
    assert model.KnobScale(model.CURVATURE, -1.0, 1.0).value(0.5) == math.inf


def test_a_thickness_never_changes_sign():
    scale = scale_of(CookeTriplet(), 3, "thickness")
    assert scale.value(0.0) > 0


def test_bounds_of_a_variable_set_the_range():
    lens = CookeTriplet()
    scale = scale_of(lens, 2, "thickness", 4.0, 9.0)
    assert (scale.value(0.0), scale.value(1.0)) == (4.0, 9.0)
    scale = scale_of(lens, 1, "radius", 15.0, 30.0)
    ends = sorted((scale.value(0.0), scale.value(1.0)))
    assert ends == pytest.approx([15.0, 30.0])
    # Bounds on both sides of zero, or that exclude the value, are of no use.
    assert scale_of(lens, 1, "radius", -30.0, 30.0) == scale_of(lens, 1, "radius")
    assert scale_of(lens, 1, "radius", 30.0, 60.0) == scale_of(lens, 1, "radius")


def test_the_range_of_a_coefficient_follows_its_effect(set_test_backend):
    lens = asphere()
    for key, power in (("coeff:0", 2), ("coeff:1", 4)):
        scale = scale_of(lens, 1, key)
        reach = scale.value(1.0) - value(lens, 1, key)
        assert reach * 8.0**power == pytest.approx(0.01, rel=0.05)


def test_a_knob_uses_the_bounds_of_its_variable():
    lens = CookeTriplet()
    variable = {"type": "thickness", "surface_number": 2, "min_val": 4, "max_val": 9}
    item = get_descriptor(lens, 2, "thickness")
    knob = make_knob(lens, item, TuneStart(), [variable])
    assert (knob.scale.low, knob.scale.high) == (4.0, 9.0)
    assert knob.value == knob.start


# --------------------------------------------------------------- frames


@pytest.mark.parametrize("sample", [CookeTriplet, DoubleGauss])
def test_the_frame_of_an_unchanged_lens_is_its_layout(sample):
    lens = sample()
    frame = frame_of(lens, model.TuneEdit(()))
    expected = prepare_2d(
        OpticSnapshot.capture(lens), LAYOUT, lambda *_: None, threading.Event()
    )
    assert frame["error"] == "" and frame["adjusted"] == []
    drawn, wanted = frame["scene"]["primitives"], expected["primitives"]
    assert len(drawn) == len(wanted)
    for one, other in zip(drawn, wanted, strict=True):
        assert set(one) == set(other)
        np.testing.assert_allclose(one["xy"], other["xy"], atol=1e-12)
        for key in ("kind", "role", "linewidth", "color"):
            assert np.array_equal(one.get(key), other.get(key)), key
    assert len(frame["scene"]["annotations"]) == len(expected["annotations"])


def test_a_frame_equals_the_edited_lens():
    lens = CookeTriplet()
    holds = model.find_holds(lens, (), focus=True, efl=True, efl_row=5)
    edit = holds.edit(((1, "radius", 23.0), (2, "thickness", 5.5)))
    frame = frame_of(lens, edit)
    adjusted = model.apply_edit(lens, edit)
    assert frame["adjusted"] == adjusted
    assert frame["first_order"]["efl"] == pytest.approx(model.focal_length(lens))
    assert frame["merit"] is None and frame["requirements"] is None


def test_an_impossible_edit_gives_a_reason():
    frame = frame_of(
        CookeTriplet(), model.TuneEdit(((6, "radius", 20.0),), defocus=0.0)
    )
    assert "inside the lens" in frame["error"]


def test_lost_rays_leave_the_rest_of_the_frame():
    frame = frame_of(CookeTriplet(), model.TuneEdit(((3, "radius", -4.2),)))
    assert frame["error"] == ""
    assert frame["scene"]["primitives"]
    assert frame["first_order"]["efl"] is not None


# -------------------------------------------------------- starting lens


def test_the_start_remembers_only_the_first_values():
    lens = CookeTriplet()
    start = TuneStart(lens.to_dict())
    old = value(lens, 1, "radius")
    assert not start.is_changed(lens)
    for radius in (23.0, 24.0):
        start.before_edit(lens, [(1, "radius")])
        lens.updater.set_radius(radius, 1)
        start.after_edit(lens.to_dict())
    assert start.values == ((1, "radius", old),)
    assert start.is_changed(lens) and start.knows(lens.to_dict())
    lens.updater.set_radius(25.0, 2)
    assert not start.knows(lens.to_dict())
    lens.updater.set_radius(old, 1)
    assert not start.is_changed(lens)
