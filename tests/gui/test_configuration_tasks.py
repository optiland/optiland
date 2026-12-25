"""Tests for the results and the stacked layouts of all configurations."""

from __future__ import annotations

import math
import threading

import numpy as np
import pytest

from optiland.samples.objectives import CookeTriplet
from optiland_gui.configurations import goals
from optiland_gui.configurations.model import (
    Cell,
    Configuration,
    ConfigurationSet,
    ParameterKey,
    ParameterRow,
)
from optiland_gui.services.configuration_tasks import (
    ALIGN_IMAGE,
    METRICS,
    evaluate,
    prepare_stack,
)
from optiland_gui.services.job_records import CalculationCancelled, OpticSnapshot
from optiland_gui.services.layout_tasks import prepare_2d
from tests.utils import assert_allclose

GAP = ParameterKey("surface", "thickness", 2)
RADIUS = ParameterKey("surface", "radius", 1)
IDS = ("wide", "mid", "tele")
GOAL = {
    "type": "f2",
    "target": 50.0,
    "min_val": None,
    "max_val": None,
    "weight": 1.0,
    "input_data": {},
}
RAYS = {"num_rays": 3, "distribution": "line_y"}


def _table(key=GAP, mid=8.0, tele=10.0, active="wide"):
    others = [i for i in IDS if i != active]
    return ConfigurationSet(
        tuple(Configuration(i, i.title()) for i in IDS),
        active,
        (ParameterRow(key, key.name),),
        {(key, i): Cell(value) for i, value in zip(others, (mid, tele), strict=True)},
    )


def _ignore(*args, **kwargs):
    pass


def _evaluate(optic, table, operands=(), progress=_ignore, cancelled=None):
    return evaluate(
        OpticSnapshot.capture(optic),
        {
            "configurations": table.to_dict(),
            "operands": list(operands),
            "operand_metadata": {},
        },
        progress,
        cancelled or threading.Event(),
    )


def _stack(optic, table, ids=IDS, **options):
    return prepare_stack(
        OpticSnapshot.capture(optic),
        {"configurations": table.to_dict(), "ids": list(ids), **RAYS, **options},
        _ignore,
        threading.Event(),
    )


class TestEvaluate:
    def test_results_belong_to_their_configuration(self, set_test_backend):
        optic = CookeTriplet()
        goal = goals.set_override(GOAL, "tele", enabled=False)
        results = _evaluate(optic, _table(), [goal])
        for name, gap in zip(IDS, (6.00755, 8.0, 10.0), strict=True):
            lens = CookeTriplet()
            lens.updater.set_thickness(gap, 2)
            lens.updater.update()
            focal = float(lens.paraxial.f2())
            values = results[name]
            assert set(values) == {*METRICS, "merit"}
            assert_allclose(values["efl"]["value"], focal)
            assert_allclose(values["fno"]["value"], focal / 10.0)
            assert_allclose(values["total_track"]["value"], float(lens.total_track))
            assert values["rms_spot"]["value"] > 0
            merit = None if name == "tele" else abs(focal - 50.0)
            if merit is None:
                assert values["merit"] == {"value": None}
            else:
                assert_allclose(values["merit"]["value"], merit)

    def test_the_active_configuration_comes_first(self):
        steps = []

        def progress(stage, done, total, details):
            steps.append((details["configuration"], done, total))
            assert details["results"]["efl"]["value"] > 0

        _evaluate(CookeTriplet(), _table(active="mid"), progress=progress)
        assert steps == [("mid", 1, 3), ("wide", 2, 3), ("tele", 3, 3)]

    def test_one_untraceable_configuration_hides_no_other(self):
        # With this radius the last field reaches no image, but the others do.
        results = _evaluate(CookeTriplet(), _table(RADIUS, 2.0, 23.0), [GOAL])
        assert results["mid"]["rms_spot"]["error"]
        assert "value" in results["mid"]["efl"]
        for name in ("wide", "tele"):
            assert all("error" not in entry for entry in results[name].values())

    def test_a_configuration_that_cannot_be_built_says_why(self):
        results = _evaluate(CookeTriplet(), _table(RADIUS, 0.0, 23.0))
        assert all("Mid" in entry["error"] for entry in results["mid"].values())
        assert results["tele"]["efl"]["value"] > 0

    def test_a_lens_without_configurations(self):
        single = ConfigurationSet.single()
        results = _evaluate(CookeTriplet(), single)
        assert list(results) == [single.active_id]

    def test_cancelling(self):
        cancelled = threading.Event()
        with pytest.raises(CalculationCancelled):
            _evaluate(
                CookeTriplet(),
                _table(),
                progress=lambda *a, **k: cancelled.set(),
                cancelled=cancelled,
            )


class TestStack:
    def test_layouts_have_names_and_do_not_overlap(self, set_test_backend):
        scene = _stack(CookeTriplet(), _table())
        placed = scene["layouts"]
        assert [(p["id"], p["label"]) for p in placed] == [(i, i.title()) for i in IDS]
        assert scene["errors"] == {}
        for upper, lower in zip(placed, placed[1:], strict=False):
            assert upper["bounds"][2] > lower["bounds"][3]
        for layout in placed:
            z0, z1, y0, y1 = layout["bounds"]
            own = [
                p["xy"]
                for p in scene["primitives"]
                if p["configuration"] == layout["id"]
            ]
            points = np.concatenate(own)
            assert np.nanmin(points[:, 0]) >= z0 - 1e-9
            assert np.nanmax(points[:, 0]) <= z1 + 1e-9
            assert np.nanmin(points[:, 1]) >= y0 - 1e-9
            assert np.nanmax(points[:, 1]) <= y1 + 1e-9

    def test_one_layout_is_the_ordinary_layout(self):
        optic = CookeTriplet()
        plain = prepare_2d(
            OpticSnapshot.capture(optic), RAYS, _ignore, threading.Event()
        )
        scene = _stack(optic, _table(), ids=["wide"])
        assert set(plain) <= set(scene)
        assert len(plain["primitives"]) == len(scene["primitives"])
        for before, after in zip(plain["primitives"], scene["primitives"], strict=True):
            assert_allclose(after["xy"], before["xy"])
            assert after["surfaces"] == before["surfaces"]
        for name in ("boundaries", "references"):
            assert set(plain[name]) == set(scene[name])

    @pytest.mark.parametrize(("align", "surface"), [("first", 1), (ALIGN_IMAGE, 7)])
    def test_alignment(self, align, surface):
        scene = _stack(CookeTriplet(), _table(), align=align)
        ends = {}
        for outlines in (scene["boundaries"], scene["references"]):
            if surface in outlines:
                z, y = outlines[surface]
                for layout in scene["layouts"]:
                    axis = np.nanargmin(np.abs(y - layout["y"]))
                    ends[layout["id"]] = z[axis]
        assert set(ends) == set(IDS)
        assert_allclose(list(ends.values()), [ends["wide"]] * 3, atol=1e-3)

    def test_surfaces_highlight_in_every_layout(self, qapp):
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        from optiland_gui.layout_highlighting import LayoutHighlightController
        from optiland_gui.surface_interaction import SurfaceInteractionState

        optic = CookeTriplet()
        scene = _stack(optic, _table())
        figure = Figure()
        canvas = FigureCanvasQTAgg(figure)
        state = SurfaceInteractionState(canvas)
        state.sync_document(optic)
        axes = figure.add_subplot()
        controller = LayoutHighlightController(axes, canvas, state, lambda: "dark")
        surfaces = list(optic.surfaces)
        controller.install_bindings(
            {},
            {},
            {surfaces[i]: xy for i, xy in scene["boundaries"].items()},
            {surfaces[i]: xy for i, xy in scene["references"].items()},
        )
        state.set_selected_indices([3])
        (shown,) = [b.artist for b in controller.bindings if b.artist.get_visible()]
        y = np.asarray(shown.get_ydata(), dtype=float)
        for layout in scene["layouts"]:
            low, high = layout["bounds"][2:]
            assert ((y >= low) & (y <= high)).any()
        # The breaks keep the line from joining two layouts.
        assert np.isnan(y).sum() == 2
        canvas.close()

    def test_the_presenter_owns_every_surface(self):
        """Its numbers must exist in the open lens."""
        scene = _stack(CookeTriplet(), _table())
        owned = {i for item in scene["primitives"] for i in item["surfaces"]}
        assert owned | set(scene["boundaries"]) | set(scene["references"]) <= set(
            range(8)
        )

    def test_a_layout_that_fails_leaves_the_others(self):
        scene = _stack(CookeTriplet(), _table(RADIUS, 0.0, 23.0))
        assert [p["id"] for p in scene["layouts"]] == ["wide", "tele"]
        assert "Mid" in scene["errors"]["mid"]

    def test_nothing_to_draw(self):
        with pytest.raises(ValueError, match="Mid"):
            _stack(CookeTriplet(), _table(RADIUS, 0.0, 23.0), ids=["mid"])

    def test_a_gap_changes_only_its_layout(self):
        scene = _stack(CookeTriplet(), _table())
        widths = [p["bounds"][1] - p["bounds"][0] for p in scene["layouts"]]
        assert_allclose(np.diff(widths), [8.0 - 6.00755, 2.0], atol=0.05, rtol=0)
        assert not math.isclose(widths[0], widths[2])
