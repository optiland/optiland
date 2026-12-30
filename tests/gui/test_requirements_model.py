"""Rows, edits and plain-English texts of a spec, without any widget."""

from __future__ import annotations

import pytest

from optiland.design import LensSpec, Requirement, metric_registry
from optiland_gui.services import requirements_model as model
from optiland_gui.services import requirements_text as wording
from optiland_gui.services.requirements_text import FieldScale

DEGREES = FieldScale(20.0, "°")


def spec() -> LensSpec:
    return LensSpec(50, 5, 20, max_ttl=80).require("mtf", min=0.3, frequency=50)


def result(requirement: Requirement, **values) -> dict:
    """One entry of ``SpecReport.to_dict()["results"]``."""
    metric = metric_registry.get(requirement.metric)
    return {
        "metric": requirement.metric,
        "label": metric.label,
        "min": requirement.min,
        "max": requirement.max,
        "options": dict(requirement.options),
        "unit": metric.unit,
        "status": "pass",
        "value": None,
        "margin": None,
        "relative_margin": None,
        "worst": None,
        "message": "",
        **values,
    }


# ----------------------------------------------------------------- rows


def test_rows_follow_the_order_of_all_requirements():
    rows = model.spec_rows(spec())
    assert [row.key for row in rows] == ["efl", "fno", "hfov", "max_ttl", "0"]
    assert [row.requirement for row in rows] == spec().all_requirements()
    assert [row.removable for row in rows] == [False, False, False, True, True]


@pytest.mark.parametrize(
    ("index", "title", "limit"),
    [
        (0, "Focal length", "50 mm ± 1%"),
        (1, "F-number", "5 ± 2%"),
        (2, "Half field of view", "at least 20°"),
        (3, "Total track length", "at most 80 mm"),
        (4, "MTF at 50 cycles/mm", "at least 0.3"),
    ],
)
def test_titles_and_limits_are_plain_words(index, title, limit):
    row = model.spec_rows(spec())[index]
    assert (row.title, row.limit) == (title, limit)


def test_two_sided_limit_and_micrometre_symbol():
    row = model.SpecRow("0", Requirement("rms_spot_um", 2, 8, {"wavelength": "all"}))
    assert row.limit == "2 to 8 µm"
    assert row.detail(None) == "Every wavelength"


def test_mtf_names_the_primary_wavelength():
    row = model.spec_rows(spec())[4]
    assert row.detail(None) == "Primary wavelength"
    assert row.detail(0.5876) == "Primary wavelength, 0.5876 µm"


def test_no_text_contains_a_registry_key():
    for metric in metric_registry:
        options = {"frequency": 50} if metric.name == "mtf" else {}
        row = model.SpecRow("0", Requirement(metric.name, max=1, options=options))
        text = f"{row.title} {row.limit} {row.detail(0.55)}"
        assert "_" not in text
        assert " um" not in text and " deg" not in text


# ---------------------------------------------------------------- edits


def test_add_change_and_remove_a_requirement():
    first = spec()
    added = model.put_requirement(first, None, Requirement("rms_spot_um", max=8))
    assert [r.metric for r in added.requirements] == ["mtf", "rms_spot_um"]
    changed = model.put_requirement(added, "0", Requirement("rms_spot_um", max=5))
    assert [r.max for r in changed.requirements] == [5.0, 8.0]
    removed = model.remove_row(changed, "1")
    assert [r.max for r in removed.requirements] == [5.0]
    assert [r.metric for r in first.requirements] == ["mtf"], "edits never mutate"


def test_track_and_back_focus_use_the_arguments_of_the_spec():
    bare = LensSpec(50, 5, 20)
    track = model.put_requirement(bare, None, Requirement("ttl_mm", max=70))
    assert (track.max_ttl, track.requirements) == (70.0, [])
    both = model.put_requirement(track, "max_ttl", Requirement("ttl_mm", 60, 70))
    assert both.max_ttl is None
    assert both.requirements == [Requirement("ttl_mm", 60, 70)]
    focus = model.put_requirement(bare, None, Requirement("bfd_mm", min=10))
    assert focus.min_bfd == 10.0
    assert model.remove_row(focus, "min_bfd").min_bfd is None
    # A second limit on the same metric must not collide with the first.
    low = model.put_requirement(bare, None, Requirement("ttl_mm", min=60))
    pair = model.put_requirement(low, None, Requirement("ttl_mm", max=70))
    assert len(pair.requirements) == 2


def test_goal_edits():
    changed = model.put_goal(spec(), "efl", 85, 0.02)
    assert (changed.efl, changed.efl_tol, changed.fno) == (85, 0.02, 5)
    assert model.put_goal(spec(), "hfov", 14).hfov == 14


def test_addable_metrics_leave_out_what_the_spec_already_sets():
    names = [m.name for m in model.addable_metrics(spec())]
    assert "rms_spot_um" in names and "mtf" in names and "bfd_mm" in names
    assert not {"efl_mm", "fno", "hfov_deg", "ttl_mm"} & set(names)


# -------------------------------------------------------------- results


def test_results_are_matched_by_requirement_not_by_position():
    rows = model.spec_rows(spec())
    results = [result(row.requirement, value=float(i)) for i, row in enumerate(rows)]
    assert model.find_result({"results": results[::-1]}, rows[4])["value"] == 4.0
    other = model.SpecRow("0", Requirement("mtf", 0.3, options={"frequency": 60}))
    assert model.find_result({"results": results}, other) is None
    assert model.find_result(None, rows[0]) is None


@pytest.mark.parametrize(
    ("limits", "values", "text"),
    [
        ({"max": 8}, (6.79, 1.21, 0.151), "1.21 µm to spare"),
        ({"max": 8}, (11.2, -3.2, -0.4), "3.2 µm over"),
        ({"min": 20}, (12, -8, -0.4), "8 µm under"),
        ({"min": 5, "max": 8}, (4, -1, -0.67), "1 µm under"),
        ({"max": 8}, (8.0, 1e-9, 1e-10), "On the limit"),
        ({"min": 1}, (0.99997, -3e-5, -3e-5), "Less than 0.0001 µm under"),
    ],
)
def test_margin_in_words(limits, values, text):
    requirement = Requirement("rms_spot_um", **limits)
    value, margin, relative = values
    entry = result(requirement, value=value, margin=margin, relative_margin=relative)
    assert wording.margin_text(entry) == text


@pytest.mark.parametrize(
    ("worst", "text"),
    [
        ({"field": [0.0, 0.0], "wavelength": 0.55, "detail": None}, "on axis"),
        (
            {"field": [0.0, 0.7], "wavelength": 0.55, "detail": "tangential"},
            "14° field, tangential",
        ),
        ({"field": [0.5, 0.5], "wavelength": None, "detail": None}, "(10°, 10°) field"),
        ({"field": None, "wavelength": None, "detail": "surface 3"}, "surface 3"),
        (None, ""),
    ],
)
def test_location_in_units_of_the_lens(worst, text):
    entry = result(Requirement("rms_spot_um", max=8), worst=worst)
    assert wording.location_text(entry, DEGREES) == text


def test_location_names_the_wavelength_only_if_every_one_is_judged():
    requirement = Requirement("rms_spot_um", max=8, options={"wavelength": "all"})
    worst = {"field": [0.0, 1.0], "wavelength": 0.6563, "detail": None}
    text = wording.location_text(result(requirement, worst=worst), DEGREES)
    assert text == "20° field, 0.6563 µm"


@pytest.mark.parametrize(
    ("message", "worst", "text"),
    [
        (
            "ValueError: hfov_deg is defined only for an object at infinity.",
            None,
            "Half field of view is defined only for an object at infinity.",
        ),
        (
            "rays fail to trace (field (0, 1), 0.55 um)",
            {"field": [0.0, 1.0], "wavelength": 0.55, "detail": "rays fail to trace"},
            "Rays fail to trace at the 20° field.",
        ),
        (
            "unreliable: caustic in direction space (field (0, 0), 0.55 um)",
            {
                "field": [0.0, 0.0],
                "wavelength": 0.55,
                "detail": "unreliable: caustic in direction space",
            },
            "Neighboring rays cross, so the result is unreliable on axis.",
        ),
        (
            "ZeroDivisionError: float division by zero",
            None,
            "The calculation failed: float division by zero.",
        ),
    ],
)
def test_errors_in_plain_words(message, worst, text):
    entry = result(
        Requirement("rms_spot_um", max=8), status="error", message=message, worst=worst
    )
    assert wording.error_text(entry, DEGREES) == text


def report_of(spec_: LensSpec, *entries: dict, diagnostics=()) -> dict:
    return {
        "passed": all(e["status"] == "pass" for e in entries),
        "results": list(entries),
        "diagnostics": list(diagnostics),
        "fields": [[0.0, 0.0], [0.0, 1.0]],
        "wavelengths": [0.4861, 0.5876],
        "primary_wavelength": 0.5876,
        "precision": 64,
    }


def test_verdict_names_the_largest_miss_and_never_counts():
    rows = model.spec_rows(spec())
    entries = [
        result(r.requirement, value=1.0, margin=1.0, relative_margin=0.5) for r in rows
    ]
    entries[4] |= {
        "status": "fail", "value": 0.06, "margin": -0.24, "relative_margin": -0.8,
    }  # fmt: skip
    verdict = model.verdict(report_of(spec(), *entries), rows)
    assert verdict.status == "fail"
    assert verdict.title == "The lens does not meet its requirements"
    assert verdict.detail == "Largest miss: MTF at 50 cycles/mm, 0.24 under."
    assert " of " not in verdict.title + verdict.detail


def test_verdict_of_a_pass_names_the_tightest_but_not_the_field_setting():
    rows = model.spec_rows(spec())
    entries = [
        result(r.requirement, value=1.0, margin=1.0, relative_margin=0.5) for r in rows
    ]
    entries[2] |= {"margin": 2e-5, "relative_margin": 1e-6}
    entries[3] |= {"margin": 4.0, "relative_margin": 0.05}
    verdict = model.verdict(report_of(spec(), *entries), rows)
    assert verdict.title == "The lens meets its requirements"
    assert verdict.detail == "Tightest: Total track length, 4 mm to spare."


def test_verdict_of_errors_and_of_an_unusable_lens():
    rows = model.spec_rows(spec())
    entries = [
        result(r.requirement, value=1.0, margin=1.0, relative_margin=0.5) for r in rows
    ]
    entries[4] |= {
        "status": "error", "margin": None, "relative_margin": None,
        "message": "rays fail to trace",
    }  # fmt: skip
    verdict = model.verdict(report_of(spec(), *entries), rows)
    assert (verdict.status, verdict.title) == (
        "error",
        "Not every requirement could be checked",
    )
    broken = {
        "severity": "error",
        "code": "OPT003",
        "message": "No aperture is defined on the optical system.",
        "fix": "lens.set_aperture(...)",
        "where": None,
    }
    verdict = model.verdict(report_of(spec(), *entries, diagnostics=[broken]), rows)
    assert verdict.title == "The lens cannot be checked yet"
    assert verdict.detail == "No aperture is defined on the optical system."


def test_conditions_line_lists_fields_and_wavelengths():
    text = wording.conditions_text(report_of(spec()), DEGREES)
    assert text == "Checked at fields 0° and 20°, wavelengths 0.4861 and 0.5876 µm."


@pytest.mark.parametrize(
    ("text", "value"), [("0.3", 0.3), (" 1e-3 ", 0.001), ("1,5", None), ("", None)]
)
def test_parse_number(text, value):
    if value is None:
        with pytest.raises(ValueError, match="Enter a"):
            wording.parse_number(text)
    else:
        assert wording.parse_number(text) == value


@pytest.mark.parametrize("text", ["nan", "inf", "-inf"])
def test_parse_number_rejects_what_a_spec_rejects(text):
    with pytest.raises(ValueError, match="Enter a number"):
        wording.parse_number(text)


def test_goals_from_the_lens_are_rounded_without_asking_for_more_field():
    goals = model.round_goals({"efl": 50.00123, "fno": 4.99987, "hfov": 14.03627})
    assert goals == {"efl": 50.0, "fno": 5.0, "hfov": 14.03}
    exact = model.round_goals({"efl": 50.0, "fno": 5.0, "hfov": 19.9999999})
    assert exact["hfov"] == 20.0
