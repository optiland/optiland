"""Tests for compensated glass substitution (pure functions, numpy backend)."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.samples.objectives import CookeTriplet
from optiland.samples.simple import CementedAchromat
from optiland_gui.services.glass_substitution import (
    constrained_curvatures,
    element_power,
    find_elements,
    substitute,
)
from optiland_gui.services.materials_model import (
    Compensation,
    GlassKind,
    GlassRef,
    RowFlag,
)
from tests.utils import assert_allclose

BK7 = GlassRef(GlassKind.CATALOG, "N-BK7", "schott")
SK16 = GlassRef(GlassKind.CATALOG, "N-SK16", "schott")


@pytest.fixture(autouse=True)
def _numpy_backend():
    be.set_backend("numpy")
    yield
    be.set_backend("numpy")


def _radii(optic):
    return [float(be.to_numpy(s.geometry.radius)) for s in optic.surfaces]


def _thin_power(optic, k):
    """``(n - 1)(c1 - c2)`` at the primary wavelength for an element in air."""
    wl = optic.primary_wavelength
    n = float(np.ravel(be.to_numpy(optic.surfaces[k].material_post.n(wl)))[0])
    c1 = 1.0 / float(be.to_numpy(optic.surfaces[k].geometry.radius))
    c2 = 1.0 / float(be.to_numpy(optic.surfaces[k + 1].geometry.radius))
    return (n - 1.0) * (c1 - c2)


def test_find_elements_triplet_and_cemented():
    triplet = find_elements(CookeTriplet())
    assert [e.first for e in triplet] == [1, 3, 5]
    assert not any(e.cemented_first or e.cemented_second for e in triplet)
    doublet = find_elements(CementedAchromat())
    assert [(e.first, e.cemented_first, e.cemented_second) for e in doublet] == [
        (1, False, True),
        (2, True, False),
    ]


def test_free_element_power_held_and_bending_kept():
    optic = CookeTriplet()
    before = _thin_power(optic, 1)
    ratio_before = _radii(optic)[1] / _radii(optic)[2]
    result, notes, flags = substitute(optic, {1: BK7})
    assert notes == []
    assert flags == RowFlag.NONE
    assert_allclose(_thin_power(result, 1), before, rtol=0, atol=1e-9)
    assert_allclose(_radii(result)[1] / _radii(result)[2], ratio_before, rtol=1e-12)
    assert result.surfaces[1].material_post.name == "N-BK7"
    # source untouched
    assert optic.surfaces[1].material_post.name == "SK16"


def test_cemented_hold_keeps_shared_curvature_and_power():
    optic = CementedAchromat()
    before = element_power(optic, 1)
    result, notes, _ = substitute(optic, {1: SK16})
    assert notes == []
    assert_allclose(element_power(result, 1), before, rtol=0, atol=1e-9)
    radii_before, radii_after = _radii(optic), _radii(result)
    assert radii_after[2] == radii_before[2]  # cemented curvature held
    assert radii_after[1] != radii_before[1]  # free side solved


def test_both_sides_cemented_not_held_note():
    optic = CookeTriplet()
    # Glass after S4 makes the F2 element and the next one a cemented triplet.
    optic.updater.set_material(SK16.to_material(), 4)
    middle = [e for e in find_elements(optic) if e.first == 4][0]
    assert middle.cemented_first and middle.cemented_second
    result, notes, _ = substitute(optic, {4: BK7})
    assert any(n.startswith("power not held: S") and "constrained" in n for n in notes)
    assert _radii(result)[4:6] == _radii(optic)[4:6]


def test_solve_or_pickup_locked_note_and_flag():
    optic = CookeTriplet()
    optic.pickups.add(1, "radius", 2, scale=-1)
    assert 2 in constrained_curvatures(optic)
    result, notes, flags = substitute(optic, {1: BK7})
    assert "power not held: S2 constrained" in notes
    assert flags & RowFlag.SOLVE_LOCKED
    assert _radii(result)[1] == _radii(optic)[1]


def test_raw_leaves_curvatures_and_image_distance():
    optic = CookeTriplet()
    result, notes, _ = substitute(optic, {1: BK7}, Compensation.RAW)
    assert _radii(result) == _radii(optic)
    assert result.surfaces[-2].thickness == optic.surfaces[-2].thickness
    assert result.surfaces[1].material_post.name == "N-BK7"
    assert notes == []


def test_refocus_moves_image_distance_to_paraxial_focus():
    optic = CookeTriplet()
    result, _, _ = substitute(optic, {1: BK7})
    assert result.surfaces[-2].thickness != optic.surfaces[-2].thickness
    ya, _ = result.paraxial.marginal_ray()
    assert abs(float(be.to_numpy(ya[-1]).ravel()[0])) < 1e-6


def test_target_power_is_used_for_finder():
    optic = CookeTriplet()
    target = 1.1 * element_power(optic, 3)
    result, _, _ = substitute(optic, {}, powers={3: target})
    assert_allclose(element_power(result, 3), target, rtol=0, atol=1e-9)


@pytest.mark.parametrize("bad_surface", [0, 2, 7])
def test_refuse_non_glass_surface(bad_surface):
    with pytest.raises(ValueError):
        substitute(CookeTriplet(), {bad_surface: BK7})


def test_refuse_mirror():
    optic = CookeTriplet()
    optic.surfaces[3].interaction_model.is_reflective = True
    with pytest.raises(ValueError):
        substitute(optic, {3: BK7})


def test_refuse_mirror_or_air_target():
    with pytest.raises(ValueError):
        substitute(CookeTriplet(), {1: GlassRef(GlassKind.MIRROR, "Mirror", None)})
    with pytest.raises(ValueError):
        substitute(CookeTriplet(), {1: GlassRef(GlassKind.AIR, "Air", None, nd=1.0)})


def test_out_of_range_note_and_flag():
    optic = CookeTriplet()
    optic.wavelengths.add(value=3.0)  # beyond N-BK7 data (2.5 um)
    _, notes, flags = substitute(optic, {1: BK7})
    assert flags & RowFlag.OUT_OF_RANGE
    assert any("clamped" in n for n in notes)
