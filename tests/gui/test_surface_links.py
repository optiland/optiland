"""Links between lens table cells: reading, checking, solving and renumbering."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.pickup import Pickup
from optiland.samples.objectives import CookeTriplet
from optiland_gui.services.link_remap import capture_links, renumber_links
from optiland_gui.services.link_solver import (
    drop_link,
    put_link,
    settle,
    store_gaps,
    try_link,
)
from optiland_gui.services.surface_links import (
    FollowSpec,
    LinkError,
    SolveSpec,
    check_spec,
    controlling_link,
    find_links,
    is_linked,
    linkable_sources,
    read_value,
    value_link,
)


@pytest.fixture
def triplet(set_test_backend):
    return CookeTriplet()


def link(optic, *specs):
    for spec in specs:
        check_spec(optic, spec)
        put_link(optic, spec)
        assert settle(optic)


def marginal_height(optic, surface):
    return float(be.to_numpy(optic.paraxial.marginal_ray()[0][surface]).item())


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------


def test_links_are_described_in_plain_words(triplet):
    link(
        triplet,
        FollowSpec(4, "radius", 3, scale=-1),
        FollowSpec(5, "conic", 2, scale=2, offset=-0.5),
        SolveSpec(6, "marginal_ray_height", 0),
        SolveSpec(5, "chief_ray_angle", 0.3),
    )
    text = {cell: item.description for cell, item in find_links(triplet).items()}
    assert text == {
        (4, "radius"): "Follows surface 3 radius \u00d7 \u22121",
        (5, "conic"): "Follows surface 2 conic \u00d7 2 \u2212 0.5",
        (6, "thickness"): "Solved so that the marginal ray height at surface 7 is 0 mm",
        (5, "radius"): "Solved so that the chief ray angle after surface 5 is 0.3 rad",
    }


def test_thickness_solve_of_surface_k_belongs_to_row_k_minus_1(triplet):
    triplet.solves.add("marginal_ray_height", 7, 0.0)
    assert is_linked(triplet, 6, "thickness")
    assert not is_linked(triplet, 7, "thickness")
    found = controlling_link(triplet, 6, "thickness")
    assert found.spec == SolveSpec(6, "marginal_ray_height", 0.0)
    assert found.source_row == 7


def test_created_thickness_solve_names_the_next_surface(triplet):
    link(triplet, SolveSpec(4, "marginal_ray_height", 4.0))
    assert triplet.solves.solves[0].surface_idx == 5
    assert marginal_height(triplet, 5) == pytest.approx(4.0)


def test_exotic_links_are_shown_but_not_editable(triplet):
    triplet.pickups.add(1, "surface_group.surfaces[i].geometry.radius", 2, scale=-1)
    triplet.pickups.add(1, "surfaces[i].geometry.k", 3)
    triplet.pickups.add(1, "surfaces[i].comment", 4)
    triplet.solves.add("quick_focus")
    links = find_links(triplet)
    assert set(links) == {
        (2, "radius"),
        (3, "conic"),
        (4, "comment"),
        (6, "thickness"),
    }
    assert all(item.spec is None for item in links.values())
    assert "quick focus" in links[6, "thickness"].description


def test_link_to_another_lens_says_so(triplet):
    triplet.pickups.add(1, "radius", 2, source_optic=CookeTriplet())
    found = controlling_link(triplet, 2, "radius")
    assert "of another lens" in found.description
    assert found.source_row is None
    assert found.spec is None


def test_last_of_two_links_on_a_cell_is_shown_and_both_are_removed(triplet):
    triplet.pickups.add(1, "radius", 2)
    triplet.pickups.add(4, "radius", 2)
    assert controlling_link(triplet, 2, "radius").source_row == 4
    drop_link(triplet, 2, "radius")
    assert triplet.pickups.pickups == []


# ----------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "field", "message"),
    [
        (FollowSpec(2, "radius", 2), "source", "itself"),
        (FollowSpec(2, "radius", 1, scale=float("nan")), "scale", "number"),
        (FollowSpec(2, "radius", 1, offset=float("inf")), "offset", "number"),
        (FollowSpec(2, "thickness", 0), "source", "infinite"),
        (FollowSpec(2, "thickness", 7), "source", "no thickness"),
        (FollowSpec(0, "thickness", 2), None, "object distance"),
        (FollowSpec(7, "radius", 2), None, "no radius"),
        (SolveSpec(6, "marginal_ray_height", float("nan")), "target", "number"),
    ],
)
def test_senseless_links_are_refused(triplet, spec, field, message):
    with pytest.raises(LinkError, match=message) as caught:
        check_spec(triplet, spec)
    assert caught.value.field == field


def test_cycle_is_refused_with_its_path(triplet):
    link(triplet, FollowSpec(2, "radius", 1), FollowSpec(3, "radius", 2))
    with pytest.raises(LinkError, match="circle: surface 3, which follows surface 2"):
        check_spec(triplet, FollowSpec(1, "radius", 3))
    # Another parameter of the same surfaces is no cycle.
    check_spec(triplet, FollowSpec(1, "conic", 3))


def test_a_link_can_be_replaced_by_its_reverse(triplet):
    link(triplet, FollowSpec(2, "radius", 1))
    check_spec(triplet, FollowSpec(2, "radius", 3))


def test_solve_that_cannot_reach_its_target_says_why(triplet):
    with pytest.raises(LinkError, match="Surface 4 is the stop"):
        try_link(triplet, SolveSpec(3, "chief_ray_height", 3.0))


def test_solve_before_a_parallel_ray_says_why(set_test_backend):
    optic = Optic()
    optic.surfaces.add(index=0, thickness=float("inf"))
    optic.surfaces.add(index=1, thickness=5, radius=50, conic=0.1)
    optic.surfaces.add(index=2, thickness=5, radius=20, material="N-BK7", is_stop=True)
    optic.surfaces.add(index=3, thickness=30, radius=-20)
    optic.surfaces.add(index=4)
    optic.set_aperture("EPD", 5)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.wavelengths.add(0.55, is_primary=True)
    with pytest.raises(LinkError, match="parallel to the axis"):
        try_link(Optic.from_dict(optic.to_dict()), SolveSpec(1, "marginal_ray_height"))
    with pytest.raises(LinkError, match="same index on both sides"):
        try_link(optic, SolveSpec(1, "marginal_ray_angle", 0.1))


@pytest.mark.parametrize("kind", ["marginal_ray_height", "marginal_ray_angle"])
def test_folded_system_is_refused_in_plain_words(triplet, kind):
    triplet.surfaces[3].geometry.cs.rx = be.array(0.2)
    triplet.surfaces[3].interaction_model.is_reflective = True
    with pytest.raises(LinkError, match="folded or tilted"):
        try_link(triplet, SolveSpec(6, kind))


def test_radius_of_zero_is_refused(triplet):
    with pytest.raises(LinkError, match="radius of 0"):
        try_link(triplet, FollowSpec(2, "radius", 1, scale=0))


def test_sources_leave_out_the_cell_and_infinite_thickness(triplet):
    assert linkable_sources(triplet, 2, "thickness") == [1, 3, 4, 5, 6]
    assert linkable_sources(triplet, 2, "radius") == [1, 3, 4, 5, 6]


# ----------------------------------------------------------------------
# Solving
# ----------------------------------------------------------------------


def test_chained_links_arrive_whatever_their_order(triplet):
    link(
        triplet,
        FollowSpec(5, "radius", 3, scale=-1),
        FollowSpec(3, "radius", 1, scale=-1),
    )
    triplet.updater.set_radius(30.0, 1)
    # Sources come first in the list, so that one core update is enough.
    triplet.updater.update()
    assert read_value(triplet, 5, "radius") == pytest.approx(30.0)


def test_pickup_of_a_solved_thickness_settles(triplet):
    link(
        triplet,
        SolveSpec(6, "marginal_ray_height", 0),
        FollowSpec(5, "thickness", 6, scale=0.05),
    )
    triplet.updater.set_radius(24.0, 1)
    assert settle(triplet)
    solved = read_value(triplet, 6, "thickness")
    assert read_value(triplet, 5, "thickness") == pytest.approx(solved * 0.05)
    assert marginal_height(triplet, 7) == pytest.approx(0, abs=1e-6)


def test_solved_gap_survives_the_removal_of_its_solve(triplet):
    link(triplet, SolveSpec(6, "marginal_ray_height", 1.0))
    solved = read_value(triplet, 6, "thickness")
    drop_link(triplet, 6, "thickness")
    triplet.updater.set_thickness(3.0, 1)
    assert read_value(triplet, 6, "thickness") == pytest.approx(solved)


def test_store_gaps_leaves_a_tilted_lens_alone(triplet):
    triplet.surfaces[3].geometry.cs.rx = be.array(0.2)
    before = [float(s.thickness) for s in triplet.surfaces]
    store_gaps(triplet)
    assert [float(s.thickness) for s in triplet.surfaces] == before


# ----------------------------------------------------------------------
# Renumbering
# ----------------------------------------------------------------------


def numbers(optic):
    pickups = [
        (p.source_surface_idx, p.target_surface_idx) for p in optic.pickups.pickups
    ]
    return pickups, [getattr(s, "surface_idx", None) for s in optic.solves.solves]


def scramble(optic):
    """Leave surface numbers that no result may depend on."""
    for pickup in optic.pickups.pickups:
        pickup.source_surface_idx = pickup.target_surface_idx = 99
    for solve in optic.solves.solves:
        if hasattr(solve, "surface_idx"):
            solve.surface_idx = 99
    optic.pickups.pickups, optic.solves.solves = [], []


def test_renumbering_ignores_what_happened_in_between(triplet):
    triplet.pickups.add(-7, "radius", 4)
    triplet.solves.add("marginal_ray_height", 7, 0)
    triplet.solves.add("quick_focus")
    captured = capture_links(triplet)
    scramble(triplet)
    assert renumber_links(triplet, captured, {4: 5, 5: 6, 6: 7, 7: 8}) == []
    assert numbers(triplet) == ([(1, 5)], [8, None])


def test_links_of_a_deleted_surface_are_dropped(triplet):
    triplet.pickups.add(1, "radius", 4)
    triplet.pickups.add(3, "radius", 5)
    triplet.solves.add("marginal_ray_height", 4, 5.0)
    triplet.solves.add("marginal_ray_angle", 6, -0.1)
    captured = capture_links(triplet)
    scramble(triplet)
    dropped = renumber_links(triplet, captured, {4: None, 5: 4, 6: 5, 7: 6})
    assert dropped == [(4, "radius"), (3, "thickness")]
    assert numbers(triplet) == ([(3, 4)], [5])


def test_other_lens_and_system_paths_keep_their_numbers(triplet):
    triplet.pickups.add(6, "radius", 3, source_optic=CookeTriplet())
    triplet.pickups.add(1, "surfaces[2].geometry.radius", 1)
    captured = capture_links(triplet)
    renumber_links(triplet, captured, {1: None, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6})
    assert numbers(triplet)[0] == [(6, 2), (1, 1)]


def test_solve_does_not_take_a_cell_that_has_an_owner(triplet):
    triplet.solves.add("marginal_ray_height", 5, 5.0)
    mapping = {4: None, 5: 4, 6: 5, 7: 6}
    captured = capture_links(triplet)
    # Without surface 4, the solve would set the thickness of surface 3.
    assert renumber_links(triplet, captured, mapping, [(3, "thickness")]) == [
        (4, "thickness")
    ]
    assert triplet.solves.solves == []


def test_solve_never_moves_to_the_object_distance(triplet):
    triplet.solves.add("marginal_ray_height", 2, 6.0)
    captured = capture_links(triplet)
    mapping = {1: None, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6}
    assert renumber_links(triplet, captured, mapping) == [(1, "thickness")]


def test_a_link_is_found_by_the_name_of_the_value_it_sets(triplet):
    triplet.pickups.add(1, "surfaces.surfaces[i].geometry.radius", 2)
    triplet.pickups.add(1, "surfaces.surfaces[i].geometry.cs.rx", 3)
    triplet.solves.add("quick_focus")
    assert is_linked(triplet, 2, "radius") and not is_linked(triplet, 2, "coeff:0")
    # A tilt leaves the shape alone.
    assert value_link(triplet, 3, "tilt_x").source_row == 1
    assert not is_linked(triplet, 3, "coeff:0")
    assert not is_linked(triplet, 3, "tilt_y")
    assert is_linked(triplet, 6, "thickness")


def test_a_pickup_of_coefficients_sets_all_of_them(triplet):
    triplet.pickups.pickups.append(
        Pickup(triplet, 1, "surfaces.surfaces[i].geometry.coefficients", 2)
    )
    assert is_linked(triplet, 2, "coeff:0") and is_linked(triplet, 2, "coeff:7")
    assert not is_linked(triplet, 2, "radius")
