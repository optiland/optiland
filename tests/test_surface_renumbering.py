"""Pickups and solves follow their surfaces when one is added or removed."""

from __future__ import annotations

import warnings
from copy import deepcopy

import pytest

import optiland.backend as be
from optiland.multiconfig import MultiConfiguration
from optiland.optic import Optic
from optiland.samples.objectives import CookeTriplet
from optiland.surfaces._renumbering import insertion_map, removal_map

from .utils import assert_allclose


def make_lens() -> Optic:
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, radius=80, thickness=4, material="N-BK7")
    lens.surfaces.add(index=2, radius=-400, thickness=5)
    lens.surfaces.add(index=3, radius=-40, thickness=2, material="N-BK7")
    lens.surfaces.add(index=4, radius=40, thickness=20)
    lens.surfaces.add(index=5, thickness=1, is_stop=True)
    lens.surfaces.add(index=6, radius=40, thickness=4, material="N-BK7")
    lens.surfaces.add(index=7, radius=-40, thickness=50)
    lens.surfaces.add(index=8)
    lens.set_aperture("EPD", 8.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.5876, is_primary=True)
    return lens


def indices(lens: Optic) -> list[tuple[int, int]]:
    return [
        (p.source_surface_idx, p.target_surface_idx) for p in lens.pickups.pickups
    ]


@pytest.fixture
def no_warnings():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Dropped the")
        yield


@pytest.mark.parametrize("make_map", [insertion_map, removal_map])
def test_maps_follow_the_surface(make_map):
    old = list("OABCI")
    for index in range(1, len(old)):
        new = old.copy()
        if make_map is insertion_map:
            new.insert(index, "new")
        else:
            del new[index]
        remap = make_map(index, len(old))
        for number in range(-len(old), len(old)):
            result = remap(number)
            if old[number] in new:
                assert new[result] == old[number]
                assert (result < 0) == (number < 0)
            else:
                assert result is None


@pytest.mark.usefixtures("no_warnings")
def test_pickup_follows_a_removal(set_test_backend):
    lens = make_lens()
    lens.pickups.add(1, "radius", 6)
    lens.updater.update()

    lens.surfaces.remove(4)
    lens.updater.update()

    assert indices(lens) == [(1, 5)]
    assert_allclose(lens.surfaces.radii[5], 80)
    assert_allclose(lens.surfaces.radii[6], -40)


@pytest.mark.usefixtures("no_warnings")
def test_pickup_follows_an_insertion(set_test_backend):
    lens = make_lens()
    lens.pickups.add(1, "radius", 6)
    lens.pickups.add(2, "thickness", 4, scale=2)
    lens.updater.update()

    lens.surfaces.add(index=2, thickness=1.0, material="N-BK7")
    lens.updater.update()

    assert indices(lens) == [(1, 7), (3, 5)]
    assert_allclose(lens.surfaces.radii[7], 80)
    assert be.isinf(lens.surfaces.radii[6])
    assert_allclose(be.ravel(lens.surfaces.get_thickness(5))[0], 10)


@pytest.mark.usefixtures("no_warnings")
def test_solve_follows_its_surface(set_test_backend):
    lens = make_lens()
    lens.solves.add("marginal_ray_height", 8, 0.0)

    lens.surfaces.remove(7)
    lens.updater.update()
    assert lens.solves.solves[0].surface_idx == 7
    assert_allclose(lens.paraxial.marginal_ray()[0][-1], 0, atol=1e-9)

    lens.surfaces.add(index=7, radius=-40, thickness=30)
    lens.updater.update()
    assert lens.solves.solves[0].surface_idx == 8
    assert_allclose(lens.paraxial.marginal_ray()[0][-1], 0, atol=1e-9)


@pytest.mark.usefixtures("no_warnings")
def test_solve_without_a_surface_stays(set_test_backend):
    lens = make_lens()
    lens.solves.add("quick_focus")
    lens.surfaces.remove(4)
    assert len(lens.solves) == 1


@pytest.mark.parametrize("removed", [1, 6])
def test_pickup_of_a_removed_surface_is_dropped(removed, set_test_backend):
    lens = make_lens()
    lens.pickups.add(1, "radius", 6)
    lens.pickups.add(2, "conic", 3)

    with pytest.warns(UserWarning, match=f"surface {removed} was removed") as record:
        lens.surfaces.remove(removed)

    assert record[0].filename == __file__
    assert len(record) == len(lens.pickups) == 1
    assert indices(lens) == [(1, 2) if removed == 1 else (2, 3)]


def test_solve_on_a_removed_surface_is_dropped(set_test_backend):
    lens = make_lens()
    lens.solves.add("marginal_ray_height", 8, 0.0)

    with pytest.warns(UserWarning, match="Dropped the .* on surface 8") as record:
        lens.surfaces.remove(8)

    assert record[0].filename == __file__
    assert len(lens.solves) == 0


@pytest.mark.usefixtures("no_warnings")
def test_negative_number_follows_its_surface(set_test_backend):
    lens = make_lens()
    lens.pickups.add(1, "radius", -3)

    lens.surfaces.remove(7)
    assert indices(lens) == [(1, -2)]
    lens.surfaces.add(index=7, radius=-40, thickness=30)
    assert indices(lens) == [(1, -3)]
    lens.surfaces.remove(5)
    assert indices(lens) == [(1, -3)]


@pytest.mark.usefixtures("no_warnings")
def test_appending_changes_no_number(set_test_backend):
    lens = make_lens()
    lens.pickups.add(1, "radius", -2)
    lens.surfaces.add(make_lens().surfaces[-1])
    lens.surfaces.add(index=10)
    assert indices(lens) == [(1, -2)]


def test_solves_follow_when_the_warning_is_an_error(set_test_backend):
    lens = make_lens()
    lens.pickups.add(1, "radius", 6)
    lens.pickups.add(1, "radius", 7)
    lens.solves.add("marginal_ray_height", 6, 3.0)
    lens.solves.add("marginal_ray_height", 8, 0.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning):
            lens.surfaces.remove(6)

    assert indices(lens) == [(1, 6)]
    assert [solve.surface_idx for solve in lens.solves.solves] == [7]


def test_rejected_edit_keeps_the_links(set_test_backend):
    lens = make_lens()
    lens.pickups.add(1, "radius", 6)
    with pytest.raises(ValueError):
        lens.surfaces.remove(0)
    with pytest.raises(IndexError):
        lens.surfaces.add(index=20, radius=10)
    assert indices(lens) == [(1, 6)]


@pytest.mark.usefixtures("no_warnings")
def test_same_insertion_keeps_configurations_linked(set_test_backend):
    zoom = MultiConfiguration(CookeTriplet())
    zoom.add_configuration()
    zoom.configurations[1].pickups.add(1, "conic", 6)

    for lens in zoom.configurations:
        lens.surfaces.add(index=3, radius=77, thickness=1, material="N-SF6")
    zoom.configurations[0].updater.set_radius(55, 5)
    for lens in zoom.configurations:
        lens.updater.update()

    first, second = zoom.configurations
    assert_allclose(second.surfaces.radii, first.surfaces.radii)
    assert_allclose(second.surfaces.radii[5], 55)
    assert indices(second)[-1] == (1, 7)


@pytest.mark.usefixtures("no_warnings")
def test_pickup_from_another_optic_is_not_dropped(set_test_backend):
    lens = make_lens()
    lens.pickups.add(4, "radius", 4, source_optic=make_lens())
    lens.surfaces.remove(4)
    assert indices(lens) == [(4, 4)]


@pytest.mark.usefixtures("no_warnings")
def test_links_stay_when_a_lens_is_cleared_and_built_again(set_test_backend):
    lens = make_lens()
    lens.pickups.add(1, "radius", 6)
    lens.pickups.add(1, "radius", -2)
    lens.solves.add("marginal_ray_height", 8, 0.0)
    surfaces = list(make_lens().surfaces)

    lens.surfaces.clear()
    for index, surface in enumerate(surfaces):
        lens.surfaces.add(surface, index=index, thickness=surface.thickness)
    lens.updater.update()

    assert indices(lens) == [(1, 6), (1, -2)]
    assert lens.solves.solves[0].surface_idx == 8
    assert_allclose(lens.surfaces.radii[6:8], [80, 80])


@pytest.mark.usefixtures("no_warnings")
def test_replaced_surfaces_do_not_touch_the_optic(set_test_backend):
    lens = make_lens()
    lens.pickups.add(1, "radius", 6)
    replaced = lens.surfaces
    lens.surfaces = make_lens().surfaces

    replaced.remove(4)
    assert indices(lens) == [(1, 6)]
    lens.surfaces.remove(4)
    assert indices(lens) == [(1, 5)]


@pytest.mark.usefixtures("no_warnings")
@pytest.mark.parametrize(
    "rebuild", [deepcopy, lambda lens: Optic.from_dict(lens.to_dict())]
)
def test_copies_renumber_their_own_links(rebuild, set_test_backend):
    lens = make_lens()
    lens.pickups.add(1, "radius", 6)
    copied = rebuild(lens)

    copied.surfaces.remove(4)

    assert indices(copied) == [(1, 5)]
    assert indices(lens) == [(1, 6)]


@pytest.mark.usefixtures("no_warnings")
def test_copy_of_the_surfaces_alone_does_not_touch_the_optic(set_test_backend):
    lens = make_lens()
    lens.pickups.add(1, "radius", 6)

    group, copied = deepcopy([lens.surfaces, lens])
    assert copied.surfaces is group
    alone = deepcopy(lens.surfaces)
    assert alone.optic is None
    alone.remove(6)
    assert indices(lens) == indices(copied) == [(1, 6)]

    copied.surfaces.remove(4)
    assert indices(copied) == [(1, 5)]


@pytest.mark.usefixtures("no_warnings")
def test_combined_optic_renumbers_its_links(set_test_backend):
    lens = make_lens()
    lens.pickups.add(1, "radius", 6)
    combined = lens + make_lens()

    combined.surfaces.remove(4)

    assert indices(combined) == [(1, 5)]
    assert indices(lens) == [(1, 6)]
