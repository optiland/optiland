from __future__ import annotations

import pytest

from optiland.pickup import Pickup, PickupManager
from optiland.samples.objectives import CookeTriplet
from tests.utils import assert_allclose

COEFFICIENTS = "surfaces.surfaces[i].geometry.coefficients"


def _linked_lens(*links, attr_type="radius"):
    """Return a lens with a ``(source, target)`` pickup per link, in order."""
    lens = CookeTriplet()
    for source, target in links:
        lens.pickups.add(source, attr_type, target)
    return lens


class TestPickup:
    def test_apply_radius(self, set_test_backend):
        lens = CookeTriplet()
        pickup = Pickup(lens, 1, "radius", 2, scale=2, offset=3)
        pickup.apply()
        r0 = lens.surfaces.radii[1]
        r1 = lens.surfaces.radii[2]
        assert r1 == 2 * r0 + 3

    def test_apply_conic(self, set_test_backend):
        lens = CookeTriplet()
        pickup = Pickup(lens, 1, "conic", 2, scale=2, offset=3)
        pickup.apply()
        k0 = lens.surfaces.conic[1]
        k1 = lens.surfaces.conic[2]
        assert k1 == 2 * k0 + 3

    def test_apply_thickness(self, set_test_backend):
        lens = CookeTriplet()
        pickup = Pickup(lens, 1, "thickness", 2, scale=1, offset=0)
        pickup.apply()
        t1 = lens.surfaces.get_thickness(1)
        t2 = lens.surfaces.get_thickness(2)
        assert t1 == t2

    def test_invalid_attr_type(self, set_test_backend):
        lens = CookeTriplet()
        pickup = Pickup(lens, 1, "invalid", 2, scale=1, offset=0)
        with pytest.raises(ValueError):
            pickup.apply()

    def test_apply_generic_coefficients(self, set_test_backend):
        lens = CookeTriplet()
        # Ensure it has aspheric coefficients
        lens.surfaces.add(
            index=1,
            radius=50,
            thickness=3,
            surface_type="even_asphere",
            coefficients=[-2e-4, -4e-6],
        )
        lens.surfaces.add(
            index=2,
            radius=-50,
            thickness=30,
            surface_type="even_asphere",
            coefficients=[0, 0],
        )
        pickup = Pickup(
            lens,
            1,
            "surfaces.surfaces[i].geometry.coefficients",
            2,
            scale=1,
            offset=0,
        )
        pickup.apply()
        assert lens.surfaces[2].geometry.coefficients == [-2e-4, -4e-6]

    def test_invalid_set_attr(self, set_test_backend):
        lens = CookeTriplet()
        pickup = Pickup(lens, 1, "invalid", 2, scale=1, offset=0)
        with pytest.raises(ValueError):
            pickup._set_value(5.0)

    def test_to_dict(self, set_test_backend):
        lens = CookeTriplet()
        pickup = Pickup(lens, 1, "radius", 2, scale=2, offset=3)
        d = pickup.to_dict()
        assert d["source_surface_idx"] == 1
        assert d["attr_type"] == "radius"
        assert d["target_surface_idx"] == 2
        assert d["scale"] == 2
        assert d["offset"] == 3

    def test_from_dict(self, set_test_backend):
        lens = CookeTriplet()
        d = {
            "source_surface_idx": 1,
            "attr_type": "radius",
            "target_surface_idx": 2,
            "scale": 2,
            "offset": 3,
        }
        pickup = Pickup.from_dict(lens, d)
        assert pickup.source_surface_idx == 1
        assert pickup.attr_type == "radius"
        assert pickup.target_surface_idx == 2
        assert pickup.scale == 2
        assert pickup.offset == 3


class TestPickupManager:
    def test_add_pickup(self, set_test_backend):
        lens = CookeTriplet()
        manager = PickupManager(lens)
        manager.add(1, "radius", 2, scale=2, offset=3)
        assert len(manager) == 1

    def test_apply_pickups(self, set_test_backend):
        lens = CookeTriplet()
        manager = PickupManager(lens)
        manager.add(1, "radius", 2, scale=2, offset=3)
        manager.apply()
        r0 = lens.surfaces[1].geometry.radius
        r1 = lens.surfaces[2].geometry.radius
        assert r1 == 2 * r0 + 3

    def test_clear_pickups(self, set_test_backend):
        lens = CookeTriplet()
        manager = PickupManager(lens)
        manager.add(1, "radius", 2, scale=2, offset=3)
        manager.clear()
        assert len(manager) == 0

    def test_to_dict(self, set_test_backend):
        lens = CookeTriplet()
        manager = PickupManager(lens)
        manager.add(1, "radius", 2, scale=2, offset=3)
        d = manager.to_dict()
        assert len(d) == 1
        assert d[0]["source_surface_idx"] == 1
        assert d[0]["attr_type"] == "radius"
        assert d[0]["target_surface_idx"] == 2
        assert d[0]["scale"] == 2
        assert d[0]["offset"] == 3

    def test_from_dict(self, set_test_backend):
        lens = CookeTriplet()
        d = [
            {
                "source_surface_idx": 1,
                "attr_type": "radius",
                "target_surface_idx": 2,
                "scale": 2,
                "offset": 3,
            },
        ]
        manager = PickupManager.from_dict(lens, d)
        assert len(manager) == 1
        assert manager.pickups[0].source_surface_idx == 1
        assert manager.pickups[0].attr_type == "radius"
        assert manager.pickups[0].target_surface_idx == 2
        assert manager.pickups[0].scale == 2
        assert manager.pickups[0].offset == 3


class TestPickupOrder:
    @pytest.mark.parametrize(
        "links", [((3, 5), (1, 3)), ((5, 6), (3, 5), (1, 3))], ids=["2", "3"]
    )
    def test_reversed_radius_chain(self, set_test_backend, links):
        lens = _linked_lens(*links)
        lens.updater.set_radius(40.0, 1)
        lens.pickups.apply()
        for _, target in links:
            assert_allclose(lens.surfaces.radii[target], 40.0)

    def test_reversed_thickness_chain(self, set_test_backend):
        lens = _linked_lens((3, 5), (1, 3), attr_type="thickness")
        lens.updater.set_thickness(7.0, 1)
        lens.pickups.apply()
        assert_allclose(lens.surfaces.get_thickness(5), 7.0)

    def test_reversed_path_chain(self, set_test_backend):
        lens = CookeTriplet()
        for index in (1, 2, 3):
            lens.surfaces.add(
                index=index,
                radius=50,
                thickness=3,
                surface_type="even_asphere",
                coefficients=[0.0, 0.0],
            )
        lens.pickups.add(2, COEFFICIENTS, 3)
        lens.pickups.add(1, COEFFICIENTS, 2)
        lens.surfaces[1].geometry.coefficients = [-2e-4, -4e-6]
        lens.pickups.apply()
        assert_allclose(lens.surfaces[3].geometry.coefficients, [-2e-4, -4e-6])

    def test_loop_runs_in_stored_order(self, set_test_backend):
        lens = _linked_lens((3, 5), (5, 3))
        lens.updater.set_radius(40.0, 3)
        lens.updater.set_radius(70.0, 5)
        lens.pickups.apply()
        assert_allclose(lens.surfaces.radii[3], 40.0)
        assert_allclose(lens.surfaces.radii[5], 40.0)

    def test_same_target_last_one_wins(self, set_test_backend):
        # The last pickup of surface 5 is fed by a pickup stored after it.
        lens = _linked_lens((1, 5), (3, 5), (2, 3))
        lens.updater.set_radius(40.0, 1)
        lens.updater.set_radius(70.0, 2)
        lens.pickups.apply()
        assert_allclose(lens.surfaces.radii[5], 70.0)

    def test_stored_order_unchanged(self, set_test_backend):
        lens = _linked_lens((3, 5), (1, 3))
        pickups = list(lens.pickups.pickups)
        data = lens.pickups.to_dict()
        lens.pickups.apply()
        assert lens.pickups.pickups == pickups
        assert lens.pickups.to_dict() == data

    def test_order_follows_replaced_pickups(self, set_test_backend):
        lens = _linked_lens((3, 5), (1, 3))
        lens.pickups.apply()
        lens.pickups.pickups[:] = [
            Pickup(lens, 1, "radius", 3),
            Pickup(lens, 3, "radius", 5),
        ][::-1]
        lens.pickups.pickups[0].offset = 2.0
        lens.updater.set_radius(40.0, 1)
        lens.pickups.apply()
        assert_allclose(lens.surfaces.radii[5], 42.0)

    def test_order_follows_index_changes(self, set_test_backend):
        lens = _linked_lens((5, 6), (1, 3))
        lens.pickups.apply()  # independent, so the stored order
        lens.pickups.pickups[0].source_surface_idx = 3
        lens.updater.set_radius(40.0, 1)
        lens.pickups.apply()
        assert_allclose(lens.surfaces.radii[6], 40.0)

    def test_source_from_another_optic(self, set_test_backend):
        source = CookeTriplet()
        source.updater.set_radius(40.0, 1)
        lens = CookeTriplet()
        lens.pickups.add(3, "radius", 5)
        lens.pickups.add(1, "radius", 3, source_optic=source)
        source.updater.set_radius(60.0, 1)
        lens.pickups.apply()
        assert_allclose(lens.surfaces.radii[5], 60.0)
