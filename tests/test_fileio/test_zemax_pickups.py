"""Zemax pickups are read into ``optic.pickups``.

A picked-up value follows its source when the source changes after loading.
A pickup Optiland cannot reproduce warns, and its value is kept as fixed. The
prescriptions are written for these tests.
"""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.fileio import load_zemax_file
from optiland.materials import Material
from tests.utils import assert_allclose

_HEADER = """VERS 140730
MODE SEQ
UNIT MM
ENPD 10
GCAT SCHOTT
FTYP 0 0 1 1 0 0 0
YFLN 0
WAVM 1 0.5875618 1
PWAV 1
"""

_OBJECT = ["CURV 0", "DISZ INFINITY"]
_IMAGE = ["CURV 0", "DISZ 0"]


def _surf(index: int, lines: list[str]) -> str:
    if not any(line.startswith("TYPE") for line in lines):
        lines = ["TYPE STANDARD", *lines]
    body = "".join(f"  {line}\n" for line in lines)
    return f"SURF {index}\n{body}"


def _load(tmp_path, *surfaces: list[str]):
    """Write a file of the object, the given surfaces and the image; load it."""
    path = tmp_path / "pickups.zmx"
    all_surfaces = [_OBJECT, *surfaces, _IMAGE]
    body = "".join(_surf(i, lines) for i, lines in enumerate(all_surfaces))
    path.write_text(_HEADER + body, encoding="utf-8")
    return load_zemax_file(str(path))


def _value(value) -> float:
    return float(be.to_numpy(value))


def test_radius_pickup_scales_the_curvature(set_test_backend, tmp_path):
    optic = _load(
        tmp_path,
        ["STOP", "CURV 0.02", "DISZ 5", "GLAS N-BK7"],
        ['CURV 0.01 4 1 0.5 0 ""', "DISZ 50"],
    )
    assert_allclose(_value(optic.surfaces[2].geometry.radius), 100.0)

    optic.updater.set_radius(40.0, 1)
    optic.updater.update()
    assert_allclose(_value(optic.surfaces[2].geometry.radius), 80.0)


def test_thickness_and_conic_pickups(set_test_backend, tmp_path):
    optic = _load(
        tmp_path,
        ["STOP", "CURV 0.02", "CONI -1", "DISZ 5", "GLAS N-BK7"],
        ["CURV -0.02", "CONI 2", "PKUP 1 -2 0", "DISZ 12", "PZUP 1 2 2 0"],
    )
    assert len(optic.pickups) == 2

    optic.updater.set_thickness(4.0, 1)
    optic.updater.set_conic(-0.5, 1)
    optic.updater.update()
    assert_allclose(_value(optic.surfaces.get_thickness(2)[0]), 10.0)
    assert_allclose(_value(optic.surfaces[2].geometry.k), 1.0)


def test_glass_pickup_follows_the_source_glass(set_test_backend, tmp_path):
    optic = _load(
        tmp_path,
        ["STOP", "CURV 0.02", "DISZ 5", "GLAS N-BK7 0 0 0 0 0"],
        ["CURV -0.02", "DISZ 2"],
        ["CURV 0.01", "DISZ 4", "GLAS N-BK7 2 1 1.5168 64.17 0"],
        ["CURV -0.01", "DISZ 50"],
    )
    assert optic.surfaces[3].material_post is optic.surfaces[1].material_post

    flint = Material("N-SF6", reference="SCHOTT")
    optic.updater.set_material(flint, 1)
    optic.updater.update()
    assert optic.surfaces[3].material_post is flint


def test_asphere_parameter_pickup(set_test_backend, tmp_path):
    optic = _load(
        tmp_path,
        ["STOP", "TYPE EVENASPH", "CURV 0.02", "PARM 2 1e-5", "DISZ 5", "GLAS N-BK7"],
        ["TYPE EVENASPH", "CURV -0.02", "PARM 2 3e-5", "PPAR 2 1 2 1e-5 0", "DISZ 50"],
    )
    optic.surfaces[1].geometry.coefficients[1] = 2e-5
    optic.updater.update()
    assert_allclose(_value(optic.surfaces[2].geometry.coefficients[1]), 5e-5)


def test_toroidal_parameter_pickup(set_test_backend, tmp_path):
    toroid = ["TYPE TOROIDAL", "PARM 1 50", "PARM 2 1e-4"]
    optic = _load(
        tmp_path,
        ["STOP", *toroid, "CURV 0.02", "DISZ 5", "GLAS N-BK7"],
        [*toroid, "CURV -0.02", "PPAR 1 1 -1 0 0", "PPAR 2 1 1 0 0", "DISZ 50"],
    )
    assert len(optic.pickups) == 2
    assert_allclose(_value(optic.surfaces[2].geometry.R_rot), -50.0)


def test_paraxial_focal_length_pickup(set_test_backend, tmp_path):
    optic = _load(
        tmp_path,
        ["STOP", "TYPE PARAXIAL", "CURV 0", "PARM 1 100", "DISZ 20"],
        ["TYPE PARAXIAL", "CURV 0", "PARM 1 200", "PPAR 1 1 2 0 0", "DISZ 50"],
    )
    optic.surfaces[1].interaction_model.f = be.array(60.0)
    optic.updater.update()
    assert_allclose(_value(optic.surfaces[2].interaction_model.f), 120.0)


def test_source_is_renumbered_past_an_ignored_surface(set_test_backend, tmp_path):
    optic = _load(
        tmp_path,
        ["CURV 0.1", "DISZ 2", "HIDE 0 0 0 0 0 1 0 0 0 0"],
        ["STOP", "CURV 0.02", "DISZ 5", "GLAS N-BK7"],
        ["CURV -0.02", "CONI 0", "PKUP 2 1 0", "DISZ 50"],
    )
    pickup = optic.pickups.pickups[0]
    assert (pickup.source_surface_idx, pickup.target_surface_idx) == (1, 2)


@pytest.mark.parametrize(
    ("lines", "reason"),
    [
        (["PPAR 3 1 -1.6 1e-9 7"], "another column"),
        (["CONI 0", "PKUP 9 1 0"], "ignored or missing"),
        (["PPAR 2 1 1 0 0"], "different types"),
    ],
)
def test_pickups_that_cannot_be_reproduced_warn(
    set_test_backend, tmp_path, lines, reason
):
    with pytest.warns(UserWarning, match=reason):
        optic = _load(
            tmp_path,
            ["STOP", "TYPE EVENASPH", "CURV 0.02", "DISZ 5", "GLAS N-BK7"],
            ["CURV -0.02", *lines, "DISZ 50"],
        )
    assert len(optic.pickups) == 0


def test_thickness_pickup_in_a_tilted_system_warns(set_test_backend, tmp_path):
    with pytest.warns(UserWarning, match="tilts and decenters"):
        optic = _load(
            tmp_path,
            ["STOP", "CURV 0.02", "DISZ 5", "GLAS N-BK7"],
            ["TYPE COORDBRK", "CURV 0", "PARM 3 5", "DISZ 0"],
            ["CURV -0.02", "PKUP 1 1 0", "DISZ 5", "PZUP 1 1 0 0"],
        )
    # The conic pickup is kept, with the surface numbered as in the optic.
    pickup = optic.pickups.pickups[0]
    assert (pickup.attr_type, pickup.target_surface_idx) == ("conic", 2)


def test_pickup_between_coordinate_breaks_warns(set_test_backend, tmp_path):
    with pytest.warns(UserWarning, match="both surfaces are coordinate breaks"):
        optic = _load(
            tmp_path,
            ["STOP", "CURV 0", "DISZ 10"],
            ["TYPE COORDBRK", "CURV 0", "PARM 3 45", "DISZ 0"],
            ["CURV 0", "GLAS MIRROR", "DISZ 0"],
            ["TYPE COORDBRK", "CURV 0", "PARM 3 45", "PPAR 3 2 1 0 0", "DISZ -10"],
        )
    assert len(optic.pickups) == 0


def test_radius_pickup_with_zero_scale_is_flat(set_test_backend, tmp_path):
    optic = _load(
        tmp_path,
        ["STOP", "CURV 0.02", "DISZ 5", "GLAS N-BK7"],
        ['CURV 0 4 1 0 0 ""', "DISZ 50"],
    )
    assert len(optic.pickups) == 0
    assert be.isinf(optic.surfaces[2].geometry.radius)


def test_conic_pickup_between_toroids(set_test_backend, tmp_path):
    toroid = ["TYPE TOROIDAL", "PARM 1 50"]
    optic = _load(
        tmp_path,
        ["STOP", *toroid, "CURV 0.02", "CONI -1", "DISZ 5", "GLAS N-BK7"],
        [*toroid, "CURV -0.02", "CONI 0", "PKUP 1 2 0", "DISZ 50"],
    )
    optic.surfaces[1].geometry.k_yz = be.array(-0.5)
    optic.updater.update()
    assert_allclose(_value(optic.surfaces[2].geometry.k_yz), -1.0)


def test_pickup_from_a_coordinate_break_warns(set_test_backend, tmp_path):
    with pytest.warns(UserWarning, match="a coordinate break becomes"):
        optic = _load(
            tmp_path,
            ["STOP", "CURV 0.02", "DISZ 5", "GLAS N-BK7"],
            ["TYPE COORDBRK", "CURV 0", "PARM 3 5", "DISZ 0"],
            ["CURV -0.02", "DISZ 50", "PZUP 2 1 0 0"],
        )
    assert len(optic.pickups) == 0


@pytest.mark.parametrize(
    ("source", "target", "reason"),
    [
        (
            ["TYPE TOROIDAL", "PARM 1 50"],
            ["CONI 0", "PKUP 1 1 0"],
            "conic of a toroidal surface separately",
        ),
        (
            ["TYPE EVENASPH"],
            ["TYPE EVENASPH", "PPAR 9 1 1 0 0"],
            "no matching value",
        ),
        (
            ["TYPE TOROIDAL", "PARM 1 50"],
            ["TYPE TOROIDAL", "PARM 1 60", "PPAR 1 1 1 10 0"],
            "an offset cannot be reproduced",
        ),
    ],
)
def test_pickups_of_surface_values_that_cannot_be_reproduced_warn(
    set_test_backend, tmp_path, source, target, reason
):
    with pytest.warns(UserWarning, match=reason):
        optic = _load(
            tmp_path,
            ["STOP", *source, "CURV 0.02", "DISZ 5", "GLAS N-BK7"],
            [*target, "CURV -0.02", "DISZ 50"],
        )
    assert len(optic.pickups) == 0


def test_radius_of_rotation_pickup_with_zero_scale_is_kept_fixed(
    set_test_backend, tmp_path
):
    optic = _load(
        tmp_path,
        ["STOP", "TYPE TOROIDAL", "PARM 1 50", "CURV 0.02", "DISZ 5", "GLAS N-BK7"],
        ["TYPE TOROIDAL", "PARM 1 0", "PPAR 1 1 0 0 0", "CURV -0.02", "DISZ 50"],
    )
    assert len(optic.pickups) == 0
    assert be.isinf(optic.surfaces[2].geometry.R_rot)
