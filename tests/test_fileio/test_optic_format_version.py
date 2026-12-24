"""Tests for the format version of saved lenses, and for the frozen files.

NEVER REGENERATE THE FILES IN ``optiland_files``, and never change the expected
values below to make a test pass. The files stand for the lenses that users have
saved. If one stops loading or gives other values, the change broke old files:
fix the change, or raise the major format version and add a migration.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import optiland.backend as be
from optiland.fileio import load_optiland_file
from optiland.optic import Optic
from optiland.samples.simple import CementedAchromat
from tests.utils import assert_allclose

FROZEN_FILES = Path(__file__).parent / "optiland_files"

# For each file: the EFL, then x, y, z, L, M, N, opd and intensity at the image
# of the ray with field (0, 1) and pupil (0.3, 0.6) at 0.5876 um.
FROZEN_LENSES = {
    "v1_0/doublet.json": (
        99.13472224783462,
        (
            -0.005958383703805303,
            5.164799745668687,
            103.5,
            -0.030388750287999207,
            -0.009408418955668255,
            0.9994938746729205,
            128.12947867155583,
            0.9978406118134091,
        ),
    ),
    "v1_0/freeform.json": (
        60.36510084825284,
        (
            0.05287582193343687,
            5.13389814800041,
            60.0,
            -0.03058592627242258,
            0.024772425870313655,
            0.9992251137909609,
            74.53635724334798,
            0.9990140422610386,
        ),
    ),
    "v1_0/coated.json": (
        51.40141684306593,
        (
            -0.018902563332776623,
            3.5561812907677863,
            54.901105695237604,
            -0.044026356051205175,
            -0.020439674106789374,
            0.9988212551278943,
            73.20075942818278,
            0.8540785161800527,
        ),
    ),
}


@pytest.mark.parametrize("name", FROZEN_LENSES)
def test_frozen_file_gives_same_lens(set_test_backend, name: str) -> None:
    efl, expected_ray = FROZEN_LENSES[name]
    lens = load_optiland_file(FROZEN_FILES / name)

    assert_allclose(lens.paraxial.f2(), efl)
    rays = lens.trace_generic(Hx=0.0, Hy=1.0, Px=0.3, Py=0.6, wavelength=0.5876)
    for attribute, expected in zip(
        ("x", "y", "z", "L", "M", "N", "opd", "i"), expected_ray, strict=True
    ):
        assert_allclose(getattr(rays, attribute), expected)


def test_frozen_pickup_and_solve_still_act(set_test_backend) -> None:
    lens = load_optiland_file(FROZEN_FILES / "v1_0/coated.json")
    lens.updater.set_radius(80.0, 1)
    lens.updater.update()

    assert_allclose(lens.surfaces[2].geometry.radius, -80.0)
    marginal_height, _ = lens.paraxial.marginal_ray()
    assert_allclose(marginal_height[-1], 0.0)
    assert float(be.to_numpy(lens.surfaces[3].geometry.cs.z).item()) > 55.0


@pytest.mark.parametrize("version", [None, 1, 1.0, 1.7])
def test_supported_version_loads(set_test_backend, version: float | None) -> None:
    lens = CementedAchromat()
    data = lens.to_dict()
    assert data.pop("version") == 1.0
    if version is not None:
        data["version"] = version

    assert_allclose(Optic.from_dict(data).paraxial.f2(), lens.paraxial.f2())


@pytest.mark.parametrize("version", [2, 2.0, 3.1, float("inf")])
def test_newer_major_version_raises(version: float) -> None:
    # Only the version is given: it must be checked before any other entry.
    with pytest.raises(ValueError, match="Upgrade Optiland") as error:
        Optic.from_dict({"version": version})
    assert f"has format version {version}," in str(error.value)
    assert "supports format version 1.0" in str(error.value)


@pytest.mark.parametrize("version", ["1.0", "two", None, True, [1, 0], float("nan")])
def test_version_that_is_not_a_number_raises(version: object) -> None:
    with pytest.raises(ValueError, match="must be a number"):
        Optic.from_dict({"version": version})
