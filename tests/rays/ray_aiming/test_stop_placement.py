"""Robust aiming at stops that are tilted, decentered or in unusual places.

The pupil is a circle on the stop, in the local frame of the stop. The aperture is
the stop size in all tests, so the stop radius is known without any pupil.
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.rays.ray_aiming.robust import RobustRayAimer

from tests.utils import assert_allclose
from tests.rays.ray_aiming.aiming_checks import fold_ratio, reachable, stop_miss, tma_with_stop_on_m3

RADIUS = 2.0
FIELDS = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (-0.6, 0.8)]


def _finish(optic: Optic) -> Optic:
    optic.set_aperture("float_by_stop_size", 2 * RADIUS)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=5.0)
    optic.wavelengths.add(value=0.55, is_primary=True)
    return optic


def _lens(**stop) -> Optic:
    """Two lenses with a stop between them, which can be tilted or decentered."""
    glass = IdealMaterial(n=1.6)
    optic = Optic()
    optic.surfaces.add(index=0, z=-np.inf)
    optic.surfaces.add(index=1, z=0.0, radius=40.0, material=glass)
    optic.surfaces.add(index=2, z=4.0, radius=-80.0)
    optic.surfaces.add(index=3, z=14.0, is_stop=True, **stop)
    optic.surfaces.add(index=4, z=24.0, radius=60.0, material=glass)
    optic.surfaces.add(index=5, z=28.0, radius=-60.0)
    optic.surfaces.add(index=6, z=50.0)
    return _finish(optic)


def _stop_on_first_surface() -> Optic:
    optic = Optic()
    optic.surfaces.add(index=0, z=-np.inf)
    optic.surfaces.add(index=1, z=0.0, rx=0.4, is_stop=True)
    optic.surfaces.add(index=2, z=10.0, radius=40.0, material=IdealMaterial(n=1.6))
    optic.surfaces.add(index=3, z=14.0, radius=-80.0)
    optic.surfaces.add(index=4, z=50.0)
    return _finish(optic)


def _stop_before_image() -> Optic:
    optic = Optic()
    optic.surfaces.add(index=0, z=-np.inf)
    optic.surfaces.add(index=1, z=0.0, radius=40.0, material=IdealMaterial(n=1.6))
    optic.surfaces.add(index=2, z=4.0, radius=-80.0)
    optic.surfaces.add(index=3, z=25.0, y=0.5, rx=0.2, is_stop=True)
    optic.surfaces.add(index=4, z=45.0)
    return _finish(optic)


def _stop_on_oblique_mirror() -> Optic:
    """A lens, and the stop on a concave mirror that folds the beam by 90 degrees."""
    optic = Optic()
    optic.surfaces.add(index=0, z=-np.inf)
    optic.surfaces.add(index=1, z=0.0, radius=80.0, material=IdealMaterial(n=1.6))
    optic.surfaces.add(index=2, z=4.0, radius=-160.0)
    optic.surfaces.add(
        index=3, z=24.0, rx=np.pi / 4, radius=-200.0, material="mirror", is_stop=True
    )
    optic.surfaces.add(index=4, y=30.0, z=24.0, rx=-np.pi / 2)
    return _finish(optic)


def _tma() -> Optic:
    optic = tma_with_stop_on_m3()
    optic.set_aperture("float_by_stop_size", 2 * RADIUS)
    return optic


def _aim(optic: Optic, field: tuple, px: np.ndarray, py: np.ndarray) -> tuple:
    wavelength = optic.primary_wavelength
    pupil = (be.array(px), be.array(py))
    return RobustRayAimer(optic).aim_rays(field, wavelength, pupil)


def _pupil() -> tuple[np.ndarray, np.ndarray]:
    """The center, a ring at half the radius and one just inside the edge."""
    angle = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    radius = np.repeat([0.5, 0.99], len(angle))
    px = np.append(0.0, radius * np.cos(np.tile(angle, 2)))
    py = np.append(0.0, radius * np.sin(np.tile(angle, 2)))
    return px, py


@pytest.mark.filterwarnings("ignore::optiland.paraxial_path.ParaxialDomainWarning")
@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: _lens(x=1.0, y=-1.5), id="decentered"),
        pytest.param(lambda: _lens(rx=np.deg2rad(30.0)), id="tilted_30"),
        pytest.param(lambda: _lens(rx=np.deg2rad(45.0)), id="tilted_45"),
        pytest.param(lambda: _lens(x=0.5, rx=0.3, ry=-0.4), id="tilted_decentered"),
        pytest.param(_stop_on_first_surface, id="first_surface"),
        pytest.param(_stop_before_image, id="before_image"),
        pytest.param(_stop_on_oblique_mirror, id="oblique_mirror"),
        pytest.param(_tma, id="tma_m3"),
    ],
)
def test_rays_fill_the_circle_on_the_stop(set_test_backend, build, field):
    optic = build()
    wavelength = optic.primary_wavelength
    px, py = _pupil()
    launch = _aim(optic, field, px, py)
    targets = (RADIUS * px, RADIUS * py)
    miss = stop_miss(optic, launch, wavelength, targets)
    lost = np.isnan(miss)
    chief = tuple(v[:1] for v in launch)

    assert not lost[0]
    assert np.all(miss[~lost] < 1e-6)
    assert np.all(fold_ratio(optic, launch, chief, wavelength)[~lost] > 0.0)
    if lost.any():
        assert not reachable(optic, chief, wavelength, targets, RADIUS)[lost].any()


@pytest.mark.filterwarnings("ignore::optiland.paraxial_path.ParaxialDomainWarning")
def test_shift_of_the_group_behind_a_fold_shifts_the_beam(set_test_backend):
    """A lens and its stop move together, so the beam on the lens stays the same."""

    def build(shift: float) -> Optic:
        optic = Optic()
        optic.surfaces.add(index=0, z=-np.inf)
        optic.surfaces.add(index=1, z=0.0)
        optic.surfaces.add(index=2, z=24.0, rx=np.pi / 4, material="mirror")
        group = {"z": 24.0 + shift, "rx": -np.pi / 2}
        glass = IdealMaterial(n=1.5)
        optic.surfaces.add(index=3, y=20.0, radius=50.0, material=glass, **group)
        optic.surfaces.add(index=4, y=24.0, radius=-50.0, **group)
        optic.surfaces.add(index=5, y=34.0, is_stop=True, **group)
        optic.surfaces.add(index=6, y=66.0, z=24.0, rx=-np.pi / 2)
        return _finish(optic)

    px, py = _pupil()
    centered = _aim(build(0.0), (0.0, 0.0), px, py)
    shifted = _aim(build(2.0), (0.0, 0.0), px, py)
    # The fold turns a shift along z into the same shift of the beam along y.
    assert_allclose(shifted[0], centered[0], atol=1e-7)
    assert_allclose(shifted[1], centered[1] + 2.0, atol=1e-7)
    assert_allclose(shifted[5], centered[5], atol=1e-12)
