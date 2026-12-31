"""s and p of a coating refer to the plane of incidence, also for unbent rays."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.coatings import (
    FresnelCoating,
    PolarizerCoating,
    RetarderCoating,
    ThinFilmCoating,
)
from optiland.materials import IdealMaterial
from optiland.rays import PolarizedRays

from .utils import assert_allclose

WAVELENGTH, AOI = 0.55, np.radians(45.0)
N_GLASS, N_FILM, D_FILM = 1.5, 2.3, 0.060
AZIMUTHS = [0.0, 30.0, 45.0, 90.0, 200.0]


def _directions(azimuth_deg, aoi=AOI):
    """Ray direction and the unit s and p vectors about the normal +z."""
    b = np.radians(azimuth_deg)
    k = np.array([np.sin(aoi) * np.cos(b), np.sin(aoi) * np.sin(b), np.cos(aoi)])
    s = np.array([np.sin(b), -np.cos(b), 0.0])
    return k, s, np.cross(k, s)


def _transmit(coating, k, n_after):
    """Transmit one ray along ``k`` through the coating on the plane z = 0."""
    zero, one = be.zeros(1), be.ones(1)
    rays = PolarizedRays(zero, zero, zero, *(be.array([v]) for v in k), one, one * 0.55)
    rays.refract(zero, zero, one, one * N_GLASS, one * n_after)
    return coating.transmit(rays, zero, zero, one)


def _power(rays, field):
    out = be.to_numpy(rays.get_output_field(be.to_complex(be.array(field[None]))))
    return np.sum(np.abs(out) ** 2)


def _airy_transmittance(pol):
    """One film between two equal media."""
    c0 = np.cos(AOI)
    c1 = np.sqrt(1 - (N_GLASS * np.sin(AOI) / N_FILM) ** 2)
    if pol == "s":
        y0, y1 = N_GLASS * c0, N_FILM * c1
    else:
        y0, y1 = N_GLASS / c0, N_FILM / c1
    r = (y0 - y1) / (y0 + y1)
    delta = 2 * np.pi * N_FILM * D_FILM * c1 / WAVELENGTH
    return 1 / (1 + 4 * r**2 / (1 - r**2) ** 2 * np.sin(delta) ** 2)


@pytest.mark.parametrize("n_after", [N_GLASS, N_GLASS + 1e-12, N_GLASS + 1e-6])
@pytest.mark.parametrize("azimuth", AZIMUTHS)
def test_buried_film_transmits_s_and_p_by_the_plane_of_incidence(
    set_test_backend, azimuth, n_after
):
    """Turning the plane of incidence about the normal changes nothing, whether
    the ray is not bent at all or by an amount near or above the round-off."""
    coating = ThinFilmCoating(
        IdealMaterial(N_GLASS),
        IdealMaterial(n_after),
        [(IdealMaterial(N_FILM), D_FILM * 1000, "H")],
    )
    k, s, p = _directions(azimuth)
    rays = _transmit(coating, k, n_after)
    assert_allclose(_power(rays, s), _airy_transmittance("s"))
    assert_allclose(_power(rays, p), _airy_transmittance("p"))


def test_absorbing_medium_of_equal_index(set_test_backend):
    """An extinction coefficient alone does not bend the ray but splits s and p."""
    n_after = N_GLASS + 2.0j
    k, s, p = _directions(0.0)
    coating = FresnelCoating(
        IdealMaterial(N_GLASS), IdealMaterial(n_after.real, n_after.imag)
    )
    rays = _transmit(coating, k, N_GLASS)
    ci = np.cos(AOI)
    ct = np.sqrt(1 - (N_GLASS * np.sin(AOI) / n_after) ** 2)
    r_s = (N_GLASS * ci - n_after * ct) / (N_GLASS * ci + n_after * ct)
    r_p = (n_after * ci - N_GLASS * ct) / (n_after * ci + N_GLASS * ct)
    assert_allclose(_power(rays, s), 1 - abs(r_s) ** 2)
    assert_allclose(_power(rays, p), 1 - abs(r_p) ** 2)


@pytest.mark.parametrize("azimuth", AZIMUTHS)
def test_axis_elements_do_not_depend_on_the_plane_of_incidence(
    set_test_backend, azimuth
):
    """A polarizer and a retarder act along their own axis for unbent rays."""
    k, _, _ = _directions(azimuth, aoi=np.radians(20.0))
    axis = np.array([1.0, 0.0, 0.0])
    along = axis - (axis @ k) * k
    along /= np.linalg.norm(along)
    across = np.cross(k, along)

    polarized = _transmit(PolarizerCoating(axis), k, N_GLASS)
    assert_allclose(_power(polarized, along), 1.0)
    assert_allclose(_power(polarized, across), 0.0, atol=1e-6)

    retarded = _transmit(RetarderCoating(np.pi / 2, axis), k, N_GLASS)
    diagonal = (along + across) / np.sqrt(2)
    field = be.to_complex(be.array(diagonal[None]))
    out = be.to_numpy(retarded.get_output_field(field))[0]
    phase = np.angle(np.vdot(out @ along, out @ across))
    assert_allclose(phase, np.pi / 2, atol=1e-6)


def test_polarizer_on_a_tilted_dummy_surface(set_test_backend):
    """Round-off in the direction of an unbent ray must not turn the basis."""
    count = 50
    axis = np.array([1.0, 0.0, 0.0])
    b = np.linspace(0.1, 6.0, count)
    k = np.stack([0.3 * np.cos(b), 0.3 * np.sin(b), np.full(count, 0.91**0.5)], 1)
    n = np.stack([0.2 * np.sin(3 * b), 0.2 * np.cos(2 * b), np.ones(count)], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    along = axis - (k @ axis)[:, None] * k
    along /= np.linalg.norm(along, axis=1, keepdims=True)

    zero, one = be.zeros(count), be.ones(count)
    rays = PolarizedRays(zero, zero, zero, *(be.array(c) for c in k.T), one, one)
    normal = [be.array(c) for c in n.T]
    rays.refract(*normal, one * N_GLASS, one * N_GLASS)
    PolarizerCoating(axis).transmit(rays, *normal)
    for field, expected in ((along, 1.0), (np.cross(k, along), 0.0)):
        out = rays.get_output_field(be.to_complex(be.array(field)))
        power = np.sum(np.abs(be.to_numpy(out)) ** 2, axis=1)
        assert_allclose(power, np.full(count, expected), atol=1e-5)


def test_normal_incidence_keeps_the_film_amplitudes_equal(set_test_backend):
    coating = ThinFilmCoating(
        IdealMaterial(N_GLASS),
        IdealMaterial(N_GLASS),
        [(IdealMaterial(N_FILM), D_FILM * 1000, "H")],
    )
    rays = _transmit(coating, np.array([0.0, 0.0, 1.0]), N_GLASS)
    r = (N_GLASS - N_FILM) / (N_GLASS + N_FILM)
    delta = 2 * np.pi * N_FILM * D_FILM / WAVELENGTH
    expected = 1 / (1 + 4 * r**2 / (1 - r**2) ** 2 * np.sin(delta) ** 2)
    for field in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]):
        assert_allclose(_power(rays, np.array(field)), expected)
