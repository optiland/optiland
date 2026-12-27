"""Tests of the polynomial pupil maps and their store."""

from __future__ import annotations

import numpy as np
import pytest

from optiland.distribution import create_distribution
from optiland.rays.ray_aiming._pupil_poly import (
    PUPIL_MAP,
    PupilMapStore,
    evaluate_maps,
    fit_coefficients,
    linear_coefficients,
    pupil_basis,
)
from optiland.samples.objectives import CookeTriplet


def _points(rings=3):
    points = create_distribution("hexapolar")
    points.generate_points(rings)
    return np.stack([points.x, points.y])


def _polynomial(point, degree):
    """Two functions of a total degree and their derivatives."""
    x, y = point
    n = degree
    value = np.stack([0.3 * x**n - x * y ** (n - 1) + 0.2 * y, y**n + 0.5 * x + 0.1])
    slope = np.array(
        [
            [0.3 * n * x ** (n - 1) - y ** (n - 1), 0.5 + 0 * x],
            [0.2 - (n - 1) * x * y ** max(n - 2, 0), n * y ** (n - 1)],
        ]
    )
    return value, slope.swapaxes(0, 1)


def _map(coefficients, radius=1.0):
    maps = np.zeros(len(coefficients), dtype=PUPIL_MAP)
    maps["coefficients"], maps["radius"] = coefficients, radius
    return maps


def test_terms_are_orthogonal_on_the_unit_disk():
    # Gauss points along the radius and equal angles integrate degree 10 exactly.
    nodes, weights = np.polynomial.legendre.leggauss(8)
    radius, angle = (nodes + 1) / 2, np.arange(16) * np.pi / 8
    point = np.stack([np.outer(radius, f(angle)).ravel() for f in (np.cos, np.sin)])
    weight = np.repeat(weights / 2 * radius, 16) * np.pi / 8
    value, _ = pupil_basis(point)
    gram = (value * weight) @ value.T
    np.testing.assert_allclose(gram, np.pi * np.eye(21), atol=1e-12)


@pytest.mark.parametrize("degree, lost, order", [(5, 5, 5), (3, 6, 3), (3, 22, 3)])
def test_fit_is_exact_for_its_own_degree(degree, lost, order):
    """Missing calibration rays lower the order. The rest of the fit stays exact."""
    point = _points()
    offset = np.stack([_polynomial(point, degree)[0]] * 2)
    offset[1, :, -lost:] = np.nan
    coefficients, orders = fit_coefficients(point, offset, np.zeros((2, 2, 21)))
    assert orders.tolist() == [5, order]
    radius, test_point = 2.5, 0.9 * _points(5)
    group = np.arange(test_point.shape[1]) % 2
    value, slope = evaluate_maps(_map(coefficients, radius), group, radius * test_point)
    expected, expected_slope = _polynomial(test_point, degree)
    np.testing.assert_allclose(value, expected, atol=1e-12)
    np.testing.assert_allclose(slope * radius, expected_slope, atol=1e-11)


def test_too_few_rays_keep_the_linear_map():
    matrix = np.array([[2.0, 0.3], [-0.1, 1.5]])
    linear = linear_coefficients(matrix[..., None])
    offset = np.full((1, 2, 37), np.nan)
    offset[..., :14] = 7.0
    coefficients, order = fit_coefficients(_points(), offset, linear)
    assert order.tolist() == [1]
    point = _points()
    value, slope = evaluate_maps(_map(coefficients), np.zeros(37, dtype=int), point)
    np.testing.assert_allclose(value, matrix @ point, atol=1e-15)
    np.testing.assert_allclose(slope, np.repeat(matrix[..., None], 37, axis=2))


def test_large_bundle_equals_small_ones():
    """A bundle is evaluated in parts. No ray may depend on where the cuts are."""
    rng = np.random.default_rng(0)
    maps = _map(rng.normal(size=(3, 2, 21)))
    point, group = rng.uniform(-0.7, 0.7, (2, 20000)), rng.integers(0, 3, 20000)
    offset, slope = evaluate_maps(maps, group, point)
    some = slice(8000, 8400)
    part = evaluate_maps(maps, group[some], point[:, some])
    np.testing.assert_allclose(offset[:, some], part[0], rtol=1e-13)
    np.testing.assert_allclose(slope[..., some], part[1], rtol=1e-12)


def _stored(fields, wavelength=0.55):
    maps = np.zeros(len(fields), dtype=PUPIL_MAP)
    maps["field"] = [(0.0, Hy, wavelength) for Hy in fields]
    maps["chief_offset"][:, 0] = fields
    return maps


def test_store_finds_fresh_stale_and_nearest_maps():
    optic, store = CookeTriplet(), PupilMapStore()
    request = np.array([[0.0, 0.5, 0.55], [0.0, 0.52, 0.55], [0.0, 0.5, 0.6]])
    store.sync(optic)
    maps, fresh = store.find(request)
    assert np.isnan(maps["chief_offset"]).all() and not fresh.any()

    store.put(_stored([0.0, 0.5, 1.0]))
    maps, fresh = store.find(request)
    assert maps["chief_offset"][:, 0].tolist() == [0.5, 0.5, 0.5]
    assert fresh.tolist() == [True, False, False]

    # The same field at another wavelength is nearer than another field.
    store.put(_stored([0.52], wavelength=0.6))
    maps, _ = store.find(np.array([[0.0, 0.52, 0.55]]))
    assert maps["chief_offset"][0, 0] == 0.52

    optic.updater.set_radius(25.0, 1)
    store.sync(optic)
    maps, fresh = store.find(request)
    assert maps["chief_offset"][0, 0] == 0.5 and not fresh.any()


def test_store_drops_the_least_recently_used_maps():
    optic, store = CookeTriplet(), PupilMapStore(capacity=3)
    for field in (0.1, 0.2, 0.3):
        store.sync(optic)
        store.put(_stored([field]))
    store.sync(optic)
    store.find(np.array([[0.0, 0.1, 0.55]]))
    store.sync(optic)
    store.put(_stored([0.4]))
    assert len(store) == 3
    wanted = np.array([[0.0, field, 0.55] for field in (0.1, 0.2, 0.3, 0.4)])
    _, fresh = store.find(wanted)
    assert fresh.tolist() == [True, False, True, True]
