"""The stop radius of ``"robust"``: the marginal ray, or the last regular ray."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import optiland.backend as be
from optiland.distribution import create_distribution
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.rays.ray_aiming import create_ray_aimer
from optiland.rays.ray_aiming.initialization import get_stop_radius_strategy
from optiland.samples.microscopes import Objective60x
from optiland.samples.objectives import (
    CookeTriplet,
    DoubleGauss,
    PetzvalLens,
    WideAngle100FOV,
)
from optiland.samples.telescopes import HubbleTelescope
from tests.rays.ray_aiming.aiming_checks import (
    high_na_singlet,
    random_retrofocus_lenses,
    reachable,
    stop_miss,
    trace_to_stop,
)
from tests.utils import assert_allclose, assert_bits_equal

WARNING = "The aperture asks for more than the lens passes on axis"


def _radius(optic, mode="robust"):
    return get_stop_radius_strategy(optic, mode).calculate_stop_radius()


def _caught(call) -> tuple:
    """The result of a call and the texts of its warnings about the stop radius."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    texts = [str(entry.message) for entry in caught]
    own = (WARNING, "RealReferenceStrategy failed")
    return result, [text for text in texts if text.startswith(own)]


def _axial_heights(optic, sines) -> np.ndarray:
    """Heights on the stop of rays from the axial object point."""
    zeros = np.zeros_like(sines)
    z = zeros + float(be.to_numpy(optic.object_surface.geometry.cs.z))
    launch = (zeros, zeros, z, zeros, sines, np.sqrt(1 - sines**2))
    return trace_to_stop(optic, launch, optic.primary_wavelength)[1]


def _ball_before_stop(diameter: float) -> Optic:
    """A sphere of radius 10 with the index of air: rays outside it are lost."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(
        index=1, radius=10.0, thickness=30.0, material=IdealMaterial(n=1.0)
    )
    optic.surfaces.add(index=2, thickness=10.0, is_stop=True)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", diameter)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(value=0.55, is_primary=True)
    return optic


@pytest.mark.parametrize(
    ("na", "expected", "percent"),
    [(0.5, 4.93878, None), (0.7, 6.85378, None), (0.75, 6.9193, 92), (0.8, 6.9193, 79)],
)
def test_radius_of_a_high_na_singlet(set_test_backend, na, expected, percent):
    radius, texts = _caught(lambda: _radius(high_na_singlet(na)))
    assert_allclose(radius, expected, rtol=1e-5)
    if percent is None:
        assert texts == []
        assert_bits_equal(radius, _radius(high_na_singlet(na), "iterative"))
    else:
        (text,) = texts
        assert text.startswith(WARNING)
        assert "land closer to the stop center again" in text
        assert "is set to 6.919 mm" in text
        found = float(text.split("rays beyond ")[1].split("%")[0])
        assert abs(found - percent) < 1


@pytest.mark.parametrize("na", [0.75, 0.8])
def test_radius_is_the_greatest_regular_height(set_test_backend, na):
    """A dense fan, traced surface by surface, gives the same radius."""
    optic = high_na_singlet(na)
    height = _axial_heights(optic, np.linspace(0.0, na, 20001))
    end = np.flatnonzero(~(np.diff(height) > 0))[0]
    radius, _ = _caught(lambda: _radius(optic))
    assert_allclose(radius, height[end], rtol=1e-5)
    assert radius <= height[end] * (1 + 1e-9)


def test_radius_where_rays_miss_a_surface(set_test_backend):
    """The rays run parallel to the axis, and the last one grazes the ball."""
    radius, texts = _caught(lambda: _radius(_ball_before_stop(30.0)))
    resolution = 15.0 * (2 / 32) / 32
    assert 10.0 - resolution <= radius <= 10.0
    assert len(texts) == 1
    assert "of the requested pupil do not reach the stop" in texts[0]


@pytest.mark.parametrize(
    "build",
    [
        CookeTriplet,
        DoubleGauss,
        PetzvalLens,
        WideAngle100FOV,
        Objective60x,
        HubbleTelescope,
        lambda: next(random_retrofocus_lenses(1)),
        lambda: _ball_before_stop(19.0),
    ],
)
def test_regular_lens_keeps_the_marginal_ray(set_test_backend, build):
    """The same bits as the height of the one marginal ray, also when repeated."""
    optic = build()
    expected = _radius(optic, "iterative")
    for _ in range(2):
        radius, texts = _caught(lambda: _radius(optic))
        assert_bits_equal(radius, expected)
        assert texts == []


def test_iterative_keeps_its_rule(set_test_backend):
    """It takes the marginal ray from behind the fold, or the paraxial height."""
    optic = high_na_singlet(0.75)
    radius, texts = _caught(lambda: _radius(optic, "iterative"))
    assert_allclose(radius, _axial_heights(optic, np.array([0.75])), rtol=1e-9)
    assert texts == []

    optic = high_na_singlet(0.8)
    radius, (text,) = _caught(lambda: _radius(optic, "iterative"))
    assert_allclose(radius, _radius(optic, "paraxial"), rtol=1e-12)
    assert "Falling back to ParaxialReferenceStrategy" in text


def test_a_change_of_the_lens_is_noticed(set_test_backend):
    """The regular pupil of the lens before the change is not used again."""
    optic = high_na_singlet(0.7)
    _radius(optic)
    optic.updater.set_radius(-7.0, 2)
    changed, texts = _caught(lambda: _radius(optic))
    assert len(texts) == 1

    fresh = high_na_singlet(0.7)
    fresh.updater.set_radius(-7.0, 2)
    assert_bits_equal(changed, _caught(lambda: _radius(fresh))[0])


def test_warning_comes_once_per_aperture_setting(set_test_backend):
    optic = high_na_singlet(0.8)
    assert len(_caught(lambda: _radius(optic))[1]) == 1
    assert _caught(lambda: _radius(optic))[1] == []
    # As in a step of an optimizer
    optic.updater.set_radius(-8.01, 2)
    assert _caught(lambda: _radius(optic))[1] == []
    optic.set_aperture("objectNA", 0.75)
    assert len(_caught(lambda: _radius(optic))[1]) == 1


def test_high_na_loses_only_rays_that_no_ray_can_replace(set_test_backend):
    optic = high_na_singlet(0.8)
    points = create_distribution("hexapolar")
    points.generate_points(6)
    Px, Py = be.to_numpy(points.x), be.to_numpy(points.y)
    wavelength = optic.primary_wavelength
    radius = float(_caught(lambda: _radius(optic))[0])
    targets = (Px * radius, Py * radius)
    for field, share in (((0.0, 0.0), 0.0), ((0.0, 1.0), 0.2)):
        launch = create_ray_aimer("robust", optic).aim_rays(
            field, wavelength, (points.x, points.y)
        )
        miss = stop_miss(optic, launch, wavelength, targets)
        lost = np.isnan(miss)
        assert miss[~lost].max() < 2e-6
        assert lost.mean() <= share
        chief = [be.to_numpy(v)[:1] for v in launch]
        can_reach = reachable(optic, chief, wavelength, targets, radius)
        assert not (lost & can_reach).any()


@pytest.mark.parametrize("na", [0.7, 0.8])
def test_gradient(na):
    """Radius and traced rays against central differences of the lens radius."""
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    be.grad_mode.enable()
    try:

        def evaluate(curvature_radius):
            optic = high_na_singlet(na)
            optic.updater.set_radius(curvature_radius, 2)
            optic.ray_tracer.set_aiming("robust")
            stop_radius = _radius(optic)
            zeros = be.zeros(3)
            rays = optic.trace_generic(
                zeros, zeros + 1.0, zeros + 0.2, be.array([-0.6, 0.1, 0.5]), 0.55
            )
            return torch.cat([stop_radius.reshape(1), rays.y, rays.M, rays.opd])

        def lens_radius(value):
            return torch.tensor(value, dtype=torch.float64, requires_grad=True)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            start = lens_radius(-8.0)
            values = evaluate(start)
            gradient = [
                torch.autograd.grad(value, start, retain_graph=True)[0].item()
                for value in values
            ]
            step = 1e-5
            plus = evaluate(lens_radius(-8.0 + step))
            minus = evaluate(lens_radius(-8.0 - step))
        expected = be.to_numpy(plus - minus) / (2 * step)
        assert np.isfinite(gradient).all()
        assert (np.abs(expected) > 1e-3).all()
        assert_allclose(np.array(gradient), expected, rtol=2e-4, atol=0)
    finally:
        be.grad_mode.disable()
        be.set_backend("numpy")
