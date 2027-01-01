from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.rays.ray_aiming.initialization import (
    FloatByStopStrategy,
    ParaxialReferenceStrategy,
    RealReferenceStrategy,
    get_stop_radius_strategy,
)
from optiland.samples.miscellaneous import NavarroWideAngleEye
from optiland.samples.objectives import CookeTriplet

from .utils import assert_allclose


def test_float_by_stop_strategy(set_test_backend):
    optic = Optic()
    optic.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    optic.surfaces.add(index=1, radius=np.inf, thickness=10, is_stop=True)
    optic.surfaces.add(index=2)

    # An explicit aperture on the stop does not set the radius
    from optiland.physical_apertures.radial import RadialAperture

    optic.surfaces[1].aperture = RadialAperture(2.5)
    optic.set_aperture("float_by_stop_size", 1.0)

    strategy = FloatByStopStrategy(optic)
    r = strategy.calculate_stop_radius()
    assert r == 0.5

    # Factory check
    s = get_stop_radius_strategy(optic, "paraxial")
    assert isinstance(s, FloatByStopStrategy)


def test_paraxial_reference_strategy(set_test_backend):
    # Create an aberrated lens where paraxial approximation differs
    optic = Optic()
    optic.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    optic.surfaces.add(index=1, radius=-10.0, thickness=5.0, material="N-BK7")
    optic.surfaces.add(index=2, radius=np.inf, thickness=20.0)
    # Stop
    optic.surfaces.add(index=3, radius=np.inf, thickness=10.0, is_stop=True)
    optic.surfaces.add(index=4)

    optic.set_aperture("EPD", 10.0)
    optic.wavelengths.add(0.55)

    strategy = ParaxialReferenceStrategy(optic)
    r_par = strategy.calculate_stop_radius()
    # Rays diverge after S1, so stop radius > EPD/2 (5.0)
    assert r_par > 5.0


def test_real_reference_strategy_vs_paraxial_simple(set_test_backend):
    # Use a single spherical surface to demonstrate Spherical Aberration
    # causing Real != Paraxial
    optic = Optic()
    # Pfx lens: R=20, n=1.5
    optic.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    optic.surfaces.add(index=1, radius=20.0, thickness=20.0, material="N-BK7")
    optic.surfaces.add(index=2, radius=np.inf, thickness=10.0, is_stop=True)

    optic.set_aperture("EPD", 36.0)  # High NA to ensure aberration
    optic.wavelengths.add(1.0)

    strat_real = RealReferenceStrategy(optic)
    r_real = strat_real.calculate_stop_radius()

    strat_par = ParaxialReferenceStrategy(optic)
    r_par = strat_par.calculate_stop_radius()

    # With large aperture, spherical aberration is significant.
    # We expect some difference. If fallback happened, diff is exactly 0.
    assert r_real != r_par

    # Factory check
    s = get_stop_radius_strategy(optic, "robust")
    assert isinstance(s, RealReferenceStrategy)


def test_finite_object_real_strategy(set_test_backend):
    optic = Optic()
    # Finite Object distance 20
    optic.surfaces.add(index=0, radius=np.inf, thickness=20.0)
    optic.surfaces.add(index=1, radius=20.0, thickness=5.0, material="N-BK7")
    optic.surfaces.add(index=2, radius=np.inf, thickness=10.0, is_stop=True)
    optic.surfaces.add(index=3)

    optic.set_aperture("EPD", 5.0)
    optic.wavelengths.add(0.55)

    strat_real = RealReferenceStrategy(optic)
    r_real = strat_real.calculate_stop_radius()

    assert r_real > 0.0


def _cooke_float_by_stop():
    lens = CookeTriplet()
    lens.set_aperture("float_by_stop_size", 9.0)
    return lens


# Two different lenses with a float_by_stop_size aperture
FLOAT_BY_STOP_LENSES = [
    pytest.param(_cooke_float_by_stop, id="CookeTriplet"),
    pytest.param(NavarroWideAngleEye, id="NavarroWideAngleEye"),
]


def _stop_bundle_radius(lens):
    """Largest radius reached on the stop surface by an on-axis ray bundle."""
    lens.ray_tracer.trace(0.0, 0.0, lens.primary_wavelength, 4, "hexapolar")
    stop = lens.surfaces[lens.surfaces.stop_index]
    return float(np.nanmax(np.hypot(be.to_numpy(stop.x), be.to_numpy(stop.y))))


@pytest.mark.parametrize("aiming", ["iterative", "robust"])
@pytest.mark.parametrize("make_lens", FLOAT_BY_STOP_LENSES)
def test_float_by_stop_aiming_fresh_lens(set_test_backend, make_lens, aiming):
    # A freshly built lens has no semi-aperture on the stop yet
    lens = make_lens()
    lens.ray_tracer.set_aiming(aiming)
    stop = lens.surfaces[lens.surfaces.stop_index]
    assert stop.semi_aperture is None

    expected = float(lens.aperture.value) / 2.0
    assert_allclose(FloatByStopStrategy(lens).calculate_stop_radius(), expected)

    # Tracing works without update_paraxial() and fills half the stop diameter
    assert_allclose(_stop_bundle_radius(lens), expected, rtol=1e-6)

    # The same after update_paraxial()
    lens.updater.update_paraxial()
    assert_allclose(_stop_bundle_radius(lens), expected, rtol=1e-6)


@pytest.mark.parametrize("aiming", ["iterative", "robust"])
def test_float_by_stop_aiming_follows_value(set_test_backend, aiming):
    lens = _cooke_float_by_stop()
    lens.ray_tracer.set_aiming(aiming)
    lens.updater.update_paraxial()

    # Change the stop diameter: the traced bundle follows, with no further
    # update_paraxial() call (the stale semi-aperture is not used)
    for scale in (0.8, 1.25):
        value = float(lens.aperture.value) * scale
        lens.set_aperture("float_by_stop_size", value)
        assert_allclose(_stop_bundle_radius(lens), value / 2.0, rtol=1e-6)


def _radial(r_max):
    from optiland.physical_apertures.radial import RadialAperture

    return RadialAperture(r_max)


def _rectangular(half_x, half_y):
    from optiland.physical_apertures.rectangular import RectangularAperture

    return RectangularAperture(-half_x, half_x, -half_y, half_y)


def _elliptical(a, b):
    from optiland.physical_apertures.elliptical import EllipticalAperture

    return EllipticalAperture(a, b)


def _polygon():
    from optiland.physical_apertures.polygon import PolygonAperture

    return PolygonAperture([-5.0, 5.0, 5.0, -5.0], [-4.0, -4.0, 4.0, 4.0])


def _spider():
    from optiland.physical_apertures.spider import SpiderAperture

    return SpiderAperture(0.5, 4)


# Apertures on a stop of radius 4.5, inside it, around it and across its edge
STOP_APERTURES = [
    pytest.param(lambda: _radial(3.0), id="radial_smaller"),
    pytest.param(lambda: _radial(6.0), id="radial_larger"),
    pytest.param(lambda: _rectangular(3.0, 2.0), id="rectangular_smaller"),
    pytest.param(lambda: _rectangular(6.0, 5.0), id="rectangular_larger"),
    pytest.param(lambda: _rectangular(6.0, 2.0), id="rectangular_across"),
    pytest.param(lambda: _elliptical(3.0, 2.0), id="elliptical_smaller"),
    pytest.param(lambda: _elliptical(6.0, 5.0), id="elliptical_larger"),
    pytest.param(lambda: _elliptical(6.0, 2.0), id="elliptical_across"),
    pytest.param(_polygon, id="polygon"),
    pytest.param(_spider, id="spider"),
]


@pytest.mark.parametrize("make_aperture", STOP_APERTURES)
def test_float_by_stop_radius_ignores_stop_aperture(set_test_backend, make_aperture):
    # The aperture value alone sets the radius, before and after
    # update_paraxial() and for a new value
    lens = _cooke_float_by_stop()
    lens.surfaces[lens.surfaces.stop_index].aperture = make_aperture()
    strategy = FloatByStopStrategy(lens)
    assert_allclose(strategy.calculate_stop_radius(), 4.5)
    lens.updater.update_paraxial()
    assert_allclose(strategy.calculate_stop_radius(), 4.5)

    lens.set_aperture("float_by_stop_size", 7.0)
    assert_allclose(strategy.calculate_stop_radius(), 3.5)


@pytest.mark.parametrize("aiming", ["iterative", "robust"])
@pytest.mark.parametrize("make_aperture", STOP_APERTURES)
def test_float_by_stop_aperture_only_blocks_rays(
    set_test_backend, make_aperture, aiming
):
    # The rays fill the stop diameter as they do without an aperture on the stop,
    # and the aperture blocks exactly those that land outside it
    lens = _cooke_float_by_stop()
    lens.ray_tracer.set_aiming(aiming)
    stop = lens.surfaces[lens.surfaces.stop_index]

    def trace():
        rays = lens.ray_tracer.trace(0.0, 0.7, lens.primary_wavelength, 4, "hexapolar")
        x, y = be.to_numpy(stop.x).ravel(), be.to_numpy(stop.y).ravel()
        return x, y, be.to_numpy(rays.i).ravel()

    x_open, y_open, intensity_open = trace()
    assert_allclose(np.hypot(x_open, y_open).max(), 4.5, rtol=1e-6)
    assert np.all(intensity_open > 0)

    aperture = make_aperture()
    stop.aperture = aperture
    x, y, intensity = trace()
    assert_allclose(x, x_open, atol=1e-9)
    assert_allclose(y, y_open, atol=1e-9)

    inside = be.to_numpy(aperture.contains(be.array(x_open), be.array(y_open)))
    np.testing.assert_array_equal(intensity > 0, inside)


@pytest.mark.parametrize("aiming", ["iterative", "robust"])
@pytest.mark.parametrize("stop_radius, clear_radius", [(5.0, 12.7), (12.7, 5.0)])
def test_float_by_stop_marginal_ray_as_in_opticstudio(
    set_test_backend, stop_radius, clear_radius, aiming
):
    # OpticStudio 24.1.3 ("Float By Stop Size", real ray aiming) sends the marginal
    # ray to the stop's semi-diameter, 5.000 and 12.700 mm, in these two lenses
    lens = Optic()
    lens.surfaces.add(index=0, thickness=150.0)
    lens.surfaces.add(
        index=1, radius=102.4, thickness=3.58, material="N-BK7", is_stop=True
    )
    lens.surfaces.add(index=2, radius=-102.4, thickness=296.42)
    lens.surfaces.add(index=3)
    lens.surfaces[1].aperture = _radial(clear_radius)
    lens.set_aperture("float_by_stop_size", 2 * stop_radius)
    lens.fields.set_type("object_height")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    lens.ray_tracer.set_aiming(aiming)

    lens.trace_generic(0, 0, 0, 1, 0.55)
    assert_allclose(be.to_numpy(lens.surfaces.y)[1, 0], stop_radius, rtol=1e-6)


@pytest.mark.parametrize(
    "stop_setup",
    [
        pytest.param(lambda cs: None, id="plain"),
        pytest.param(lambda cs: setattr(cs, "rx", be.array(0.3)), id="tilted_0.3"),
        pytest.param(lambda cs: setattr(cs, "y", be.array(0.5)), id="decentred"),
    ],
)
@pytest.mark.filterwarnings("ignore::optiland.paraxial_path.ParaxialDomainWarning")
def test_float_by_stop_radius_same_as_semi_aperture(set_test_backend, stop_setup):
    # After update_paraxial() the stop radius is the one the aimers used before
    # the change: the semi-aperture of the stop surface, i.e. half the stop
    # diameter, also for a tilted or decentred stop
    lens = _cooke_float_by_stop()
    stop = lens.surfaces[lens.surfaces.stop_index]
    stop_setup(stop.geometry.cs)
    lens.updater.update_paraxial()

    radius = FloatByStopStrategy(lens).calculate_stop_radius()
    assert_allclose(radius, float(stop.semi_aperture), rtol=1e-12, atol=0)
    assert_allclose(radius, float(lens.aperture.value) / 2.0, rtol=1e-12, atol=0)


def test_float_by_stop_one_element_array_values(set_test_backend):
    # The aperture value may be a length-1 array
    lens = _cooke_float_by_stop()
    lens.set_aperture("float_by_stop_size", be.array([9.0]))
    assert_allclose(FloatByStopStrategy(lens).calculate_stop_radius(), 4.5)


def _radial_obscuration():
    from optiland.physical_apertures.radial import RadialAperture

    # What the Zemax reader makes of ``OBSC 0 0.2 0``: no outer limit
    return RadialAperture(r_min=0.2, r_max=float("inf"))


def _rectangular_all_infinite():
    from optiland.physical_apertures.rectangular import RectangularAperture

    inf = float("inf")
    return RectangularAperture(-inf, inf, -inf, inf)


def _rectangular_x_max_infinite():
    from optiland.physical_apertures.rectangular import RectangularAperture

    return RectangularAperture(-4.0, float("inf"), -2.0, 2.0)


def _rectangular_y_max_infinite():
    from optiland.physical_apertures.rectangular import RectangularAperture

    return RectangularAperture(-4.0, 4.0, -2.0, float("inf"))


@pytest.mark.parametrize(
    "make_aperture",
    [
        pytest.param(_radial_obscuration, id="radial_obscuration"),
        pytest.param(_rectangular_x_max_infinite, id="rectangular_x_max_infinite"),
        pytest.param(_rectangular_y_max_infinite, id="rectangular_y_max_infinite"),
    ],
)
def test_float_by_stop_infinite_limit_radius(set_test_backend, make_aperture):
    # An infinite outer limit means "no limit". The radius is half the stop
    # diameter, as update_paraxial() stores
    lens = _cooke_float_by_stop()
    stop = lens.surfaces[lens.surfaces.stop_index]
    stop.aperture = make_aperture()
    strategy = FloatByStopStrategy(lens)
    assert_allclose(strategy.calculate_stop_radius(), 4.5)

    lens.updater.update_paraxial()
    assert_allclose(strategy.calculate_stop_radius(), float(stop.semi_aperture))

    # The radius follows a new aperture value
    lens.set_aperture("float_by_stop_size", 7.0)
    assert_allclose(strategy.calculate_stop_radius(), 3.5)


@pytest.mark.parametrize("aiming", ["iterative", "robust"])
@pytest.mark.parametrize(
    "make_aperture",
    [
        pytest.param(_radial_obscuration, id="radial_obscuration"),
        pytest.param(_rectangular_all_infinite, id="rectangular_all_infinite"),
    ],
)
def test_float_by_stop_infinite_limit_aiming(set_test_backend, make_aperture, aiming):
    # The aimers get a finite stop radius, trace the lens and fill half the stop
    # diameter
    lens = _cooke_float_by_stop()
    stop = lens.surfaces[lens.surfaces.stop_index]
    stop.aperture = make_aperture()
    lens.ray_tracer.set_aiming(aiming)

    assert_allclose(_stop_bundle_radius(lens), 4.5, rtol=1e-6)
    assert not np.isnan(be.to_numpy(stop.x)).any()


# A lens with a floating stop as a Zemax file (the stop diameter 2.0 is a
# semi-diameter, so the aperture value is 4.0), with a central obscuration
# OBSC 0 0.2 0 on the stop, which the reader imports with no outer limit.
_ZEMAX_FLOATING_STOP_OBSCURATION = """MODE SEQ
UNIT MM X W X CM MR CPMM
FLOA
FTYP 0 0 1 1 0 0 0
XFLN 0.
YFLN 0.0
PWAV 1
WAVM 1 0.5876 1
SURF 0
  TYPE STANDARD
  CURV 0.
  DISZ INFINITY
SURF 1
  TYPE STANDARD
  CURV 0.025
  DISZ 4.0
  GLAS N-BK7 1 0 1.5168 64.17
SURF 2
  TYPE STANDARD
  CURV -0.025
  DISZ 10.0
SURF 3
  STOP
  TYPE STANDARD
  CURV 0.0
  DISZ 20.0
  DIAM 2.0 1 0 0 1 ""
  OBSC 0 0.2 0
SURF 4
  TYPE STANDARD
  CURV 0.
  DISZ 0.
"""


def test_float_by_stop_zemax_central_obscuration(set_test_backend, tmp_path):
    # The lens read from the Zemax file traces with both aimers and fills the stop
    # to its semi-diameter (2.0)
    from optiland.fileio import load_zemax_file

    path = tmp_path / "floating_stop.zmx"
    path.write_text(_ZEMAX_FLOATING_STOP_OBSCURATION, encoding="utf-8")
    lens = load_zemax_file(str(path))
    assert lens.aperture.ap_type == "float_by_stop_size"
    assert_allclose(FloatByStopStrategy(lens).calculate_stop_radius(), 2.0)

    for aiming in ("iterative", "robust"):
        lens.ray_tracer.set_aiming(aiming)
        assert_allclose(_stop_bundle_radius(lens), 2.0, rtol=1e-6)
