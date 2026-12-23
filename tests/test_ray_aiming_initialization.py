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

    # Set explicit aperture on stop
    from optiland.physical_apertures.radial import RadialAperture

    optic.surfaces[1].aperture = RadialAperture(2.5)
    optic.set_aperture("float_by_stop_size", 1.0)

    strategy = FloatByStopStrategy(optic)
    r = strategy.calculate_stop_radius()
    assert r == 2.5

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


def test_float_by_stop_radial_aperture_unchanged(set_test_backend):
    # A stop with its own radial or rectangular aperture still sets the radius,
    # whatever the aperture value or semi-aperture are
    from optiland.physical_apertures.radial import RadialAperture
    from optiland.physical_apertures.rectangular import RectangularAperture

    lens = _cooke_float_by_stop()
    stop = lens.surfaces[lens.surfaces.stop_index]
    strategy = FloatByStopStrategy(lens)

    stop.aperture = RadialAperture(3.0)
    assert_allclose(strategy.calculate_stop_radius(), 3.0)
    lens.updater.update_paraxial()
    assert_allclose(strategy.calculate_stop_radius(), 3.0)

    stop.aperture = RectangularAperture(-4.0, 4.0, -2.0, 2.0)
    assert_allclose(strategy.calculate_stop_radius(), 3.0)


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


def test_float_by_stop_other_physical_aperture(set_test_backend):
    # A stop with another kind of physical aperture (here elliptical): the radius
    # is taken from the aperture extent, the same value update_paraxial() stores,
    # so it does not depend on whether update_paraxial() has been called
    from optiland.physical_apertures.elliptical import EllipticalAperture

    lens = _cooke_float_by_stop()
    stop = lens.surfaces[lens.surfaces.stop_index]
    stop.aperture = EllipticalAperture(6.0, 5.0)
    strategy = FloatByStopStrategy(lens)
    assert stop.semi_aperture is None
    assert_allclose(strategy.calculate_stop_radius(), 6.0)

    lens.ray_tracer.set_aiming("iterative")
    lens.ray_tracer.trace(0.0, 0.0, lens.primary_wavelength, 4, "hexapolar")

    lens.updater.update_paraxial()
    assert_allclose(strategy.calculate_stop_radius(), float(stop.semi_aperture))
    assert_allclose(strategy.calculate_stop_radius(), 6.0)

    # The radius follows a new aperture value without update_paraxial(): half the
    # value 14.0 is larger than the extent, as update_paraxial() would give
    lens.set_aperture("float_by_stop_size", 14.0)
    assert_allclose(strategy.calculate_stop_radius(), 7.0)
    lens.updater.update_paraxial()
    assert_allclose(strategy.calculate_stop_radius(), float(stop.semi_aperture))


def _polygon():
    from optiland.physical_apertures.polygon import PolygonAperture

    return PolygonAperture([-5.0, 5.0, 5.0, -5.0], [-4.0, -4.0, 4.0, 4.0])


def _spider():
    from optiland.physical_apertures.spider import SpiderAperture

    return SpiderAperture(0.5, 4)


@pytest.mark.parametrize(
    "make_aperture, expected",
    [
        pytest.param(_polygon, 5.0, id="polygon"),
        pytest.param(_spider, 4.5, id="spider"),
    ],
)
def test_float_by_stop_other_apertures_same_before_and_after_update(
    set_test_backend, make_aperture, expected
):
    # For every other kind of physical aperture the radius on a fresh lens is the
    # one update_paraxial() stores afterwards
    lens = _cooke_float_by_stop()
    stop = lens.surfaces[lens.surfaces.stop_index]
    stop.aperture = make_aperture()
    strategy = FloatByStopStrategy(lens)

    fresh = strategy.calculate_stop_radius()
    assert_allclose(fresh, expected)

    lens.updater.update_paraxial()
    assert_allclose(fresh, float(stop.semi_aperture))
    assert_allclose(strategy.calculate_stop_radius(), fresh)


def test_float_by_stop_one_element_array_values(set_test_backend):
    # The aperture value, the aperture extent and an infinite outer limit may be
    # length-1 arrays
    from optiland.physical_apertures.elliptical import EllipticalAperture
    from optiland.physical_apertures.radial import RadialAperture

    lens = _cooke_float_by_stop()
    lens.set_aperture("float_by_stop_size", be.array([9.0]))
    strategy = FloatByStopStrategy(lens)
    assert_allclose(strategy.calculate_stop_radius(), 4.5)

    stop = lens.surfaces[lens.surfaces.stop_index]
    stop.aperture = EllipticalAperture(be.array([6.0]), be.array([5.0]))
    assert_allclose(strategy.calculate_stop_radius(), 6.0)

    # An infinite outer limit given as a length-1 array
    stop.aperture = RadialAperture(r_min=0.2, r_max=be.array([float("inf")]))
    assert_allclose(strategy.calculate_stop_radius(), 4.5)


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
    # An infinite outer limit gave an infinite stop radius. It now means "no
    # limit", so the radius is half the stop diameter, as update_paraxial() stores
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
