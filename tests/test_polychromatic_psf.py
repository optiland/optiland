"""PSFs of several wavelengths: energy weights, lateral color, sampling."""

from __future__ import annotations

import gc
import weakref

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.ndimage import map_coordinates
from scipy.special import j1

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.psf import FFTPSF, MMDFTPSF, HuygensPSF, ScalarFFTPSF
from optiland.rays import PolarizationState
from optiland.samples.objectives import DoubleGauss

from .utils import assert_allclose, assert_bits_equal

SPECTRUM = ((0.45, 1.0), (0.55, 3.0), (0.7, 0.5))  # wavelength in um, weight
DG_WAVELENGTHS = (0.4861, 0.5876, 0.6563)  # of the DoubleGauss, primary 0.5876
# On the y axis, on the x axis and skew with unequal components, so that a swap
# of the axes shows.
FIELDS = [(0, 0.7), (0.7, 0), (0.5, 0.4)]

ENGINES = [
    pytest.param(FFTPSF, {"num_rays": 32}, id="fft"),
    pytest.param(MMDFTPSF, {"num_rays": 32}, id="mmdft"),
    pytest.param(HuygensPSF, {"num_rays": 24, "image_size": 16}, id="huygens"),
]


@pytest.fixture
def no_grad(set_test_backend):
    """Both backends, without the cost of recording gradients in Torch."""
    if be.get_backend() == "torch":
        be.grad_mode.disable()
    yield
    if be.get_backend() == "torch":
        be.grad_mode.enable()


class AbsorbingGlass(IdealMaterial):
    """Index 1.5 with an absorption that rises steeply towards the blue."""

    def _cache_state(self):
        return None  # not a function of the stored parameters

    def _calculate_k(self, wavelength, **kwargs):
        return 2.5e-5 * (0.45 / wavelength) ** 8


def _paraboloid(spectrum=SPECTRUM, plate=None) -> Optic:
    """An f/10 paraboloid mirror on axis: no aberration, no chromatic error."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(index=1, thickness=1, material=plate or "Air")
    optic.surfaces.add(index=2, thickness=110)
    optic.surfaces.add(
        index=3, thickness=-100, radius=-200, conic=-1, material="mirror", is_stop=True
    )
    optic.surfaces.add(index=4)
    optic.set_aperture("EPD", 10)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    for i, (value, weight) in enumerate(spectrum):
        optic.wavelengths.add(value, is_primary=i == len(spectrum) // 2, weight=weight)
    return optic


def _np(values) -> np.ndarray:
    return np.asarray(be.to_numpy(values), dtype=float)


def _chief(optic, field, wavelength) -> np.ndarray:
    """Chief-ray intercept (x, y) on the untilted image plane in um."""
    rays = optic.trace_generic(*field, Px=0.0, Py=0.0, wavelength=wavelength)
    return np.array([_np(rays.x)[0], _np(rays.y)[0]]) * 1e3


def _centroid(psf) -> np.ndarray:
    """Centroid (x, y) in um from pixel ``n // 2``."""
    image = _np(psf.psf)
    dx, dy, _ = psf._get_pixel_pitch()
    samples = np.arange(image.shape[0]) - image.shape[0] // 2
    return np.array(
        [image.sum(0) @ samples * dx, image.sum(1) @ samples * dy]
    ) / np.sum(image)


def _residual(reference, model) -> float:
    """Largest deviation after a gain fit, relative to the peak.

    The gain is free because Huygens refers the Strehl ratio to the on-axis
    pupil, and the FFT-type PSFs to the pupil of the field.
    """
    gain = np.sum(reference * model) / np.sum(model**2)
    return np.max(np.abs(reference - gain * model)) / np.max(reference)


# --- one wavelength ---------------------------------------------------------


@pytest.mark.parametrize("cls, options", ENGINES)
@pytest.mark.parametrize("field", [(0, 0), (0.5, 0.4)])
def test_every_way_to_name_one_wavelength_is_identical(
    set_test_backend, cls, options, field
):
    lens = DoubleGauss()
    reference = cls(lens, field, "primary", **options)
    lens.wavelengths.wavelengths[0].weight = 0.0
    lens.wavelengths.wavelengths[2].weight = 0.0
    lens.wavelengths.wavelengths[1].weight = 0.3
    for wavelength in (0.5876, [0.5876], "all"):
        psf = cls(lens, field, wavelength, **options)
        assert_bits_equal(psf.psf, reference.psf)
        assert psf._get_pixel_pitch() == reference._get_pixel_pitch()


def test_one_wavelength_keeps_the_fft(set_test_backend):
    psf = ScalarFFTPSF(DoubleGauss(), (0, 0.7), [0.5876], num_rays=32, grid_size=64)
    pupil = np.pad(np.asarray(be.to_numpy(psf.pupils[0])), 16)
    expected = np.abs(np.fft.fftshift(np.fft.fft2(pupil))) ** 2
    expected *= 100 / np.sum(np.abs(pupil) > 0) ** 2
    assert_allclose(psf.psf, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("cls, options", ENGINES)
def test_primary_of_weight_zero_stays_usable(set_test_backend, cls, options):
    lens = DoubleGauss()
    lens.wavelengths.wavelengths[1].weight = 0.0
    psf = cls(lens, (0, 0), "primary", **options)
    assert [point.value for point in psf.wavelengths] == [0.5876]


@pytest.mark.parametrize("polarized", [False, True])
@pytest.mark.parametrize("cls, options", ENGINES)
def test_a_repeated_wavelength_reproduces_the_single_one(
    set_test_backend, cls, options, polarized
):
    """The polychromatic path is continuous with the monochromatic one."""
    lens = DoubleGauss()
    if polarized:
        if cls is MMDFTPSF:
            pytest.skip("MMDFTPSF is scalar")
        lens.polarization = PolarizationState(is_polarized=False)
    single = cls(lens, (0, 0.7), 0.5876, **options)
    double = cls(lens, (0, 0.7), [0.5876, 0.5876], **options)
    assert_allclose(double.psf, single.psf, rtol=0, atol=1e-10)
    assert_allclose(double._get_pixel_pitch()[:2], single._get_pixel_pitch()[:2])


# --- closed form and energy -------------------------------------------------


@pytest.mark.parametrize("cls", [FFTPSF, MMDFTPSF, HuygensPSF])
def test_ideal_system_matches_weighted_airy_patterns(no_grad, cls):
    """Peak irradiance of power P at wavelength w is proportional to P / w^2."""
    optic = _paraboloid()
    if cls is HuygensPSF:
        options = {"image_size": 33, "pixel_pitch": 2e-3}
    elif cls is MMDFTPSF:
        options = {"image_size": 33, "pixel_pitch": 2.0}
    else:
        options = {"grid_size": 128}
    psf = cls(optic, (0, 0), "all", num_rays=64, **options)
    assert_allclose(psf.strehl_ratio(), 1.0, rtol=1e-9)

    dx, dy, _ = psf._get_pixel_pitch()
    samples = np.arange(psf.psf.shape[0]) - psf.psf.shape[0] // 2
    r = np.hypot(*np.meshgrid(samples * dx, samples * dy))
    r[r == 0] = 1e-9
    fno = float(_np(psf._get_working_FNO()))
    expected = 0.0
    for value, weight in SPECTRUM:
        v = np.pi * r / (value * fno)
        expected = expected + weight / value**2 * (2 * j1(v) / v) ** 2
    expected *= 100 / sum(weight / value**2 for value, weight in SPECTRUM)
    # The 64-sample pupil has a staircase edge. That alone gives 0.29 % for one
    # wavelength, and it falls to 0.08 % at 128 samples. Sums of the
    # peak-normalized PSFs are off by several percent.
    assert_allclose(psf.psf, expected, rtol=0, atol=0.35)


@pytest.mark.parametrize("cls", [MMDFTPSF, HuygensPSF])
def test_share_of_each_wavelength_is_its_transmitted_power(no_grad, cls):
    optic = _paraboloid(plate=AbsorbingGlass(1.5))
    # Wide grid. Its pitch stays below 0.45 um * F/10, so sums are integrals.
    options = {"num_rays": 48, "image_size": 48}
    options["pixel_pitch"] = 4.4 if cls is MMDFTPSF else 4.4e-3
    total = _np(cls(optic, (0, 0), "all", **options).psf)
    parts, power = [], []
    for value, weight in SPECTRUM:
        parts.append(_np(cls(optic, (0, 0), value, **options).psf).ravel())
        depth = 4 * np.pi * 2.5e-5 * (0.45 / value) ** 8 * 1e3 / value
        power.append(weight * np.exp(-depth))
    coefficients, *_ = np.linalg.lstsq(np.array(parts).T, total.ravel(), rcond=None)
    share = coefficients * np.sum(parts, axis=1)
    # 1 - 2 / (pi v) of an Airy pattern is inside v = pi r / (w F). At r = 106 um
    # that is 99.1 % at 0.45 um and 98.7 % at 0.7 um, so shares can differ by
    # 0.5 %. The square-of-wavelength error would be a factor of 2.4.
    assert_allclose(share / np.sum(share), np.array(power) / sum(power), rtol=1e-2)


def test_huygens_sum_scales_with_the_reference_radius(no_grad):
    """The energy of a squared Huygens sum goes as 1 / R^2, and the weight as R^2."""
    optic, options = _paraboloid(), {"num_rays": 48, "image_size": 48}
    energies, radii = [], []
    for strategy in ("chief_ray", "centroid"):  # R = 100 mm and 221 mm
        psf = HuygensPSF(
            optic, (0, 0), 0.55, strategy=strategy, pixel_pitch=4.4e-3, **options
        )
        energies.append(np.sum(_np(psf.psf)) * float(_np(psf.normalization)))
        radii.append(psf.get_data((0, 0), 0.55).radius)
    assert_allclose(energies[0] / energies[1], (radii[1] / radii[0]) ** 2, rtol=1e-4)

    # The radii of a lens differ by only 0.2 % between wavelengths, too little
    # to show in the PSF, so the weights are compared directly.
    options = {"num_rays": 24, "image_size": 8, "strategy": "centroid"}
    huygens = HuygensPSF(DoubleGauss(), (0, 0), "all", **options)
    mmdft = MMDFTPSF(DoubleGauss(), (0, 0), "all", **options)
    expected = [
        float(_np(weight)) * huygens.get_data((0, 0), point.value).radius ** 2
        for weight, point in zip(
            mmdft._spectrum.weights, mmdft.wavelengths, strict=True
        )
    ]
    weights = [float(_np(weight)) for weight in huygens._spectrum.weights]
    assert_allclose(weights, np.array(expected) / sum(expected), rtol=1e-9)


# --- lateral color ----------------------------------------------------------


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("cls", [FFTPSF, MMDFTPSF])
def test_centroid_includes_lateral_color(no_grad, cls, field):
    lens = DoubleGauss()
    options = {"num_rays": 100}
    if cls is MMDFTPSF:
        options |= {"image_size": 128, "pixel_pitch": 1.75}
    else:
        options |= {"grid_size": 128}
    power, centers, shifts = [], [], []
    origin = _chief(lens, field, 0.5876)
    for value in DG_WAVELENGTHS:
        psf = cls(lens, field, value, **options)
        power.append(np.mean(_np(psf.get_data(field, value).intensity)))
        centers.append(_centroid(psf))
        shifts.append(_chief(lens, field, value) - origin)
    power = np.array(power) / np.sum(power)
    expected = power @ (np.array(centers) + np.array(shifts))
    lateral = power @ np.array(shifts)

    poly = cls(lens, field, "all", **options)
    # The shifts move about 1e-4 of the energy over the edges of the 200 um grid.
    assert_allclose(_centroid(poly), expected, rtol=0, atol=0.02)
    # The tolerance resolves the sign and the axis of the lateral color.
    assert np.linalg.norm(lateral) > 0.6
    assert np.max(np.abs(_centroid(poly) - (expected - 2 * lateral))) > 0.5


@pytest.mark.parametrize("strategy", ["centroid", "best_fit"])
def test_offsets_follow_the_reference_sphere(no_grad, strategy):
    """All strategies place the light where the Huygens integral finds it.

    A best-fit sphere is centred at the focus of its wavelength, up to 80 um
    from the image, where the chief ray is 11 um away from its intercept.
    """
    lens, field = DoubleGauss(), (0, 0.7)
    options = {"num_rays": 48, "image_size": 41, "strategy": strategy}
    huygens = HuygensPSF(lens, field, [0.4861, 0.6563], pixel_pitch=1.6e-3, **options)
    blue_red = MMDFTPSF(lens, field, [0.4861, 0.6563], pixel_pitch=1.6, **options)
    # The origins, the blue chief ray and the blue sphere, differ by the coma of
    # the lens, below 0.5 um here. Without the projection onto the image the
    # best-fit centroid is off by 8 um.
    assert abs(_centroid(blue_red)[1] - _centroid(huygens)[1]) < 1.0


def test_origin_is_the_primary_else_the_first_wavelength(no_grad):
    lens, field = DoubleGauss(), (0, 0.7)
    options = {"num_rays": 64, "image_size": 81, "pixel_pitch": 1.8}
    blue, green, red = DG_WAVELENGTHS
    primary = MMDFTPSF(lens, field, [blue, red, green], **options)
    assert_allclose(primary.psf, MMDFTPSF(lens, field, "all", **options).psf)
    assert_allclose(primary.pupil, primary.pupils[2])

    from_blue = _centroid(MMDFTPSF(lens, field, [blue, red], **options))
    from_red = _centroid(MMDFTPSF(lens, field, [red, blue], **options))
    expected = _chief(lens, field, red) - _chief(lens, field, blue)
    # The change of origin moves the 146 um window, hence the truncated tails.
    assert_allclose(from_blue - from_red, expected, rtol=0, atol=0.1)


# --- agreement of the engines -----------------------------------------------


@pytest.mark.parametrize(
    "field, rotation", [*((f, 0.0) for f in FIELDS), ((0, 0.7), 0.5)]
)
def test_engines_agree_as_well_as_for_one_wavelength(no_grad, field, rotation):
    """HuygensPSF integrates at physical image points, without an offset.

    The rotated image surface separates its local axes from the global ones. The
    monochromatic FFTPSF ignores the axis coupling of skew fields and of that
    rotation, so the monochromatic MMDFTPSF sets the expected agreement.
    """
    lens = DoubleGauss()
    lens.image_surface.geometry.cs.rz = be.array(rotation)
    size, pitch = 25, 2.4
    residuals = []
    for wavelength in (*DG_WAVELENGTHS, "all"):
        options = {"num_rays": 40, "image_size": size}
        huygens = HuygensPSF(
            lens, field, wavelength, pixel_pitch=pitch / 1e3, **options
        )
        mmdft = MMDFTPSF(lens, field, wavelength, pixel_pitch=pitch, **options)
        residuals.append(_residual(_np(huygens.psf), _np(mmdft.psf)))
    *single, poly = residuals
    assert max(single) < 0.03  # the comparison itself is meaningful
    assert poly <= max(single)

    fft = FFTPSF(lens, field, "all", num_rays=40, grid_size=160)
    dx, dy, _ = fft._get_pixel_pitch()
    offsets = (np.arange(size) - size // 2) * pitch
    x, y = np.meshgrid(offsets, offsets)
    sampled = map_coordinates(_np(fft.psf), [y / dy + 80, x / dx + 80], order=3)
    assert _residual(_np(huygens.psf), sampled) <= max(single)


@pytest.mark.parametrize("field", [(0, 0), (0, 0.7)])
def test_vectorial_engines_agree(no_grad, field):
    lens = DoubleGauss()
    lens.polarization = PolarizationState(is_polarized=False)
    residuals = []
    for wavelength in (*DG_WAVELENGTHS, "all"):
        huygens = HuygensPSF(
            lens, field, wavelength, num_rays=32, image_size=17, pixel_pitch=2e-3
        )
        fft = FFTPSF(lens, field, wavelength, num_rays=32, grid_size=128)
        assert "Vectorial" in type(fft).__name__ + type(huygens).__name__
        dx, dy, _ = fft._get_pixel_pitch()
        offsets = (np.arange(17) - 8) * 2.0
        x, y = np.meshgrid(offsets, offsets)
        sampled = map_coordinates(_np(fft.psf), [y / dy + 64, x / dx + 64], order=3)
        residuals.append(_residual(_np(huygens.psf), sampled))
    assert residuals[-1] <= max(residuals[:-1])
    assert max(residuals[:-1]) < 0.05


# --- sampling ---------------------------------------------------------------


@pytest.mark.parametrize("field", [(0, 0), *FIELDS])
def test_default_grid_holds_no_alias(no_grad, field):
    """Blue repeats at the shortest distance, measured from its own image point."""
    lens = DoubleGauss()
    psf = MMDFTPSF(lens, field, "all", num_rays=64, image_size=64)
    blue = FFTPSF(lens, field, 0.4861, num_rays=64, grid_size=64)
    periods = 64 * np.array(blue._get_pixel_pitch()[:2])
    shifts = np.abs(_chief(lens, field, 0.4861) - _chief(lens, field, 0.5876))
    limit = np.min(periods - 2 * shifts)
    if 0 in field:
        assert_allclose(64 * psf.pixel_pitch, limit, rtol=1e-9)
    else:  # the period is rotated, so the square grid loses its corners
        assert 0.85 * limit < 64 * psf.pixel_pitch < limit


def test_grid_is_checked_against_every_wavelength(no_grad):
    lens = DoubleGauss()
    primary = MMDFTPSF(lens, (0, 0), "primary", num_rays=64, image_size=64)
    grid = {"num_rays": 64, "pixel_pitch": primary.pixel_pitch}
    MMDFTPSF(lens, (0, 0), "primary", image_size=64, **grid)
    with pytest.raises(ValueError, match="pad size"):
        MMDFTPSF(lens, (0, 0), "all", image_size=64, **grid)
    # Without a size, the shortest wavelength sets it.
    assert MMDFTPSF(lens, (0, 0), "all", **grid).image_size == int(64 * 0.4861 / 0.5876)


def test_lateral_color_beyond_the_sampled_image_is_rejected(set_test_backend):
    """Four rays repeat the image within the lateral color of this field."""
    with pytest.raises(ValueError, match="Increase num_rays"):
        FFTPSF(DoubleGauss(), (0, 0.7), [0.4, 0.5876], num_rays=4, grid_size=16)
    FFTPSF(DoubleGauss(), (0, 0.7), [0.4, 0.5876], num_rays=32, grid_size=64)


@pytest.mark.parametrize("options", [{}, {"oversample": 4.0}])
def test_huygens_grid_covers_every_wavelength(no_grad, options):
    lens = DoubleGauss()
    options = {"num_rays": 16, "image_size": 16, **options}
    poly = HuygensPSF(lens, (0, 0.7), "all", **options)
    pitches = [
        float(HuygensPSF(lens, (0, 0.7), value, **options).pixel_pitch)
        for value in DG_WAVELENGTHS
    ]
    if "oversample" in options:  # enough samples for the highest cutoff
        assert_allclose(poly.pixel_pitch, min(pitches))
    else:
        assert float(poly.pixel_pitch) >= max(pitches)
    assert_allclose(float(poly.cy) * 1e3, _chief(lens, (0, 0.7), 0.5876)[1])


# --- weights and arguments --------------------------------------------------


@pytest.mark.parametrize("cls, options", ENGINES)
def test_weights(no_grad, cls, options):
    lens = DoubleGauss()
    default = cls(lens, (0, 0.7), "all", **options)
    # All weights of the lens are 1, as those of a list.
    listed = cls(lens, (0, 0.7), list(DG_WAVELENGTHS), **options)
    assert_allclose(listed.psf, default.psf)

    for point in lens.wavelengths.wavelengths:
        point.weight = 7.0
    assert_allclose(cls(lens, (0, 0.7), "all", **options).psf, default.psf)

    lens.wavelengths.wavelengths[0].weight = 0.0
    reduced = cls(lens, (0, 0.7), "all", **options)
    pair = cls(lens, (0, 0.7), [0.5876, 0.6563], **options)
    assert_allclose(reduced.psf, pair.psf)
    assert np.max(np.abs(_np(reduced.psf) - _np(default.psf))) > 0.1


@pytest.mark.parametrize("cls, options", ENGINES)
def test_invalid_spectra(no_grad, cls, options):
    lens = DoubleGauss()
    with pytest.raises(ValueError, match="weight above zero"):
        cls(lens, (0, 0), [], **options)
    with pytest.raises(ValueError, match="Invalid wavelength string"):
        cls(lens, (0, 0), "blue", **options)
    for point in lens.wavelengths.wavelengths:
        point.weight = 0.0
    with pytest.raises(ValueError, match="weight above zero"):
        cls(lens, (0, 0), "all", **options)


def test_planar_reference_is_rejected(set_test_backend):
    with pytest.raises(ValueError, match="spherical wavefront references"):
        FFTPSF(DoubleGauss(), (0, 0), "all", num_rays=32, afocal=True)


def test_huygens_normalization_can_be_reused(no_grad):
    lens, options = DoubleGauss(), {"num_rays": 24, "image_size": 16}
    on_axis = HuygensPSF(lens, (0, 0), "all", **options)
    field = HuygensPSF(lens, (0, 0.7), "all", **options)
    # The mean ideal peak differs through the irradiance weights only.
    assert_allclose(on_axis.normalization, field.normalization, rtol=1e-2)
    half = HuygensPSF(
        lens, (0, 0.7), "all", normalization=2 * field.normalization, **options
    )
    assert_allclose(2 * half.psf, field.psf)


# --- results of the base class ----------------------------------------------


@pytest.mark.parametrize("cls, options", ENGINES)
def test_base_class_results(set_test_backend, cls, options):
    psf = cls(DoubleGauss(), (0, 0.7), "all", **options)
    image = _np(psf.psf)
    dx, dy, unit = psf._get_pixel_pitch()
    assert unit == "µm"
    assert_allclose(psf.strehl_ratio(), image.max() / 100)
    coordinates, values = psf.cross_section("y")
    assert_allclose(values, image[:, np.argmax(image.max(axis=0))])
    assert_allclose(coordinates, (np.arange(len(image)) - len(image) // 2) * dy)
    _, line = psf.line_spread_function("x")
    assert_allclose(line, image.sum(axis=0) * dy)
    figure, _ = psf.view(num_points=len(image))
    plt.close(figure)
    figure, _ = psf.view_cross_section(show=False)
    plt.close(figure)


# --- gradient ---------------------------------------------------------------


@pytest.mark.parametrize(
    "cls, options",
    [
        (MMDFTPSF, {"num_rays": 32, "image_size": 40, "pixel_pitch": 0.7}),
        (FFTPSF, {"num_rays": 40, "grid_size": 48}),
        (HuygensPSF, {"num_rays": 24, "image_size": 16, "pixel_pitch": 1e-3}),
    ],
)
def test_torch_gradient_matches_finite_difference(cls, options, request):
    """The centroid depends on the radius through the lateral color as well."""
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    request.addfinalizer(lambda: be.set_backend("numpy"))
    be.set_precision("float64")
    be.grad_mode.enable()

    def centroid(radius):
        lens = DoubleGauss()
        lens.surfaces[5].geometry.radius = radius
        line = torch.sum(cls(lens, (0, 0.7), "all", **options).psf, dim=1)
        samples = torch.arange(len(line), dtype=torch.float64) - len(line) // 2
        return torch.sum(line * samples) / torch.sum(line)

    def value(radius):
        return float(centroid(torch.tensor(radius, dtype=torch.float64)).detach())

    start = float(DoubleGauss().surfaces[5].geometry.radius.detach())
    radius = torch.tensor(start, dtype=torch.float64, requires_grad=True)
    (gradient,) = torch.autograd.grad(centroid(radius), radius)
    assert torch.isfinite(gradient)
    step = 1e-5
    difference = (value(start + step) - value(start - step)) / (2 * step)
    # Observed: 1e-6 for the DFTs, 5e-5 for Huygens (round-off of the difference).
    assert_allclose(gradient, difference, rtol=5e-4)


@pytest.mark.parametrize("psf_class,options", ENGINES)
@pytest.mark.parametrize("wavelength", ["primary", "all"])
def test_a_dropped_psf_is_freed_at_once(
    set_test_backend, psf_class, options, wavelength
):
    """No reference cycle: with torch, one would keep whole gradient graphs."""
    psf = psf_class(DoubleGauss(), (0, 0), wavelength, **options)
    reference = weakref.ref(psf)
    gc.disable()
    try:
        del psf
        assert reference() is None
    finally:
        gc.enable()
