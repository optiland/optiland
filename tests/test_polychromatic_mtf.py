"""MTFs of several wavelengths: OTF sum, lateral color, power, frequency axis."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

import optiland.backend as be
from optiland.analysis import ThroughFocusMTF
from optiland.materials import IdealMaterial
from optiland.mtf import FFTMTF, GeometricMTF, HuygensMTF, SampledMTF
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem, OptimizerGeneric
from optiland.optimization.operand.image_quality import ImageQualityOperand
from optiland.psf import MMDFTPSF
from optiland.rays import PolarizationState
from optiland.samples.objectives import CookeTriplet, DoubleGauss
from optiland.utils import get_working_FNO

from .test_polychromatic_psf import SPECTRUM, AbsorbingGlass
from .utils import assert_allclose, assert_bits_equal

DG_WAVELENGTHS = [0.4861, 0.5876, 0.6563]  # of the DoubleGauss, primary 0.5876
# Of the f/10 `_ideal_lens`: the marginal ray leaves it at a height of 5 mm towards
# the focus at the angle t, with 5 / sin(t) = 100 * 0.5 / (1.5 * cos(t) - 1).
WORKING_FNO = 10.03738
AXES = {"tangential": 0, "sagittal": 1}

ENGINES = [
    pytest.param(FFTMTF, {"num_rays": 32}, id="fft"),
    pytest.param(HuygensMTF, {"num_rays": 24, "image_size": 16}, id="huygens"),
    pytest.param(GeometricMTF, {"num_rays": 32, "num_points": 32}, id="geometric"),
]


@pytest.fixture
def no_grad(set_test_backend):
    """Both backends, without the cost of recording gradients in Torch."""
    if be.get_backend() == "torch":
        be.grad_mode.disable()
    yield
    if be.get_backend() == "torch":
        be.grad_mode.enable()


def _np(values) -> np.ndarray:
    return np.asarray(be.to_numpy(values), dtype=float)


def _ideal_lens(absorbing) -> Optic:
    """An f/10 hyperbolic lens: no aberration on axis, and no chromatic error.

    The vectorial engines need a lens, because the polarization of a mirror changes
    its MTF. The absorption is in a plate in the collimated beam.
    """
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    plate = AbsorbingGlass(1.5) if absorbing else "Air"
    optic.surfaces.add(index=1, thickness=1, material=plate)
    optic.surfaces.add(index=2, thickness=5)
    optic.surfaces.add(index=3, thickness=2, material=IdealMaterial(1.5))
    optic.surfaces.add(index=4, thickness=100, radius=-50, conic=-2.25, is_stop=True)
    optic.surfaces.add(index=5)
    optic.set_aperture("EPD", 10)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    for value, weight in SPECTRUM:
        optic.wavelengths.add(value, is_primary=value == 0.55, weight=weight)
    return optic


def _ideal_powers(absorbing) -> np.ndarray:
    """Weight times transmission of each wavelength of the `_ideal_lens`."""
    values, weights = np.array(SPECTRUM).T
    depth = 4 * np.pi * 2.5e-5 * (0.45 / values) ** 8 * 1e3 / values
    return weights * np.exp(-depth * absorbing)


def _curve(mtf, azimuth) -> tuple[np.ndarray, np.ndarray]:
    """Frequency axis and MTF of the first field."""
    axis = AXES[azimuth]
    if isinstance(mtf, GeometricMTF):
        frequency = mtf.freq
    else:
        frequency = (mtf.freq_tang, mtf.freq_sag)[axis][0]
    return _np(frequency), _np(mtf.mtf[0][axis])


def _sampled(optic, field, wavelength, frequencies, azimuth, num_rays=64) -> np.ndarray:
    mtf = SampledMTF(optic, field, wavelength, num_rays=num_rays)
    tangential = azimuth == "tangential"
    pairs = [(0.0, float(f)) if tangential else (float(f), 0.0) for f in frequencies]
    return np.array([float(_np(value)) for value in mtf.calculate_mtf(pairs)])


def _circular(ratio) -> np.ndarray:
    """Diffraction-limited MTF of a circular pupil."""
    u = np.clip(ratio, 0, 1)
    return 2 / np.pi * (np.arccos(u) - u * np.sqrt(1 - u**2))


def _rays(optic, field, wavelength, px, py):
    rays = optic.trace_generic(*field, Px=px, Py=py, wavelength=wavelength)
    return [_np(values)[0] for values in (rays.x, rays.y, rays.L, rays.M)]


def _image_otfs(optic, field, frequencies, azimuth, num_rays) -> list[tuple]:
    """Fourier transforms of the monochromatic PSFs on physical image grids.

    Everything is in image coordinates: the PSFs come from matrix DFTs and the
    lateral color from chief rays.

    Returns:
        For each wavelength the power, the OTF about the chief ray, the direction
        of the frequencies, and the chief-ray shift from the primary wavelength.
    """
    px, py = (0.0, 1.0) if azimuth == "tangential" else (1.0, 0.0)
    origin = np.array(_rays(optic, field, optic.primary_wavelength, 0.0, 0.0)[:2])
    parts = []
    for point in optic.wavelengths.wavelengths:
        psf = MMDFTPSF(
            optic, field, point.value, num_rays=num_rays, image_size=2 * num_rays
        )
        image = _np(psf.psf)
        samples = np.arange(2 * num_rays) - num_rays
        dx, dy, _ = psf._get_pixel_pitch()
        # One pupil axis is one frequency direction, which for a skew field is not
        # exactly an image axis. The rays converge, hence the sign.
        plus = np.array(_rays(optic, field, point.value, px, py)[2:])
        minus = np.array(_rays(optic, field, point.value, -px, -py)[2:])
        direction = (minus - plus) / np.linalg.norm(minus - plus)
        cycles = np.outer(frequencies, samples * 1e-3)
        columns = np.exp(-2j * np.pi * cycles * direction[0] * dx)
        rows = np.exp(-2j * np.pi * cycles * direction[1] * dy)
        otf = np.sum((rows @ image) * columns, axis=1) / np.sum(image)
        shift = np.array(_rays(optic, field, point.value, 0.0, 0.0)[:2]) - origin
        power = point.weight * np.sum(_np(psf.get_data(field, point.value).intensity))
        parts.append((power, otf, direction, shift))
    return parts


def _combine(parts, frequencies, variant="") -> np.ndarray:
    """Add the OTFs of `_image_otfs`. `variant` makes one deliberate mistake."""
    sign = {"dropped": 0, "flipped": 1}.get(variant, -1)
    total = 0.0
    for power, otf, direction, shift in parts:
        path = direction @ (shift[::-1] if variant == "swapped" else shift)
        otf = otf * np.exp(sign * 2j * np.pi * frequencies * path)
        total = total + power * (np.abs(otf) if variant == "mean" else otf)
    return np.abs(total) / sum(part[0] for part in parts)


# --- one wavelength ---------------------------------------------------------


@pytest.mark.parametrize("cls, options", ENGINES)
@pytest.mark.parametrize("polarized", [False, True])
def test_every_way_to_name_one_wavelength_is_identical(
    no_grad, cls, options, polarized
):
    lens = DoubleGauss()
    if polarized:
        lens.updater.set_polarization(PolarizationState(is_polarized=False))
    fields = [(0, 0), (0.7, 0.4)]
    reference = cls(lens, fields, "primary", **options)
    lens.wavelengths.wavelengths[0].weight = 0.0
    lens.wavelengths.wavelengths[2].weight = 0.0
    lens.wavelengths.wavelengths[1].weight = 0.3
    for wavelength in (0.5876, [0.5876], "all"):
        mtf = cls(lens, fields, wavelength, **options)
        assert _np(mtf.max_freq) == _np(reference.max_freq)
        for curves, expected in zip(mtf.mtf, reference.mtf, strict=True):
            for curve, other in zip(curves, expected, strict=True):
                assert_bits_equal(curve, other)
        assert_bits_equal(mtf.freq[0], reference.freq[0])


def test_every_way_to_name_one_wavelength_is_identical_sampled(no_grad):
    lens, frequencies = DoubleGauss(), [0, 20, 60]
    reference = _sampled(lens, (0, 0.7), "primary", frequencies, "tangential", 32)
    lens.wavelengths.wavelengths[0].weight = 0.0
    lens.wavelengths.wavelengths[2].weight = 0.0
    for wavelength in (0.5876, [0.5876], "all"):
        mtf = _sampled(lens, (0, 0.7), wavelength, frequencies, "tangential", 32)
        # The least-squares fit of Torch is not reproducible to the last bit.
        exact = be.get_backend() == "numpy"
        assert_allclose(mtf, reference, rtol=0 if exact else 1e-10, atol=0)


@pytest.mark.parametrize("cls, options", ENGINES)
def test_a_repeated_wavelength_reproduces_the_single_one(no_grad, cls, options):
    """The polychromatic path is continuous with the monochromatic one."""
    single = cls(DoubleGauss(), [(0.7, 0.4)], 0.5876, **options)
    double = cls(DoubleGauss(), [(0.7, 0.4)], [0.5876, 0.5876], **options)
    for azimuth in AXES:
        frequency, curve = _curve(double, azimuth)
        expected_frequency, expected = _curve(single, azimuth)
        assert_allclose(frequency, expected_frequency)
        # Torch histograms, of the geometric MTF, are in single precision. At an
        # image height of 17 mm that is 1e-6 mm, up to 400 cycles/mm.
        single_precision = cls is GeometricMTF and be.get_backend() == "torch"
        tolerance = 1e-4 if single_precision else 1e-9
        assert_allclose(curve, expected, rtol=0, atol=tolerance)


# --- closed form, frequency axis and power ----------------------------------


def _ideal(absorbing, frequencies, fno=WORKING_FNO) -> np.ndarray:
    """Power-weighted mean of the diffraction limits of the `_ideal_lens`."""
    curves = [_circular(frequencies * value * 1e-3 * fno) for value, _ in SPECTRUM]
    return np.average(curves, axis=0, weights=_ideal_powers(absorbing))


@pytest.mark.parametrize("absorbing", [False, True])
@pytest.mark.parametrize(
    "cls, options, tolerance",
    [
        # The staircase edge of the pupil changes a monochromatic MTF by up to
        # 0.004 at 64 samples.
        pytest.param(FFTMTF, {"num_rays": 64, "grid_size": 128}, 5e-3, id="fft"),
        # A 128-pixel window is 16 Airy units wide at 0.45 um. Observed: 0.015.
        pytest.param(HuygensMTF, {"num_rays": 16}, 2e-2, id="huygens"),
        # A point image, scaled by the closed form.
        pytest.param(GeometricMTF, {"num_rays": 16}, 1e-4, id="geometric"),
    ],
)
@pytest.mark.parametrize("polarized", [False, True])
def test_ideal_system_is_the_mean_of_circular_pupils(
    no_grad, cls, options, tolerance, polarized, absorbing
):
    """Each wavelength keeps its own cutoff and its transmitted power."""
    if polarized and cls is GeometricMTF:
        pytest.skip("GeometricMTF is not vectorial")
    optic = _ideal_lens(absorbing)
    if polarized:
        optic.updater.set_polarization(PolarizationState(is_polarized=False))
    mtf = cls(optic, wavelength="all", **options)
    fno = WORKING_FNO
    assert_allclose(mtf.max_freq, 1 / (0.45e-3 * fno))
    for azimuth in AXES:
        frequency, curve = _curve(mtf, azimuth)
        assert_allclose(curve[0], 1.0, rtol=1e-9)
        expected = _ideal(absorbing, frequency, fno)
        assert_allclose(curve, expected, rtol=0, atol=tolerance)
        # Above the cutoff of 0.7 um, only the other two contribute.
        between = (frequency > 1 / (0.7e-3 * 10)) & (frequency < 1 / (0.46e-3 * 10))
        assert np.count_nonzero(between) >= 5
    if cls is GeometricMTF:
        assert_allclose(mtf.diff_limited_mtf, mtf.mtf[0][0], rtol=0, atol=1e-4)
    # The absorption moves the curve by more than the tolerances of the FFT.
    change = _ideal(True, frequency) - _ideal(False, frequency)
    assert np.max(np.abs(change)) > 0.01


@pytest.mark.parametrize("absorbing", [False, True])
def test_ideal_sampled_mtf(no_grad, absorbing):
    frequencies = np.array([0.0, 30.0, 90.0, 150.0, 200.0, 230.0])
    values = _sampled(_ideal_lens(absorbing), (0, 0), "all", frequencies, "sagittal")
    # The staircase edge of the 64-sample pupil, as for the FFT.
    assert_allclose(values, _ideal(absorbing, frequencies), rtol=0, atol=5e-3)
    assert values[-1] == 0


@pytest.mark.parametrize("cls, options", ENGINES[:2])
def test_frequency_axis_is_that_of_the_shortest_wavelength(no_grad, cls, options):
    """Tangential and sagittal axes keep their own steps off axis."""
    lens, fields = DoubleGauss(), [(0, 0), (0, 1)]
    mtf = cls(lens, fields, "all", **options)
    blue = cls(lens, fields, 0.4861, **options)
    assert_allclose(mtf.max_freq, blue.max_freq)
    for k in range(2):
        assert_allclose(mtf.freq_tang[k], blue.freq_tang[k])
        assert_allclose(mtf.freq_sag[k], blue.freq_sag[k])
    if cls is FFTMTF:
        assert _np(mtf.freq_tang[1])[1] < 0.98 * _np(mtf.freq_sag[1])[1]


# --- lateral color ----------------------------------------------------------


@pytest.mark.parametrize("field", [(0, 0.7), (0.7, 0), (0.7, 0.4)])
def test_otfs_are_added_with_their_lateral_color(no_grad, field):
    """The reference and its deliberate mistakes are computed in image space."""
    lens, num_rays = DoubleGauss(), 64
    mtf = FFTMTF(lens, [field], "all", num_rays=num_rays, grid_size=128)
    mistakes = dict.fromkeys(["dropped", "flipped", "swapped", "mean"], 0.0)
    for azimuth in AXES:
        frequency, curve = _curve(mtf, azimuth)
        keep = frequency < 120
        frequency, curve = frequency[keep], curve[keep]
        parts = _image_otfs(lens, field, frequency, azimuth, num_rays)
        expected = _combine(parts, frequency)
        # The two image grids cut off the PSF tails at different places.
        assert_allclose(curve, expected, rtol=0, atol=6e-4)
        # The pupil copy of SampledMTF is not on the pupil grid. That changes a
        # monochromatic MTF by as much as the staircase edge of the pupil.
        sampled = _sampled(lens, field, "all", frequency[::3], azimuth, num_rays)
        assert_allclose(sampled, expected[::3], rtol=0, atol=3e-3)
        for variant in mistakes:
            error = np.max(np.abs(curve - _combine(parts, frequency, variant)))
            mistakes[variant] = max(mistakes[variant], error)
    # Observed: 0.0055 or more.
    assert min(mistakes.values()) > 5e-3


def test_sum_of_otfs_differs_from_the_mean_of_mtfs(no_grad):
    """The full field of the Cooke triplet at 60 cycles/mm."""
    lens, field = CookeTriplet(), (0, 1)
    arguments = (field, "all", [60.0], "tangential")
    poly = _sampled(lens, *arguments)[0]
    values = [point.value for point in lens.wavelengths.wavelengths]
    single = [_sampled(lens, field, v, [60.0], "tangential")[0] for v in values]
    assert_allclose(poly, 0.0887, atol=2e-3)
    assert_allclose(np.mean(single), 0.203, atol=3e-3)


def test_strategies_place_the_images_alike(no_grad):
    """The offsets follow the centre of the reference sphere of each strategy."""
    lens, field = DoubleGauss(), (0, 0.7)
    options = {"num_rays": 64, "grid_size": 128}
    chief = FFTMTF(lens, [field], "all", **options)
    centroid = FFTMTF(lens, [field], "all", strategy="centroid", **options)
    keep = _curve(chief, "tangential")[0] < 60
    for azimuth in AXES:
        expected = _curve(chief, azimuth)[1][keep]
        # The new reference sphere alone moves the monochromatic MTFs by up to
        # 0.0014. With the offsets of the chief rays the difference is 0.0067.
        curve = _curve(centroid, azimuth)[1][keep]
        assert_allclose(curve, expected, rtol=0, atol=2e-3)


@pytest.mark.parametrize("scale", [True, False])
def test_geometric_mtf_matches_a_direct_ray_sum(no_grad, scale):
    lens, field = CookeTriplet(), (0, 1)
    lens.wavelengths.wavelengths[0].weight = 2.0
    mtf = GeometricMTF(
        lens, [field], "all", num_rays=40, num_points=200, max_freq=100, scale=scale
    )
    frequency = _np(mtf.freq)
    fnos = {
        point.value: float(_np(get_working_FNO(lens, (0, 0), point.value)))
        for point in lens.wavelengths.wavelengths
    }
    for azimuth in AXES:
        total, power = 0.0, 0.0
        for point in lens.wavelengths.wavelengths:
            rays = lens.trace(*field, point.value, 40, "uniform")
            lit = _np(rays.i) > 0
            position = _np(rays.y if azimuth == "tangential" else rays.x)[lit]
            otf = np.mean(np.exp(-2j * np.pi * np.outer(frequency, position)), axis=1)
            if scale:
                ratio = frequency * point.value * 1e-3 * fnos[point.value]
                otf = otf * _circular(ratio)
            share = point.weight * np.sum(_np(rays.i)[lit])
            total, power = total + share * otf, power + share
        # The histogram has 201 bins over a spot of 0.05 mm.
        assert_allclose(mtf.mtf[0][AXES[azimuth]], abs(total) / power, atol=1e-3)
    assert_allclose(mtf.cutoff_freq, 1 / (0.48e-3 * fnos[0.48]))


class _LongPassPlate(AbsorbingGlass):
    """A plate that lets no light through below ``edge`` (in micrometers)."""

    def __init__(self, edge):
        super().__init__(1.5)
        self.edge = edge

    def _calculate_k(self, wavelength, **kwargs):
        return be.where(be.as_array_1d(wavelength) < self.edge, 1.0, 0.0)


@pytest.mark.parametrize("scale", [True, False])
def test_geometric_mtf_of_wavelengths_without_light(no_grad, scale):
    """A blocked wavelength does not count, and without any light the MTF is 0."""
    options = {"num_rays": 24, "num_points": 32, "max_freq": 100, "scale": scale}

    def curves(edge, wavelength):
        lens = _ideal_lens(absorbing=False)
        lens.surfaces[1].material_post = _LongPassPlate(edge)
        mtf = GeometricMTF(lens, [(0, 0)], wavelength, **options)
        return [_np(curve) for curve in mtf.mtf[0]]

    for curve, expected in zip(
        curves(0.5, [0.45, 0.65]), curves(0.5, 0.65), strict=True
    ):
        assert_allclose(curve, expected, atol=1e-6)
    for curve in curves(1.0, [0.45, 0.65]):
        assert_allclose(curve, np.zeros(32), atol=0)


# --- agreement of the engines and with OpticStudio --------------------------


def test_matches_opticstudio(no_grad):
    """The published on-axis values, at the tolerance of their validation case."""
    from .validation.cases_published import (
        opticstudio_double_gauss_polychromatic_mtf as case,
    )

    mtf = FFTMTF(DoubleGauss(), [(0, 0)], "all", num_rays=128, grid_size=1024)
    values = np.interp([10, 20, 30, 40, 50], *_curve(mtf, "tangential"))
    # Observed: 0.0060. The mean of the monochromatic MTFs, without the glass
    # absorption of Optiland, is 0.0051 away. The primary wavelength is 0.046 away.
    assert_allclose(values, case()[1], rtol=0, atol=0.01)


@pytest.mark.parametrize(
    "field, polarized", [((0, 1), False), ((0.7, 0.4), False), ((0, 1), True)]
)
def test_engines_agree_as_well_as_for_one_wavelength(no_grad, field, polarized):
    lens = CookeTriplet()
    lens.set_aperture("EPD", 4)  # a PSF that fits into the Huygens window
    if polarized:
        lens.updater.set_polarization(PolarizationState(is_polarized=False))
    values = [point.value for point in lens.wavelengths.wavelengths]
    residuals = []
    for wavelength in (*values, "all"):
        fft = FFTMTF(lens, [field], wavelength, num_rays=24, grid_size=64)
        huygens = HuygensMTF(lens, [field], wavelength, num_rays=24, image_size=64)
        assert ("Vectorial" in type(fft).__name__) is polarized
        assert ("Vectorial" in type(huygens).__name__) is polarized
        errors = []
        for azimuth in AXES:
            frequency, curve = _curve(fft, azimuth)
            other = np.interp(frequency, *_curve(huygens, azimuth))
            errors.append(np.max(np.abs(curve - other)[frequency < 100]))
        residuals.append(max(errors))
    *single, poly = residuals
    # Observed: 0.059, from the light outside the Huygens window of 64 pixels.
    assert max(single) < 0.07
    # The Huygens window is set by the shortest wavelength. For the others it holds
    # fewer Airy rings, and the light outside is inversely proportional to it.
    assert poly <= max(single) * max(values) / min(values)


# --- weights and arguments --------------------------------------------------


@pytest.mark.parametrize("cls, options", ENGINES)
def test_weights(no_grad, cls, options):
    lens, field = DoubleGauss(), (0, 0.7)
    poly = _curve(cls(lens, [field], "all", **options), "tangential")[1]
    # All weights of the lens are 1, as those of a list.
    listed = cls(lens, [field], DG_WAVELENGTHS, **options)
    assert listed.wavelength == DG_WAVELENGTHS if cls is not GeometricMTF else True
    assert_allclose(_curve(listed, "tangential")[1], poly)

    for point in lens.wavelengths.wavelengths:
        point.weight = 7.0
    scaled = cls(lens, [field], "all", **options)
    assert_allclose(_curve(scaled, "tangential")[1], poly)

    lens.wavelengths.wavelengths[0].weight = 0.0
    reduced = cls(lens, [field], "all", **options)
    pair = cls(lens, [field], DG_WAVELENGTHS[1:], **options)
    assert_allclose(_curve(reduced, "tangential")[1], _curve(pair, "tangential")[1])
    assert_allclose(reduced.max_freq, pair.max_freq)
    assert np.max(np.abs(_curve(reduced, "tangential")[1] - poly)) > 1e-3


def test_weights_of_sampled_mtf(no_grad):
    lens, field = DoubleGauss(), (0, 0.7)
    arguments = ([15.0, 45.0], "tangential", 32)
    poly = _sampled(lens, field, "all", *arguments)
    assert_allclose(_sampled(lens, field, DG_WAVELENGTHS, *arguments), poly)
    for point, weight in zip(lens.wavelengths.wavelengths, (0, 7, 7), strict=True):
        point.weight = float(weight)
    pair = _sampled(lens, field, DG_WAVELENGTHS[1:], *arguments)
    assert_allclose(_sampled(lens, field, "all", *arguments), pair)
    assert np.max(np.abs(pair - poly)) > 1e-3


def test_reference_wavelength_describes_the_attributes(no_grad):
    """The primary wavelength if it is included, otherwise the first one."""
    lens, options = DoubleGauss(), {"num_rays": 32}
    blue, green, red = DG_WAVELENGTHS
    for wavelength, value in (
        ("all", green),
        ([red, green], green),
        ([red, blue], red),
    ):
        poly, single = (
            FFTMTF(lens, [(0, 0.7)], w, **options) for w in (wavelength, value)
        )
        assert poly.resolved_wavelength == value
        assert poly.wavelength == wavelength
        assert_allclose(poly.FNO[0], single.FNO[0])
        assert_allclose(poly.psf[0], single.psf[0])
        poly, single = (
            SampledMTF(lens, (0, 0.7), w, **options) for w in (wavelength, value)
        )
        assert poly.wavelength == value
        assert_allclose(poly.opd_waves, single.opd_waves)
        assert_allclose(poly.otf_at_zero, single.otf_at_zero)
    # The MTF does not depend on the choice of the origin.
    pair = [FFTMTF(lens, [(0, 0.7)], w, **options) for w in ([red, blue], [blue, red])]
    assert_allclose(pair[0].mtf[0][0], pair[1].mtf[0][0])


@pytest.mark.parametrize("cls", [FFTMTF, HuygensMTF, GeometricMTF, SampledMTF])
def test_invalid_spectra(no_grad, cls):
    lens = DoubleGauss()
    field = (0, 0) if cls is SampledMTF else [(0, 0)]
    with pytest.raises(ValueError, match="weight above zero"):
        cls(lens, field, [])
    with pytest.raises(ValueError, match="Invalid wavelength string"):
        cls(lens, field, "blue")
    for point in lens.wavelengths.wavelengths:
        point.weight = 0.0
    with pytest.raises(ValueError, match="weight above zero"):
        cls(lens, field, "all")


def test_sampled_mtf_uses_replaced_attributes(no_grad):
    """The public attributes stay the inputs of `calculate_mtf`."""
    mtf = SampledMTF(DoubleGauss(), (0, 0.7), "primary", num_rays=32)
    other = SampledMTF(DoubleGauss(), (0, 0.7), 0.4861, num_rays=32)
    before = _np(mtf.calculate_mtf([(0, 30.0)])[0])
    mtf.P1, mtf.zernike_fit = other.P1, other.zernike_fit
    assert abs(_np(mtf.calculate_mtf([(0, 30.0)])[0]) - before) > 1e-3
    mtf.otf_at_zero = 0
    assert _np(mtf.calculate_mtf([(0, 30.0)])[0]) == 0.0


def test_defaults_stay_monochromatic(no_grad):
    for cls, options in (param.values for param in ENGINES):
        default = cls(DoubleGauss(), [(0, 0)], **options)
        primary = cls(DoubleGauss(), [(0, 0)], "primary", **options)
        assert_bits_equal(default.mtf[0][0], primary.mtf[0][0])


# --- plots and other users --------------------------------------------------


@pytest.mark.parametrize("cls, options", ENGINES)
def test_reference_curve_is_the_mean_of_the_limits(no_grad, cls, options):
    optic = _ideal_lens(absorbing=True)
    figure, axes = cls(optic, wavelength="all", **options).view(add_reference=True)
    frequency, curve = axes.lines[-1].get_data()
    plt.close(figure)
    fno = WORKING_FNO
    # All rays cross the plate along the axis, so the shares are exact. The
    # tolerance is for the rounded F-number.
    assert_allclose(curve, _ideal(True, frequency, fno), rtol=0, atol=1e-5)
    assert_allclose(frequency[-1], 1 / (0.45e-3 * fno))


def test_through_focus(no_grad):
    lens = DoubleGauss()
    options = {"num_steps": 3, "fields": [(0, 0.7)], "num_rays": 32}
    scan = ThroughFocusMTF(lens, 20.0, wavelength="all", **options)
    expected = _sampled(lens, (0, 0.7), "all", [20.0], "tangential", 32)[0]
    assert_allclose(scan.results[1][0]["tangential"], expected)

    figure, axes = scan.view()
    assert "0.486, 0.588, 0.656" in axes.get_title()
    plt.close(figure)


@pytest.mark.parametrize("method", ["sampled", "geometric"])
@pytest.mark.parametrize("wavelength", ["all", DG_WAVELENGTHS[:2]])
def test_operand_matches_the_analysis(no_grad, method, wavelength):
    lens = DoubleGauss()
    lens.wavelengths.wavelengths[0].weight = 0.4
    for azimuth, axis in AXES.items():
        value = ImageQualityOperand.mtf(
            lens, 0, 0.7, wavelength, 30.0, azimuth, method, 32
        )
        if method == "sampled":
            expected = _sampled(lens, (0, 0.7), wavelength, [30.0], azimuth, 32)[0]
        else:
            mtf = GeometricMTF(lens, [(0, 0.7)], wavelength, 32, max_freq=30.0)
            expected = mtf.mtf[0][axis][-1]
        assert_allclose(value, expected)


def test_operand_in_an_optimization(set_test_backend):
    """The spectrum is weighted inside the operand, not again by the merit function."""
    lens = DoubleGauss()
    for point, weight in zip(lens.wavelengths.wavelengths, (0.5, 2, 3), strict=True):
        point.weight = float(weight)
    problem = OptimizationProblem()
    data = {"optic": lens, "Hx": 0, "Hy": 0, "wavelength": "all"}
    data |= {"frequency": 40.0, "num_rays": 16}
    problem.add_operand("mtf", target=1.0, weight=2.0, input_data=data)
    listed = data | {"wavelength": DG_WAVELENGTHS}
    problem.add_operand("mtf", target=1.0, weight=0.0, input_data=listed)
    assert problem.operands[0].effective_weight() == 2.0
    assert problem.operands[1].effective_weight() == 0.0
    before = float(_np(problem.operands[0].value))
    assert_allclose(problem.sum_squared(), (2 * (1 - before)) ** 2)
    problem.add_variable(lens, "thickness", surface_number=len(lens.surfaces) - 2)
    OptimizerGeneric(problem).optimize(maxiter=1)
    assert float(_np(problem.operands[0].value)) > before + 0.01


# --- gradient ---------------------------------------------------------------


@pytest.mark.parametrize("engine", ["operand", "fft"])
def test_torch_gradient_matches_finite_difference(engine, request):
    """Off axis, the MTF depends on the radius through the lateral color as well."""
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    request.addfinalizer(lambda: be.set_backend("numpy"))
    be.set_precision("float64")
    be.grad_mode.enable()

    def evaluate(radius):
        lens = DoubleGauss()
        lens.surfaces[5].geometry.radius = radius
        if engine == "operand":
            return ImageQualityOperand.mtf(lens, 0.7, 0.4, "all", 30.0, num_rays=32)
        mtf = FFTMTF(lens, [(0.7, 0.4)], "all", num_rays=32, grid_size=64)
        return mtf.mtf[0][0][5]

    start = float(DoubleGauss().surfaces[5].geometry.radius.detach())
    radius = torch.tensor(start, dtype=torch.float64, requires_grad=True)
    (gradient,) = torch.autograd.grad(evaluate(radius), radius)
    assert torch.isfinite(gradient)
    step = 1e-5
    upper, lower = (
        float(evaluate(torch.tensor(start + s, dtype=torch.float64)).detach())
        for s in (step, -step)
    )
    assert_allclose(gradient, (upper - lower) / (2 * step), rtol=1e-4)
