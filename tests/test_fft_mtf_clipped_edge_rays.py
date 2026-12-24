"""FFT MTF and PSF calibration with clipped or non-finite edge rays (issue #1339)."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

import optiland.backend as be
from optiland.mtf import FFTMTF
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.psf import FFTPSF, MMDFTPSF
from optiland.psf._fft_sampling import pupil_direction_matrix, pupil_frequency_steps
from optiland.samples.objectives import CookeTriplet
from tests.utils import assert_allclose

WAVELENGTH = 0.6328
# Edge-ray order used by the MTF frequency calibration: chief, +Y, -Y, +X, -X.
PX = [0.0, 0.0, 0.0, 1.0, -1.0]
PY = [0.0, 1.0, -1.0, 0.0, 0.0]

pytestmark = pytest.mark.parametrize(
    "set_test_backend",
    be.list_available_backends(),
    indirect=True,
    ids=[f"backend={b}" for b in be.list_available_backends()],
)


def _singlet(r_max=None, image_radius=np.inf):
    """Singlet with a 10 degree field; r_max clips surface 2 (None: no aperture).

    r_max=5.0 clips only the +Y edge ray of the 10 degree field; r_max=4.5
    clips all four edge rays but leaves the chief ray.
    """
    aperture = None if r_max is None else RadialAperture(r_max=r_max, r_min=0.0)
    optic = Optic()
    optic.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    optic.surfaces.add(
        index=1, radius=102.4, thickness=3.58, material="N-BK7", is_stop=True
    )
    optic.surfaces.add(index=2, radius=-102.4, thickness=98.806, aperture=aperture)
    optic.surfaces.add(index=3, radius=image_radius)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=10.0)
    optic.wavelengths.add(WAVELENGTH, is_primary=True)
    return optic


def _poison(
    optic, indices, fields=("x", "y", "z", "L", "M", "N", "i"), pair_limit=None
):
    """Make the 5-ray edge traces return NaN for the given ray indices.

    The pupil grid trace is never touched. The 2-ray symmetric retraces the FFT
    calibration makes at a reduced pupil fraction are left alone unless
    ``pair_limit`` is given: then every such ray beyond that fraction is NaN
    (``pair_limit=0.0`` poisons them all). ``fields`` names the ray attributes
    that are set to NaN.
    """
    original = optic.trace_generic

    def trace_generic(*args, **kwargs):
        rays = original(*args, **kwargs)
        px = be.to_numpy(kwargs.get("Px", []))
        py = be.to_numpy(kwargs.get("Py", []))
        bad = None
        if px.size == 5:
            bad = indices
        elif px.size == 2 and pair_limit is not None:
            bad = [k for k in range(2) if max(abs(px[k]), abs(py[k])) > pair_limit]
        if bad:
            for name in fields:
                data = be.to_numpy(getattr(rays, name)).copy()
                data[bad] = np.nan
                setattr(rays, name, be.array(data))
        return rays

    optic.trace_generic = trace_generic
    return optic


def _messages_of(function):
    """Result of a function and its frequency-axis warning messages."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function()
    caught = [w for w in caught if "frequency axis" in str(w.message)]
    assert all(w.category is UserWarning for w in caught)
    return result, [str(w.message) for w in caught]


def _mtf_and_warnings(optic):
    """FFTMTF at the 10 degree field and its frequency-axis warning messages."""
    return _messages_of(lambda: FFTMTF(optic, fields=[(0.0, 1.0)]))


def _assert_fractions(messages, **expected):
    """Exactly one warning per named axis, each naming its pupil fraction."""
    found = {}
    for message in messages:
        assert "field (0.0, 1.0)" in message
        axis, fraction = re.search(
            r"MTF (\w+) frequency axis.*pupil fraction (\d\.\d+)", message
        ).groups()
        found[axis] = float(fraction)
    assert len(messages) == len(found)
    assert found == expected


def _intensity(optic, field=(0.0, 1.0)):
    rays = optic.trace_generic(
        *field, Px=be.array(PX), Py=be.array(PY), wavelength=WAVELENGTH
    )
    return be.to_numpy(rays.i)


def _directions(optic, field=(0.0, 1.0)):
    rays = optic.trace_generic(
        *field, Px=be.array(PX), Py=be.array(PY), wavelength=WAVELENGTH
    )
    return np.stack([be.to_numpy(a) for a in (rays.L, rays.M, rays.N)], axis=-1)


def _step(diff, n_rays):
    """Image-space frequency step for a direction difference on a flat image."""
    bandwidth = np.hypot(diff[0], diff[1])  # drop the image-normal (Z) component
    return bandwidth / ((n_rays - 1) * WAVELENGTH * 1e-3)


def test_clean_lens_is_unchanged(set_test_backend):
    """Reference values were taken from upstream master before this change."""
    optic = CookeTriplet()
    mtf = FFTMTF(optic)
    steps = [
        (5.797285689389743, 5.797285689389743),
        (5.258226945851494, 5.644128495203525),
        (4.7857063493957765, 5.4614046155862415),
    ]
    for k in range(len(mtf.resolved_fields)):
        assert_allclose(mtf._frequency_steps[k][0], steps[k][0], rtol=1e-9, atol=0)
        assert_allclose(mtf._frequency_steps[k][1], steps[k][1], rtol=1e-9, atol=0)
    assert_allclose(
        mtf.mtf[1][0][[1, 5, 20]],
        [0.914633421771287, 0.2774208707755274, 0.008832745653056568],
        rtol=1e-6,
        atol=1e-9,
    )
    assert_allclose(
        mtf.mtf[2][1][[1, 5, 20]],
        [0.9402329099863617, 0.3349603227795208, 0.07432294583596011],
        rtol=1e-6,
        atol=1e-9,
    )


@pytest.mark.parametrize("make_optic", [CookeTriplet, _singlet])
def test_normal_lens_does_not_warn(set_test_backend, make_optic):
    _, messages = _mtf_and_warnings(make_optic())
    assert messages == []


def _symmetric_diff(optic, axis, frac, field=(0.0, 1.0)):
    """Independent (d(+p) - d(-p)) / p from a direct trace, and both intensities."""
    px, py = (0.0, frac) if axis == "y" else (frac, 0.0)
    rays = optic.trace_generic(
        *field,
        Px=be.array([px, -px]),
        Py=be.array([py, -py]),
        wavelength=WAVELENGTH,
    )
    d = np.stack([be.to_numpy(a) for a in (rays.L, rays.M, rays.N)], axis=-1)
    return (d[0] - d[1]) / frac, be.to_numpy(rays.i)


def test_one_clipped_edge_ray_is_retraced_symmetrically(set_test_backend):
    """A pair with one clipped ray is retraced at a reduced pupil fraction."""
    optic = _singlet(5.0)
    assert _intensity(optic).tolist()[1] == 0.0  # +Y edge ray is clipped
    assert (_intensity(optic)[[0, 2, 3, 4]] > 0).all()
    mtf, messages = _mtf_and_warnings(optic)
    n = mtf.num_rays
    for frac in (0.95, 0.9, 0.8, 0.7, 0.5):
        diff, inten = _symmetric_diff(optic, "y", frac)
        if (inten > 0).all():
            break
    _assert_fractions(messages, tangential=frac)
    assert_allclose(mtf.freq_tang[0][1], _step(diff, n), rtol=1e-9, atol=0)
    d = _directions(optic)
    doubled = _step(2 * (d[2] - d[0]), n)  # the retired one-ray-against-chief rule
    assert abs(float(be.to_numpy(mtf.freq_tang[0][1])) - doubled) > 1e-5 * doubled
    # The sagittal pair is complete and keeps the plain two-ray difference.
    assert_allclose(mtf.freq_sag[0][1], _step(d[3] - d[4], n), rtol=1e-9, atol=0)
    assert np.isfinite(be.to_numpy(mtf.mtf[0][0])).all()


def test_one_nan_edge_ray_gives_finite_axis_and_mtf(set_test_backend):
    optic = _poison(_singlet(), [1])
    mtf, messages = _mtf_and_warnings(optic)
    _assert_fractions(messages, tangential=0.95)
    assert np.isfinite(be.to_numpy(mtf.freq_tang[0])).all()
    assert np.isfinite(be.to_numpy(mtf.freq_sag[0])).all()
    assert np.isfinite(be.to_numpy(mtf.mtf[0][0])).all()
    assert np.isfinite(be.to_numpy(mtf.mtf[0][1])).all()


def test_pair_with_no_usable_rays_raises_instead_of_borrowing_an_axis(
    set_test_backend,
):
    optic = _poison(_singlet(), [1, 2], pair_limit=0.0)
    with pytest.raises(ValueError, match="raytrace errors"):
        FFTMTF(optic, fields=[(0.0, 1.0)])


def test_all_edge_rays_clipped_are_retraced_inside_the_aperture(set_test_backend):
    """Both pairs fall back to the largest pupil fraction that still transmits."""
    clipped = _singlet(4.5)
    assert (_intensity(clipped)[1:] == 0).all()
    mtf, messages = _mtf_and_warnings(clipped)
    _assert_fractions(messages, tangential=0.8, sagittal=0.9)
    n = mtf.num_rays
    for axis, steps, expected in (
        ("y", mtf.freq_tang[0], 0.8),
        ("x", mtf.freq_sag[0], 0.9),
    ):
        for frac in (0.95, 0.9, 0.8, 0.7, 0.5):
            diff, inten = _symmetric_diff(clipped, axis, frac)
            if (inten > 0).all():
                break
        assert frac == expected  # larger fractions still reach the 4.5 aperture
        assert_allclose(steps[1], _step(diff, n), rtol=1e-9, atol=0)


@pytest.mark.parametrize(
    "pair_limit,frac", [(None, 0.95), (0.93, 0.9), (0.85, 0.8), (0.75, 0.7), (0.6, 0.5)]
)
def test_largest_usable_pupil_fraction_is_used(set_test_backend, pair_limit, frac):
    optic = _poison(_singlet(), [2], pair_limit=pair_limit)
    mtf, messages = _mtf_and_warnings(optic)
    _assert_fractions(messages, tangential=frac)
    diff, _ = _symmetric_diff(_singlet(), "y", frac)
    assert_allclose(mtf.freq_tang[0][1], _step(diff, mtf.num_rays), rtol=1e-9, atol=0)


def test_fully_clipped_pair_uses_its_finite_rays_not_the_other_axis(
    set_test_backend,
):
    """No reduced pair is usable: the finite clipped full-pupil pair is used."""
    reference = _singlet()
    d = _directions(reference)
    optic = _singlet()
    inner = optic.trace_generic

    def trace_generic(*args, **kwargs):
        rays = inner(*args, **kwargs)
        px = be.to_numpy(kwargs.get("Px", []))
        data = be.to_numpy(rays.i).copy()
        if px.size == 5:
            data[[1, 2]] = 0.0  # both tangential edge rays clipped
        elif px.size == 2 and px[0] == 0.0:
            data[:] = 0.0  # and every tangential reduced pair too
        rays.i = be.array(data)
        return rays

    optic.trace_generic = trace_generic
    mtf, messages = _mtf_and_warnings(optic)
    assert len(messages) == 1
    assert "tangential" in messages[0]
    assert "clipped full-pupil edge rays" in messages[0]
    n = mtf.num_rays
    assert_allclose(mtf.freq_tang[0][1], _step(d[1] - d[2], n), rtol=1e-9, atol=0)
    assert_allclose(mtf.freq_sag[0][1], _step(d[3] - d[4], n), rtol=1e-9, atol=0)
    tang = float(be.to_numpy(mtf.freq_tang[0][1]))
    sag = float(be.to_numpy(mtf.freq_sag[0][1]))
    assert abs(tang - sag) > 1e-4 * sag  # the two bandwidths really differ


def test_missing_chief_ray_raises(set_test_backend):
    optic = _singlet(image_radius=-60.0)
    mtf = FFTMTF(optic, fields=[(0.0, 1.0)])
    _poison(optic, [0])
    with pytest.raises(ValueError, match="raytrace errors"):
        mtf._get_mtf_frequency_steps((0.0, 1.0))


def test_steps_raise_when_no_edge_ray_is_finite(set_test_backend):
    optic = _singlet()
    mtf = FFTMTF(optic, fields=[(0.0, 1.0)])
    _poison(optic, [1, 2, 3, 4], pair_limit=0.0)
    with pytest.raises(ValueError, match="raytrace errors"):
        mtf._get_mtf_frequency_steps((0.0, 1.0))


def test_position_only_nan_edge_ray_is_left_out(set_test_backend):
    """A ray that missed a surface may keep finite-looking direction data."""
    nan_pos = _poison(_singlet(), [1], fields=("x", "y", "z"))
    nan_all = _poison(_singlet(), [1])
    mtf_pos, messages = _mtf_and_warnings(nan_pos)
    mtf_all, _ = _mtf_and_warnings(nan_all)
    _assert_fractions(messages, tangential=0.95)
    steps_pos, steps_all = mtf_pos._frequency_steps[0], mtf_all._frequency_steps[0]
    assert_allclose(steps_pos[0], steps_all[0], rtol=1e-12, atol=0)


@pytest.mark.parametrize("psf_class", [FFTPSF, MMDFTPSF])
@pytest.mark.parametrize(
    "lens,fractions",
    [
        (lambda: _singlet(5.0), {"tangential": 0.9}),
        (lambda: _singlet(4.5), {"tangential": 0.8, "sagittal": 0.9}),
        (lambda: _poison(_singlet(), [1]), {"tangential": 0.95}),
    ],
    ids=["one-clipped", "all-clipped", "one-nan"],
)
def test_psf_has_the_calibration_of_the_mtf(
    set_test_backend, psf_class, lens, fractions
):
    """The PSF pitch follows the MTF steps, with one warning for each axis."""
    n, size = 64, 128
    mtf, _ = _messages_of(
        lambda: FFTMTF(lens(), fields=[(0.0, 1.0)], num_rays=n, grid_size=size)
    )
    tangential, sagittal = (float(step) for step in mtf._frequency_steps[0])

    def build_and_measure():
        grid = "grid_size" if psf_class is FFTPSF else "image_size"
        psf = psf_class(lens(), (0.0, 1.0), WAVELENGTH, num_rays=n, **{grid: size})
        return psf, [psf._get_psf_units(psf.psf) for _ in range(2)][1]

    (psf, extent), messages = _messages_of(build_and_measure)
    _assert_fractions(messages, **fractions)
    assert np.isfinite(be.to_numpy(psf.psf)).all()
    if psf_class is FFTPSF:
        expected = (1e3 / sagittal, 1e3 / tangential)
    else:  # square pixels, set by the larger step
        expected = (1e3 / max(tangential, sagittal),) * 2
    assert_allclose(extent, expected, rtol=1e-9, atol=0)


@pytest.mark.parametrize("psf_class", [FFTPSF, MMDFTPSF])
def test_polychromatic_psf_uses_the_same_calibration(set_test_backend, psf_class):
    """A clipped edge ray warns at each wavelength and gives the same pitch."""
    optic = _singlet(r_max=5.0)
    grid = "grid_size" if psf_class is FFTPSF else "image_size"

    def results(wavelength):
        psf = psf_class(optic, (0, 1), wavelength, num_rays=32, **{grid: 64})
        return psf, psf._get_pixel_pitch()[:2]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        single, single_pitch = results(WAVELENGTH)
        double, double_pitch = results([WAVELENGTH, WAVELENGTH])
    assert_allclose(double_pitch, single_pitch)
    assert_allclose(double.psf, single.psf, rtol=0, atol=1e-10)

    _, messages = _messages_of(lambda: results([0.5, WAVELENGTH]))
    assert len(messages) == 2  # one for each wavelength


@pytest.mark.parametrize("r_max", [5.0, 4.5])
def test_direction_matrix_has_the_frequency_steps(set_test_backend, r_max):
    """On a flat image, its columns are the steps, also for replaced pairs."""
    optic = _singlet(r_max)
    (tangential, sagittal), _ = _messages_of(
        lambda: pupil_frequency_steps(optic, (0.0, 1.0), WAVELENGTH, 3)
    )
    matrix, messages = _messages_of(
        lambda: pupil_direction_matrix(optic, (0.0, 1.0), WAVELENGTH)
    )
    assert messages == []  # the steps already give the warnings
    norms = np.linalg.norm(be.to_numpy(matrix), axis=0) / (WAVELENGTH * 1e-3)
    assert_allclose(norms, [float(sagittal), float(tangential)], rtol=1e-9, atol=0)
