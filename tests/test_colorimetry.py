from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import pytest

import optiland.backend as be
from optiland.colorimetry import core
from optiland.colorimetry.plotting import plot_cie_1931_chromaticity_diagram
from tests.utils import assert_allclose

matplotlib.use("Agg")  # use non-interactive backend for testing


@pytest.fixture(autouse=True)
def skip_torch_without_numpy_bridge(set_test_backend):
    if be.get_backend() != "torch":
        return

    import torch

    try:
        _ = torch.tensor([0.0]).numpy()
    except Exception as exc:
        pytest.skip(f"Torch backend unavailable in this env: {exc}")


def _as_float(value):
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def test_spectrum_to_xyz_white_reflectance():
    wavelengths = list(range(380, 781, 5))
    values = [1.0] * len(wavelengths)

    X, Y, Z = core.spectrum_to_xyz(wavelengths=wavelengths, values=values)
    x, y, _ = core.xyz_to_xyY(X, Y, Z)
    r, g, b = core.xyz_to_srgb(X, Y, Z)

    assert_allclose(Y, 100.0, rtol=1e-6, atol=1e-6)
    assert abs(_as_float(x) - 0.3127385736725134) < 1e-6
    assert abs(_as_float(y) - 0.32905204701686674) < 1e-6
    # Just below 255 before quantization (r 254.995, b 254.97), so white is white
    assert _as_float(r) == 255
    assert _as_float(g) == 255
    assert _as_float(b) == 255


def test_spectrum_to_xyz_requires_visible_range():
    wavelengths = list(range(420, 701, 10))
    values = [1.0] * len(wavelengths)

    with pytest.raises(ValueError, match="does not cover"):
        core.spectrum_to_xyz(wavelengths=wavelengths, values=values)


def test_spectrum_to_xyz_illuminant_length_check():
    wavelengths = list(range(380, 781, 5))
    values = [1.0] * len(wavelengths)
    illuminant = [1.0] * (len(wavelengths) - 1)

    with pytest.raises(ValueError, match="Illuminant must have the same size"):
        core.spectrum_to_xyz(
            wavelengths=wavelengths,
            values=values,
            illuminant=illuminant,
        )


def test_xyz_to_xyY_vectorized_inputs():
    xyz = be.array(
        [
            [41.24, 21.26, 1.93],
            [35.76, 71.52, 11.92],
        ]
    )

    x, y, Y = core.xyz_to_xyY(xyz)

    xy_sum = xyz[:, 0] + xyz[:, 1] + xyz[:, 2]
    expected_x = xyz[:, 0] / xy_sum
    expected_y = xyz[:, 1] / xy_sum

    assert_allclose(x, expected_x)
    assert_allclose(y, expected_y)
    assert_allclose(Y, xyz[:, 1])


def test_xyz_to_xyY_handles_zero_sum():
    x, y, Y = core.xyz_to_xyY(0.0, 0.0, 0.0)

    assert _as_float(Y) == 0.0
    assert abs(_as_float(x) - 0.3127) < 1e-6
    assert abs(_as_float(y) - 0.3290) < 1e-6


def test_xyz_to_srgb_white_point():
    # D65 white point in XYZ (scaled for Y=100)
    X, Y, Z = 95.047, 100.0, 108.883
    r, g, b = core.xyz_to_srgb(X, Y, Z)

    r_val = _as_float(r)
    g_val = _as_float(g)
    b_val = _as_float(b)

    assert 254 <= r_val <= 255
    assert 254 <= g_val <= 255
    assert 254 <= b_val <= 255


@pytest.mark.parametrize("level", [0, 1, 13, 117, 118, 200, 254, 255])
def test_xyz_to_srgb_recovers_an_encoded_grey_level(level):
    # Decode the 8-bit grey level with the inverse sRGB transfer function and
    # scale the D65 white point with it. Encoding must return the same level,
    # also for a luminance a quarter of a code value to either side.
    def decode(code):
        c = code / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    for offset in (-0.25, 0.0, 0.25):
        linear = decode(level + offset)
        rgb = core.xyz_to_srgb(95.047 * linear, 100.0 * linear, 108.883 * linear)
        assert [_as_float(c) for c in rgb] == [level] * 3


def test_xyz_to_xyY_packed_scalar_raises():
    with pytest.raises(ValueError, match="Scalar input requires X, Y, Z arguments"):
        core.xyz_to_xyY(1.0)


def test_xyz_to_xyY_packed_first_axis_shape3():
    xyz = be.array(
        [
            [41.24, 35.76],
            [21.26, 71.52],
            [1.93, 11.92],
        ]
    )

    x, y, Y = core.xyz_to_xyY(xyz)

    expected_x = xyz[0] / (xyz[0] + xyz[1] + xyz[2])
    expected_y = xyz[1] / (xyz[0] + xyz[1] + xyz[2])

    assert_allclose(x, expected_x)
    assert_allclose(y, expected_y)
    assert_allclose(Y, xyz[1])


def test_xyz_to_xyY_packed_middle_axis_shape3():
    xyz = be.array(
        [
            [
                [41.24, 35.76],
                [21.26, 71.52],
                [1.93, 11.92],
            ],
            [
                [19.01, 20.00],
                [20.00, 21.00],
                [21.99, 22.00],
            ],
        ]
    )

    x, y, Y = core.xyz_to_xyY(xyz)

    X_expected = xyz[:, 0, :]
    Y_expected = xyz[:, 1, :]
    Z_expected = xyz[:, 2, :]
    denom = X_expected + Y_expected + Z_expected

    assert_allclose(x, X_expected / denom)
    assert_allclose(y, Y_expected / denom)
    assert_allclose(Y, Y_expected)


def test_xyz_to_xyY_packed_without_axis_3_raises():
    xyz = be.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="dimension of size 3"):
        core.xyz_to_xyY(xyz)


def test_xyz_to_srgb_clip_fallback_without_astype():
    r, g, b = core.xyz_to_srgb(95.047, 100.0, 108.883)

    assert 0 <= _as_float(r) <= 255
    assert 0 <= _as_float(g) <= 255
    assert 0 <= _as_float(b) <= 255


@pytest.mark.parametrize(
    ("wavelength", "dominant"),
    [(0.6563, 0), (0.5461, 1), (0.4861, 2)],
    ids=["C-red", "e-green", "F-blue"],
)
def test_wavelength_to_srgb_dominant_channel(wavelength, dominant):
    rgb = core.wavelength_to_srgb(wavelength)

    assert all(type(channel) is float for channel in rgb)
    assert all(0.0 <= channel <= 1.0 for channel in rgb)
    assert rgb[dominant] == 1.0
    assert all(rgb[i] < 1.0 for i in range(3) if i != dominant)


def test_wavelength_to_srgb_is_normalized_over_the_whole_visible_range():
    # The CIE values near both ends are tiny; they must not round to black.
    for nm in range(380, 781):
        rgb = core.wavelength_to_srgb(nm / 1000)
        assert max(rgb) == 1.0, nm
        assert min(rgb) >= 0.0, nm


@pytest.mark.parametrize(
    ("wavelength", "expected"),
    [(0.450, (0.310, 0.0, 1.0)), (0.600, (1.0, 0.277, 0.0))],
)
def test_wavelength_to_srgb_keeps_the_hue(wavelength, expected):
    # Expected: the published CIE 1931 values at this wavelength through the
    # IEC 61966-2-1 matrix, normalized before the transfer function. Clipping the
    # peak channel instead gives 0.42 (450 nm) and 0.43 (600 nm).
    rgb = core.wavelength_to_srgb(wavelength)

    assert_allclose(be.array(rgb), be.array(expected), atol=0.04, rtol=0.0)


def test_wavelength_to_srgb_interpolates_between_table_entries():
    below, between, above = (
        core.wavelength_to_srgb(wavelength)[1] for wavelength in (0.587, 0.5875, 0.588)
    )

    assert above < between < below


@pytest.mark.parametrize("wavelength", [0.3799, 0.7801, 1.55, float("nan")])
def test_wavelength_to_srgb_outside_visible_range_raises(wavelength):
    with pytest.raises(ValueError, match="outside the visible range"):
        core.wavelength_to_srgb(wavelength)


def test_plot_cie_1931_diagram_no_legend():
    fig, ax = plot_cie_1931_chromaticity_diagram(show_legend=False)
    assert fig is not None
    assert ax is not None
    assert ax.get_legend() is None
    plt.close(fig)


def test_plot_cie_1931_diagram_with_legend():
    fig, ax = plot_cie_1931_chromaticity_diagram(color="contour", show_legend=True)
    assert fig is not None
    assert ax is not None
    assert ax.get_legend() is not None
    plt.close(fig)


def test_plot_cie_1931_diagram_fill_mode():
    fig, ax = plot_cie_1931_chromaticity_diagram(color="fill", show_legend=False)
    assert fig is not None
    assert ax is not None
    assert len(ax.images) == 1
    plt.close(fig)


def test_plot_cie_1931_diagram_no_mode_with_existing_axes():
    fig, ax = plt.subplots(figsize=(6, 6))
    fig2, ax2 = plot_cie_1931_chromaticity_diagram(ax=ax, color="no", show_legend=True)
    assert fig2 is fig
    assert ax2 is ax
    assert ax.get_legend() is not None
    plt.close(fig)
