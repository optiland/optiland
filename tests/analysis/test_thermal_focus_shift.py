"""Tests for ThermalFocusShift analysis."""

from __future__ import annotations

from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import optiland.backend as be
from optiland.analysis import ThermalFocusShift
from optiland.materials import MaterialAtConditions
from optiland.samples.objectives import CookeTriplet
from tests.environment.test_thermal import REFERENCE, WAVELENGTH, _bk7_singlet
from tests.utils import assert_allclose

matplotlib.use("Agg")


def test_zero_at_reference_temperature(set_test_backend):
    lens = _bk7_singlet()
    analysis = ThermalFocusShift(
        lens,
        temperatures=[0.0, REFERENCE, 60.0],
        mount_cte=23.6e-6,
    )
    assert_allclose(analysis.data["defocus"][1], 0.0, atol=1e-10)
    assert_allclose(analysis.data["focal_length_change"][1], 0.0, atol=1e-10)


def test_zero_at_custom_reference_temperature(set_test_backend):
    lens = _bk7_singlet()
    ref = 25.0
    analysis = ThermalFocusShift(
        lens,
        temperatures=[ref],
        reference_temperature=ref,
        mount_cte=23.6e-6,
    )
    assert_allclose(analysis.data["defocus"][0], 0.0, atol=1e-10)
    assert_allclose(analysis.data["focal_length_change"][0], 0.0, atol=1e-10)


def test_nbk7_singlet_analytic_defocus(set_test_backend):
    """Analytic check for an N-BK7 singlet in an aluminium mount (20 -> 60 °C).

    In the thin-lens limit, heating by ``dT`` shifts the focal length by:

        df = f * (alpha_glass - (dn/dT) / (n - 1)) * dT

    while the aluminium mount moves the image plane behind the lens by:

        dL = alpha_mount * L * dT

    where ``L`` is the nominal lens-to-image distance (back focal distance).
    Because positive defocus means the focus lies behind the image surface:

        defocus_analytic = f * (alpha_glass - (dn/dT) / (n - 1)) * dT
                           - alpha_mount * L * dT

    Expected value is approximately -0.087 mm (-87 µm).
    """
    alpha_mount = 23.6e-6
    delta_t = 40.0
    lens = _bk7_singlet()

    analysis = ThermalFocusShift(
        lens,
        temperatures=[REFERENCE + delta_t],
        mount_cte=alpha_mount,
    )

    f_nom = float(be.to_numpy(lens.paraxial.f2()).reshape(-1)[0])
    length_l = float(be.to_numpy(lens.surfaces[2].thickness).reshape(-1)[0])

    glass = lens.surfaces[1].material_post
    n_ref = float(
        be.to_numpy(MaterialAtConditions(glass, REFERENCE).n(WAVELENGTH)).reshape(-1)[0]
    )
    n_hot = float(
        be.to_numpy(
            MaterialAtConditions(glass, REFERENCE + delta_t).n(WAVELENGTH)
        ).reshape(-1)[0]
    )
    dndt = (n_hot - n_ref) / delta_t
    alpha_glass = glass.thermal_expansion

    defocus_analytic = (
        f_nom * (alpha_glass - dndt / (n_ref - 1.0)) * delta_t
        - alpha_mount * length_l * delta_t
    )

    defocus_computed = float(be.to_numpy(analysis.data["defocus"][0]))
    assert defocus_computed == pytest.approx(defocus_analytic, rel=0.05)
    assert defocus_computed == pytest.approx(-0.087, abs=0.01)


def test_input_optic_unchanged(set_test_backend):
    lens = _bk7_singlet()
    thicknesses_before = [be.copy(be.asarray(s.thickness)) for s in lens.surfaces]
    radii_before = [be.copy(be.asarray(s.geometry.radius)) for s in lens.surfaces]
    image_z_before = be.copy(be.asarray(lens.surfaces[-1].geometry.cs.z))

    analysis = ThermalFocusShift(lens, mount_cte=23.6e-6)
    # Trigger _generate_data() again explicitly to ensure repeated calls are safe
    analysis._generate_data()

    for s, t_before, r_before in zip(
        lens.surfaces, thicknesses_before, radii_before, strict=True
    ):
        assert_allclose(s.thickness, t_before)
        assert_allclose(s.geometry.radius, r_before)
    assert_allclose(lens.surfaces[-1].geometry.cs.z, image_z_before)


def test_defaults(set_test_backend):
    lens = _bk7_singlet()
    analysis = ThermalFocusShift(lens, mount_cte=23.6e-6)
    temps = analysis.data["temperatures"]
    defocus = analysis.data["defocus"]
    efl_change = analysis.data["focal_length_change"]

    assert be.size(temps) == 9
    assert be.size(defocus) == 9
    assert be.size(efl_change) == 9
    assert_allclose(temps, be.linspace(-20, 60, 9))

    # Defocus should be monotonic in temperature for a singlet in aluminium
    diffs = be.to_numpy(defocus[1:] - defocus[:-1])
    assert (diffs < 0).all()


def test_thermal_kwargs_forwarded(set_test_backend):
    lens = _bk7_singlet()
    a1 = ThermalFocusShift(lens, temperatures=[60.0], mount_cte=0.0)
    a2 = ThermalFocusShift(lens, temperatures=[60.0], mount_cte=23.6e-6)
    d1 = float(be.to_numpy(a1.data["defocus"][0]))
    d2 = float(be.to_numpy(a2.data["defocus"][0]))
    assert d1 != pytest.approx(d2, abs=1e-4)


def test_wavelength_argument(set_test_backend):
    lens = CookeTriplet()
    a_primary = ThermalFocusShift(lens, temperatures=[60.0], mount_cte=23.6e-6)
    a_blue = ThermalFocusShift(
        lens, temperatures=[60.0], wavelength=0.4861, mount_cte=23.6e-6
    )
    assert float(be.to_numpy(a_primary.data["defocus"][0])) != pytest.approx(
        float(be.to_numpy(a_blue.data["defocus"][0])), abs=1e-6
    )

    with pytest.raises(ValueError, match="wavelength"):
        ThermalFocusShift(lens, wavelength="all")


def test_view_smoke(set_test_backend):
    lens = CookeTriplet()
    analysis = ThermalFocusShift(lens, mount_cte=23.6e-6)
    fig, ax = analysis.view(show=False)
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    assert len(fig.axes) == 2
    plt.close(fig)


def test_view_on_existing_figure(set_test_backend):
    lens = CookeTriplet()
    analysis = ThermalFocusShift(lens, mount_cte=23.6e-6)
    existing = plt.figure()
    fig, ax = analysis.view(fig_to_plot_on=existing)
    assert fig is existing
    assert ax in fig.axes
    plt.close(fig)


@patch("matplotlib.pyplot.show")
def test_view_shows_by_default(mock_show, set_test_backend):
    lens = CookeTriplet()
    analysis = ThermalFocusShift(lens, mount_cte=23.6e-6)
    fig, _ = analysis.view()
    mock_show.assert_called_once()
    plt.close(fig)
