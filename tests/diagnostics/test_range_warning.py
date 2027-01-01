from __future__ import annotations

import warnings

import pytest

import optiland.backend as be
from optiland.analysis import SpotDiagram
from optiland.materials import Material
from optiland.materials.warnings import OptilandMaterialWarning
from optiland.mtf import FFTMTF
from optiland.optic import Optic
from optiland.rays.ray_aiming._warnings import silence_aiming_warnings
from optiland.samples.objectives import CookeTriplet
from optiland.wavefront import OPD


def _singlet(material: Material, wavelength: float) -> Optic:
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(
        index=1, radius=100, thickness=4, material=material, is_stop=True
    )
    optic.surfaces.add(index=2, thickness=60)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 5.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.wavelengths.add(wavelength, is_primary=True)
    return optic


def _range_warnings(function) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function()
    return [
        str(w.message)
        for w in caught
        if issubclass(w.category, OptilandMaterialWarning)
        # Not the warning that a material has no extinction data.
        and "outside the data range" in str(w.message)
    ]


@pytest.mark.parametrize(
    "analysis",
    [
        SpotDiagram,
        lambda optic: OPD(optic, (0, 0), 12.0),
        lambda optic: FFTMTF(optic, num_rays=32),
    ],
)
def test_analysis_warns_once_per_lens(set_test_backend, analysis):
    optic = _singlet(Material("N-BK7", catalog="schott"), 12.0)
    (message,) = _range_warnings(lambda: analysis(optic))
    assert "N-BK7" in message
    assert "12 µm" in message
    assert _range_warnings(lambda: analysis(optic)) == []


def test_new_wavelength_warns_again(set_test_backend):
    optic = _singlet(Material("N-BK7", catalog="schott"), 0.55)
    assert _range_warnings(lambda: SpotDiagram(optic)) == []
    assert len(_range_warnings(lambda: SpotDiagram(optic, wavelengths=[12.0]))) == 1
    assert len(_range_warnings(lambda: SpotDiagram(optic, wavelengths=[13.0]))) == 1


def test_infrared_lens_is_silent_in_its_range(set_test_backend):
    # The Abbe number needs visible indices, which germanium data do not cover.
    optic = _singlet(Material("Ge", reference="Burnett"), 10.0)

    def use():
        optic.surfaces.abbe()
        SpotDiagram(optic)

    assert _range_warnings(use) == []


def test_silent_in_optimization_runs(set_test_backend):
    optic = _singlet(Material("N-BK7", catalog="schott"), 12.0)

    def use():
        with silence_aiming_warnings():
            SpotDiagram(optic)

    assert _range_warnings(use) == []
    assert len(_range_warnings(lambda: SpotDiagram(optic))) == 1


def test_silent_on_visible_lens(set_test_backend):
    assert _range_warnings(lambda: SpotDiagram(CookeTriplet())) == []
