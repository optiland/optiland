"""Tests for the warning about keyword arguments that no wavefront strategy uses."""

from __future__ import annotations

import warnings

import pytest

from optiland.mtf import FFTMTF, ScalarFFTMTF
from optiland.psf import (
    FFTPSF,
    MMDFTPSF,
    HuygensPSF,
    ScalarFFTPSF,
    ScalarHuygensPSF,
)
from optiland.rays import PolarizationState
from optiland.samples.objectives import CookeTriplet
from optiland.wavefront import OPD, OPDFan, Wavefront, ZernikeOPD
from optiland.wavefront.strategy import create_strategy

FIELD = (0, 0)
WAVELENGTH = 0.55

# One field and one wavelength each, with the smallest sampling the class accepts.
ANALYSES = {
    "OPD": lambda lens, **kw: OPD(lens, FIELD, WAVELENGTH, 4, **kw),
    "OPDFan": lambda lens, **kw: OPDFan(lens, [FIELD], [WAVELENGTH], 8, **kw),
    "Wavefront": lambda lens, **kw: Wavefront(lens, [FIELD], [WAVELENGTH], 4, **kw),
    "ZernikeOPD": lambda lens, **kw: ZernikeOPD(
        lens, FIELD, WAVELENGTH, num_rings=6, num_terms=9, **kw
    ),
    "ScalarFFTPSF": lambda lens, **kw: ScalarFFTPSF(lens, FIELD, WAVELENGTH, 32, **kw),
    "MMDFTPSF": lambda lens, **kw: MMDFTPSF(lens, FIELD, WAVELENGTH, 32, **kw),
    "ScalarHuygensPSF": lambda lens, **kw: ScalarHuygensPSF(
        lens, FIELD, WAVELENGTH, 16, 16, **kw
    ),
    "ScalarFFTMTF": lambda lens, **kw: ScalarFFTMTF(
        lens, [FIELD], WAVELENGTH, 32, **kw
    ),
}

FACTORIES = {
    "FFTPSF": lambda lens, **kw: FFTPSF(lens, FIELD, WAVELENGTH, 32, **kw),
    "HuygensPSF": lambda lens, **kw: HuygensPSF(lens, FIELD, WAVELENGTH, 16, 16, **kw),
    "FFTMTF": lambda lens, **kw: FFTMTF(lens, [FIELD], WAVELENGTH, 32, **kw),
}


def _unknown_argument_warnings(build, *args, **kwargs) -> list[warnings.WarningMessage]:
    """Return the warnings about unknown keyword arguments that a call gives."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build(*args, **kwargs)
    return [w for w in caught if "Unknown keyword arguments" in str(w.message)]


@pytest.mark.parametrize("name", ANALYSES)
def test_unknown_argument_warns_once(set_test_backend, name):
    caught = _unknown_argument_warnings(ANALYSES[name], CookeTriplet(), typo_arg=3)

    assert len(caught) == 1
    assert caught[0].category is UserWarning
    assert "typo_arg" in str(caught[0].message)
    assert "'chief_ray'" in str(caught[0].message)
    # The warning points at the line of the caller, not into the package.
    assert caught[0].filename == __file__


@pytest.mark.parametrize("polarized", [False, True])
@pytest.mark.parametrize("name", FACTORIES)
def test_factory_forwards_unknown_argument(set_test_backend, name, polarized):
    lens = CookeTriplet()
    if polarized:
        lens.updater.set_polarization(PolarizationState(is_polarized=False))

    caught = _unknown_argument_warnings(FACTORIES[name], lens, typo_arg=3)

    assert len(caught) == 1
    assert caught[0].filename == __file__


def test_mtf_of_many_fields_repeats_the_same_warning(set_test_backend):
    # The MTF builds one PSF per field. Only warnings with the same text and line can
    # be merged by the default filter.
    caught = _unknown_argument_warnings(
        ScalarFFTMTF, CookeTriplet(), num_rays=32, typo_arg=3
    )

    assert len({(str(w.message), w.filename, w.lineno) for w in caught}) == 1


def test_one_warning_lists_all_unknown_arguments(set_test_backend):
    caught = _unknown_argument_warnings(
        ANALYSES["OPD"], CookeTriplet(), num_rings=64, typo_arg=3
    )

    assert len(caught) == 1
    message = str(caught[0].message)
    assert "num_rings, typo_arg" in message
    assert "Use num_rays instead of num_rings" in message


@pytest.mark.parametrize("strategy", ["centroid", "best_fit"])
def test_valid_strategy_option_does_not_warn(set_test_backend, strategy):
    caught = _unknown_argument_warnings(
        ANALYSES["OPD"], CookeTriplet(), strategy=strategy, robust_trim_std=2.0
    )

    assert caught == []


def test_option_of_another_strategy_warns(set_test_backend):
    caught = _unknown_argument_warnings(
        ANALYSES["OPD"], CookeTriplet(), strategy="chief_ray", robust_trim_std=2.0
    )

    assert len(caught) == 1
    assert "robust_trim_std" in str(caught[0].message)
    assert "Did you mean" not in str(caught[0].message)


@pytest.mark.parametrize(
    ("typo", "suggestion"),
    [("robust_trim", "robust_trim_std"), ("afocl", "afocal")],
)
def test_warning_suggests_a_near_name(set_test_backend, typo, suggestion):
    caught = _unknown_argument_warnings(
        create_strategy, "centroid", CookeTriplet(), None, **{typo: 1}
    )

    assert f"Did you mean: {suggestion}?" in str(caught[0].message)
