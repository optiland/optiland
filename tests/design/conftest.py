"""Fake ``protolens`` module with the interface that ``optiland.design`` uses."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass

import pytest

import optiland.backend as be
from optiland.samples.objectives import CookeTriplet, DoubleGauss


@dataclass
class FakeCandidate:
    optic: object
    metrics: dict
    flags: dict
    n_elements: int
    glasses: list


def make_candidate(optic, n_elements, rms=10.0, **flag_overrides):
    flags = {
        "valid": True,
        "out_of_domain": False,
        "near_known_design": False,
        "constraint_violated": False,
    }
    flags.update(flag_overrides)
    metrics = {
        "rms_spot_um": rms,
        "rms_wfe_waves": 0.1,
        "strehl_est": 0.9,
        "efl_mm": 50.0,
        "fno": 4.0,
        "ttl_mm": 60.0,
        "bfd_mm": 20.0,
        "max_distortion_pct": 0.5,
    }
    return FakeCandidate(optic, metrics, flags, n_elements, ["N-BK7"] * n_elements)


class FakeStartingPointError(RuntimeError):
    """Stands in for ``protolens.StartingPointError``."""


@pytest.fixture
def fake_protolens(monkeypatch, set_test_backend):
    """Install a fake protolens; ``module.calls`` records each call."""
    module = types.ModuleType("protolens")
    module.__optiland_contract__ = 1
    module.StartingPointError = FakeStartingPointError
    module.calls = []
    module.result = None

    def design(fno, hfov, efl, **kwargs):
        module.calls.append({"fno": fno, "hfov": hfov, "efl": efl, **kwargs})
        if module.result is not None:
            return module.result(fno, hfov, efl, kwargs)
        return [
            make_candidate(CookeTriplet(), 3, rms=5.0),
            make_candidate(DoubleGauss(), 6, rms=8.0),
        ]

    module.design = design
    monkeypatch.setitem(sys.modules, "protolens", module)
    return module


@pytest.fixture(autouse=True)
def _restore_backend():
    yield
    be.set_backend("numpy")
    be.set_precision("float64")  # a hostile fake may leave numpy at float32
