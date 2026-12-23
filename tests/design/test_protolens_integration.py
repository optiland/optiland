"""End-to-end check against the real protolens package and weights.

Skipped unless protolens is installed and its weight bundle is already on
disk (``PROTOLENS_BUNDLE`` or ``$PROTOLENS_HOME/bundle``); the test never
downloads weights.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import pytest

import optiland.backend as be
from optiland.design import StartingPointError, StartingPoints, starting_points
from optiland.optic import Optic

protolens = pytest.importorskip("protolens")


def _bundle_available() -> bool:
    env = os.environ.get("PROTOLENS_BUNDLE")
    if env:
        return Path(env).is_dir()
    try:
        from protolens import _weights
    except ImportError:
        return False
    return _weights._complete(_weights.cache_dir())


pytestmark = pytest.mark.skipif(
    not _bundle_available(), reason="protolens weights not on disk"
)

METRIC_KEYS = {
    "rms_spot_um",
    "rms_wfe_waves",
    "strehl_est",
    "efl_mm",
    "fno",
    "ttl_mm",
    "bfd_mm",
    "max_distortion_pct",
}
FLAG_KEYS = {"valid", "out_of_domain", "near_known_design", "constraint_violated"}
REQUEST = (2.8, 20.0, 50.0)


@pytest.fixture(scope="module")
def points() -> StartingPoints:
    be.set_backend("numpy")
    be.set_precision("float64")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return starting_points(*REQUEST, n=2, effort="fast", seed=0)


def test_contract_version():
    assert protolens.__optiland_contract__ == 1


def test_returns_optics_at_requested_first_order(points):
    fno, _, efl = REQUEST
    assert 1 <= len(points) <= 2
    for p in points:
        assert isinstance(p.optic, Optic)
        assert p.optic.paraxial.f2() == pytest.approx(efl, rel=0.01)
        assert p.optic.paraxial.FNO() == pytest.approx(fno, rel=0.01)
        assert p.metrics["efl_mm"] == pytest.approx(efl, rel=0.01)
        assert p.metrics["fno"] == pytest.approx(fno, rel=0.01)


def test_metric_and_flag_keys(points):
    for p in points:
        assert set(p.metrics) == METRIC_KEYS
        assert set(p.flags) == FLAG_KEYS
        assert p.flags["valid"]
        assert p.n_elements == len(p.glasses) >= 1


def test_backend_state_unchanged(points):
    be.set_backend("numpy")
    be.set_precision("float32")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            starting_points(*REQUEST, n=1, effort="fast", seed=1)
        assert be.get_backend() == "numpy"
        assert be.get_precision() == 32
    finally:
        be.set_precision("float64")


def test_catalog_restriction():
    from optiland.materials import MaterialRegistry

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pts = starting_points(*REQUEST, n=1, effort="fast", seed=0, catalogs=["SCHOTT"])
    schott = {m.lower() for m in MaterialRegistry.instance().list_materials("schott")}
    for p in pts:
        assert p.glasses
        assert all(g.lower() in schott for g in p.glasses), p.glasses


def test_impossible_request_raises_optiland_error():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(StartingPointError):
            starting_points(*REQUEST, n=1, effort="fast", seed=0, max_ttl=1.0)
