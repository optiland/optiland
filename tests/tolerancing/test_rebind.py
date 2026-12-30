"""Tests for reading the nominal design again: rebind()."""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest

import optiland.backend as be
from optiland.multiconfig import MultiConfiguration
from optiland.samples.objectives import CookeTriplet
from optiland.tolerancing import (
    Distribution,
    EndPoint,
    MultiConfigTolerancing,
    Parabolic,
    RangeSampler,
    ToleranceType,
    Tolerancing,
    TruncatedNormal,
    Uniform,
    tolerance_registry,
)
from optiland.tolerancing.monte_carlo import MonteCarlo
from tests.utils import assert_allclose

ARGUMENTS = {
    "radius": {"surface_number": 1},
    "fringes": {"surface_number": 1},
    "irregularity": {"surface_number": 1},
    "conic": {"surface_number": 1},
    "thickness": {"surface_number": 2, "adjust": 4},
    "surface_decenter": {"surface_number": 1, "axis": "y"},
    "surface_tilt": {"surface_number": 1, "axis": "x"},
    "element_decenter": {"first": 1, "last": 2, "axis": "x"},
    "element_tilt": {"first": 1, "last": 2, "axis": "y"},
    "element_roll": {"first": 1, "last": 2},
    "index": {"surface_number": 1},
    "abbe": {"surface_number": 1},
}


def _state(optic) -> np.ndarray:
    """Radius, conic, index and pose of every surface."""
    rows = []
    for surface in optic.surfaces:
        geometry = surface.geometry
        cs = geometry.cs
        values = [geometry.radius, getattr(geometry, "k", 0.0)]
        values += [cs.x, cs.y, cs.z, cs.rx, cs.ry, cs.rz]
        values += [surface.material_post.n(0.55)]
        rows.append([float(np.ravel(be.to_numpy(be.array(v)))[0]) for v in values])
    return np.nan_to_num(np.array(rows), posinf=1e99, neginf=-1e99)


def _redesign(optic) -> None:
    optic.updater.set_radius(25.0, 1)
    optic.updater.set_conic(-0.2, 1)
    optic.updater.set_thickness(5.0, 2)
    optic.updater.set_thickness(4.5, 4)
    optic.updater.set_index(1.7, 1)
    optic.surfaces[1].geometry.cs.y = be.array(0.01)
    optic.surfaces[1].geometry.cs.rx = be.array(0.002)


def test_every_registered_type_is_covered():
    assert set(ARGUMENTS) == set(tolerance_registry.names())


@pytest.mark.parametrize("name", [n for n in ARGUMENTS if n != "abbe"])
def test_reset_restores_the_new_design(set_test_backend, name):
    lens = CookeTriplet()
    tolerancing = Tolerancing(lens)
    tolerance = tolerancing.add_tolerance(name, 0.01, **ARGUMENTS[name])
    _redesign(lens)
    expected = _state(lens)
    tolerancing.rebind()
    tolerance.apply_value(0.005)
    tolerancing.reset()
    assert_allclose(_state(lens), expected, rtol=1e-6)


def test_abbe_takes_the_new_glass(set_test_backend):
    lens = CookeTriplet()
    tolerance = Tolerancing(lens).add_tolerance("abbe", 0.1, surface_number=1)
    glass = lens.surfaces[5].material_post.__class__("N-BK7")
    lens.updater.set_material(glass, 1)
    tolerance.rebind()
    tolerance.apply_value(0.05)
    tolerance.reset()
    assert lens.surfaces[1].material_post is glass


def test_default_semi_aperture_follows_the_design(set_test_backend):
    lens = CookeTriplet()
    tolerancing = Tolerancing(lens)
    default = tolerancing.add_tolerance("fringes", 1, surface_number=6)
    given = tolerancing.add_tolerance("fringes", 1, surface_number=6, semi_aperture=7.0)
    before = default.type.semi_aperture
    lens.set_aperture("EPD", 5.0)
    tolerancing.rebind()
    assert default.type.semi_aperture < before
    assert given.type.semi_aperture == 7.0


def _problem(lens) -> Tolerancing:
    tolerancing = Tolerancing(lens)
    tolerancing.add_operand(
        "rms_spot_size",
        {
            "optic": lens,
            "surface_number": -1,
            "Hx": 0,
            "Hy": 0,
            "num_rays": 3,
            "wavelength": 0.55,
            "distribution": "hexapolar",
        },
        target=0.0,
    )
    tolerancing.add_tolerance("thickness", 0.01, surface_number=2)
    tolerancing.add_perturbation("conic", RangeSampler(0, 0.1, 2), surface_number=5)
    tolerancing.add_compensator("thickness", surface_number=6)
    return tolerancing


def test_monte_carlo_keeps_the_new_design(set_test_backend):
    lens = CookeTriplet()
    tolerancing = _problem(lens)
    lens.updater.set_thickness(5.0, 2)  # toleranced
    lens.updater.set_thickness(41.0, 6)  # compensator
    lens.updater.set_conic(-0.3, 5)  # perturbation
    expected = _state(lens)
    tolerancing.rebind()
    MonteCarlo(tolerancing).run(2, seed=1)
    assert_allclose(_state(lens), expected, rtol=1e-6)


@pytest.mark.parametrize(
    "duplicate", [copy.deepcopy, lambda t: pickle.loads(pickle.dumps(t))]
)
def test_copies_rebind_to_their_own_lens(duplicate):
    be.set_backend("numpy")
    lens = CookeTriplet()
    original = _problem(lens)
    twin = duplicate(original)
    twin.optic.updater.set_thickness(5.0, 2)
    twin.rebind()
    twin.perturbations[0].apply_value(0.01)
    twin.reset()
    assert_allclose(twin.optic.surfaces.get_thickness(2)[0], 5.0)
    original.reset()
    assert_allclose(lens.surfaces.get_thickness(2)[0], 6.00755)


def test_rebind_refuses_an_applied_deviation(set_test_backend):
    lens = CookeTriplet()
    tolerancing = _problem(lens)
    tolerance = tolerancing.perturbations[0]
    tolerance.apply_value(0.01)
    with pytest.raises(RuntimeError, match="Thickness S2"):
        tolerancing.rebind()
    with pytest.raises(RuntimeError, match="Thickness S2"):
        tolerance.rebind()
    tolerancing.reset()
    assert_allclose(lens.surfaces.get_thickness(2)[0], 6.00755)


def test_failed_rebind_changes_nothing(set_test_backend):
    lens = CookeTriplet()
    tolerancing = Tolerancing(lens)
    tolerancing.add_tolerance("thickness", 0.01, surface_number=2)
    tolerancing.add_tolerance("radius", 0.01, surface_number=1)
    before = _state(lens)
    lens.updater.set_thickness(5.0, 2)
    lens.updater.set_radius(be.inf, 1)
    with pytest.raises(ValueError):
        tolerancing.rebind()
    tolerancing.reset()
    assert_allclose(_state(lens), before)


def test_rebind_leaves_the_graph_of_the_optimization():
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    try:
        lens = CookeTriplet()
        tolerancing = _problem(lens)
        value = torch.tensor(41.0, requires_grad=True) * 1.0
        variable = tolerancing.compensator.variables[0]
        variable.update(value)
        assert variable.value.requires_grad
        tolerancing.rebind()
        assert not be.array(variable.initial_value).requires_grad
        assert_allclose(variable.initial_value, 41.0)
    finally:
        be.set_backend("numpy")


def test_custom_type_rebinds_without_extra_code(set_test_backend):
    class Custom(ToleranceType):
        label = "custom"

        def __init__(self, optic, surface_number):
            super().__init__(optic)
            self.nominal = optic.surfaces.get_thickness(surface_number)[0]

        def apply(self, delta):
            pass

        def reset(self):
            pass

    lens = CookeTriplet()
    custom = Custom(lens, surface_number=2)
    lens.updater.set_thickness(5.0, 2)
    custom.rebind()
    assert_allclose(custom.nominal, 5.0)
    assert custom.path_change(None) is None


def test_multi_configuration_is_refused(set_test_backend):
    tolerancing = MultiConfigTolerancing(MultiConfiguration(CookeTriplet()))
    tolerancing.add_tolerance("thickness", 0.01, surface_number=2)
    with pytest.raises(NotImplementedError, match="new MultiConfigTolerancing"):
        tolerancing.rebind()


class _Triangle(Distribution):
    """Has no closed form of its own."""

    def sample(self, rng, minus, plus):
        return float(rng.triangular(minus, minus, plus))


@pytest.mark.parametrize(
    ("distribution", "mean", "std"),
    [
        (TruncatedNormal(), 1.0, 0.8796256610342398),
        (TruncatedNormal(num_sigma=6), 1.0, 1 / 3),
        (Uniform(), 1.0, 2 / np.sqrt(3)),
        (Parabolic(), 1.0, 2 * np.sqrt(0.6)),
        (EndPoint(), 1.0, 2.0),
        (_Triangle(), 1 / 3, 4 / np.sqrt(18)),
    ],
)
def test_moments(distribution, mean, std):
    result = distribution.moments(-1.0, 3.0)
    tolerance = 0.02 if isinstance(distribution, _Triangle) else 1e-6
    assert result == pytest.approx((mean, std), abs=tolerance)
    rng = np.random.default_rng(3)
    draws = [distribution.sample(rng, -1.0, 3.0) for _ in range(20_000)]
    assert (np.mean(draws), np.std(draws)) == pytest.approx((mean, std), abs=0.04)
