"""Thermal and internal-transmission contracts for native DataMaterial definitions."""

from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import optiland.backend as be
from optiland._epoch import evaluation_epoch
from optiland.environment import EnvironmentalConditions, kohlrausch_refractive_index
from optiland.materials import (
    BaseMaterial,
    DataMaterial,
    Material,
    MaterialAtConditions,
)
from optiland.materials.thermal import air_index
from tests.utils import assert_allclose


def _nbk7_data_material() -> tuple[Material, DataMaterial]:
    catalog = Material("N-BK7", catalog="schott")
    coeffs = [float(c) for c in be.to_numpy(catalog.coefficients).ravel()]
    therm = [float(c) for c in be.to_numpy(catalog.thermdispcoef).ravel()]
    native = DataMaterial.from_coefficients(
        "formula 2",
        coeffs,
        wavelength_range=(0.3, 2.5),
        thermal={
            "kind": "schott",
            "reference_temperature_c": float(catalog._t0),
            "coefficients": therm,
        },
        name="N-BK7 native",
    )
    return catalog, native


def test_schott_thermal_matches_material_file_and_analytic_formula(set_test_backend):
    catalog, native = _nbk7_data_material()
    waves = np.array([[0.45, 0.55], [0.65, 1.05]])
    temp_c, pressure_atm = 45.0, 1.25

    expected = catalog.n(be.asarray(waves), temperature=temp_c, pressure=pressure_atm)
    actual = native.n(be.asarray(waves), temperature=temp_c, pressure=pressure_atm)
    assert_allclose(actual, expected)

    # Default pressure is 1.0 atm; temperature=None returns base index.
    assert_allclose(
        native.n(0.55, temperature=temp_c),
        native.n(0.55, temperature=temp_c, pressure=1.0),
    )
    assert_allclose(native.n(0.55), catalog.n(0.55))
    assert_allclose(
        native.n(0.55, temperature=catalog._t0, pressure=1.0), catalog.n(0.55)
    )

    # Shared Kohlrausch air evaluator agrees with environment module directly.
    n_air_direct = kohlrausch_refractive_index(
        be.asarray(waves),
        EnvironmentalConditions(temperature=temp_c, pressure=pressure_atm * 101325.0),
    )
    assert_allclose(air_index(be.asarray(waves), temp_c, pressure_atm), n_air_direct)


def test_constant_thermal_matches_analytic_expectation(set_test_backend):
    t0 = 20.0
    dn_dt = 1.2e-5
    material = DataMaterial.from_coefficients(
        "formula 5",
        [1.5, 0.01, -2.0],
        thermal={
            "kind": "constant",
            "reference_temperature_c": t0,
            "dn_dt": dn_dt,
        },
    )
    w = 0.55
    temp_c, pressure_atm = 60.0, 0.8
    n_air_ref = air_index(w, t0, 1.0)
    n_air_sys = air_index(w, temp_c, pressure_atm)
    w_rel = w * n_air_sys / n_air_ref
    base_n = 1.5 + 0.01 / w_rel**2
    expected = (base_n * n_air_ref + dn_dt * (temp_c - t0)) / n_air_sys
    assert_allclose(material.n(w, temperature=temp_c, pressure=pressure_atm), expected)

    # Vacuum limit (pressure = 0 atm): n_air_sys == 1.0.
    w_vac = w / n_air_ref
    expected_vac = (1.5 + 0.01 / w_vac**2) * n_air_ref + dn_dt * (temp_c - t0)
    assert_allclose(material.n(w, temperature=temp_c, pressure=0.0), expected_vac)


def test_corning_thermal_matches_integrated_polynomial(set_test_backend):
    t0 = 22.0
    c = (9.39e-6, 2.35e-8, -1.32e-11, 3.03e-7, -4.45e-10, 1.42e-13)
    material = DataMaterial.from_coefficients(
        "formula 5",
        [1.46],
        thermal={
            "kind": "corning",
            "reference_temperature_c": t0,
            "coefficients": c,
        },
    )
    waves = np.array([0.4, 0.55, 1.0])
    temp_c, pressure_atm = 72.0, 1.1
    n_air_ref = air_index(be.asarray(waves), t0, 1.0)
    n_air_sys = air_index(be.asarray(waves), temp_c, pressure_atm)
    dt = temp_c - t0
    dt2 = 0.5 * (temp_c**2 - t0**2)
    dt3 = (temp_c**3 - t0**3) / 3.0
    dn_abs = (c[0] * dt + c[1] * dt2 + c[2] * dt3) + (
        c[3] * dt + c[4] * dt2 + c[5] * dt3
    ) / be.asarray(waves) ** 2
    expected = (1.46 * n_air_ref + dn_abs) / n_air_sys
    assert_allclose(
        material.n(be.asarray(waves), temperature=temp_c, pressure=pressure_atm),
        expected,
    )

    # Reducing Corning to c0 only matches ConstantThermal.
    corning_const = DataMaterial.from_coefficients(
        "formula 5",
        [1.46],
        thermal={
            "kind": "corning",
            "reference_temperature_c": t0,
            "coefficients": [c[0], 0.0, 0.0, 0.0, 0.0, 0.0],
        },
    )
    const_mat = DataMaterial.from_coefficients(
        "formula 5",
        [1.46],
        thermal={"kind": "constant", "reference_temperature_c": t0, "dn_dt": c[0]},
    )
    assert_allclose(
        corning_const.n(0.55, temperature=temp_c, pressure=pressure_atm),
        const_mat.n(0.55, temperature=temp_c, pressure=pressure_atm),
    )


def test_transmission_quadratic_stencil_tie_breaking_and_beer_conversion(
    set_test_backend,
):
    # Exact quadratic reproduction on interior and boundary points.
    samples_w = [0.4, 0.5, 0.6, 0.8]
    quad = lambda w: 0.9 - 0.5 * (w - 0.6) ** 2
    thickness_mm = 10.0
    material = DataMaterial.from_samples(
        [0.3, 1.0],
        [1.6, 1.4],
        extinction={
            "kind": "internal_transmission",
            "wavelengths_um": samples_w,
            "values": [quad(w) for w in samples_w],
            "thickness_mm": thickness_mm,
        },
    )
    query = np.array([0.4, 0.45, 0.55, 0.7, 0.8])
    expected_t = quad(query)
    expected_k = -query * np.log(expected_t) / (4.0 * math.pi * 1000.0 * thickness_mm)
    assert_allclose(material.internal_transmission(be.asarray(query)), expected_t)
    assert_allclose(material.k(be.asarray(query)), expected_k)

    # Exact binary-float tie-breaking toward shorter wavelengths at (0.5 + 1.25)/2 = 0.875.
    tie_mat = DataMaterial.from_samples(
        [0.4, 1.5],
        [1.5, 1.5],
        extinction={
            "kind": "internal_transmission",
            "wavelengths_um": [0.5, 0.75, 1.0, 1.25],
            "values": [0.6, 0.8, 0.8, 0.2],
            "thickness_mm": 5.0,
        },
    )
    # Shorter triple (0.5, 0.75, 1.0) at 0.875:
    # l0 = -0.125, l1 = 0.75, l2 = 0.375 -> 0.6*(-0.125) + 0.8*0.75 + 0.8*0.375 = 0.825.
    assert_allclose(tie_mat.internal_transmission(0.875), 0.825)

    # Non-uniform grid: nearest 3 to 0.89 are (0.9, 0.91, 0.92), not (0.1, 0.9, 0.91).
    nonuniform = DataMaterial.from_samples(
        [0.1, 1.0],
        [1.5, 1.5],
        extinction={
            "kind": "internal_transmission",
            "wavelengths_um": [0.1, 0.9, 0.91, 0.92],
            "values": [0.2, 0.8, 0.82, 0.84],
            "thickness_mm": 10.0,
        },
    )
    # Linear values on (0.9, 0.91, 0.92) with slope 2 -> at 0.89 gives 0.78.
    assert_allclose(nonuniform.internal_transmission(0.89), 0.78)

    # Two-sample fallback uses linear interpolation.
    two_pt = DataMaterial.from_samples(
        [0.4, 0.8],
        [1.5, 1.5],
        extinction={
            "kind": "internal_transmission",
            "wavelengths_um": [0.4, 0.8],
            "values": [0.5, 0.9],
            "thickness_mm": 10.0,
        },
    )
    assert_allclose(two_pt.internal_transmission(0.6), 0.7)


def test_transmission_independent_support_zero_transparent_and_zero_thickness(
    set_test_backend,
):
    material = DataMaterial.from_samples(
        [0.3, 1.0],
        [1.6, 1.4],
        extinction={
            "kind": "internal_transmission",
            "wavelengths_um": [0.4, 0.5, 0.6],
            "values": [0.0, 0.5, 1.0],
            "thickness_mm": 10.0,
        },
        bounds="clamp",
    )
    assert material.spectral_range("n") == (0.3, 1.0)
    assert material.spectral_range("k") == (0.4, 0.6)

    # Queries outside transmission support are rejected even with bounds="clamp".
    assert_allclose(material.n(0.35), 1.6 - 0.2 * (0.05 / 0.7))
    with pytest.raises(ValueError, match="range"):
        material.k(0.35)
    with pytest.raises(ValueError, match="range"):
        material.internal_transmission(0.65)

    # Exact transparent limit (T == 1.0 -> k == +0.0, T(d) == 1.0).
    k_trans = float(be.to_numpy(material.k(0.6)).item())
    assert k_trans == 0.0 and not math.copysign(1.0, k_trans) < 0
    assert_allclose(material.internal_transmission(0.6, thickness_mm=25.0), 1.0)

    # Zero transmission is retained in native data & internal_transmission,
    # but k() fails because finite k cannot represent T == 0.
    assert_allclose(material.internal_transmission(0.4), 0.0)
    assert_allclose(material.internal_transmission(0.4, thickness_mm=20.0), 0.0)
    with pytest.raises(ValueError, match="Zero internal transmission"):
        material.k(0.4)

    # Exact zero-thickness limit returns 1.0 even at absorbing / zero-T wavelengths.
    assert_allclose(material.internal_transmission(0.4, thickness_mm=0.0), 1.0)
    assert_allclose(material.internal_transmission(0.5, thickness_mm=0.0), 1.0)

    # Transparent material (no extinction) gives exact 1.0 at any nonnegative thickness.
    clear = DataMaterial.from_coefficients("formula 5", [1.5])
    assert_allclose(clear.internal_transmission(0.55), 1.0)
    assert_allclose(clear.internal_transmission(0.55, thickness_mm=0.0), 1.0)


def test_transmission_rejects_overshoot_and_undershoot(set_test_backend):
    overshoot = DataMaterial.from_samples(
        [0.3, 0.8],
        [1.5, 1.5],
        extinction={
            "kind": "internal_transmission",
            "wavelengths_um": [0.4, 0.5, 0.6],
            "values": [0.9, 1.0, 0.99],
            "thickness_mm": 10.0,
        },
    )
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        overshoot.k(0.52)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        overshoot.internal_transmission(0.52)

    undershoot = DataMaterial.from_samples(
        [0.3, 0.8],
        [1.5, 1.5],
        extinction={
            "kind": "internal_transmission",
            "wavelengths_um": [0.4, 0.5, 0.6],
            "values": [0.0, 0.01, 0.9],
            "thickness_mm": 10.0,
        },
    )
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        undershoot.k(0.45)


def test_transmission_precision_collapse_is_rejected(set_test_backend):
    is_torch = be.get_backend() == "torch"
    if is_torch:
        be.set_precision("float32")
    try:
        waves = [0.50000000000001, 0.50000000000002, 0.6]
        material = DataMaterial.from_samples(
            [0.4, 0.8],
            [1.5, 1.5],
            extinction={
                "kind": "internal_transmission",
                "wavelengths_um": waves,
                "values": [0.8, 0.8, 0.8],
                "thickness_mm": 10.0,
            },
        )
        if is_torch:
            with pytest.raises(ValueError, match="distinct.*backend precision"):
                material.k(0.55)
        else:
            assert be.all(be.isfinite(material.k(0.55)))
    finally:
        if is_torch:
            be.set_precision("float64")


@pytest.mark.parametrize(
    "thermal",
    [
        {
            "kind": "schott",
            "reference_temperature_c": 20.0,
            "coefficients": [1.86e-6, 1.31e-8, -1.37e-11, 4.34e-7, 6.27e-10, 0.17],
        },
        {"kind": "constant", "reference_temperature_c": 20.0, "dn_dt": 1.2e-5},
        {
            "kind": "corning",
            "reference_temperature_c": 20.0,
            "coefficients": [9.39e-6, 2.35e-8, -1.32e-11, 3.03e-7, -4.45e-10, 1.42e-13],
        },
    ],
)
def test_torch_gradients_through_thermal_and_transmission(thermal, set_test_backend):
    if be.get_backend() != "torch":
        pytest.skip("Torch gradient contract")
    import torch

    material = DataMaterial.from_coefficients(
        "formula 5",
        [1.5, 0.01, -2.0],
        extinction={
            "kind": "internal_transmission",
            "wavelengths_um": [0.4, 0.55, 0.7],
            "values": [0.7, 0.9, 0.85],
            "thickness_mm": 10.0,
        },
        thermal=thermal,
    )
    # Warm scalar caches before requesting independent gradients.
    material.n(0.5, temperature=50.0, pressure=1.1)
    material.k(0.5)

    eps = 1e-6
    for _ in range(2):
        w = torch.tensor([0.5, 0.6], dtype=torch.float64, requires_grad=True)
        n_val = material.n(w, temperature=50.0, pressure=1.1)
        n_val.sum().backward()
        fd_n = (
            material.n(w.detach() + eps, temperature=50.0, pressure=1.1)
            - material.n(w.detach() - eps, temperature=50.0, pressure=1.1)
        ) / (2 * eps)
        torch.testing.assert_close(w.grad, fd_n, rtol=1e-5, atol=1e-8)

        w2 = torch.tensor([0.5, 0.6], dtype=torch.float64, requires_grad=True)
        material.k(w2).sum().backward()
        fd_k = (material.k(w2.detach() + eps) - material.k(w2.detach() - eps)) / (
            2 * eps
        )
        torch.testing.assert_close(w2.grad, fd_k, rtol=1e-5, atol=1e-10)


def test_mutation_isolation_and_native_json_roundtrip(set_test_backend):
    t_waves = [0.6, 0.4, 0.5]
    t_vals = [0.9, 0.0, 0.8]
    coeffs = [1.86e-6, 1.31e-8, -1.37e-11, 4.34e-7, 6.27e-10, 0.17]
    material = DataMaterial.from_coefficients(
        "formula 5",
        [1.5, 0.01, -2.0],
        wavelength_range=(0.3, 2.0),
        extinction={
            "kind": "internal_transmission",
            "wavelengths_um": t_waves,
            "values": t_vals,
            "thickness_mm": 10.0,
        },
        thermal={
            "kind": "schott",
            "reference_temperature_c": 20.0,
            "coefficients": coeffs,
        },
        bounds="clamp",
        name="roundtrip",
    )
    t_waves[0] = 0.99
    t_vals[1] = 0.5
    coeffs[0] = 999.0

    encoded = material.to_dict()
    encoded["definition"]["thermal"]["coefficients"][0] = -1.0
    encoded["definition"]["extinction"]["values"][0] = 0.5

    payload = json.loads(json.dumps(material.to_dict(), allow_nan=False))
    restored = BaseMaterial.from_dict(payload)
    assert isinstance(restored, DataMaterial)
    assert restored.definition == material.definition
    assert restored.bounds == "clamp"
    assert_allclose(
        restored.n(0.55, temperature=55.0, pressure=1.2),
        material.n(0.55, temperature=55.0, pressure=1.2),
    )
    assert_allclose(restored.k(0.55), material.k(0.55))
    assert_allclose(restored.internal_transmission(0.4), 0.0)

    with pytest.raises(FrozenInstanceError):
        material.definition.thermal.coefficients = (0.0,) * 6  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        material.definition.extinction.thickness_mm = 20.0  # type: ignore[misc]


def test_epoch_and_material_at_conditions_caching(set_test_backend):
    _, native = _nbk7_data_material()
    cold = MaterialAtConditions(native, temperature=0.0, pressure=1.0)
    hot = MaterialAtConditions(native, temperature=80.0, pressure=1.5)
    with evaluation_epoch():
        n_cold_1 = native.n(0.55, temperature=0.0, pressure=1.0)
        n_hot_1 = native.n(0.55, temperature=80.0, pressure=1.5)
        n_cold_2 = native.n(0.55, temperature=0.0, pressure=1.0)
        assert_allclose(n_cold_1, n_cold_2)
        assert float(be.to_numpy(n_cold_1).item()) != float(be.to_numpy(n_hot_1).item())
        assert_allclose(cold.n(0.55), n_cold_1)
        assert_allclose(hot.n(0.55), n_hot_1)


@pytest.mark.parametrize(
    "bad_extra",
    [
        {"thermal": "not_a_dict"},
        {"thermal": {"kind": "unknown"}},
        {
            "thermal": {
                "kind": "schott",
                "reference_temperature_c": 20.0,
                "coefficients": [1.0, 2.0],
            }
        },
        {
            "thermal": {
                "kind": "schott",
                "reference_temperature_c": -300.0,
                "coefficients": [0.0] * 6,
            }
        },
        {
            "thermal": {
                "kind": "constant",
                "reference_temperature_c": 20.0,
                "dn_dt": True,
            }
        },
        {
            "thermal": {
                "kind": "corning",
                "reference_temperature_c": 20.0,
                "coefficients": [0.0] * 5,
            }
        },
        {
            "extinction": {
                "kind": "internal_transmission",
                "wavelengths_um": [0.4, 0.8],
                "values": [0.5, 1.1],
                "thickness_mm": 10.0,
            }
        },
        {
            "extinction": {
                "kind": "internal_transmission",
                "wavelengths_um": [0.4, 0.8],
                "values": [0.5, 0.9],
                "thickness_mm": 0.0,
            }
        },
        {
            "extinction": {
                "kind": "internal_transmission",
                "wavelengths_um": [0.4, 0.8],
                "values": [0.5, 0.9],
                "thickness_mm": -5.0,
            }
        },
    ],
)
def test_invalid_thermal_and_transmission_definitions_are_rejected(bad_extra):
    base = {
        "dispersion": {"kind": "formula", "formula": "formula 5", "coefficients": [1.5]}
    }
    with pytest.raises(ValueError):
        DataMaterial({**base, **bad_extra})


def test_invalid_runtime_thermal_conditions_are_rejected(set_test_backend):
    material = DataMaterial.from_coefficients(
        "formula 5",
        [1.5],
        thermal={
            "kind": "schott",
            "reference_temperature_c": 20.0,
            "coefficients": [1e-6, 0.0, 0.0, 1e-7, 0.0, 0.55],
        },
    )
    with pytest.raises(ValueError, match="Temperature"):
        material.n(0.5, temperature=float("nan"))
    with pytest.raises(ValueError, match="Pressure"):
        material.n(0.5, temperature=30.0, pressure=-0.1)
    with pytest.raises(ValueError, match="non-positive denominator"):
        material.n(0.5, temperature=-300.0, pressure=1.0)
    # Pole at wavelength == lambda_tk == 0.55
    with pytest.raises(ValueError, match="non-finite"):
        material.n(0.55, temperature=30.0, pressure=1.0)
