"""C1b: media, coatings and mirror reflectance lowered to checked tables.

Numbers come from SPEC_NSQ_Updates_20261219.md section 5.1 (C1b): one-point
tables for monochromatic scenes, 64 starting points refined by doubling,
|n_table - n_true| <= 1e-6, |R_table - R_true| <= 1e-4, cap 4096.

Kramer Harrison, 2026
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import optiland.backend as be
from optiland.backend.utils import to_numpy
from optiland.coatings import FresnelCoating
from optiland.nonsequential.ir import lower, scene_ir_from_dict, scene_ir_to_dict
from optiland.nonsequential.testing import conformance_scenes
from optiland.nonsequential.ir.tables import (
    K_TOLERANCE,
    MAX_TABLE_POINTS,
    N_TOLERANCE,
    R_TOLERANCE,
    START_TABLE_POINTS,
    AngularSpectralTable,
    SpectralTable,
    TableRefinementError,
    build_angular_table,
    build_spectral_table,
)
from tests.nonsequential._ir_scenes import (
    IR_SCENES,
    add_detector,
    polychromatic_lens,
    spectral_mirror,
)


def _np(x):
    if hasattr(x, "detach"):
        x = x.detach()
    return np.asarray(to_numpy(x), dtype=np.float64)


class TestSpectralTableRefinement:
    def test_monochromatic_span_gives_exact_one_point_table(self):
        table = build_spectral_table(
            lambda wl: 1.5 + 0.0 * wl, (0.55, 0.55), "n", N_TOLERANCE, label="x"
        )
        assert table.wavelengths_um.tolist() == [0.55]
        assert table.evaluate(np.array([0.55, 0.9])).tolist() == [1.5, 1.5]

    def test_starts_at_64_points(self):
        table = build_spectral_table(
            lambda wl: 1.5 + 0.0 * wl, (0.4, 0.8), "n", N_TOLERANCE, label="x"
        )
        assert table.wavelengths_um.size == START_TABLE_POINTS == 64

    def test_doubles_until_midpoints_pass(self):
        # Linear-interpolation error of a*wl^2 is a*h^2/4: a = 0.2 fails at
        # 64 points (h = 0.4/63 -> 2.0e-6) and passes at 128 (5.0e-7).
        table = build_spectral_table(
            lambda wl: 1.5 + 0.2 * wl**2, (0.4, 0.8), "n", N_TOLERANCE, label="x"
        )
        assert table.wavelengths_um.size == 128

    def test_cap_raises_with_worst_offender(self):
        def wiggly(wl):
            return 1.5 + 0.01 * np.sin(5000.0 * wl)

        with pytest.raises(TableRefinementError, match=r"4096 points.*worst") as info:
            build_spectral_table(wiggly, (0.4, 0.8), "n", N_TOLERANCE, label="wig")
        assert "wig" in str(info.value)
        assert MAX_TABLE_POINTS == 4096

    def test_rejects_non_increasing_wavelengths(self):
        with pytest.raises(ValueError, match="strictly increase"):
            SpectralTable(np.array([0.5, 0.5]), np.array([1.0, 1.0]), "n")


class TestAngularTable:
    def test_constant_needs_only_the_cos_endpoints(self):
        table = build_angular_table(
            lambda wl, c: (0.0 * wl + 0.02, 0.0 * wl + 0.97),
            (0.55, 0.55),
            R_TOLERANCE,
            label="x",
        )
        assert table.R.shape == (1, 2)
        R, T = table.evaluate(np.array([0.55, 0.55]), np.array([0.1, 0.9]))
        np.testing.assert_allclose(R, [0.02, 0.02], rtol=1e-15)
        np.testing.assert_allclose(T, [0.97, 0.97], rtol=1e-15)

    def test_refines_the_cos_axis(self):
        # R = cos^2 has interpolation error h^2/4 <= 1e-4 -> h <= 0.02,
        # so the uniform cos grid needs 64 points (h = 1/63).
        table = build_angular_table(
            lambda wl, c: (c**2, 1.0 - c**2), (0.55, 0.55), R_TOLERANCE, label="x"
        )
        assert table.cos_aoi.size == 64
        c = np.linspace(0.0, 1.0, 1001)
        R, T = table.evaluate(np.full_like(c, 0.55), c)
        assert np.max(np.abs(R - c**2)) <= R_TOLERANCE
        assert np.max(np.abs(T - (1.0 - c**2))) <= R_TOLERANCE

    def test_rejects_non_uniform_cos_grid(self):
        with pytest.raises(ValueError, match="uniform"):
            AngularSpectralTable(
                np.array([0.5]),
                np.array([0.0, 0.3, 1.0]),
                np.zeros((1, 3)),
                np.ones((1, 3)),
            )


class TestLowering:
    def test_polychromatic_glass_meets_midpoint_tolerance(self, set_test_backend):
        scene = polychromatic_lens()
        ir = lower(scene)
        glass = next(m for m in ir.media if m.name == "N-BK7")
        wl = glass.n_table.wavelengths_um
        assert wl[0] == pytest.approx(0.45) and wl[-1] == pytest.approx(0.65)
        material = scene.surfaces[0].material_back
        mid = 0.5 * (wl[:-1] + wl[1:])
        n_true = _np(material.n(be.array(mid)))
        assert np.max(np.abs(glass.n_table.evaluate(mid) - n_true)) <= N_TOLERANCE
        k_true = _np(material.k(be.array(mid)))
        assert np.max(np.abs(glass.k_table.evaluate(mid) - k_true)) <= K_TOLERANCE

    def test_vacuum_tables(self):
        ir = lower(polychromatic_lens())
        vac = next(m for m in ir.media if m.name == "vacuum")
        assert np.all(vac.n_table.values == 1.0)
        assert np.all(vac.k_table.values == 0.0)

    def test_mirror_callable_becomes_spectral_r_table(self):
        scene = spectral_mirror()
        ir = lower(scene)
        mirror = ir.primitives[0]
        assert isinstance(mirror.mirror_reflectance, SpectralTable)
        assert mirror.mirror_reflectance.kind == "R"
        wl = mirror.mirror_reflectance.wavelengths_um
        mid = 0.5 * (wl[:-1] + wl[1:])
        exact = 0.85 + 0.1 * np.sin(6.0 * mid)
        err = np.abs(mirror.mirror_reflectance.evaluate(mid) - exact)
        assert np.max(err) <= R_TOLERANCE

    def test_constant_mirror_is_a_float(self):
        scene = spectral_mirror()
        scene.surfaces[0].reflectance = 0.9
        add_detector(scene, "X", 50.0)
        assert lower(scene).primitives[0].mirror_reflectance == 0.9

    def test_coating_tables_on_both_sides_bare_faces_none(self):
        ir = lower(IR_SCENES["coated_window"]())
        entry, exit_ = ir.primitives
        for table in (entry.coating_front, entry.coating_back):
            assert isinstance(table, AngularSpectralTable)
            assert np.all(table.R == 0.02)
            assert np.all(table.T == 0.97)
        assert exit_.coating_front is None and exit_.coating_back is None

    def test_polarized_coating_still_raises_at_lowering(self):
        scene = IR_SCENES["coated_window"]()
        scene.surfaces[0].coating = object.__new__(FresnelCoating)
        with pytest.raises(NotImplementedError, match="polarized"):
            lower(scene)

    def test_tables_false_skips_every_table(self):
        ir = lower(IR_SCENES["coated_window"](), tables=False)
        assert all(m.n_table is None and m.k_table is None for m in ir.media)
        assert all(p.coating_front is None for p in ir.primitives)

    def test_json_round_trip_keeps_tables(self):
        ir = lower(spectral_mirror())
        ir2 = scene_ir_from_dict(json.loads(json.dumps(scene_ir_to_dict(ir))))
        for m1, m2 in zip(ir.media, ir2.media, strict=True):
            np.testing.assert_array_equal(m1.n_table.values, m2.n_table.values)
            np.testing.assert_array_equal(
                m1.k_table.wavelengths_um, m2.k_table.wavelengths_um
            )
        r1 = ir.primitives[0].mirror_reflectance
        r2 = ir2.primitives[0].mirror_reflectance
        assert isinstance(r2.values, np.ndarray)
        np.testing.assert_array_equal(r1.values, r2.values)


def _assert_tables_match_exact(scene) -> None:
    """Every table vs its live model, at the emitter wavelengths and between."""
    ir = lower(scene, strict=False)
    lo = min(float(np.min(s.spectrum.wavelengths)) for s in scene.sources)
    hi = max(float(np.max(s.spectrum.wavelengths)) for s in scene.sources)
    emitted = np.unique(
        np.concatenate([np.asarray(s.spectrum.wavelengths) for s in scene.sources])
    )
    wl = np.unique(np.concatenate([emitted, np.linspace(lo, hi, 257)]))
    wl_be = be.array(wl)
    if hasattr(wl_be, "detach"):
        wl_be = wl_be.detach()
    for prim, comp in zip(ir.primitives, scene.surfaces, strict=True):
        for medium_id, material in (
            (prim.front_medium_id, comp.material_front),
            (prim.back_medium_id, comp.material_back),
        ):
            medium = ir.media[medium_id]
            n_err = np.abs(medium.n_table.evaluate(wl) - _np(material.n(wl_be)))
            k_err = np.abs(medium.k_table.evaluate(wl) - _np(material.k(wl_be)))
            assert np.max(n_err) <= N_TOLERANCE, (prim.name, medium.name)
            assert np.max(k_err) <= K_TOLERANCE, (prim.name, medium.name)
        if prim.coating_front is not None:
            for table in (prim.coating_front, prim.coating_back):
                R, T = table.evaluate(wl, np.full_like(wl, 0.7))
                assert np.max(np.abs(R - comp.coating.reflectance)) <= R_TOLERANCE
                assert np.max(np.abs(T - comp.coating.transmittance)) <= R_TOLERANCE
        if isinstance(prim.mirror_reflectance, SpectralTable):
            from optiland.nonsequential.components.coating_support import (  # noqa: PLC0415
                resolve_reflectance,
            )

            exact = _np(resolve_reflectance(comp.reflectance, wl_be))
            err = np.abs(prim.mirror_reflectance.evaluate(wl) - exact)
            assert np.max(err) <= R_TOLERANCE, prim.name


@pytest.mark.parametrize("name", sorted(IR_SCENES))
def test_tables_agree_with_exact_evaluation(name, set_test_backend):
    _assert_tables_match_exact(IR_SCENES[name]())


@pytest.mark.parametrize("conf", conformance_scenes(), ids=lambda c: c.name)
def test_tables_agree_on_conformance_scenes(conf, set_test_backend):
    _assert_tables_match_exact(conf.build())


@pytest.mark.parametrize("conf", conformance_scenes(), ids=lambda c: c.name)
def test_every_conformance_scene_lowers_with_tables(conf):
    ir = lower(conf.build(), strict=False)
    assert all(m.n_table is not None and m.k_table is not None for m in ir.media)
