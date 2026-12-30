"""Regression tests for duplicated or out-of-order tabulated database rows."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials import Material, MaterialFile
from optiland.materials.rii import decode_table
from optiland.optic import Optic


def test_decode_table_sorts_and_deduplicates_exact_rows():
    index, extinction = decode_table(
        {
            "type": "tabulated nk",
            "data": "0.6 1.6 0.02\n0.4 1.4 0.01\n0.4 1.4 0.01\n0.5 1.5 0.015\n",
        }
    )
    assert index is not None
    assert extinction is not None
    assert index.wavelengths_um == (0.4, 0.5, 0.6)
    assert index.indices == (1.4, 1.5, 1.6)
    assert extinction.wavelengths_um == (0.4, 0.5, 0.6)
    assert extinction.values == (0.01, 0.015, 0.02)


def test_decode_table_preserves_conflicting_duplicate_wavelengths(tmp_path):
    path = tmp_path / "conflict.yml"
    path.write_text(
        "DATA:\n"
        "- type: tabulated n\n"
        "  data: |\n"
        "    0.4 1.50\n"
        "    0.5 1.51\n"
        "    0.5 1.52\n"
        "    0.6 1.53\n",
        encoding="utf-8",
    )
    material = MaterialFile(str(path))
    with pytest.raises(ValueError, match="distinct and increasing"):
        material.n(0.55)


def test_decode_table_nk_keeps_row_alignment_on_partial_conflicts(tmp_path):
    path = tmp_path / "nk_partial_conflict.yml"
    path.write_text(
        "DATA:\n"
        "- type: tabulated nk\n"
        "  data: |\n"
        "    0.4 1.50 0.01\n"
        "    0.5 1.51 0.02\n"
        "    0.5 1.51 0.03\n"
        "    0.6 1.53 0.04\n",
        encoding="utf-8",
    )
    index, extinction = decode_table(
        {
            "type": "tabulated nk",
            "data": ("0.4 1.50 0.01\n0.5 1.51 0.02\n0.5 1.51 0.03\n0.6 1.53 0.04\n"),
        }
    )
    assert index is not None and extinction is not None
    assert index.wavelengths_um == extinction.wavelengths_um == (0.4, 0.5, 0.5, 0.6)

    material = MaterialFile(str(path))
    with pytest.raises(ValueError, match="distinct and increasing"):
        material.n(0.55)
    with pytest.raises(ValueError, match="distinct and increasing"):
        material.k(0.55)


def test_spectral_range_uses_sorted_endpoints(tmp_path):
    path = tmp_path / "unsorted_endpoints.yml"
    path.write_text(
        "DATA:\n"
        "- type: tabulated n\n"
        "  data: |\n"
        "    0.7 1.7\n"
        "    0.4 1.4\n"
        "    0.9 1.9\n"
        "    0.6 1.6\n",
        encoding="utf-8",
    )
    material = MaterialFile(str(path))
    assert material.spectral_range("n") == pytest.approx((0.4, 0.9))


@pytest.mark.parametrize(
    ("name", "catalog"),
    [
        ("NICF-A", "hikari"),
        ("NICF-U", "hikari"),
        ("NICF-V", "hikari"),
        ("NIFS-A", "hikari"),
        ("NIFS-S", "hikari"),
        ("NIFS-U", "hikari"),
        ("NIFS-V", "hikari"),
        ("CTK8", "lzos"),
        ("OF1", "lzos"),
        ("L-BAL35P", "ohara"),
    ],
)
def test_database_glasses_with_duplicate_or_unsorted_rows_evaluate(
    name, catalog, set_test_backend
):
    material = Material(name, catalog=catalog)
    n_val = float(np.asarray(be.to_numpy(material.n(0.5876))).item())
    k_val = float(np.asarray(be.to_numpy(material.k(0.5876))).item())
    assert np.isfinite(n_val) and n_val > 1.0
    assert np.isfinite(k_val) and k_val >= 0.0


def test_ray_trace_through_unsorted_and_duplicate_glasses(set_test_backend):
    for name, catalog in (("CTK8", "lzos"), ("L-BAL35P", "ohara")):
        optic = Optic()
        optic.surfaces.add(index=0, thickness=np.inf)
        optic.surfaces.add(
            index=1,
            radius=50.0,
            thickness=5.0,
            is_stop=True,
            material=Material(name, catalog=catalog),
        )
        optic.surfaces.add(index=2, radius=-50.0, thickness=50.0)
        optic.surfaces.add(index=3)
        optic.set_aperture("EPD", 10.0)
        optic.fields.set_type("angle")
        optic.fields.add(y=0.0)
        optic.wavelengths.add(0.5876, is_primary=True)

        rays = optic.trace(Hx=0.0, Hy=0.0, wavelength=0.5876, num_rays=3)
        assert np.all(np.isfinite(be.to_numpy(rays.x)))
        assert np.all(np.isfinite(be.to_numpy(rays.i)))
