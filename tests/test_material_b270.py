"""B270 gives the index of Schott's catalog formula, not a four-decimal table (#1370)."""

from __future__ import annotations

import optiland.backend as be
from optiland.materials import Material

from .utils import assert_allclose

# The catalog's own nd and Vd for B270 (its NM line), which the formula must reproduce.
CATALOG_ND = 1.52308
CATALOG_VD = 58.571369

D_LINE_UM = 0.5875618
F_LINE_UM = 0.4861327
C_LINE_UM = 0.6562725


def test_b270_index_and_abbe_number_match_the_catalog(set_test_backend):
    material = Material("B270")
    n_d = be.to_numpy(material.n(D_LINE_UM))
    n_f = be.to_numpy(material.n(F_LINE_UM))
    n_c = be.to_numpy(material.n(C_LINE_UM))

    # The old table gave n_d = 1.52300, 8e-5 off; the formula gives the catalog's value.
    assert_allclose(n_d, CATALOG_ND, rtol=0, atol=1e-6)
    assert_allclose((n_d - 1) / (n_f - n_c), CATALOG_VD, rtol=0, atol=1e-4)


def test_b270_covers_the_catalog_wavelength_range(set_test_backend):
    # The old table spanned 0.436 to 0.656 um and held its end values beyond them
    # (1.5341 at 0.4 um, 1.5203 at 1.06 um). The formula covers 0.334 to 2.5 um.
    material = Material("B270")
    assert_allclose(be.to_numpy(material.n(0.4)), 1.538920, rtol=0, atol=1e-6)
    assert_allclose(be.to_numpy(material.n(1.06)), 1.512427, rtol=0, atol=1e-6)
