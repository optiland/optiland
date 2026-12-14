"""Tests for the pair/triplet glass finder and "Make real" (numpy, headless)."""

from __future__ import annotations

import threading
import time
import warnings

import numpy as np
import pytest

from optiland.materials import GlassTable
from optiland.optic import Optic
from optiland_gui.services import glass_finder as gf
from optiland_gui.services.materials_model import FinderRequest, Palette
from tests.utils import assert_allclose

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

ALL_CATALOGS = ("schott", "ohara", "hoya", "cdgm", "hikari", "sumita")


@pytest.fixture(scope="module")
def table() -> GlassTable:
    return GlassTable.load()


def _doublet() -> Optic:
    """Return a zero-thickness cemented N-BK7/N-F2 doublet (equal heights)."""
    optic = Optic()
    optic.add_surface(index=0, radius=float("inf"), thickness=float("inf"))
    optic.add_surface(
        index=1, radius=60.0, thickness=0.0, material="N-BK7", is_stop=True
    )
    optic.add_surface(index=2, radius=-40.0, thickness=0.0, material="N-F2")
    optic.add_surface(index=3, radius=-120.0, thickness=100.0)
    optic.add_surface(index=4)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(0.0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


@pytest.fixture(scope="module")
def cooke() -> Optic:
    from optiland.samples.objectives import CookeTriplet

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CookeTriplet()


def _palette(*pairs: tuple[str, str]) -> Palette:
    return Palette(include=frozenset(pairs))


def test_thin_doublet_closed_form_pair_solver(table):
    """Equal heights, no other elements: phi1 = Phi V1 / (V1 - V2).

    This is the classic thin achromatic doublet condition, see Kingslake and
    Johnson, Lens Design Fundamentals, 2nd ed., chapter on achromatic
    doublets (phi1 / V1 + phi2 / V2 = 0 with phi1 + phi2 = Phi).
    """
    bk7 = table.lookup("N-BK7", "schott")
    f2 = table.lookup("N-F2", "schott")
    v = np.array([bk7["vd"], f2["vd"]], dtype=float)
    p = np.array([bk7["pgf"], f2["pgf"]], dtype=float)
    problem = gf._Problem(
        y=np.array([1.0, 1.0]), phi0=np.array([0.012, 0.008]), c_rest=0.0, s_rest=0.0
    )
    i, j, phi, _ = gf.solve_pairs(problem, v, p)
    row = int(np.nonzero((i == 0) & (j == 1))[0][0])
    big_phi = 0.02
    assert_allclose(phi[row, 0], big_phi * v[0] / (v[0] - v[1]), atol=1e-9, rtol=0)
    assert_allclose(phi[row, 1], -big_phi * v[1] / (v[0] - v[1]), atol=1e-9, rtol=0)


def test_doublet_optic_candidate_matches_closed_form(table):
    """Through ``run_finder`` on a real doublet the BK7/F2 pair is reproduced."""
    optic = _doublet()
    layers = gf.glass_layers(optic)
    big_phi = sum(layer.power for layer in layers)
    request = FinderRequest(
        (1, 2), 0, _palette(("N-BK7", "schott"), ("N-F2", "schott")), 10
    )
    found = gf.run_finder(optic, request, table)
    best = next(c for c in found if [r.name for r in c.refs] == ["N-BK7", "N-F2"])
    v1, v2 = best.refs[0].vd, best.refs[1].vd
    assert_allclose(best.powers[0], big_phi * v1 / (v1 - v2), atol=1e-9, rtol=0)
    assert_allclose(best.powers[0] + best.powers[1], big_phi, atol=1e-12, rtol=0)


def test_pair_ranking_finds_crown_flint(table):
    optic = _doublet()
    palette = _palette(
        ("N-BK7", "schott"),
        ("N-F2", "schott"),
        ("N-SK16", "schott"),
        ("N-SF6", "schott"),
    )
    found = gf.run_finder(optic, FinderRequest((1, 2), 0, palette, 20), table)
    assert found
    residuals = [abs(c.secondary_residual) for c in found]
    assert residuals == sorted(residuals)
    top = found[0]
    assert top.refs[0].vd > 55.0 > 40.0 > top.refs[1].vd  # crown first, flint second
    assert top.powers[0] > 0 > top.powers[1]


def _check_constraints(optic, request, candidate, table, with_secondary):
    problem = gf._build_problem(optic, request.surfaces)
    v = np.array([r.vd for r in candidate.refs])
    p = np.array(
        [float(table.lookup(r.name, r.catalog)["pgf"]) for r in candidate.refs]
    )
    phi = np.array(candidate.powers)
    assert_allclose(problem.y @ phi, problem.target, atol=1e-9, rtol=0)
    assert_allclose(np.sum(problem.y**2 * phi / v), -problem.c_rest, atol=1e-9, rtol=0)
    if with_secondary:
        assert_allclose(
            np.sum(problem.y**2 * phi * p / v), -problem.s_rest, atol=1e-9, rtol=0
        )


def test_triplet_satisfies_three_constraints(cooke, table):
    palette = Palette(catalogs=("schott", "ohara"))
    request = FinderRequest((1, 3, 5), 0, palette, 10)
    found = gf.run_finder(cooke, request, table)
    assert len(found) == 10
    for candidate in found:
        _check_constraints(cooke, request, candidate, table, with_secondary=True)
        assert abs(candidate.secondary_residual) < 1e-9
    ratios = [c.power_ratio_max for c in found]
    assert ratios == sorted(ratios)


def test_non_adjacent_elements_and_pair_constraints(cooke, table):
    """Elements 1 and 5 of the Cooke triplet (not neighbours) work."""
    request = FinderRequest((1, 5), 0, Palette(catalogs=("schott",)), 15)
    found = gf.run_finder(cooke, request, table)
    assert found
    for candidate in found:
        _check_constraints(cooke, request, candidate, table, with_secondary=False)


def test_large_power_solutions_discarded(cooke, table):
    request = FinderRequest((1, 3), 0, Palette(catalogs=("schott", "ohara")), 2000)
    found = gf.run_finder(cooke, request, table)
    assert found
    assert max(c.power_ratio_max for c in found) <= gf.MAX_POWER_RATIO + 1e-12
    problem = gf._build_problem(cooke, (1, 3))
    limit = gf.MAX_POWER_RATIO * abs(problem.phi_group)
    assert all(max(abs(x) for x in c.powers) <= limit + 1e-12 for c in found)


def test_prefilter_spans_extremes(table):
    _, values = gf.candidate_table(Palette(catalogs=ALL_CATALOGS), table)
    keep = gf.prefilter_extremes(values)
    assert len(keep) == gf.TRIPLET_PREFILTER
    assert values[keep, 1].min() == values[:, 1].min()
    assert values[keep, 3].max() == values[:, 3].max()
    assert values[keep, 3].min() == values[:, 3].min()


def test_triplet_timing_under_three_seconds(cooke, table):
    request = FinderRequest((1, 3, 5), 0, Palette(catalogs=ALL_CATALOGS), 20)
    start = time.perf_counter()
    found = gf.run_finder(cooke, request, table)
    assert time.perf_counter() - start < 3.0
    assert found


def test_invalid_selection_raises(cooke, table):
    with pytest.raises(ValueError):
        gf.run_finder(
            cooke, FinderRequest((1,), 0, Palette(catalogs=("schott",))), table
        )
    with pytest.raises(ValueError):
        gf.run_finder(
            cooke, FinderRequest((1, 2), 0, Palette(catalogs=("schott",))), table
        )  # surface 2 starts an air gap


def test_empty_palette_returns_nothing(cooke, table):
    assert gf.run_finder(cooke, FinderRequest((1, 3), 0, Palette()), table) == []


def test_prepare_finder_and_apply_powers(cooke, table):
    class Snapshot:
        def restore(self):
            return cooke

    request = FinderRequest((1, 3), 0, Palette(catalogs=("schott",)), 3)
    events = []
    result = gf.prepare_finder(
        Snapshot(),
        {"request": request, "table": table},
        lambda *a, **k: events.append(a),
        threading.Event(),
    )
    assert len(result["candidates"]) == 3
    assert events
    mapping = gf.apply_target_powers(result["candidates"][0], request.surfaces)
    assert [s for s, _ in mapping] == [1, 3]
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(Exception, match="") as info:
        gf.prepare_finder(
            Snapshot(), {"request": request}, lambda *a, **k: None, cancelled
        )
    assert type(info.value).__name__ == "CalculationCancelled"


def test_nearest_real_ordering(table):
    palette = Palette(catalogs=("schott", "ohara"))
    bk7 = table.lookup("N-BK7", "schott")
    refs = gf.nearest_real(
        float(bk7["nd"]), float(bk7["vd"]), float(bk7["dpgf"]), palette, table, k=8
    )
    assert len(refs) == 8
    assert (refs[0].name, refs[0].catalog) == ("N-BK7", "schott")

    def dist(ref):
        return (
            ((ref.nd - bk7["nd"]) / gf.NEAREST_SCALE_ND) ** 2
            + ((ref.vd - bk7["vd"]) / gf.NEAREST_SCALE_VD) ** 2
            + ((ref.dpgf - bk7["dpgf"]) / gf.NEAREST_SCALE_DPGF) ** 2
        )

    distances = [dist(r) for r in refs]
    assert distances == sorted(distances)
    # Without dPgF the Vd/nd distance alone orders the results.
    plain = gf.nearest_real(1.5168, 64.17, None, palette, table, k=3)
    assert len(plain) == 3 and plain[0].vd == pytest.approx(64.17, abs=0.5)
    assert gf.nearest_real(1.5, 60.0, None, Palette(), table) == []


def test_nearest_real_k_and_catalog_rank_tiebreak(table):
    """Identical glasses in two catalogs tie on distance; palette order wins."""
    bk7 = table.lookup("N-BK7", "schott")
    args = (float(bk7["nd"]), float(bk7["vd"]), float(bk7["dpgf"]))
    first = gf.nearest_real(*args, Palette(catalogs=("schott", "cdgm")), table, k=3)
    assert len(first) == 3 and first[0].catalog == "schott"
    assert gf.nearest_real(*args, Palette(catalogs=("schott",)), table, k=0) == []
