from __future__ import annotations

import subprocess
import sys
import warnings

import pytest

import optiland.backend as be
from optiland.design import StartingPointError, StartingPoints, starting_points
from optiland.optimization import OptimizationProblem
from optiland.samples.objectives import CookeTriplet
from tests.design.conftest import make_candidate

ARGS = (4.0, 20.0, 50.0)


def test_import_does_not_load_protolens_or_torch():
    code = "import sys, optiland.design; assert 'protolens' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "protolens", None)
    with pytest.raises(ImportError, match=r"optiland\[design\]"):
        starting_points(*ARGS)


def test_contract_mismatch(fake_protolens):
    fake_protolens.__optiland_contract__ = 2
    with pytest.raises(ImportError, match="contract 2.*contract 1"):
        starting_points(*ARGS)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fno": 0},
        {"hfov": 0},
        {"hfov": 90},
        {"efl": -1},
        {"n": 0},
        {"n": 2.5},
        {"n_elements": (4, 2)},
        {"max_ttl": 0},
        {"min_bfd": -3},
        {"effort": "slow"},
        {"catalogs": []},
        {"catalogs": ["not_a_catalog"]},
    ],
)
def test_argument_validation(fake_protolens, kwargs):
    base = {"fno": 4.0, "hfov": 20.0, "efl": 50.0}
    base.update(kwargs)
    with pytest.raises(ValueError):
        starting_points(**base)
    assert fake_protolens.calls == []


def test_forwards_arguments_and_canonical_catalogs(fake_protolens):
    starting_points(
        *ARGS,
        n=3,
        n_elements=(3, 5),
        max_ttl=70.0,
        min_bfd=10.0,
        catalogs=["SCHOTT", "ohara"],
        effort="fast",
        seed=7,
        device="cpu",
    )
    call = fake_protolens.calls[0]
    assert call["catalogs"] == ["schott", "ohara"]
    assert (call["n"], call["n_elements"], call["seed"]) == (3, (3, 5), 7)
    assert (call["max_ttl"], call["min_bfd"]) == (70.0, 10.0)
    assert (call["effort"], call["device"]) == ("fast", "cpu")


def test_ranking_indexing_summary(fake_protolens):
    pts = starting_points(*ARGS)
    assert isinstance(pts, StartingPoints)
    assert len(pts) == 2
    assert [p.rank for p in pts] == [1, 2]
    assert pts[0].n_elements == 3 and pts[-1].n_elements == 6
    assert pts[0].specs["efl"] == 50.0 and pts.specs["fno"] == 4.0
    df = pts.summary()
    assert list(df["rank"]) == [1, 2]
    assert list(df["elements"]) == [3, 6]
    assert {"rms_spot_um", "rms_wfe_waves", "strehl_est", "ttl_mm", "bfd_mm"} <= set(
        df.columns
    )


def test_invalid_candidates_dropped(fake_protolens):
    fake_protolens.result = lambda *a: [
        make_candidate(CookeTriplet(), 3, valid=False),
        make_candidate(CookeTriplet(), 3, rms=2.0),
    ]
    pts = starting_points(*ARGS)
    assert len(pts) == 1 and pts[0].metrics["rms_spot_um"] == 2.0


def test_zero_valid_raises(fake_protolens):
    fake_protolens.result = lambda *a: [make_candidate(CookeTriplet(), 3, valid=False)]
    with pytest.raises(StartingPointError, match="fno=4.0"):
        starting_points(*ARGS)


def test_protolens_error_reraised_as_optiland_error(fake_protolens):
    def no_design(*a):
        raise fake_protolens.StartingPointError("no valid design for F/4")

    fake_protolens.result = no_design
    with pytest.raises(StartingPointError, match="no valid design") as info:
        starting_points(*ARGS)
    assert isinstance(info.value.__cause__, fake_protolens.StartingPointError)


def test_other_protolens_errors_pass_through(fake_protolens):
    def offline(*a):
        raise RuntimeError("run protolens download")

    fake_protolens.result = offline
    with pytest.raises(RuntimeError, match="download") as info:
        starting_points(*ARGS)
    assert not isinstance(info.value, StartingPointError)


def test_non_glass_catalog_rejected(fake_protolens):
    with pytest.raises(ValueError, match="glass catalog"):
        starting_points(*ARGS, catalogs=["Ag"])
    assert fake_protolens.calls == []


def test_out_of_domain_warns_and_flags(fake_protolens):
    fake_protolens.result = lambda *a: [
        make_candidate(CookeTriplet(), 3, out_of_domain=True)
    ]
    with pytest.warns(UserWarning, match="domain"):
        pts = starting_points(*ARGS)
    assert pts[0].flags["out_of_domain"]
    assert len(pts.warnings) == 1


def test_constraint_violation_names_constraint(fake_protolens):
    fake_protolens.result = lambda *a: [
        make_candidate(CookeTriplet(), 3, constraint_violated=True)
    ]
    with pytest.warns(UserWarning, match="max_ttl"):
        starting_points(*ARGS, max_ttl=40.0)  # fixture TTL is 60


def test_long_efl_wfe_warning(fake_protolens):
    cand = make_candidate(CookeTriplet(), 3)
    cand.metrics["rms_wfe_waves"] = 2.5
    fake_protolens.result = lambda *a: [cand]
    with pytest.warns(UserWarning, match="wavefront"):
        starting_points(*ARGS)


def test_clean_run_emits_no_warning(fake_protolens):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        starting_points(*ARGS)


def test_backend_state_restored(fake_protolens):
    start = be.get_backend()
    precision = be.get_precision()

    def hostile(fno, hfov, efl, kwargs):
        be.set_backend("numpy")
        be.set_precision("float32")
        return [make_candidate(CookeTriplet(), 3)]

    fake_protolens.result = hostile
    starting_points(*ARGS)
    assert be.get_backend() == start
    assert be.get_precision() == precision


def test_backend_restored_when_protolens_raises(fake_protolens):
    start = be.get_backend()

    def boom(*a):
        be.set_backend("numpy")
        raise RuntimeError("weights missing")

    fake_protolens.result = boom
    with pytest.raises(RuntimeError):
        starting_points(*ARGS)
    assert be.get_backend() == start


def test_draw_passthrough(fake_protolens, monkeypatch):
    pts = starting_points(*ARGS)
    seen = {}
    monkeypatch.setattr(
        type(pts[0].optic), "draw", lambda self, *a, **k: seen.update(k) or "fig"
    )
    assert pts[0].draw(num_rays=3) == "fig"
    assert seen == {"num_rays": 3}


def test_problem_builder(fake_protolens):
    pt = starting_points(*ARGS, max_ttl=80.0, min_bfd=5.0)[0]
    problem = pt.optimization_problem(num_rays=3)
    assert isinstance(problem, OptimizationProblem)
    names = [op.operand_type for op in problem.operands]
    n_fields = len(pt.optic.fields.get_field_coords())
    n_wl = len(pt.optic.wavelengths.get_wavelengths())
    assert names.count("f2") == 1
    assert names.count("rms_spot_size") == n_fields * n_wl
    assert names.count("total_track") == 1
    # one center-thickness operand per glass gap plus one for the BFD gap
    assert names.count("edge_thickness") >= 1
    assert names.count("center_thickness") == names.count("edge_thickness") + 1
    kinds = [v.type for v in problem.variables]
    assert kinds.count("thickness") == pt.optic.surfaces.num_surfaces - 2
    # object and image surfaces are never variables
    surf_numbers = {v.kwargs["surface_number"] for v in problem.variables}
    assert 0 not in surf_numbers
    assert pt.optic.surfaces.num_surfaces - 1 not in surf_numbers
    assert float(be.to_numpy(problem.sum_squared())) >= 0.0


def test_problem_omits_optional_operands(fake_protolens):
    problem = starting_points(*ARGS)[0].optimization_problem()
    names = [op.operand_type for op in problem.operands]
    assert "total_track" not in names
    # no BFD operand: only glass-gap center-thickness operands remain
    assert names.count("center_thickness") == names.count("edge_thickness")
