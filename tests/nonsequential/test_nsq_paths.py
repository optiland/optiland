"""C4a/C4b: in-trace path signatures, path filters and path ranking.

The signatures are checked against an independent source: the event-by-event
log of ``record_paths=True``. In a stack of flat windows a reflection is
exactly a sign flip of the z direction cosine, so the log alone says which
surface reflected each ray.

Kramer Harrison, 2026
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace

import numpy as np
import pytest

import optiland.backend as be
from optiland.backend.utils import to_numpy
from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import (
    CollimatedSourceConfig,
    IrradianceDetectorConfig,
    LambertianBSDF,
    LensConfig,
    MirrorConfig,
    NSQMaterial,
    NSQScene,
    RayDatabaseConfig,
    Spectrum,
    SurfaceConfig,
)
from optiland.nonsequential import paths as nsq_paths
from optiland.nonsequential.backends.base import UnsupportedSceneError
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.ir import lower, scene_ir_from_dict, scene_ir_to_dict
from optiland.nonsequential.ir.scene_ir import SamplingPolicy
from optiland.nonsequential.paths import (
    PathFilter,
    exact_path,
    ghost_order,
    hit,
    nominal,
    overflowed,
    reflected_at,
    scattered_at,
)
from optiland.nonsequential.signatures import (
    EventType,
    decode_event,
    encode_event,
    resolve_max_events,
)
from tests.utils import assert_allclose

FLAT = 1e9  # radius [mm]: flat to far below the direction-cosine sign


def window_scene(
    num_windows: int = 2,
    policy: SamplingPolicy | None = None,
    detectors: dict[str, PathFilter | None] | None = None,
    absorb: bool = True,
    front: SurfaceConfig | None = None,
) -> NSQScene:
    """Collimated beam through flat windows W0, W1, ... onto detectors at z=60."""
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-5.0, ry=0.05),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=2.0
        ),
    )
    for i in range(num_windows):
        scene.add_lens(
            f"W{i}",
            CoordinateSystem(z=10.0 * i),
            LensConfig(
                r1=FLAT,
                r2=FLAT,
                thickness=3.0,
                material="N-BK7",
                front_aperture_radius=20.0,
                front=front if i == 0 else None,
            ),
        )
    for name, path_filter in (detectors or {"D": None}).items():
        scene.add_detector(
            name,
            CoordinateSystem(z=60.0),
            IrradianceDetectorConfig(
                width=80,
                height=80,
                num_pixels_x=8,
                num_pixels_y=8,
                absorb=absorb,
                path_filter=path_filter,
            ),
        )
    scene.sampling_policy = policy or SamplingPolicy(
        reflect_prob=0.4, rr_start_flux=0.0
    )
    return scene


def ledger_total(result) -> float:
    """Flux booked at every destination [W]."""
    return (
        result.total_flux_detected
        - result.total_flux_tapped
        + result.total_flux_filtered
        + result.total_flux_absorbed
        + result.total_flux_coating
        + result.total_flux_bulk_absorbed
        + result.total_flux_escaped
        + result.total_flux_lost
    )


def oracle_paths(result, detector: str = "D") -> dict[str, list[float]]:
    """Path label -> detected fluxes, rebuilt from the recorded ray log."""
    events = result.ray_paths["events"]
    out: dict[str, list[float]] = defaultdict(list)
    for ray_id in np.unique(events["ray_id"]):
        rows = events[events["ray_id"] == ray_id]
        rows = rows[rows["event_type"] == "hit"]
        label: list[str] = []
        for here, after in zip(rows[:-1], rows[1:], strict=True):
            if np.sign(here["N"]) != np.sign(after["N"]):
                label.append(f"{here['component_name']} R")
        if len(rows) and rows[-1]["component_name"] == detector:
            out[", ".join(label) or "nominal"].append(float(rows[-1]["flux"]))
    return out


# ---------------------------------------------------------------------------
# Signatures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("event_type", list(EventType))
def test_event_code_round_trip(event_type):
    assert decode_event(encode_event(1234, event_type)) == (1234, event_type)


def test_signatures_match_the_recorded_ray_log(set_test_backend):
    scene = window_scene()
    scene.detectors[0].name = "D"
    result = scene.trace(1500, seed=3, paths=16, record_paths=True)
    expected = oracle_paths(result)
    table = result.paths.rank("D", top_k=None)

    rows = {r.path: r for r in table if not r.overflow}
    assert set(rows) == {p for p in expected if p.count(" R") <= 16}
    assert len(rows) > 10  # the scene really exercises several paths
    for path, fluxes in expected.items():
        assert rows[path].num_rays == len(fluxes)
        assert_allclose(rows[path].flux, sum(fluxes), rtol=1e-6, atol=0.0)
        assert rows[path].ghost_order == path.count(" R")


@pytest.mark.parametrize(
    "policy",
    [
        SamplingPolicy(),
        SamplingPolicy(reflect_prob="auto", split_depth=3, rr_start_flux=0.0),
    ],
    ids=["default", "splitting"],
)
def test_tracking_does_not_change_the_trace(policy):
    be.set_backend("numpy")
    plain = window_scene(policy=policy).trace(4000, seed=5)
    tracked = window_scene(policy=policy).trace(4000, seed=5, paths=True)
    assert plain.paths is None
    assert tracked.paths is not None
    assert np.array_equal(plain.detectors["D"].data, tracked.detectors["D"].data)
    for name in ("detected", "tapped", "absorbed", "escaped", "lost"):
        attr = f"total_flux_{name}"
        assert getattr(plain, attr) == getattr(tracked, attr)


def test_untracked_bundles_carry_no_signature():
    from optiland.nonsequential.rng import NSQRng

    rays = window_scene().sources[0].generate(np.arange(4), NSQRng(1))
    assert rays.sig_events is None and rays.event_type is None
    assert rays.compact().sig_events is None


def test_splitting_agrees_with_the_closed_form():
    """Split children keep their parent's history and add their own event.

    With ``split_depth`` above the path length every path is deterministic.
    With face reflectance r and single-pass glass transmittance a, the nominal
    path carries (1 - r)**2 a and each internal round trip multiplies by
    (r a)**2.
    """
    be.set_backend("numpy")
    scene = window_scene(
        num_windows=1,
        policy=SamplingPolicy(split_depth=8, split_budget=1e6, rr_start_flux=0.0),
    )
    table = scene.trace(200, seed=1, paths=True).paths.rank("D")
    flux = {r.path: r.flux for r in table}
    round_trip = "W0.back R, W0.front R"
    n = float(np.squeeze(NSQMaterial.from_glass("N-BK7").n(0.55)))
    r = ((n - 1.0) / (n + 1.0)) ** 2  # at 0.05 rad this is good to 1e-3
    a = flux["nominal"] / (1.0 - r) ** 2
    gain = flux[round_trip] / flux["nominal"]
    assert 0.99 < a <= 1.0
    assert_allclose(gain, (r * a) ** 2, rtol=2e-3)
    assert_allclose(flux[f"{round_trip}, {round_trip}"] / flux[round_trip], gain)
    assert table[0].num_rays == table[1].num_rays == 200


def test_mirror_and_scatter_events(set_test_backend):
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=0.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=1.0
        ),
    )
    scene.add_mirror(
        "M",
        CoordinateSystem(z=10.0),
        MirrorConfig(
            radius=FLAT,
            reflectance=1.0,
            aperture_radius=5.0,
            surface=SurfaceConfig(
                bsdf=LambertianBSDF(reflectance_value=1.0), scatter_fraction=0.5
            ),
        ),
    )
    scene.add_detector(
        "D", CoordinateSystem(z=-5.0), RayDatabaseConfig(width=1e4, height=1e4)
    )
    table = scene.trace(2000, seed=2, paths=True).paths.rank("D")
    by_path = {r.path: r for r in table}
    assert set(by_path) == {"M.surface mirror", "M.surface scatter R"}
    assert all(r.ghost_order == 0 for r in table)
    assert_allclose(by_path["M.surface mirror"].flux, 0.5, atol=0.05)


def test_scatter_replaces_the_fresnel_event_and_sees_both_sides(set_test_backend):
    front = SurfaceConfig(
        bsdf=LambertianBSDF(reflectance_value=1.0, transmissive_fraction=0.5),
        scatter_fraction=1.0,
    )
    scene = window_scene(num_windows=1, front=front)
    scene.add_detector(
        "behind", CoordinateSystem(z=-20.0), RayDatabaseConfig(width=500, height=500)
    )
    result = scene.trace(3000, seed=4, paths=True)
    first = {
        decode_event(r.signature[0])
        for name in ("D", "behind")
        for r in result.paths.rank(name, top_k=None)
        if r.signature
    }
    front_id = [p.name for p in lower(scene, strict=False).primitives].index("W0.front")
    assert (front_id, EventType.SCATTER_R) in first
    assert (front_id, EventType.SCATTER_T) in first


def test_overflow_is_reported_not_hidden(set_test_backend):
    scene = window_scene(policy=SamplingPolicy(reflect_prob=0.75, rr_start_flux=0.0))
    small = scene.trace(4000, seed=1, max_depth=40, paths=4).paths.rank("D", None)
    large = scene.trace(4000, seed=1, max_depth=40, paths=16).paths.rank("D", None)
    over = [r for r in small if r.overflow]
    assert len(over) == 1
    assert over[0].path == "overflow (> 4 events)"
    long_rays = sum(r.num_rays for r in large if r.overflow or len(r.signature) > 4)
    assert over[0].num_rays == long_rays
    assert sum(r.num_rays for r in small) == sum(r.num_rays for r in large)


@pytest.mark.parametrize("bad", [1, 3, 17])
def test_event_count_limits(bad):
    with pytest.raises(ValueError, match="between 4 and 16"):
        resolve_max_events(bad)


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


def _expect(path_filter, predicate):
    """Traced flux of a filtered detector vs a predicate on the full ranking."""
    scene = window_scene(detectors={"all": None, "some": path_filter})
    result = scene.trace(4000, seed=7, paths=16)
    rows = [r for r in result.paths.rank("all", None) if not r.overflow]
    expected = sum(r.flux for r in rows if predicate(r))
    assert 0.0 < expected < result.paths.rank("all").total_flux
    got = float(to_numpy(result.detectors["some"].total_flux))
    assert_allclose(got, expected, rtol=1e-5)
    assert_allclose(result.paths.rank("some").total_flux, expected, rtol=1e-6)
    return result


FILTER_CASES = {
    "order": (ghost_order(2), lambda r: r.ghost_order == 2),
    "order_range": (
        ghost_order(min=1, max=3) | nominal(),
        lambda r: r.ghost_order <= 3,
    ),
    "nominal": (nominal(), lambda r: r.signature == ()),
    "component": (reflected_at("W1"), lambda r: "W1." in r.path),
    "surface": (reflected_at("W0.back"), lambda r: "W0.back" in r.path),
    "and_not": (
        ghost_order(2) & ~reflected_at("W0"),
        lambda r: r.ghost_order == 2 and "W0" not in r.path,
    ),
}


@pytest.mark.parametrize("case", FILTER_CASES)
def test_filters_select_what_they_say(set_test_backend, case):
    _expect(*FILTER_CASES[case])


def test_exact_path_selects_one_row(set_test_backend):
    ranking = window_scene().trace(4000, seed=7, paths=True).paths.rank("D")
    ghost = next(r for r in ranking if r.ghost_order == 2)
    result = _expect(exact_path(ghost), lambda r: r.signature == ghost.signature)
    assert [r.path for r in result.paths.rank("some")] == [ghost.path]


def test_hit_includes_transmission_and_scattered_at_is_empty(set_test_backend):
    scene = window_scene(
        detectors={
            "all": None,
            "through": hit("W1.back"),
            "untouched": ~hit("W1"),
            "scattered": scattered_at(),
            "over": overflowed(),
        }
    )
    det = scene.trace(1000, seed=1).detectors
    total = float(to_numpy(det["all"].total_flux))
    assert_allclose(float(to_numpy(det["through"].total_flux)), total, rtol=1e-6)
    for name in ("untouched", "scattered", "over"):
        assert float(to_numpy(det[name].total_flux)) == 0.0


def test_filter_split_is_complete_and_the_ledger_closes(set_test_backend):
    """nominal + rest = everything, although all three share one plane."""
    plain = window_scene().trace(4000, seed=9)
    scene = window_scene(
        detectors={"all": None, "nominal": nominal(), "rest": ~nominal()}
    )
    result = scene.trace(4000, seed=9)
    data = {k: to_numpy(d.data) for k, d in result.detectors.items()}
    assert_allclose(data["all"], to_numpy(plain.detectors["D"].data), rtol=1e-6)
    assert_allclose(data["nominal"] + data["rest"], data["all"], rtol=1e-5)
    assert result.total_flux_filtered == 0.0
    assert_allclose(result.total_flux_tapped, plain.total_flux_detected, rtol=1e-6)
    assert_allclose(ledger_total(result), ledger_total(plain), rtol=1e-6)


@pytest.mark.parametrize("absorb", [True, False])
def test_rejected_rays_end_at_an_absorbing_detector(set_test_backend, absorb):
    plain = window_scene(absorb=absorb).trace(4000, seed=9)
    scene = window_scene(detectors={"D": ghost_order(2)}, absorb=absorb)
    result = scene.trace(4000, seed=9)
    assert result.num_rays_escaped == plain.num_rays_escaped
    assert_allclose(ledger_total(result), ledger_total(plain), rtol=1e-6)
    if absorb:
        expected = plain.total_flux_detected - result.total_flux_detected
        assert_allclose(result.total_flux_filtered, expected, rtol=1e-6)
    else:
        assert result.total_flux_filtered == 0.0
        assert_allclose(result.total_flux_tapped, result.total_flux_detected, rtol=1e-6)


def test_one_absorbing_detector_ends_every_ray_of_its_plane(set_test_backend):
    """A see-through ghost detector in front of an absorbing one changes nothing."""
    plain = window_scene().trace(4000, seed=9)
    scene = window_scene(detectors={"ghosts": ghost_order(2)}, absorb=False)
    scene.add_detector(
        "D", CoordinateSystem(z=60.0), IrradianceDetectorConfig(width=80, height=80)
    )
    result = scene.trace(4000, seed=9)
    assert result.num_rays_escaped == plain.num_rays_escaped
    assert result.detectors["ghosts"].num_rays_hit > 0
    assert result.detectors["D"].num_rays_hit == plain.detectors["D"].num_rays_hit
    assert_allclose(ledger_total(result), ledger_total(plain), rtol=1e-6)


def test_unfiltered_detectors_on_one_plane_behave_as_before():
    be.set_backend("numpy")
    scene = window_scene(detectors={"first": None, "second": None})
    for kwargs in ({}, {"paths": True}):
        result = scene.trace(500, seed=1, **kwargs)
        assert result.detectors["first"].total_flux > 0.0
        assert result.detectors["second"].total_flux == 0.0


def test_filter_expressions_reject_misuse():
    with pytest.raises(TypeError, match="&, | and ~"):
        ghost_order(2) and nominal()
    with pytest.raises(ValueError, match="either n or min/max"):
        ghost_order()
    with pytest.raises(ValueError, match="either n or min/max"):
        ghost_order(2, max=3)
    with pytest.raises(TypeError):
        ghost_order(2) & "L1"


def test_unknown_name_and_too_many_targets_raise():
    be.set_backend("numpy")
    scene = window_scene(detectors={"D": reflected_at("nope")})
    with pytest.raises(ValueError, match="'nope'.*Known names.*W0.front"):
        scene.trace(10, seed=1)

    names = [f"W{i}" for i in range(65)]
    many = hit(names[0])
    for name in names[1:]:
        many = many | hit(name)
    scene = window_scene(num_windows=65, detectors={"D": many})
    with pytest.raises(ValueError, match="65 different hit.. targets; at most 64"):
        scene.trace(10, seed=1)


def test_filter_survives_scene_json_and_ir_json(tmp_path):
    be.set_backend("numpy")
    expr = (ghost_order(2) & ~reflected_at("W1")) | exact_path([4, 8]) | hit("W0")
    scene = window_scene(detectors={"D": expr, "all": None})
    path = tmp_path / "scene.json"
    scene.to_json(path)
    loaded = NSQScene.from_json(path)
    assert [d.path_filter for d in loaded.detectors] == [expr, None]
    assert "path_filter" not in json.loads(path.read_text())["detectors"][1]

    ir = lower(scene, strict=False)
    restored = scene_ir_from_dict(json.loads(json.dumps(scene_ir_to_dict(ir))))
    assert restored.sensors[0].path_filter == ir.sensors[0].path_filter


def test_backend_without_path_support_is_refused():
    class Legacy(NumpyBackend):
        supports_paths = False

    be.set_backend("numpy")
    with pytest.raises(UnsupportedSceneError, match="path signatures"):
        window_scene().trace(10, backend=Legacy(), paths=True)
    with pytest.raises(UnsupportedSceneError, match="path signatures"):
        window_scene(detectors={"D": nominal()}).trace(10, backend=Legacy())
    assert window_scene().trace(10, backend=Legacy()).paths is None


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


def test_rank_shares_errors_and_table(set_test_backend):
    result = window_scene().trace(20_000, seed=11, paths=True)
    full = result.paths.rank("D", top_k=None)
    assert_allclose(sum(r.share for r in full), 1.0, rtol=1e-9)
    assert_allclose(full.total_flux, result.total_flux_detected, rtol=1e-5)
    assert [r.flux for r in full] == sorted((r.flux for r in full), reverse=True)

    top = result.paths.rank("D", top_k=3)
    assert len(top) == 3 and top.num_paths == len(full)
    assert top[0].path == "nominal"
    assert "of" in str(top) and "nominal" in str(top)
    assert list(top.to_dataframe()["path"]) == [r.path for r in top]
    with pytest.raises(KeyError, match="No detector named 'x'"):
        result.paths.rank("x")


def test_relative_error_matches_the_spread_over_seeds():
    be.set_backend("numpy")
    scene = window_scene()
    rows = []
    for seed in range(40):
        table = scene.trace(1000, seed=seed, paths=True).paths.rank("D", None)
        rows.append({r.path: r for r in table}["W0.back R, W0.front R"])
    fluxes = np.array([r.flux for r in rows])
    spread = fluxes.std(ddof=1) / fluxes.mean()
    quoted = np.mean([r.relative_error for r in rows])
    # Standard error of a standard deviation from 40 samples is 11 %.
    assert 0.6 < quoted / spread < 1.5


def test_ranking_is_independent_of_batch_size():
    be.set_backend("numpy")
    tables = [
        window_scene().trace(5000, seed=2, batch_size=b, paths=True).paths.rank("D")
        for b in (700, 5000)
    ]
    assert [r.signature for r in tables[0]] == [r.signature for r in tables[1]]
    assert [r.num_rays for r in tables[0]] == [r.num_rays for r in tables[1]]


def test_hash_collisions_are_resolved(monkeypatch):
    """A zero multiplier makes the hash depend on the last column only."""
    rows = np.array([[1, 2, -1], [3, 4, -1], [1, 2, -1], [5, 6, 7]], dtype=np.int32)
    monkeypatch.setattr(nsq_paths, "_HASH_MULTIPLIER", 0)
    first, inverse = nsq_paths._group_rows(rows)
    assert len(first) == 3
    assert (rows[first][inverse] == rows).all()


def test_exact_path_rejects_the_overflow_row():
    row = window_scene().trace(200, seed=1, paths=True).paths.rank("D")[0]
    with pytest.raises(ValueError, match="aggregates"):
        exact_path(replace(row, overflow=True))
