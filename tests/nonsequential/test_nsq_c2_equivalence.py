"""C2: the batched intersection engine reproduces the pre-change engine.

``data/c2_pre_change_totals.json`` holds detector and ledger totals that the
engine produced *before* C2 (per-component intersection loop), traced in
float64 on the NumPy backend at fixed seeds. Every scene in
:func:`tests.nonsequential._c2_scenes.equivalence_scenes` must reproduce
them within 1e-12 relative. Integer counters must match exactly.

That engine used a self-intersection threshold (25 ulps of the ray's
coordinates) that let some rays hit the surface they had just reached again.
In ``ir/scattering_lens`` 4 of 20 000 rays do so. The threshold has been fixed
since, so these tests trace with the old one: they compare the intersection
engines, not the threshold.

Regenerate (only from a pre-change engine)::

    python -m tests.nonsequential.test_nsq_c2_equivalence --regenerate

Kramer Harrison, 2026
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import optiland.backend as be
from optiland.backend.utils import to_numpy
from optiland.nonsequential import _tol
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.ray_bundle import NSQRayBundle
from tests.nonsequential._c2_scenes import EquivalenceScene, equivalence_scenes

DATA_PATH = Path(__file__).parent / "data" / "c2_pre_change_totals.json"
REL_TOL = 1e-12

_LEDGER_FLOATS = (
    "total_flux_in",
    "total_flux_detected",
    "total_flux_tapped",
    "total_flux_absorbed",
    "total_flux_coating",
    "total_flux_bulk_absorbed",
    "total_flux_escaped",
    "total_flux_lost",
)
_LEDGER_INTS = (
    "num_rays_total",
    "num_rays_absorbed",
    "num_rays_escaped",
    "num_rays_flux_killed",
    "num_rays_depth_killed",
)


def _detector_totals(det_result: object) -> dict[str, float]:
    """Scalar fingerprints of one detector result.

    ``flux_sum`` and ``flux_weighted`` (a position-weighted checksum) catch a
    ray landing in a different bin, which ``total_flux`` alone would miss.
    """
    out: dict[str, float] = {}
    if hasattr(det_result, "total_flux"):
        out["total_flux"] = float(to_numpy(det_result.total_flux))
    if hasattr(det_result, "num_rays_hit"):
        out["num_rays_hit"] = int(det_result.num_rays_hit)
    for attr in ("data", "flux"):
        arr = getattr(det_result, attr, None)
        if arr is None:
            continue
        flat = np.asarray(to_numpy(arr), dtype=np.float64).ravel()
        weights = 1.0 + np.arange(flat.size, dtype=np.float64) / max(flat.size, 1)
        out[f"{attr}_sum"] = float(flat.sum())
        out[f"{attr}_weighted"] = float((flat * weights).sum())
        break
    return out


def _use_pre_change_threshold(patch: pytest.MonkeyPatch) -> None:
    """Restore the self-intersection threshold of the pre-change engine."""

    def coordinate_scale(rays: NSQRayBundle) -> np.ndarray:
        largest = be.maximum(be.abs(rays.x), be.abs(rays.y))
        return be.maximum(largest, be.abs(rays.z))

    patch.setattr(NSQRayBundle, "coordinate_scale", coordinate_scale)
    patch.setattr(_tol, "DEFAULT_ACCEPT_K_FLOAT64", 25)


def trace_totals(spec: EquivalenceScene) -> dict[str, object]:
    """Trace one scene on the NumPy backend in float64 and fingerprint it.

    Args:
        spec: The scene and its trace settings.

    Returns:
        JSON-ready dict of ledger and per-detector totals.
    """
    be.set_backend("numpy")
    be.set_precision("float64")
    with pytest.MonkeyPatch.context() as patch:
        _use_pre_change_threshold(patch)
        result = spec.build().trace(
            num_rays=spec.num_rays,
            seed=spec.seed,
            max_depth=spec.max_depth,
            backend=NumpyBackend(seed=spec.seed),
        )
    totals: dict[str, object] = {
        key: float(getattr(result, key)) for key in _LEDGER_FLOATS
    }
    totals.update({key: int(getattr(result, key)) for key in _LEDGER_INTS})
    totals["detectors"] = {
        name: _detector_totals(det) for name, det in result.detectors.items()
    }
    return totals


def _close(new: float, ref: float, scale: float) -> bool:
    """``REL_TOL`` relative closeness.

    The only absolute floor is one float64 ulp of ``scale`` (the launched
    flux), so a ledger term that is zero up to rounding compares as zero.
    """
    floor = np.finfo(np.float64).eps * scale
    return abs(new - ref) <= max(REL_TOL * max(abs(ref), abs(new)), floor)


def _max_rel_dev(new: dict, ref: dict, path: str, devs: list) -> None:
    for key, ref_val in ref.items():
        new_val = new[key]
        if isinstance(ref_val, dict):
            _max_rel_dev(new_val, ref_val, f"{path}/{key}", devs)
        elif isinstance(ref_val, int) and not isinstance(ref_val, bool):
            devs.append((f"{path}/{key}", float(new_val != ref_val) * np.inf))
        else:
            denom = max(abs(ref_val), abs(new_val))
            devs.append(
                (f"{path}/{key}", abs(new_val - ref_val) / denom if denom else 0.0)
            )


def _stored() -> dict[str, dict]:
    with DATA_PATH.open() as fh:
        return json.load(fh)


_SCENES = equivalence_scenes()


@pytest.mark.parametrize("spec", _SCENES, ids=[s.name for s in _SCENES])
def test_totals_match_pre_change_engine(spec: EquivalenceScene) -> None:
    """Detector and ledger totals equal the stored pre-change totals."""
    ref = _stored()[spec.name]
    new = trace_totals(spec)
    scale = float(ref["total_flux_in"])

    for key in _LEDGER_INTS:
        assert new[key] == ref[key], f"{key}: {new[key]} != {ref[key]}"
    for key in _LEDGER_FLOATS:
        assert _close(new[key], ref[key], scale), f"{key}: {new[key]!r} vs {ref[key]!r}"
    assert set(new["detectors"]) == set(ref["detectors"])
    for det_name, ref_det in ref["detectors"].items():
        new_det = new["detectors"][det_name]
        assert set(new_det) == set(ref_det)
        for key, ref_val in ref_det.items():
            if key == "num_rays_hit":
                assert new_det[key] == ref_val, f"{det_name}.{key}"
            else:
                assert _close(new_det[key], ref_val, scale), (
                    f"{det_name}.{key}: {new_det[key]!r} vs {ref_val!r}"
                )


def test_every_scene_has_stored_totals() -> None:
    """The fixture covers the full scene list (no silently skipped scene)."""
    assert set(_stored()) == {s.name for s in _SCENES}


def _regenerate() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = {spec.name: trace_totals(spec) for spec in _SCENES}
    DATA_PATH.write_text(
        json.dumps(data, indent=1, sort_keys=True) + "\n", newline="\n"
    )
    print(f"wrote {len(data)} scenes to {DATA_PATH}")


def _report() -> None:
    stored = _stored()
    devs: list[tuple[str, float]] = []
    for spec in _SCENES:
        _max_rel_dev(trace_totals(spec), stored[spec.name], spec.name, devs)
    worst = max(devs, key=lambda d: d[1])
    nonzero = sum(1 for _, d in devs if d > 0.0)
    print(
        f"{len(devs)} values, {nonzero} differ; max rel dev {worst[1]:.3e} at {worst[0]}"
    )


if __name__ == "__main__":
    if "--regenerate" in sys.argv:
        _regenerate()
    else:
        _report()
