"""C1c: authoritative front/back medium ids and populated volumes.

The consistency test traces 1e4 rays per scene through the reference
engine and checks, on every refractive and reflective hit, that the medium a
ray ends up in (``rays.n_current``/``k_current``, resolved by the live
component from ``n_geom``) is the IR medium on the side of ``n_geom`` the ray
now travels toward: ``back_medium_id`` along ``+n_geom``, ``front_medium_id``
along ``-n_geom``. A mismatch is a lowering bug (SPEC_NSQ_Updates_20261219.md,
section 5.1, C1c).

Kramer Harrison, 2026
"""

from __future__ import annotations

import numpy as np
import pytest

from optiland.backend.utils import to_numpy
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.components.reflective import ReflectiveComponent
from optiland.nonsequential.components.refractive import RefractiveComponent
from optiland.nonsequential.ir import PrimitiveIR, lower
from optiland.nonsequential.ir.bsdf_ir import BsdfIR
from optiland.nonsequential.ir.tables import K_TOLERANCE, N_TOLERANCE
from optiland.nonsequential.testing import conformance_scenes
from tests.nonsequential._ir_scenes import IR_SCENES, cemented_doublet

CONSISTENCY_RAYS = 10_000

# Conformance scenes in which no ray ever interacts with a surface (a bare
# source/detector pair, or decoys placed off the beam), so there is no hit
# whose medium could be checked.
_NO_INTERACTION = {"inverse_square", "lambertian_cos4", "bench_surface_count"}


def _prim(**overrides) -> PrimitiveIR:
    kwargs = {
        "id": 0,
        "kind": "plane",
        "to_world": np.eye(4),
        "params": {},
        "bsdf": BsdfIR(kind="none"),
        "interior_medium_id": 1,
        "exterior_medium_id": 0,
        "volume_id": None,
        "component_kind": "refractive",
        "scatter_fraction": 1.0,
    }
    kwargs.update(overrides)
    return PrimitiveIR(**kwargs)


class TestMediumIds:
    def test_new_ids_default_from_aliases(self):
        p = _prim()
        assert (p.front_medium_id, p.back_medium_id) == (0, 1)

    def test_disagreeing_alias_raises(self):
        with pytest.raises(ValueError, match="disagrees"):
            _prim(front_medium_id=1)

    def test_lens_faces(self):
        ir = lower(IR_SCENES["polychromatic_lens"]())
        front, back, _edge = ir.primitives
        glass = next(m.id for m in ir.media if m.name == "N-BK7")
        vacuum = next(m.id for m in ir.media if m.name == "vacuum")
        assert (front.front_medium_id, front.back_medium_id) == (vacuum, glass)
        assert (back.front_medium_id, back.back_medium_id) == (glass, vacuum)
        assert front.exterior_medium_id == front.front_medium_id
        assert front.interior_medium_id == front.back_medium_id


class TestVolumes:
    def test_lens_is_one_volume(self):
        ir = lower(IR_SCENES["polychromatic_lens"]())
        (volume,) = ir.volumes
        assert volume.boundary_primitive_ids == (0, 1, 2)
        assert ir.media[volume.interior_medium_id].name == "N-BK7"
        assert all(p.volume_id == 0 for p in ir.primitives)

    def test_doublet_shares_the_cemented_interface(self):
        ir = lower(cemented_doublet())
        crown, flint = ir.volumes
        names = [p.name for p in ir.primitives]
        cemented = names.index("D.cemented")
        assert cemented in crown.boundary_primitive_ids
        assert cemented in flint.boundary_primitive_ids
        assert ir.primitives[cemented].volume_id == crown.id
        assert ir.media[crown.interior_medium_id].name == "N-BK7"
        assert ir.media[flint.interior_medium_id].name == "N-SF2"
        # The cemented face's media are the two interiors, front to back.
        p = ir.primitives[cemented]
        assert p.front_medium_id == crown.interior_medium_id
        assert p.back_medium_id == flint.interior_medium_id

    def test_bare_surfaces_form_no_volume(self):
        ir = lower(IR_SCENES["coated_window"]())
        assert ir.volumes == ()
        assert all(p.volume_id is None for p in ir.primitives)


def _record_hits(monkeypatch) -> list[tuple]:
    """Wrap ``interact`` to log (component, rays, n_geom, hit rows) afterwards."""
    log: list[tuple] = []
    for cls in (RefractiveComponent, ReflectiveComponent):
        original = cls.interact

        def wrapped(
            self,
            rays,
            t,
            normals,
            hit_mask,
            rng,
            bsdf_ir,
            n_geom,
            *a,
            _original=original,
            **kw,
        ):
            _original(self, rays, t, normals, hit_mask, rng, bsdf_ir, n_geom, *a, **kw)
            rows = np.flatnonzero(to_numpy(hit_mask))
            if rows.size:
                dirs = np.stack(
                    [to_numpy(rays.L), to_numpy(rays.M), to_numpy(rays.N)], axis=1
                )[rows]
                log.append(
                    (
                        self,
                        np.einsum("ij,ij->i", dirs, np.asarray(to_numpy(n_geom))[rows]),
                        np.asarray(to_numpy(rays.wavelength))[rows],
                        np.asarray(to_numpy(rays.n_current))[rows],
                        np.asarray(to_numpy(rays.k_current))[rows],
                        np.asarray(to_numpy(rays.flux))[rows],
                    )
                )

        monkeypatch.setattr(cls, "interact", wrapped)
    return log


def _assert_ir_medium_matches_reference_engine(
    scene, monkeypatch, require_hits: bool = True
) -> None:
    ir = lower(scene, strict=False)
    index_of = {id(c): i for i, c in enumerate(scene.surfaces)}
    log = _record_hits(monkeypatch)
    scene.trace(num_rays=CONSISTENCY_RAYS, seed=3, backend=NumpyBackend(seed=3))

    checked = 0
    for component, along, wl, n_cur, k_cur, flux in log:
        prim = ir.primitives[index_of[id(component)]]
        live = flux > 0.0  # a zero-weight ray carries no medium claim
        ids = np.where(along > 0.0, prim.back_medium_id, prim.front_medium_id)
        for medium_id in np.unique(ids[live]):
            rows = live & (ids == medium_id)
            medium = ir.media[medium_id]
            n_err = np.abs(medium.n_table.evaluate(wl[rows]) - n_cur[rows])
            k_err = np.abs(medium.k_table.evaluate(wl[rows]) - k_cur[rows])
            assert np.max(n_err) <= N_TOLERANCE, (prim.name, medium.name)
            assert np.max(k_err) <= K_TOLERANCE, (prim.name, medium.name)
            checked += int(rows.sum())
    if require_hits:
        assert checked > 0


@pytest.mark.parametrize("name", sorted(IR_SCENES))
def test_ir_medium_matches_reference_engine_on_every_hit(name, monkeypatch):
    _assert_ir_medium_matches_reference_engine(IR_SCENES[name](), monkeypatch)


@pytest.mark.parametrize("conf", conformance_scenes(), ids=lambda c: c.name)
def test_ir_medium_matches_reference_on_conformance_scenes(conf, monkeypatch):
    _assert_ir_medium_matches_reference_engine(
        conf.build(), monkeypatch, require_hits=conf.name not in _NO_INTERACTION
    )
