"""Tests for the Materials workspace P0 contracts."""

from __future__ import annotations

import pickle

import pytest

from optiland.materials import AbbeMaterial, IdealMaterial, Material
from optiland_gui.services.glass_map_surface import FakeMapSurface, MapSurface
from optiland_gui.services.materials_model import (
    Compensation,
    DesignGlassRow,
    FinderCandidate,
    GlassKind,
    GlassRef,
    Palette,
    PreviewRequest,
    PreviewResult,
    RowFlag,
)


def test_glass_ref_round_trip_dict_and_pickle():
    ref = GlassRef(GlassKind.CATALOG, "N-BK7", "schott", 1.5168, 64.17, 0.0)
    assert GlassRef.from_dict(ref.to_dict()) == ref
    assert pickle.loads(pickle.dumps(ref)) == ref
    assert ref.key == "schott/N-BK7"
    assert ref.label() == "N-BK7 (schott)"


def test_from_material_catalog():
    ref = GlassRef.from_material(Material("N-BK7", catalog="schott"))
    assert ref.kind is GlassKind.CATALOG
    assert (ref.name, ref.catalog) == ("N-BK7", "schott")
    assert ref.nd == pytest.approx(1.5168, abs=1e-4)
    assert ref.vd == pytest.approx(64.17, abs=0.05)


def test_from_material_bare_name_resolves_catalog():
    ref = GlassRef.from_material(Material("N-BK7"))
    assert ref.kind is GlassKind.CATALOG
    assert ref.catalog == "schott"


def test_from_material_model_air_ideal_mirror_unknown():
    model = GlassRef.from_material(AbbeMaterial(1.62, 36.0, model="buchdahl"))
    assert model.kind is GlassKind.MODEL
    assert model.nd == pytest.approx(1.62, abs=1e-9)
    assert model.vd == pytest.approx(36.0, rel=1e-3)
    assert GlassRef.from_material(IdealMaterial(1.0)).kind is GlassKind.AIR
    ideal = GlassRef.from_material(IdealMaterial(1.7))
    assert (ideal.kind, ideal.nd) == (GlassKind.IDEAL, pytest.approx(1.7))
    mirror = GlassRef.from_material(IdealMaterial(1.0), reflective=True)
    assert mirror.kind is GlassKind.MIRROR
    assert GlassRef.from_material(object()).kind is GlassKind.UNKNOWN


def test_to_material_round_trips_kind():
    for ref in (
        GlassRef(GlassKind.CATALOG, "N-BK7", "schott"),
        GlassRef(GlassKind.MODEL, "Model", None, 1.62, 36.0),
        GlassRef(GlassKind.AIR, "Air", None, 1.0),
        GlassRef(GlassKind.IDEAL, "Ideal", None, 1.7),
    ):
        assert GlassRef.from_material(ref.to_material()).kind is ref.kind
    with pytest.raises(ValueError):
        GlassRef(GlassKind.MIRROR, "Mirror", None).to_material()
    with pytest.raises(ValueError):
        GlassRef(GlassKind.MODEL, "Model", None).to_material()


def test_palette_contains_and_round_trip():
    palette = Palette(
        catalogs=("schott", "ohara"),
        include=frozenset({("H-K9L", "cdgm")}),
        exclude=frozenset({("N-SF66", "schott")}),
        preferred_only=True,
    )
    assert palette.contains("N-BK7", "schott")
    assert palette.contains("H-K9L", "cdgm")
    assert not palette.contains("N-SF66", "schott")
    assert not palette.contains("H-ZF52", "cdgm")
    assert palette.catalog_rank("ohara") == 1
    assert palette.catalog_rank("cdgm") == 2
    assert Palette.from_dict(palette.to_dict()) == palette
    assert Palette.from_dict(None) == Palette()


def test_row_flags_and_substitutable():
    ref = GlassRef(GlassKind.CATALOG, "N-BK7", "schott")
    row = DesignGlassRow(1, (1, 2), ref, flags=RowFlag.AMBIGUOUS | RowFlag.NO_ND)
    assert RowFlag.AMBIGUOUS in row.flags and row.substitutable
    row.flags |= RowFlag.CONFIG_VARIES
    assert not row.substitutable
    air = DesignGlassRow(2, None, GlassRef(GlassKind.AIR, "Air", None))
    assert not air.substitutable


def test_preview_and_finder_types_pickle():
    ref = GlassRef(GlassKind.CATALOG, "N-F2", "schott")
    request = PreviewRequest(3, 0, ((1, ref),), None, Compensation.RAW, "full")
    assert pickle.loads(pickle.dumps(request)) == request
    result = PreviewResult(3, "RMS spot", 2.0, 1.5)
    assert result.headline_delta == pytest.approx(-0.5)
    candidate = FinderCandidate((ref, ref), (0.01, -0.005), 1e-6, 2.0, result)
    assert pickle.loads(pickle.dumps(candidate)).refs == (ref, ref)


def test_fake_map_surface_implements_protocol(qapp):
    surface = FakeMapSurface()
    assert isinstance(surface, MapSurface)
    surface.set_scene({"points": [], "markers": [{"surface": 1}]})
    assert surface.markers == [{"surface": 1}]
    surface.highlight(["schott/N-BK7"])
    surface.set_drag_enabled(False, "heavy system")
    assert surface.highlighted == ["schott/N-BK7"]
    assert (surface.drag_enabled, surface.drag_reason) == (False, "heavy system")
