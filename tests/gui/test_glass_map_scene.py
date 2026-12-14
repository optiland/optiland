"""Pure scene builder of the glass map."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from optiland.materials import GlassTable
from optiland_gui.services.glass_map_scene import build_scene
from optiland_gui.services.materials_model import (
    DesignGlassRow,
    GlassKind,
    GlassRef,
    Palette,
)


@pytest.fixture(scope="module")
def frame():
    return GlassTable.load().frame


def row(surface, kind, name, catalog, nd=None, vd=None, dpgf=None):
    return DesignGlassRow(surface, None, GlassRef(kind, name, catalog, nd, vd, dpgf))


def test_points_keyed_and_palette_flagged(frame):
    scene = build_scene(frame, Palette(catalogs=("schott",)))
    by_key = {p["key"]: p for p in scene["points"]}
    bk7 = by_key["schott/N-BK7"]
    assert bk7["in_palette"] and bk7["kind"] == "catalog"
    assert bk7["x"] == pytest.approx(64.17, abs=0.1)
    assert bk7["y"] == pytest.approx(1.5168, abs=1e-3)
    assert not any(p["in_palette"] for p in scene["points"] if p["catalog"] == "hoya")
    assert scene["axes"]["x"] == {
        "key": "vd",
        "label": "Abbe number Vd",
        "reversed": True,
    }
    assert scene["axes"]["y"]["key"] == "nd" and scene["normal_line"] is None
    json.dumps(scene, allow_nan=False)


def test_glasses_without_nd_are_excluded(frame):
    scene = build_scene(frame, Palette(catalogs=("ami",)))
    keys = {p["key"] for p in scene["points"]}
    assert "ami/AMTIR-1" not in keys
    nd_count = int((frame["nd"].notna() & frame["vd"].notna()).sum())
    assert len(build_scene(frame, Palette())["points"]) <= nd_count


def test_include_exclude(frame):
    palette = Palette(
        catalogs=("schott",),
        exclude=frozenset({("N-BK7", "schott")}),
    )
    by_key = {p["key"]: p for p in build_scene(frame, palette)["points"]}
    assert not by_key["schott/N-BK7"]["in_palette"]


def test_pgf_projection_has_normal_line(frame):
    scene = build_scene(frame, Palette(catalogs=("schott",)), projection="pgf_vd")
    (x0, y0), (x1, y1) = scene["normal_line"]
    assert y0 == pytest.approx(0.6438 - 0.001682 * x0)
    assert y1 == pytest.approx(0.6438 - 0.001682 * x1)
    assert scene["axes"]["y"]["key"] == "pgf" and scene["axes"]["x"]["key"] == "vd"
    assert all(0.4 < p["y"] < 0.8 for p in scene["points"])


def test_user_glass_kind():
    frame = pd.DataFrame(
        {
            "name": ["Mine", "N-BK7"],
            "catalog": ["lab", "schott"],
            "nd": [1.6, 1.5168],
            "vd": [40.0, 64.17],
            "pgf": [0.57, 0.536],
            "dpgf": [0.0, 0.0],
            "provenance_nd": ["user", "catalog"],
        }
    )
    scene = build_scene(frame, Palette(catalogs=("lab",)))
    kinds = {p["key"]: p["kind"] for p in scene["points"]}
    assert kinds == {"lab/Mine": "user", "schott/N-BK7": "catalog"}


def test_markers(frame):
    rows = [
        row(1, GlassKind.CATALOG, "N-BK7", "schott", 1.5168, 64.17),
        row(2, GlassKind.AIR, "Air", None, 1.0),
        row(3, GlassKind.MODEL, "Model", None, 1.7, 30.0, 0.01),
        row(4, GlassKind.MIRROR, "Mirror", None),
        row(5, GlassKind.CATALOG, "NoNd", "ami"),
    ]
    scene = build_scene(frame, Palette(), rows, focused=3)
    assert [m["surface"] for m in scene["markers"]] == [1, 3]
    bk7, model = scene["markers"]
    assert (bk7["x"], bk7["y"], bk7["kind"], bk7["focused"]) == (
        64.17,
        1.5168,
        "catalog",
        False,
    )
    assert model["kind"] == "model" and model["focused"] and model["key"] is None
    pgf = build_scene(frame, Palette(), rows, projection="pgf_vd")["markers"]
    assert pgf[1]["y"] == pytest.approx(0.6438 - 0.001682 * 30.0 + 0.01)
    assert pgf[0]["y"] == pytest.approx(0.536, abs=0.01)


def test_unknown_projection(frame):
    with pytest.raises(ValueError):
        build_scene(frame, Palette(), projection="nope")
