"""Export tests for the 3D viewers (issue #1064: glTF 2.0)."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import vtk

from optiland.nonsequential import sequential_to_nonsequential
from optiland.nonsequential.visualization import NSQViewer3D
from optiland.samples.objectives import CookeTriplet
from optiland.visualization.base import BaseViewer3D
from optiland.visualization.system import OpticViewer3D

TRIANGLES = 4
LINES = 1


def _gltf(path: Path) -> dict:
    gltf = json.loads(path.read_text(encoding="utf-8"))
    assert gltf["asset"]["version"] == "2.0"
    assert gltf.get("buffers")
    assert all(buffer["uri"].startswith("data:") for buffer in gltf["buffers"])
    return gltf


def _modes(gltf: dict) -> list[int]:
    return [
        primitive.get("mode", TRIANGLES)
        for mesh in gltf.get("meshes", [])
        for primitive in mesh.get("primitives", [])
    ]


@contextlib.contextmanager
def _track_started_interactors():
    started = []

    class _RecordingInteractor(vtk.vtkRenderWindowInteractor):
        def Start(self):
            started.append(self)

    with patch.object(vtk, "vtkRenderWindowInteractor", _RecordingInteractor):
        yield started


class _ConcreteViewer3D(BaseViewer3D):
    def view(self, **kwargs):
        return None


def _sphere_window():
    renderer = vtk.vtkRenderer()
    source = vtk.vtkSphereSource()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(source.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    renderer.AddActor(actor)
    window = vtk.vtkRenderWindow()
    window.AddRenderer(renderer)
    window.SetSize(64, 64)
    return window


class TestBaseExportGltf:
    @pytest.mark.parametrize(
        "filename, expected",
        [("scene", "scene.gltf"), ("scene.GLTF", "scene.GLTF")],
    )
    def test_writes_self_contained_gltf(self, tmp_path, filename, expected):
        window = _sphere_window()
        try:
            written = _ConcreteViewer3D(None)._export_gltf(window, tmp_path / filename)
        finally:
            window.Finalize()
        assert written == tmp_path / expected and written.exists()
        assert window.GetOffScreenRendering() == 1
        assert _modes(_gltf(written)) == [TRIANGLES]

    def test_missing_parent_directory_raises(self, tmp_path):
        window = _sphere_window()
        target = tmp_path / "missing" / "x.gltf"
        try:
            with pytest.raises(OSError, match="could not be written"):
                _ConcreteViewer3D(None)._export_gltf(window, target)
        finally:
            window.Finalize()
        assert not target.exists()


class TestOpticViewer3DGltfExport:
    @pytest.fixture
    def optic(self, set_test_backend):
        return CookeTriplet()

    def test_export_cooke_triplet(self, tmp_path, optic):
        written = OpticViewer3D(optic).export_gltf(tmp_path / "cooke", num_rays=3)
        assert written == tmp_path / "cooke.gltf"
        modes = _modes(_gltf(written))
        assert modes.count(TRIANGLES) == 4  # three elements + image plane
        assert modes.count(LINES) > 0
        assert not any(p.suffix == ".bin" for p in tmp_path.iterdir())

    def test_export_does_not_start_interactor(self, tmp_path, optic):
        viewer = OpticViewer3D(optic)
        with _track_started_interactors() as started:
            assert viewer.export_gltf(tmp_path / "x.gltf", num_rays=3).exists()
        assert started == []


class TestNSQViewer3DGltfExport:
    @pytest.fixture
    def scene(self, set_test_backend):
        return sequential_to_nonsequential(CookeTriplet())

    @pytest.mark.parametrize("num_rays, has_lines", [(3, True), (0, False)])
    def test_export_writes_meshes_and_optional_rays(
        self, tmp_path, scene, num_rays, has_lines
    ):
        written = NSQViewer3D(scene).export_gltf(tmp_path / "nsq", num_rays=num_rays)
        modes = _modes(_gltf(written))
        assert modes.count(TRIANGLES) > 0
        assert (modes.count(LINES) > 0) is has_lines
