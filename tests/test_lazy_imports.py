"""What an import loads, and that each lazy name still resolves.

The first group runs in fresh interpreters, because the test session itself has
Torch, VTK and IPython loaded. One interpreter makes several checks, since each
start costs seconds. There is no check of the wall-clock time.
"""

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import optiland
import optiland.backend as be
import optiland.optimization.optimizer.live_plotter as live_plotter

ROOT = Path(__file__).resolve().parents[1]

ROOT_NAMES = {
    "ComponentRenderer": "optiland.visualization.component_renderer",
    "GeometryFactory": "optiland.surfaces.factories.geometry_factory",
    "InteractionModelFactory": "optiland.surfaces.factories.interaction_model_factory",
    "ParaxialDomainWarning": "optiland.paraxial_path",
    "SurfaceFactory": "optiland.surfaces.factories.surface_factory",
    "UnsupportedParaxialGeometryError": "optiland.paraxial_path",
    "operand_registry": "optiland.optimization.operand.operand",
}


def _run(script: str) -> None:
    """Run ``script`` in a fresh interpreter and fail with its output."""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_backend_import_is_light_and_torch_loads_on_demand():
    _run("""
import sys
import optiland.backend as be

heavy = ("torch", "vtk", "vtkmodules", "IPython", "pandas", "matplotlib.pyplot")
assert [name for name in heavy if name in sys.modules] == []

import numpy as np
be.set_backend("numpy")
assert be.array_equal(be.sin(be.array([0.0])), be.array([0.0]))
assert be.ndarray is np.ndarray
assert "ndarray" in dir(be)
assert "torch" not in sys.modules, "the NumPy backend must not load Torch"

# A blocked import leaves None in sys.modules.
sys.modules["torch"] = None
assert be.ndarray is np.ndarray
del sys.modules["torch"]

try:
    import torch
except ImportError:
    sys.exit()
assert isinstance(torch.zeros(1), be.ndarray)
assert isinstance(np.zeros(1), be.ndarray)
assert be.get_backend() == "numpy"
assert "optiland.backend.torch_backend" not in sys.modules
be.set_backend("torch")
assert isinstance(be.array([1.0]), torch.Tensor)
assert be.array_equal(be.array([1.0]), be.array([1.0]))
assert be.list_available_backends() == ["numpy", "torch"]
""")


def test_broken_torch_counts_as_missing():
    _run('''
import importlib.abc
import importlib.util
import sys

class BrokenTorch(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Torch is on disk, but a library that it needs does not load."""

    attempts = 0

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch":
            return importlib.util.spec_from_loader(fullname, self)

    def exec_module(self, module):
        BrokenTorch.attempts += 1
        raise OSError("[WinError 126] The specified module could not be found")

sys.meta_path.insert(0, BrokenTorch())
import numpy as np
import optiland.backend as be

for _ in range(2):
    try:
        be.set_backend("torch")
    except ValueError as error:
        assert str(error) == (
            "Unknown backend 'torch'. Valid options are: numpy. Install the extra "
            "for a missing backend, e.g. pip install optiland[torch]."
        ), str(error)
    else:
        raise AssertionError("set_backend must fail")
    assert be.list_available_backends() == ["numpy"]
assert BrokenTorch.attempts == 1
assert be.get_backend() == "numpy"
assert be.ndarray is np.ndarray
assert not hasattr(be, "TorchBackend")
''')


def test_optic_import_and_2d_drawing_do_not_load_vtk_or_ipython():
    _run("""
import sys
import optiland.optic

def loaded():
    return [n for n in ("vtk", "vtkmodules", "IPython") if n in sys.modules]

assert loaded() == []

import optiland
lens = optiland.samples.objectives.CookeTriplet()
lens.draw()
import optiland.optimization
assert loaded() == []

viewer = optiland.visualization.OpticViewer3D
assert viewer is optiland.visualization.system.OpticViewer3D
assert viewer is optiland.visualization.system.optic_viewer_3d.OpticViewer3D
assert "vtk" in sys.modules
""")


def test_modules_import_first_in_any_order():
    # The root package used to import everything in one fixed order, which hid
    # that some modules could not be the first to load. Loading the packages
    # again in one process is much faster than one process for each of them.
    _run("""
import importlib
import pkgutil
import sys
import optiland

names = [m.name for m in pkgutil.iter_modules(optiland.__path__)]
failures = {}
for name in names:
    if name.startswith("_"):
        continue
    for loaded in [m for m in sys.modules if m.split(".")[0] == "optiland"]:
        del sys.modules[loaded]
    try:
        importlib.import_module(f"optiland.{name}")
    except ImportError as error:
        failures[name] = str(error)
assert not failures, failures
""")


@pytest.mark.parametrize("name", ROOT_NAMES)
def test_root_names_resolve(name):
    module = sys.modules[ROOT_NAMES[name]]
    assert getattr(optiland, name) is getattr(module, name)
    assert name in dir(optiland)
    assert name in optiland.__all__


@pytest.mark.parametrize(
    "path",
    [
        "optic.Optic",
        "materials.IdealMaterial",
        "psf.FFTPSF",
        "samples.objectives.CookeTriplet",
        "colorimetry.core.spectrum_to_xyz",
        "interactions.phase_interaction_model.PhaseInteractionModel",
        "visualization.component_renderer.ComponentRenderer",
        "backend.numpy_backend.NumpyBackend",
    ],
)
def test_submodules_resolve_by_attribute_access(path):
    value = optiland
    for part in path.split("."):
        value = getattr(value, part)
    assert isinstance(value, type | types.FunctionType)


@pytest.mark.parametrize("name", ["missing", "a.b", "__main__", "__wrapped__"])
def test_unknown_root_attribute(name):
    assert not hasattr(optiland, name)
    with pytest.raises(AttributeError, match="module 'optiland' has no attribute"):
        getattr(optiland, name)
    assert "optiland.__main__" not in sys.modules


@pytest.mark.parametrize(
    "module", [optiland.visualization, optiland.visualization.system, live_plotter]
)
def test_unknown_attribute_of_lazy_modules(module):
    with pytest.raises(AttributeError, match="has no attribute 'missing'"):
        module.missing  # noqa: B018


def test_backend_ndarray_covers_both_libraries():
    torch = pytest.importorskip("torch")
    assert be.ndarray == (np.ndarray, torch.Tensor)
    assert isinstance(be.TorchBackend, type)


def test_live_plotter_display_is_the_ipython_function():
    display = pytest.importorskip("IPython.display").display
    assert live_plotter.display is display
