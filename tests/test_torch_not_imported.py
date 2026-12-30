"""Core modules must not import torch when they are imported.

The import of torch takes seconds, and the NumPy backend does not need it. A
module that needs torch at import time belongs in :data:`TORCH_MODULES`, and
only code of the Torch path may load it. The sources are parsed, not imported,
so the check does not depend on what other tests have loaded.

Kramer Harrison, 2026
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import optiland.optimization
from optiland.backend._torch import loaded_torch
from optiland.backend.utils import is_torch_tensor
from optiland.utils import machine_eps

ROOT = Path(__file__).resolve().parents[1]
# torch, and the modules (or packages) that import it.
TORCH_MODULES = (
    "torch",
    "optiland.backend.torch_backend",
    "optiland.geometries._chebyshev_zero_terms",
    "optiland.geometries.forbes._whole_sum",
    "optiland.geometries.forbes._zero_terms",
    "optiland.ml",
    "optiland.nonsequential",
    "optiland.optimization.evaluators._param_sync",
    "optiland.optimization.evaluators.autograd",
    "optiland.optimization.optimizer.torch",
    "optiland.optimization.variable.torch",
)
OPTIMIZERS = ("TorchAdamOptimizer", "TorchSGDOptimizer")


def _needs_torch(name: str) -> bool:
    return any(name == m or name.startswith(f"{m}.") for m in TORCH_MODULES)


def _import_time_nodes(node: ast.AST):
    """Yield the nodes that run on import: no functions, no TYPE_CHECKING blocks."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            continue
        if isinstance(child, ast.If) and "TYPE_CHECKING" in ast.unparse(child.test):
            for statement in child.orelse:
                yield statement
                yield from _import_time_nodes(statement)
            continue
        yield child
        yield from _import_time_nodes(child)


def _torch_imports(source: str, module: str, is_package: bool = False) -> list[str]:
    """Return the names under TORCH_MODULES that ``module`` imports on import."""
    found = []
    for node in _import_time_nodes(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = module.split(".")
                parts = parts[: len(parts) - node.level + is_package]
                base = ".".join([*parts, base]).rstrip(".")
            names = [f"{base}.{alias.name}" for alias in node.names]
        else:
            continue
        found += [name for name in names if _needs_torch(name)]
    return found


def test_core_modules_do_not_import_torch():
    found = {}
    for path in sorted((ROOT / "optiland").rglob("*.py")):
        parts = path.relative_to(ROOT).with_suffix("").parts
        is_package = parts[-1] == "__init__"
        module = ".".join(parts[:-1] if is_package else parts)
        if _needs_torch(module):
            continue
        names = _torch_imports(path.read_text(encoding="utf-8"), module, is_package)
        if names:
            found[module] = names
    assert not found


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import torch.nn as nn", ["torch.nn"]),
        ("try:\n    import torch\nexcept ImportError:\n    torch = None", ["torch"]),
        ("from . import _zero_terms", ["optiland.geometries.forbes._zero_terms"]),
        ("class A:\n    from torch import nn", ["torch.nn"]),
        ("def f():\n    import torch", []),
        ("if TYPE_CHECKING:\n    from torch import Tensor", []),
        ("import torchvision", []),
    ],
)
def test_the_check_finds_import_time_imports(source, expected):
    assert _torch_imports(source, "optiland.geometries.forbes.geometry") == expected


def test_helpers_do_not_import_torch(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert loaded_torch() is None
    assert not is_torch_tensor(np.ones(2))
    assert machine_eps(np.ones(2, dtype=np.float32)) == np.finfo(np.float32).eps
    assert "torch" not in sys.modules


def test_torch_optimizers_resolve_on_access():
    pytest.importorskip("torch")
    from optiland.optimization.optimizer import torch as package

    namespace = {}
    exec("from optiland.optimization import *", namespace)
    for name in OPTIMIZERS:
        assert name in dir(optiland.optimization)
        assert getattr(optiland.optimization, name) is getattr(package, name)
        assert namespace[name] is getattr(package, name)
    assert "OptimizationProblem" in namespace


def test_torch_optimizers_are_missing_if_torch_does_not_load(monkeypatch):
    def broken(*args):
        raise OSError("a library of torch does not load")

    monkeypatch.setattr(optiland.optimization, "_import_module", broken)
    for name in OPTIMIZERS:
        assert not hasattr(optiland.optimization, name)
    with pytest.raises(ImportError):
        from optiland.optimization import TorchAdamOptimizer  # noqa: F401
    exec("from optiland.optimization import *", {})


def test_unknown_name_raises_attribute_error():
    with pytest.raises(AttributeError, match="has no attribute 'NoSuchName'"):
        _ = optiland.optimization.NoSuchName


@pytest.mark.parametrize("module", ["optiland.optic", "optiland.optimization"])
def test_import_does_not_load_torch(module):
    code = f"import sys, {module}; assert 'torch' not in sys.modules"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
