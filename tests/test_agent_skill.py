"""Run the code in the bundled agent skill so it cannot drift from the API.

The skill in ``skills/optiland/`` teaches AI coding assistants how to use
Optiland. Every ```` ```python ```` block in its Markdown files is executed
here, in order, one namespace per file, so a renamed class, method or
argument fails this test instead of misleading an assistant.

The text around the snippets also names operands, variable types, surface
types, analyses and tolerance types; those names are checked against the
registries and modules they come from.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib
import pytest

import optiland.backend as be

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SKILL_DIR = Path(__file__).resolve().parents[1] / "skills" / "optiland"
_FENCE = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)
_FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)

# This file switches the backend itself, so it runs once, not per backend.
_BACKEND_FILE = "backends-and-gradients.md"


def _skill_files() -> list[Path]:
    return sorted(SKILL_DIR.rglob("*.md"))


def _snippets(path: Path) -> list[str]:
    return _FENCE.findall(path.read_text(encoding="utf-8"))


def _run_snippets(path: Path) -> None:
    namespace: dict = {"__name__": "__skill__"}
    for i, code in enumerate(_snippets(path)):
        try:
            exec(compile(code, f"{path.name}[{i}]", "exec"), namespace)
        finally:
            plt.close("all")


@pytest.fixture(autouse=True)
def _no_vtk_windows(monkeypatch):
    """Fail instead of opening an interactive 3D window."""
    from optiland.optic import Optic

    def _refuse(*args, **kwargs):
        raise AssertionError("skill snippets must not call draw3D()")

    monkeypatch.setattr(Optic, "draw3D", _refuse)


def test_skill_has_valid_frontmatter():
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    match = _FRONTMATTER.match(text)
    assert match, "SKILL.md must start with YAML frontmatter"
    fields = dict(
        line.split(":", 1) for line in match.group(1).splitlines() if ":" in line
    )
    assert fields["name"].strip() == SKILL_DIR.name
    description = fields["description"].strip()
    assert 0 < len(description) <= 1024


def test_skill_references_exist():
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    referenced = set(re.findall(r"`(references/[\w\-]+\.md)`", text))
    assert referenced, "SKILL.md should point to its reference files"
    for rel in referenced:
        assert (SKILL_DIR / rel).is_file(), f"missing {rel}"
    on_disk = {f"references/{p.name}" for p in (SKILL_DIR / "references").glob("*.md")}
    assert on_disk == referenced, "every reference file is linked from SKILL.md"


@pytest.mark.parametrize(
    "path",
    [p for p in _skill_files() if p.name != _BACKEND_FILE],
    ids=lambda p: p.relative_to(SKILL_DIR).as_posix(),
)
def test_skill_snippets_run(path, set_test_backend, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_snippets(path)


def test_backend_snippets_run(tmp_path, monkeypatch):
    if "torch" not in be.list_available_backends():
        pytest.skip("PyTorch is not installed")
    monkeypatch.chdir(tmp_path)
    try:
        _run_snippets(SKILL_DIR / "references" / _BACKEND_FILE)
    finally:
        be.set_backend("numpy")


def _backticked_after(text: str, marker: str) -> list[str]:
    """Return the backticked names in the paragraph that starts at ``marker``."""
    start = text.index(marker)
    end = text.find("\n\n", start)
    return re.findall(r'`"?([\w\-]+)"?`', text[start:end])


def test_named_operands_exist():
    from optiland.optimization.operand import operand_registry

    text = (SKILL_DIR / "references" / "optimization.md").read_text(encoding="utf-8")
    for name in _backticked_after(text, "Common operands:"):
        assert name in operand_registry, f"unknown operand {name!r}"


def test_named_variable_types_exist():
    import inspect

    from optiland.optimization.variable import Variable

    # Variable maps type names to classes in a dict literal inside a method,
    # so check the names against its source.
    source = inspect.getsource(Variable)
    text = (SKILL_DIR / "references" / "optimization.md").read_text(encoding="utf-8")
    names = [
        n
        for n in _backticked_after(text, "Variable types include")
        if n != "coeff_number"
    ]
    for name in names:
        assert f'"{name}":' in source, f"unknown variable type {name!r}"


def test_named_tolerance_types_exist():
    from optiland.tolerancing import tolerance_registry

    text = (SKILL_DIR / "references" / "tolerancing.md").read_text(encoding="utf-8")
    for name in _backticked_after(text, "Types:"):
        tolerance_registry.get(name)


def test_named_surface_types_exist():
    from typing import get_args

    from optiland._types import SurfaceType

    text = (SKILL_DIR / "references" / "building-systems.md").read_text(
        encoding="utf-8"
    )
    row = next(
        line for line in text.splitlines() if line.startswith("| `surface_type`")
    )
    names = re.findall(r'`"([\w]+)"`', row)
    assert set(names) == set(get_args(SurfaceType))


def test_named_analyses_exist():
    import optiland.analysis as analysis

    text = (SKILL_DIR / "references" / "analysis.md").read_text(encoding="utf-8")
    for name in _backticked_after(text, "Other analyses in"):
        if name == "optiland.analysis":
            continue
        assert hasattr(analysis, name), f"optiland.analysis has no {name}"


def test_named_distributions_exist():
    from typing import get_args

    from optiland._types import DistributionType

    text = (SKILL_DIR / "references" / "analysis.md").read_text(encoding="utf-8")
    names = _backticked_after(text, "Other distributions:")
    assert set(names) <= set(get_args(DistributionType))
