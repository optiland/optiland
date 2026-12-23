"""The requirements guide and the metric recipe match the code."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import optiland.backend as be
from optiland.design import REQUIRED, metric_registry

DOCS = Path(__file__).parents[2] / "docs"
GUIDE = DOCS / "design_spec_guide.rst"
RECIPES = DOCS / "developers_guide" / "extension_recipes.rst"


def _python_blocks(text):
    blocks = re.findall(r"\.\. code-block:: python\n\n((?:   .*\n|\n)+)", text)
    return "\n".join(re.sub(r"^   ", "", b, flags=re.MULTILINE) for b in blocks)


def _options(metric):
    parts = []
    for name, default in metric.options.items():
        if default is REQUIRED:
            parts.append(f"``{name}`` (required)")
        else:
            value = f'"{default}"' if isinstance(default, str) else default
            parts.append(f"``{name}={value}``")
    return ", ".join(parts) or "-"


def test_metric_table_lists_the_registry():
    text = GUIDE.read_text(encoding="utf-8")
    rows = re.findall(
        r"   \* - ``(\w+)``\n     - (.+)\n     - (.+)\n     - (.+)\n", text
    )
    assert rows == [
        (m.name, m.unit or "-", m.description, _options(m)) for m in metric_registry
    ]


@pytest.fixture
def numpy_backend():
    before = be.get_backend()
    be.set_backend("numpy")
    yield
    be.set_backend(before)


def test_guide_code_prints_the_report_shown(
    numpy_backend, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    text = GUIDE.read_text(encoding="utf-8")
    exec(_python_blocks(text), {})
    shown = re.search(r"\.\. code-block:: text\n\n((?:   .*\n)+)", text).group(1)
    assert capsys.readouterr().out == re.sub(r"^   ", "", shown, flags=re.MULTILINE)


def test_recipe_registers_a_metric(numpy_backend, monkeypatch):
    from optiland.design import LensSpec
    from optiland.samples.objectives import CookeTriplet

    monkeypatch.setattr(metric_registry, "_metrics", dict(metric_registry._metrics))
    text = RECIPES.read_text(encoding="utf-8").split("Recipe 9:")[1]
    exec(_python_blocks(text), {})
    spec = LensSpec(efl=50, fno=5, hfov=20).require("exit_pupil_mm", max=100)
    result = spec.evaluate(CookeTriplet())[-1]
    assert result.status.value == "pass"
    assert result.value == pytest.approx(result.requirement.max - result.margin)
