"""Tests for the headless command line, ``python -m optiland``."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from optiland import _cli
from optiland.design import LensSpec
from optiland.fileio import save_optiland_file
from optiland.optic import Optic
from optiland.samples.objectives import CookeTriplet

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(capsys, *argv):
    code = _cli.main(list(argv))
    return code, capsys.readouterr()


def _run_json(capsys, *argv):
    code, output = _run(capsys, *argv, "--json")
    return code, json.loads(output.out)


@pytest.fixture
def good_file(tmp_path):
    path = tmp_path / "triplet.json"
    save_optiland_file(CookeTriplet(), path)
    return str(path)


@pytest.fixture
def broken_file(tmp_path):
    lens = Optic()
    lens.surfaces.add(index=0, radius=float("inf"), thickness=float("inf"))
    lens.surfaces.add(index=1, radius=50.0, thickness=5.0, material="N-BK7")
    lens.surfaces.add(index=2)
    path = tmp_path / "broken.json"
    save_optiland_file(lens, path)
    return str(path)


def test_info_json(capsys):
    code, data = _run_json(capsys, "info")
    assert code == 0
    assert set(data) == {
        "optiland_version",
        "python_version",
        "backends",
        "plugins",
    }
    assert data["backends"]["numpy"]["available"] is True
    assert set(data["backends"]["torch"]) == {"available", "version", "cuda", "mps"}
    assert set(data["plugins"]) == {
        "optiland.surfaces",
        "optiland.materials",
        "optiland.analyses",
    }


def test_info_text(capsys):
    code, output = _run(capsys, "info")
    assert code == 0
    assert "Optiland " in output.out
    assert "numpy: " in output.out
    assert "optiland.surfaces: " in output.out


def test_info_without_torch(capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` fail
    code, data = _run_json(capsys, "info")
    assert code == 0
    assert data["backends"]["torch"]["available"] is False
    code, output = _run(capsys, "info")
    assert "torch: not available" in output.out


def test_check_clean_file(capsys, good_file):
    code, data = _run_json(capsys, "check", good_file)
    assert code == 0
    assert data["loaded"] is True
    assert data["ok"] is True
    assert data["errors"] == 0

    code, output = _run(capsys, "check", good_file)
    assert code == 0
    assert "DiagnosticReport" in output.out


def test_check_file_with_errors(capsys, broken_file):
    code, data = _run_json(capsys, "check", broken_file)
    assert code == 1
    assert data["ok"] is False
    assert data["errors"] > 0
    assert len(data["diagnostics"]) == data["errors"] + data["warnings"]
    finding = data["diagnostics"][0]
    assert set(finding) == {"severity", "code", "message", "fix", "where", "doc_url"}
    assert finding["severity"] in {"error", "warning"}

    code, output = _run(capsys, "check", broken_file)
    assert code == 1
    assert finding["code"] in output.out


@pytest.mark.parametrize("content", [None, "not json", "[1, 2]"])
def test_check_unreadable_file(capsys, tmp_path, content):
    path = tmp_path / "bad.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")

    code, data = _run_json(capsys, "check", str(path))
    assert code == 2
    assert data["loaded"] is False
    assert "could not load" in data["error"]

    code, output = _run(capsys, "check", str(path))
    assert code == 2
    assert output.out == ""
    assert "could not load" in output.err


def test_skill_path_in_checkout(capsys):
    code, data = _run_json(capsys, "skill", "path")
    assert code == 0
    assert (Path(data["path"]) / "SKILL.md").is_file()

    code, output = _run(capsys, "skill", "path")
    assert output.out.strip() == data["path"]


def test_skill_path_prefers_packaged_copy(capsys, tmp_path, monkeypatch):
    packaged = tmp_path / "_skill"
    packaged.mkdir()
    (packaged / "SKILL.md").write_text("packaged", encoding="utf-8")
    monkeypatch.setattr(_cli, "_PACKAGE_DIR", tmp_path)
    code, data = _run_json(capsys, "skill", "path")
    assert code == 0
    assert Path(data["path"]) == packaged


def test_skill_missing(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(_cli, "_PACKAGE_DIR", tmp_path / "optiland")
    for argv in (["path"], ["install", "--dest", str(tmp_path)]):
        code, data = _run_json(capsys, "skill", *argv)
        assert code == 1
        assert "not bundled" in data["error"]


def test_skill_install(capsys, tmp_path):
    argv = ("skill", "install", "--dest", str(tmp_path))
    code, data = _run_json(capsys, *argv)
    assert code == 0
    target = Path(data["path"])
    assert target == tmp_path.resolve() / "optiland"
    assert (target / "SKILL.md").is_file()
    assert list((target / "references").glob("*.md"))

    (target / "SKILL.md").write_text("edited", encoding="utf-8")
    code, output = _run(capsys, *argv)
    assert code == 1
    assert "--force" in output.err
    assert (target / "SKILL.md").read_text(encoding="utf-8") == "edited"

    code, output = _run(capsys, *argv, "--force")
    assert code == 0
    assert (target / "SKILL.md").read_text(encoding="utf-8") != "edited"


def test_module_entry_point():
    code = (
        "import runpy, sys\n"
        "sys.argv = ['optiland', 'info', '--json']\n"
        "try:\n"
        "    runpy.run_module('optiland', run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0, exc.code\n"
        "gui = [m for m in sys.modules if m.startswith(('PySide6', 'optiland_gui'))]\n"
        "assert not gui, gui\n"
        "assert 'optiland.design' not in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "optiland_version" in json.loads(result.stdout)


def _spec_file(tmp_path, max_ttl=80.0):
    path = tmp_path / "spec.json"
    LensSpec(efl=50, fno=5, hfov=20, max_ttl=max_ttl).save(path)
    return str(path)


def test_evaluate_passed(capsys, set_test_backend, good_file, tmp_path):
    spec = _spec_file(tmp_path)
    code, data = _run_json(capsys, "evaluate", good_file, spec)
    assert code == 0
    assert data["loaded"] is True
    assert data["passed"] is True
    assert data["file"] == good_file
    assert data["spec_file"] == spec
    assert [r["status"] for r in data["results"]] == ["pass"] * 4

    code, output = _run(capsys, "evaluate", good_file, spec)
    assert code == 0
    assert output.out.startswith(f"{good_file}\nThe lens meets the spec")


def test_evaluate_not_passed(capsys, set_test_backend, good_file, tmp_path):
    spec = _spec_file(tmp_path, max_ttl=55.0)
    code, data = _run_json(capsys, "evaluate", good_file, spec)
    assert code == 1
    assert data["passed"] is False
    assert data["results"][-1]["status"] == "fail"

    code, output = _run(capsys, "evaluate", good_file, spec)
    assert code == 1
    assert "The lens does not meet the spec" in output.out


def test_evaluate_error_result(capsys, set_test_backend, broken_file, tmp_path):
    spec = _spec_file(tmp_path)
    code, data = _run_json(capsys, "evaluate", broken_file, spec)
    assert code == 1
    assert data["loaded"] is True
    assert {r["status"] for r in data["results"]} == {"error"}

    code, output = _run(capsys, "evaluate", broken_file, spec)
    assert code == 1
    assert "ERROR" in output.out


def test_evaluate_that_raises(capsys, set_test_backend, good_file, tmp_path):
    """A lens that loads but cannot be evaluated gives a message, no traceback."""
    data = json.loads(Path(good_file).read_text(encoding="utf-8"))
    data["aperture"]["value"] = "abc"
    Path(good_file).write_text(json.dumps(data), encoding="utf-8")
    spec = _spec_file(tmp_path)

    code, result = _run_json(capsys, "evaluate", good_file, spec)
    assert code == 1
    assert result["loaded"] is True
    assert result["passed"] is False
    assert "could not evaluate" in result["error"]

    code, output = _run(capsys, "evaluate", good_file, spec)
    assert code == 1
    assert output.out == ""
    assert output.err.startswith("error: could not evaluate")


def _assert_unreadable(capsys, lens, spec, bad):
    code, data = _run_json(capsys, "evaluate", lens, spec)
    assert code == 2
    assert data["loaded"] is False
    assert f"could not load {bad}" in data["error"]

    code, output = _run(capsys, "evaluate", lens, spec)
    assert code == 2
    assert output.out == ""
    assert f"could not load {bad}" in output.err


@pytest.mark.parametrize("content", [None, "not json", "[1, 2]"])
def test_evaluate_unreadable_lens(capsys, tmp_path, content):
    path = tmp_path / "bad.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    _assert_unreadable(capsys, str(path), _spec_file(tmp_path), str(path))


@pytest.mark.parametrize(
    "content",
    [
        None,
        "not json",
        "[1, 2]",
        '{"efl": 50, "fno": 5}',
        '{"efl": 50, "fno": 5, "hfov": 20, "requirements": 3}',
        '{"efl": 50, "fno": 5, "hfov": 20, "requirements": [{"metric": "mtff"}]}',
    ],
)
def test_evaluate_invalid_spec(capsys, good_file, tmp_path, content):
    path = tmp_path / "bad.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    _assert_unreadable(capsys, good_file, str(path), str(path))


def test_evaluate_json_stdout_with_warnings(good_file, tmp_path):
    """Warnings and library prints during evaluation must not reach stdout."""
    code = (
        "import sys, warnings\n"
        "from optiland import _cli\n"
        "from optiland.design import LensSpec\n"
        "evaluate = LensSpec.evaluate\n"
        "def noisy(self, optic):\n"
        "    warnings.warn('noisy evaluation')\n"
        "    print('library print')\n"
        "    return evaluate(self, optic)\n"
        "LensSpec.evaluate = noisy\n"
        "sys.exit(_cli.main(sys.argv[1:]))\n"
    )
    argv = ["evaluate", good_file, _spec_file(tmp_path), "--json"]
    result = subprocess.run(
        [sys.executable, "-c", code, *argv],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "noisy evaluation" in result.stderr
    assert "library print" in result.stderr
    assert json.loads(result.stdout)["passed"] is True


def test_non_ascii_on_a_legacy_console(monkeypatch, good_file, tmp_path):
    """A redirected Windows stream is cp1252, which lacks most characters."""
    lens = tmp_path / "\u03bb.json"
    lens.write_bytes(Path(good_file).read_bytes())
    bad_spec = tmp_path / "bad.json"
    bad_spec.write_text(
        '{"efl": 50, "fno": 5, "hfov": 20, "requirements": '
        '[{"metric": "\\u03bb", "max": 1}]}',
        encoding="utf-8",
    )
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    err = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="backslashreplace")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    assert _cli.main(["evaluate", str(lens), _spec_file(tmp_path)]) == 0
    assert _cli.main(["check", str(lens)]) == 0
    assert _cli.main(["evaluate", str(lens), str(bad_spec)]) == 2
    out.flush()
    err.flush()
    assert b"\\u03bb.json" in out.buffer.getvalue()
    assert b"Unknown metric '\\u03bb'" in err.buffer.getvalue()
