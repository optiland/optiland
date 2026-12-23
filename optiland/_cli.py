"""Headless command-line interface, run as ``python -m optiland``.

Every subcommand prints plain text, or JSON with ``--json``. Nothing here
modifies an optical system or imports the GUI; ``skill install`` is the only
subcommand that writes to disk. Imports needed by a single subcommand are made
inside it.

Kramer Harrison, 2026
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from optiland.diagnostics import DiagnosticReport

EXIT_OK = 0
EXIT_ERRORS = 1
EXIT_UNREADABLE = 2

_PACKAGE_DIR = Path(__file__).resolve().parent

_T = TypeVar("_T")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: Arguments without the program name. Defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code.

    Raises:
        SystemExit: If the arguments are invalid or ``--help`` is given.
    """
    args = _build_parser().parse_args(argv)
    return args.handler(args)


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="print JSON")

    parser = argparse.ArgumentParser(
        prog="python -m optiland",
        description="Headless command-line tools for Optiland.",
    )
    commands = parser.add_subparsers(required=True, metavar="command")

    info = commands.add_parser(
        "info", parents=[common], help="show version, backends and plugins"
    )
    info.set_defaults(handler=_info)

    check = commands.add_parser(
        "check",
        parents=[common],
        help="check a saved lens file",
        description="Check a saved lens file. Exit code: 0 no errors, "
        "1 errors found, 2 file could not be loaded.",
    )
    check.add_argument("file", help="Optiland JSON file")
    check.set_defaults(handler=_check)

    evaluate = commands.add_parser(
        "evaluate",
        parents=[common],
        help="judge a saved lens file against a spec",
        description="Judge a saved lens file against a saved LensSpec. Exit "
        "code: 0 passed, 1 not passed, 2 a file could not be loaded.",
    )
    evaluate.add_argument("file", metavar="LENS", help="Optiland JSON file")
    evaluate.add_argument("spec", metavar="SPEC", help="file written by LensSpec.save")
    evaluate.set_defaults(handler=_evaluate)

    skill = commands.add_parser("skill", help="locate or install the agent skill")
    actions = skill.add_subparsers(required=True, metavar="action")
    path = actions.add_parser(
        "path", parents=[common], help="print the folder of the bundled skill"
    )
    path.set_defaults(handler=_skill_path)
    install = actions.add_parser(
        "install", parents=[common], help="copy the skill into a skills directory"
    )
    install.add_argument(
        "--dest",
        required=True,
        help="skills directory; the skill is copied to DEST/optiland",
    )
    install.add_argument(
        "--force", action="store_true", help="overwrite an installed copy"
    )
    install.set_defaults(handler=_skill_install)

    return parser


def _emit(args: argparse.Namespace, data: dict[str, Any], text: str) -> None:
    output = json.dumps(data, indent=2) if args.json else text
    # A redirected Windows stream cannot encode every file name; escape those
    # characters instead of failing.
    encoding = sys.stdout.encoding or "utf-8"
    print(output.encode(encoding, "backslashreplace").decode(encoding))


def _fail(args: argparse.Namespace, data: dict[str, Any], code: int) -> int:
    """Report ``data["error"]`` as JSON on stdout or as text on stderr."""
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print(f"error: {data['error']}", file=sys.stderr)
    return code


def _attempt(action: Callable[[], _T]) -> tuple[_T | None, str | None]:
    """Run ``action`` and return its result, or why it raised.

    Anything it prints goes to stderr, so that stdout holds only the answer.
    """
    try:
        with contextlib.redirect_stdout(sys.stderr):
            return action(), None
    except Exception as exc:  # noqa: BLE001 - a message and exit code, no traceback
        return None, f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------
# info
# --------------------------------------------------------------------------


def _info(args: argparse.Namespace) -> int:
    data = _collect_info()
    lines = [
        f"Optiland {data['optiland_version']}",
        f"Python {data['python_version']}",
        "Backends:",
    ]
    for name, backend in data["backends"].items():
        if not backend["available"]:
            lines.append(f"  {name}: not available")
            continue
        extra = "".join(
            f", {device.upper()} {'yes' if backend[device] else 'no'}"
            for device in ("cuda", "mps")
            if device in backend
        )
        lines.append(f"  {name}: {backend['version']}{extra}")
    lines.append("Plugins:")
    for group, plugins in data["plugins"].items():
        names = ", ".join(plugin["name"] for plugin in plugins) or "none"
        lines.append(f"  {group}: {names}")
    _emit(args, data, "\n".join(lines))
    return EXIT_OK


def _collect_info() -> dict[str, Any]:
    import importlib.metadata
    import platform

    import numpy

    from optiland import plugins

    try:
        version = importlib.metadata.version("optiland")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"

    groups = (
        plugins.SURFACES_GROUP,
        plugins.MATERIALS_GROUP,
        plugins.ANALYSES_GROUP,
    )
    return {
        "optiland_version": version,
        "python_version": platform.python_version(),
        "backends": {
            "numpy": {"available": True, "version": numpy.__version__},
            "torch": _torch_info(),
        },
        # Listed from package metadata only: plugin code is not run.
        "plugins": {
            group: [
                {"name": entry_point.name, "value": entry_point.value}
                for entry_point in importlib.metadata.entry_points(group=group)
            ]
            for group in groups
        },
    }


def _torch_info() -> dict[str, Any]:
    try:
        import torch
    except (ImportError, OSError):
        return {"available": False, "version": None, "cuda": False, "mps": False}
    return {
        "available": True,
        "version": str(torch.__version__),
        "cuda": bool(torch.cuda.is_available()),
        "mps": bool(torch.backends.mps.is_available()),
    }


# --------------------------------------------------------------------------
# check
# --------------------------------------------------------------------------


def _check(args: argparse.Namespace) -> int:
    from optiland.diagnostics import check_system
    from optiland.fileio import load_optiland_file

    lens, problem = _attempt(partial(load_optiland_file, args.file))
    if problem is not None:
        error = f"could not load {args.file}: {problem}"
        data = {"file": args.file, "loaded": False, "error": error}
        return _fail(args, data, EXIT_UNREADABLE)

    report = check_system(lens)
    _emit(args, _report_data(args.file, report), f"{args.file}\n{report}")
    return EXIT_OK if report.ok else EXIT_ERRORS


def _report_data(file: str, report: DiagnosticReport) -> dict[str, Any]:
    from dataclasses import asdict

    return {
        "file": file,
        "loaded": True,
        "ok": report.ok,
        "errors": len(report.errors),
        "warnings": len(report.warnings),
        "diagnostics": [
            {**asdict(finding), "severity": finding.severity.value}
            for finding in report
        ],
    }


# --------------------------------------------------------------------------
# evaluate
# --------------------------------------------------------------------------


def _evaluate(args: argparse.Namespace) -> int:
    from optiland.design import LensSpec
    from optiland.fileio import load_optiland_file

    data = {"file": args.file, "spec_file": args.spec, "loaded": False}
    loaded = []
    for path, load in ((args.file, load_optiland_file), (args.spec, LensSpec.load)):
        value, problem = _attempt(partial(load, path))
        if problem is not None:
            error = f"could not load {path}: {problem}"
            return _fail(args, data | {"error": error}, EXIT_UNREADABLE)
        loaded.append(value)
    lens, spec = loaded
    data["loaded"] = True

    def judge() -> tuple[dict[str, Any], str]:
        report = spec.evaluate(lens)
        return report.to_dict(), str(report)

    # A lens can load and still hold values that fail only when it is traced.
    judged, problem = _attempt(judge)
    if problem is not None:
        error = f"could not evaluate {args.file}: {problem}"
        return _fail(args, data | {"passed": False, "error": error}, EXIT_ERRORS)
    report, text = judged
    _emit(args, data | report, f"{args.file}\n{text}")
    return EXIT_OK if report["passed"] else EXIT_ERRORS


# --------------------------------------------------------------------------
# skill
# --------------------------------------------------------------------------


def _find_skill() -> Path | None:
    """Return the skill folder of an installed wheel or a source checkout."""
    candidates = (
        _PACKAGE_DIR / "_skill",  # wheel
        _PACKAGE_DIR.parent / "skills" / "optiland",  # checkout, editable install
    )
    return next((p for p in candidates if (p / "SKILL.md").is_file()), None)


_NO_SKILL = "the agent skill is not bundled with this installation"


def _skill_path(args: argparse.Namespace) -> int:
    source = _find_skill()
    if source is None:
        return _fail(args, {"error": _NO_SKILL}, EXIT_ERRORS)
    _emit(args, {"path": str(source)}, str(source))
    return EXIT_OK


def _skill_install(args: argparse.Namespace) -> int:
    import shutil

    source = _find_skill()
    if source is None:
        return _fail(args, {"error": _NO_SKILL}, EXIT_ERRORS)

    target = Path(args.dest).expanduser().resolve() / "optiland"
    if target.exists() and not args.force:
        error = f"{target} already exists; use --force to overwrite it"
        return _fail(args, {"error": error}, EXIT_ERRORS)

    try:
        shutil.copytree(source, target, dirs_exist_ok=True)
    except OSError as exc:
        error = f"could not copy the skill to {target}: {exc}"
        return _fail(args, {"error": error}, EXIT_ERRORS)

    _emit(args, {"path": str(target)}, f"Installed the Optiland skill to {target}")
    return EXIT_OK
