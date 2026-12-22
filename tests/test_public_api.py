"""Snapshot of the public API of ``optiland``, which is frozen.

``public_api.txt`` lists each public class and function with its parameters and
defaults. A name is public if a caller can import it without writing a leading
underscore, which includes what a package ``__init__`` re-exports from a private
module. ``nonsequential`` is left out while it is in beta.

Not covered: module constants and registries, and inherited members. A method
that moves to a base class shows as removed, although callers still have it.

The sources are parsed, not imported, so the result does not depend on the
installed optional packages or the active backend. Type annotations are left
out: changing one does not break a caller.

A definition that moved passes if its old module still imports it.

To record an intended change (a new name, or a new parameter with a default)::

    python -m tests.test_public_api --update
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = Path(__file__).with_name("public_api.txt")
SKIP = ("nonsequential",)
KINDS = ("property", "classmethod", "staticmethod", "setter")
# Classes whose class attributes are part of how a caller uses them.
FIELD_CLASSES = ("dataclass", "Enum", "Flag", "NamedTuple", "TypedDict")

Api = dict[str, str]


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Return kind and parameters of a function, without annotations."""
    args = node.args
    for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg]:
        if arg is not None:
            arg.annotation = None
    if args.kwarg is not None:
        args.kwarg.annotation = None
    names = [ast.unparse(d).split(".")[-1] for d in node.decorator_list]
    kinds = "".join(f"{name} " for name in names if name in KINDS)
    return f"{kinds}({ast.unparse(args)})"


def _statements(body: list[ast.stmt]):
    """Yield statements, also those inside ``if`` and ``try`` blocks."""
    for node in body:
        if isinstance(node, ast.If | ast.Try):
            handlers = getattr(node, "handlers", [])
            yield from _statements(node.body + node.orelse)
            for handler in handlers:
                yield from _statements(handler.body)
        else:
            yield node


def _definitions(body: list[ast.stmt], prefix: str, fields: bool, api: Api) -> None:
    """Add the public definitions of ``body`` to ``api``."""
    for node in _statements(body):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            dunder = node.name.startswith("__") and node.name.endswith("__")
            if node.name.startswith("_") and not dunder:
                continue
            key = f"{prefix}{node.name}"
            signature = _signature(node)
            # A property and its setter share one name.
            api[key] = f"{api[key]} | {signature}" if key in api else signature
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            bases = [ast.unparse(base) for base in node.bases]
            decorators = [ast.unparse(d) for d in node.decorator_list]
            markers = " ".join(bases + decorators)
            has_fields = any(name in markers for name in FIELD_CLASSES)
            entry = f"class({', '.join(bases)})"
            if has_fields:
                # Order and decorator arguments (kw_only) shape the constructor.
                order = ", ".join(
                    n.target.id
                    for n in _statements(node.body)
                    if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
                )
                entry += f" {' '.join(decorators)} [{order}]"
            api[f"{prefix}{node.name}"] = entry
            _definitions(node.body, f"{prefix}{node.name}.", has_fields, api)
        elif fields and isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and not target.id.startswith("_"):
                    value = "" if node.value is None else ast.unparse(node.value)
                    api[f"{prefix}{target.id}"] = f"field = {value}".rstrip(" =")


def _imports(tree: ast.Module, module: str, is_package: bool) -> dict[str, str]:
    """Map each public name imported from optiland to the path it comes from."""
    found = {}
    for node in _statements(tree.body):
        if not isinstance(node, ast.ImportFrom):
            continue
        source = node.module or ""
        if node.level:
            parts = module.split(".")
            parts = parts[: len(parts) - node.level + is_package]
            source = ".".join([*parts, source]).rstrip(".")
        if source.split(".")[0] != "optiland":
            continue
        for alias in node.names:
            name = alias.asname or alias.name
            if not name.startswith("_"):
                found[f"{module}.{name}"] = f"{source}.{alias.name}"
    return found


def _is_private(path: str) -> bool:
    return any(p.startswith("_") and p != "__init__" for p in path.split("."))


def collect(root: Path = ROOT) -> tuple[Api, Api]:
    """Return the recorded API and everything that is reachable under it.

    The first holds each public definition and each re-export of a public
    package ``__init__``. The second adds the imports of the other modules.
    """
    defined: Api = {}
    aliases: dict[str, str] = {}
    exported: set[str] = set()
    for path in sorted((root / "optiland").rglob("*.py")):
        parts = list(path.relative_to(root).with_suffix("").parts)
        is_package = parts[-1] == "__init__"
        if is_package:
            parts.pop()
        if any(p in SKIP for p in parts):
            continue
        module = ".".join(parts)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        # Private modules are read too: public modules import from them.
        _definitions(tree.body, f"{module}.", False, defined)
        imports = _imports(tree, module, is_package)
        aliases.update(imports)
        if is_package and not _is_private(module):
            exported.update(imports)

    reachable = dict(defined)
    recorded = {k: v for k, v in defined.items() if not _is_private(k)}
    for name, source in aliases.items():
        seen = set()
        while source in aliases and source not in defined and source not in seen:
            seen.add(source)
            source = aliases[source]
        if source not in defined:
            continue
        entries = {
            name + key[len(source) :]: value
            for key, value in defined.items()
            if key == source or key.startswith(f"{source}.")
        }
        reachable.update(entries)
        if name in exported:
            # A public definition already lists its members under its own path.
            recorded.update(entries if _is_private(source) else {name: entries[name]})
    return recorded, reachable


def read_snapshot() -> Api:
    """Return the committed snapshot."""
    lines = SNAPSHOT.read_text(encoding="utf-8").splitlines()
    return dict(line.split(": ", 1) for line in lines)


def differences(snapshot: Api, recorded: Api, reachable: Api) -> list[str]:
    """Describe each difference between the snapshot and the sources."""
    messages = []
    for name, value in snapshot.items():
        if name not in reachable:
            messages.append(f"REMOVED {name}")
        elif reachable[name] != value:
            messages.append(f"CHANGED {name}: {value} -> {reachable[name]}")
    messages += [f"ADDED {name}" for name in recorded if name not in snapshot]
    return messages


def update() -> None:
    """Rewrite the snapshot from the sources.

    A name that moved and is still imported at its old path stays listed.
    """
    recorded, reachable = collect()
    old = read_snapshot() if SNAPSHOT.exists() else {}
    recorded.update({name: reachable[name] for name in old if name in reachable})
    text = "".join(f"{name}: {recorded[name]}\n" for name in sorted(recorded))
    SNAPSHOT.write_text(text, encoding="utf-8", newline="\n")


def test_public_api_matches_snapshot():
    messages = differences(read_snapshot(), *collect())
    assert not messages, (
        "The public API of optiland is frozen (AGENTS.md) and it differs from "
        "tests/public_api.txt. REMOVED or CHANGED breaks callers: restore the "
        "name or signature. For an intended addition, run "
        "'python -m tests.test_public_api --update' and commit the file.\n"
        + "\n".join(messages)
    )


def _api(root: Path, files: dict[str, str]) -> tuple[Api, Api]:
    for name, text in {"__init__.py": "", **files}.items():
        path = root / "optiland" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return collect(root)


CLASS = "class A:\n    def f(self, x=1): ...\n"


def test_move_to_private_module_with_reexport_passes(tmp_path):
    before = _api(tmp_path / "a", {"m.py": CLASS})[0]
    after = _api(
        tmp_path / "b", {"m.py": "from optiland._n import A\n", "_n.py": CLASS}
    )
    assert differences(before, *after) == []


def test_reexport_of_private_definition_is_checked(tmp_path):
    files = {"__init__.py": "from optiland._n import A\n", "_n.py": CLASS}
    before = _api(tmp_path / "a", files)[0]
    files["_n.py"] = CLASS.replace("x=1", "y=1")
    messages = differences(before, *_api(tmp_path / "b", files))
    assert [m.split()[0] for m in messages] == ["CHANGED"]


def test_dataclass_field_order_is_checked(tmp_path):
    text = "@dataclass\nclass A:\n    a: int\n    b: int\n"
    before = _api(tmp_path / "a", {"m.py": text})[0]
    swapped = text.replace("a: int\n    b: int", "b: int\n    a: int")
    assert differences(before, *_api(tmp_path / "b", {"m.py": swapped}))


if __name__ == "__main__":
    if sys.argv[1:] != ["--update"]:
        raise SystemExit("usage: python -m tests.test_public_api --update")
    update()
