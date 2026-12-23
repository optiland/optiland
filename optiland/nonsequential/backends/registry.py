"""Backend registry for Non-Sequential Raytracing.

Resolves the ``backend=`` argument of ``NSQScene.trace`` to a
:class:`~optiland.nonsequential.backends.base.TracerBackend`. The built-in
backends are ``"numpy"`` and ``"torch"``. Third-party backends register under
the ``optiland.nsq_backends`` entry-point group and are loaded lazily; a
plugin that fails to import warns once and is skipped, so a broken plugin
never breaks ``import optiland``.

Kramer Harrison, 2026
"""

from __future__ import annotations

import warnings
from dataclasses import fields, is_dataclass
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Any

from optiland.backend.utils import is_torch_tensor
from optiland.nonsequential.backends.base import (
    TracerBackend,
    Unsupported,
    UnsupportedSceneError,
)

if TYPE_CHECKING:
    from optiland.nonsequential.ir.scene_ir import SceneIR
    from optiland.nonsequential.scene import NSQScene

ENTRY_POINT_GROUP = "optiland.nsq_backends"

_INSTALL_HINTS = {"drjit": "pip install optiland-drjit"}
_BUILTIN = ("numpy", "torch")

_plugin_classes: dict[str, type[TracerBackend]] | None = None
_plugin_errors: dict[str, str] = {}


def _load_plugins() -> dict[str, type[TracerBackend]]:
    """Load plugin backend classes once; skip, with one warning, any that fail."""
    global _plugin_classes  # noqa: PLW0603
    if _plugin_classes is None:
        loaded: dict[str, type[TracerBackend]] = {}
        for ep in entry_points(group=ENTRY_POINT_GROUP):
            if ep.name in _BUILTIN:
                continue
            try:
                loaded[ep.name] = ep.load()
            except Exception as exc:  # noqa: BLE001 -- any plugin failure is skipped
                _plugin_errors[ep.name] = f"{type(exc).__name__}: {exc}"
                warnings.warn(
                    f"NSQ backend plugin {ep.name!r} failed to load and was "
                    f"skipped ({_plugin_errors[ep.name]}).",
                    stacklevel=3,
                )
        _plugin_classes = loaded
    return _plugin_classes


def available_backends() -> dict[str, str]:
    """Names of the backends that can be requested, with a short description.

    Returns:
        Mapping of backend name to a one-line description. Always contains
        ``"numpy"`` and, if PyTorch is installed, ``"torch"``.
    """
    out = {"numpy": "NumPy reference engine (CPU, forward only)"}
    try:
        import torch  # noqa: F401, PLC0415

        out["torch"] = "PyTorch reference engine (autograd)"
    except ImportError:
        pass
    for name, cls in _load_plugins().items():
        out[name] = (cls.__doc__ or "plugin backend").strip().splitlines()[0]
    return out


def get_backend(name: str, **options: Any) -> TracerBackend:
    """Instantiate a backend by name.

    Args:
        name: ``"numpy"``, ``"torch"`` or a plugin name.
        **options: Forwarded to the backend constructor (e.g. ``seed``).

    Returns:
        The backend instance.

    Raises:
        ValueError: If ``name`` is not available. The message lists the
            available names and, for known plugins, how to install them.
    """
    if name == "numpy":
        from optiland.nonsequential.backends.numpy_backend import (  # noqa: PLC0415
            NumpyBackend,
        )

        return NumpyBackend(**options)
    if name == "torch":
        from optiland.nonsequential.backends.torch_backend import (  # noqa: PLC0415
            TorchBackend,
        )

        return TorchBackend(**options)
    plugins = _load_plugins()
    if name in plugins:
        return plugins[name](**options)
    msg = f"Unknown NSQ backend {name!r}. Available: {sorted(available_backends())}."
    if name in _plugin_errors:
        msg += f" The plugin failed to load: {_plugin_errors[name]}."
    elif name in _INSTALL_HINTS:
        msg += f" To install it: {_INSTALL_HINTS[name]}"
    raise ValueError(msg)


def ir_requires_grad(ir: SceneIR) -> bool:
    """True if any tensor reachable from the IR requires gradients."""

    def walk(value: Any) -> bool:
        if is_torch_tensor(value):
            return bool(value.requires_grad)
        if isinstance(value, dict):
            return any(walk(v) for v in value.values())
        if isinstance(value, list | tuple):
            return any(walk(v) for v in value)
        if is_dataclass(value) and not isinstance(value, type):
            return any(walk(getattr(value, f.name)) for f in fields(value))
        return False

    return walk(ir)


def _check_paths(backend: TracerBackend, needs_paths: bool) -> list[Unsupported]:
    if not needs_paths or backend.supports_paths:
        return []
    return [Unsupported("paths", "path signatures and path filters are not supported")]


def _check(
    backend: TracerBackend, ir: SceneIR, requires_grad: bool, needs_paths: bool
) -> list[Unsupported]:
    lo, hi = backend.supported_ir_versions
    problems = _check_paths(backend, needs_paths)
    if not lo <= ir.schema_version <= hi:
        problems.append(
            Unsupported(
                "schema_version",
                f"IR version {ir.schema_version} is outside the supported "
                f"range [{lo}, {hi}]",
            )
        )
    return problems + list(backend.unsupported(ir, requires_grad=requires_grad))


def _overrides_check(backend: TracerBackend) -> bool:
    """True if the backend can ever refuse a scene (skips lowering otherwise)."""
    return (
        type(backend).unsupported is not TracerBackend.unsupported
        or backend.supported_ir_versions != TracerBackend.supported_ir_versions
    )


def _reference(seed: int | None, requires_grad: bool | None) -> TracerBackend:
    """The reference engine: torch if gradients or the torch backend is active."""
    import optiland.backend as be  # noqa: PLC0415

    if requires_grad or be.get_backend() == "torch":
        return get_backend("torch", seed=seed)
    return get_backend("numpy", seed=seed)


def resolve_backend(
    backend: TracerBackend | str | None,
    scene: NSQScene,
    seed: int | None = None,
    needs_paths: bool = False,
) -> tuple[TracerBackend, str]:
    """Resolve the ``backend=`` argument to an instance and an engine note.

    Args:
        backend: A backend instance (used as given), a name, ``"auto"``, or
            None (the reference engine for the active ``optiland.backend``).
        scene: The scene about to be traced.
        seed: RNG seed forwarded to a backend built from a name.
        needs_paths: Whether the trace needs path signatures.

    Returns:
        ``(backend, note)``; ``note`` is a one-line explanation of the choice
        for ``SimulationResult.report()``.

    Raises:
        UnsupportedSceneError: A named plugin backend cannot trace the scene.
            Raised before any ray is traced, listing every unsupported node.
        ValueError: Unknown backend name.
    """
    resolved, note, _ = resolve_backend_with_ir(backend, scene, seed, needs_paths)
    return resolved, note


def resolve_backend_with_ir(
    backend: TracerBackend | str | None,
    scene: NSQScene,
    seed: int | None = None,
    needs_paths: bool = False,
) -> tuple[TracerBackend, str, SceneIR | None]:
    """:func:`resolve_backend`, plus the IR that the support check lowered.

    Args:
        backend: See :func:`resolve_backend`.
        scene: The scene about to be traced.
        seed: RNG seed forwarded to a backend built from a name.
        needs_paths: See :func:`resolve_backend`.

    Returns:
        ``(backend, note, ir)``; ``ir`` is None if no check needed the scene
        to be lowered.
    """
    if backend is None:
        resolved = _reference(seed, None)
        note = f"{type(resolved).__name__} (default for active backend)"
        return resolved, note, None

    if backend == "auto":
        return _resolve_auto(scene, seed, needs_paths)

    named = isinstance(backend, str)
    instance = get_backend(backend, seed=seed) if named else backend
    ir = None
    if _overrides_check(instance):
        from optiland.nonsequential.ir.lower import lower  # noqa: PLC0415

        ir = lower(scene, strict=False)
        problems = _check(instance, ir, ir_requires_grad(ir), needs_paths)
    else:
        problems = _check_paths(instance, needs_paths)
    label = backend if named else type(instance).__name__
    if problems:
        raise UnsupportedSceneError(label, problems)
    return instance, f"{label} (requested)", ir


def _resolve_auto(
    scene: NSQScene, seed: int | None, needs_paths: bool
) -> tuple[TracerBackend, str, SceneIR | None]:
    """Plugins by priority whose ``unsupported()`` is empty, else the reference."""
    plugins = _load_plugins()
    if not plugins:
        resolved = _reference(seed, None)
        note = f"{type(resolved).__name__} (auto: no plugin backends)"
        return resolved, note, None

    from optiland.nonsequential.ir.lower import lower  # noqa: PLC0415

    ir = lower(scene, strict=False)
    grad = ir_requires_grad(ir)
    skipped: list[str] = []
    candidates = sorted(
        ((name, get_backend(name, seed=seed)) for name in plugins),
        key=lambda item: -item[1].priority,
    )
    for name, candidate in candidates:
        problems = _check(candidate, ir, grad, needs_paths)
        if not problems:
            skipped_txt = f"; skipped: {'; '.join(skipped)}" if skipped else ""
            return candidate, f"{name} (auto{skipped_txt})", ir
        first = problems[0]
        extra = f" (+{len(problems) - 1} more)" if len(problems) > 1 else ""
        skipped.append(f"{name}: {first.node_path}: {first.reason}{extra}")
    resolved = _reference(seed, grad)
    note = f"{type(resolved).__name__} (auto; skipped: {'; '.join(skipped)})"
    return resolved, note, ir
