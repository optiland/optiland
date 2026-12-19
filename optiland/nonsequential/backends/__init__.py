"""Backends subpackage for Non-Sequential Raytracing."""

from __future__ import annotations

from .base import TracerBackend, Unsupported, UnsupportedSceneError
from .numpy_backend import NumpyBackend
from .registry import available_backends, get_backend

__all__ = [
    "NumpyBackend",
    "TracerBackend",
    "Unsupported",
    "UnsupportedSceneError",
    "available_backends",
    "get_backend",
]

try:
    from .torch_backend import TorchBackend  # noqa: F401

    __all__ += ["TorchBackend"]
except ImportError:
    pass
