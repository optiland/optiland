"""Access to torch without importing it.

The import of torch takes seconds, so the core modules must not cause it on the
NumPy backend. They do not need it there: a tensor, or the active Torch
backend, shows that torch is already loaded.
"""

from __future__ import annotations

import sys
from typing import Any


def loaded_torch() -> Any:
    """Return the torch module if it is loaded. This function never imports it.

    Use it in code that has a tensor or runs on the Torch backend.

    Returns:
        ModuleType or None: The torch module, or None if nothing has imported
        torch, for example because it is not installed.
    """
    return sys.modules.get("torch")
