"""Detached copies of tensors that carry autograd history.

``copy.deepcopy`` refuses a PyTorch tensor that is not a graph leaf, which is
the case for any value computed from other tensors (for example a
semi-aperture set by ``update_paraxial`` or a radius set to ``1 / c``). The
helper in this module lets the ``__deepcopy__`` methods of ``Optic``,
``SurfaceGroup`` and ``Surface`` copy such tensors anyway: each one is
replaced in the copy by a detached clone, so the copy has no autograd history
and the original keeps its graph. Leaf tensors are copied as usual and keep
``requires_grad``.
"""

from __future__ import annotations

import types
from typing import Any

import optiland.backend as be

_NO_STATE = (
    type,
    types.ModuleType,
    types.FunctionType,
    types.BuiltinFunctionType,
    types.MethodType,
)

# Key under which the ids of the objects already searched are kept in the memo
# of a ``deepcopy`` call. The ``__deepcopy__`` methods of an optic, its surface
# group and its surfaces all call ``seed_detached_copies`` during one copy, and
# this makes each object be searched once instead of once per call.
_SEARCHED_KEY = "optiland.detached_copy.searched"


def seed_detached_copies(root: Any, memo: dict) -> None:
    """Put a detached clone of each tensor under ``root`` that has autograd history
    in ``memo``, since ``deepcopy`` refuses such tensors.

    Call this from a ``__deepcopy__`` method before the attributes are copied,
    and only on the PyTorch backend. ``deepcopy`` then finds the clone in
    ``memo`` and uses it, so a tensor that is referenced from several places
    is still one tensor in the copy.

    Args:
        root: The object (or dict, list, ...) whose contents are searched.
        memo: The memo dictionary of the ongoing ``deepcopy``.
    """
    stack, seen = [root], memo.setdefault(_SEARCHED_KEY, set())
    while stack:
        obj = stack.pop()
        if id(obj) in seen or isinstance(obj, _NO_STATE):
            continue
        seen.add(id(obj))
        if be.is_torch_tensor(obj):
            if obj.grad_fn is not None and id(obj) not in memo:
                memo[id(obj)] = obj.detach().clone()
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, list | tuple | set | frozenset):
            stack.extend(obj)
        else:
            stack.extend(getattr(obj, "__dict__", {}).values())
            for cls in type(obj).__mro__:
                slots = cls.__dict__.get("__slots__", ())
                for name in (slots,) if isinstance(slots, str) else slots:
                    stack.append(getattr(obj, name, None))
