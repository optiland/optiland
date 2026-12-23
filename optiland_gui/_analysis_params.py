"""Normalization of analysis constructor parameters for the settings form."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any, get_type_hints

from . import gui_plot_utils

if TYPE_CHECKING:
    from collections.abc import Callable

_EMPTY = inspect.Parameter.empty
_MISSING = (None, _EMPTY)

#: Forward-reference annotation strings mapped to concrete types.
_STRING_ANNOTATIONS = {"int": int, "float": float, "bool": bool, "str": str}


def resolve_annotation(annotation: Any, default_value: Any) -> Any:
    """Resolve a raw annotation into a type the widget factory understands.

    String (forward-reference) annotations are mapped to common types; unknown
    strings and missing annotations fall back to the type of the default value.

    Args:
        annotation: Raw annotation, possibly a string, ``None`` or ``empty``.
        default_value: Default value used to infer a missing annotation.

    Returns:
        The resolved annotation, or ``None``/``empty`` if nothing was inferred.
    """
    if isinstance(annotation, str):
        # Forward-reference string; unknown strings infer from the default value.
        if "tuple" in annotation.lower():
            annotation = tuple
        else:
            annotation = _STRING_ANNOTATIONS.get(annotation)
    if annotation in _MISSING:
        # bool is a subclass of int, so it must be tested first.
        for kind in (bool, int, float, str):
            if isinstance(default_value, kind):
                return kind
    return annotation


def _fixed_type(kind: type) -> Callable[[Any, Any], tuple[Any, Any]]:
    """Return an override that forces ``kind`` and keeps the default."""

    def override(annotation: Any, default_value: Any) -> tuple[Any, Any]:
        return kind, default_value

    return override


def _default_if_blank(
    kind: type, fallback: Any, blanks: tuple = _MISSING
) -> Callable[[Any, Any], tuple[Any, Any]]:
    """Return an override that substitutes ``kind``/``fallback`` for blanks."""

    def override(annotation: Any, default_value: Any) -> tuple[Any, Any]:
        if default_value in blanks:
            return kind, fallback
        return annotation, default_value

    return override


def _grid_size_override(annotation: Any, default_value: Any) -> tuple[Any, Any]:
    """Grid size is always an integer and defaults to 128."""
    return int, (128 if default_value in _MISSING else default_value)


#: Per-parameter overrides applied after annotation resolution.
_PARAM_OVERRIDES: dict[str, Callable[[Any, Any], tuple[Any, Any]]] = {
    "max_freq": _fixed_type(str),
    "grid_size": _grid_size_override,
    "field": _default_if_blank(tuple, (0.0, 0.0), (None, _EMPTY, "")),
    "pupil": _default_if_blank(tuple, (0.0, 0.0), (None, _EMPTY, "")),
    # wavelength (singular) is required: default to primary
    "wavelength": _default_if_blank(str, "primary", (None, _EMPTY, "")),
    # MMDFTPSF requires explicit image_size/pixel_pitch when they are None
    "image_size": _default_if_blank(int, 128),
    "pixel_pitch": _default_if_blank(float, 5e-6),
}


def apply_param_overrides(
    param_name: str, annotation: Any, default_value: Any
) -> tuple[Any, Any]:
    """Apply the parameter-specific annotation and default overrides.

    Args:
        param_name: Constructor parameter name.
        annotation: Resolved annotation.
        default_value: Default value of the parameter.

    Returns:
        The ``(annotation, default_value)`` pair after overriding.
    """
    override = _PARAM_OVERRIDES.get(param_name)
    if override is None:
        return annotation, default_value
    return override(annotation, default_value)


def prepare_param_details(param_name, param_info, default_override=None):
    """Prepares the label, default value, and annotation for a parameter."""
    label_text = param_name.replace("_", " ").title() + ":"
    default_value = (
        default_override if default_override is not None else param_info.get("default")
    )

    annotation = resolve_annotation(param_info.get("annotation"), default_value)
    annotation, default_value = apply_param_overrides(
        param_name, annotation, default_value
    )
    return label_text, default_value, annotation


def get_analysis_params(analysis_class):
    """Gets constructor and view parameters for a given analysis class."""
    try:
        module = inspect.getmodule(analysis_class)
        resolved_hints = get_type_hints(
            analysis_class.__init__, globalns=getattr(module, "__dict__", None)
        )
    except (TypeError, NameError):
        resolved_hints = {}

    init_params = gui_plot_utils.get_analysis_parameters(analysis_class)
    for name, info in init_params.items():
        # Only overwrite with the resolved hint when it was actually resolved;
        # otherwise keep the raw annotation (may be a forward-ref string).
        resolved = resolved_hints.get(name)
        if resolved is not None:
            info["annotation"] = resolved

    view_params = {}
    if hasattr(analysis_class, "view") and callable(analysis_class.view):
        view_sig = inspect.signature(analysis_class.view)
        view_arg_defaults = {
            "add_airy_disk": (bool, False),
            "cmap": (str, "inferno"),
            "normalize": (bool, True),
            "cross_section": (str, ""),
        }
        for arg, (arg_type, default) in view_arg_defaults.items():
            if arg in view_sig.parameters and arg not in init_params:
                view_params[arg] = {"default": default, "annotation": arg_type}

    return init_params, view_params


def parse_tuple_str(s, expected_type=float, expected_len=2):
    if not s or not isinstance(s, str):
        return None
    try:
        parts = tuple(map(expected_type, s.split(",")))
        return parts if len(parts) == expected_len else None
    except (ValueError, TypeError):
        return None


def parse_max_freq(text):
    """Parses an integer frequency, keeping the text when it is not one."""
    try:
        return int(text)
    except (ValueError, TypeError):
        return text  # Return text on failure


def parse_cross_section(text):
    """Parses a cross-section string (e.g., 'cross-x, 128')."""
    parts = [p.strip() for p in text.split(",")]
    if len(parts) == 2 and parts[0].lower() in ["cross-x", "cross-y"]:
        try:
            return (parts[0].lower(), int(parts[1]))
        except ValueError:
            pass  # Fall through to return the original text
    return text
