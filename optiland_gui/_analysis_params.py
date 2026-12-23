"""Parameters of an analysis: which ones it has, and how their text is parsed.

Nothing here uses a widget. ``AnalysisSettingsForm`` turns the result into one.
"""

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


def prepare_param_details(param_name: str, param_info: dict) -> tuple[str, Any, Any]:
    """Return the label, default value and annotation of a parameter.

    Args:
        param_name: Constructor or view parameter name.
        param_info: Its entry from :func:`get_analysis_params`.

    Returns:
        The label text, the default value and the resolved annotation.
    """
    label_text = param_name.replace("_", " ").title() + ":"
    default_value = param_info.get("default")
    annotation = resolve_annotation(param_info.get("annotation"), default_value)
    annotation, default_value = apply_param_overrides(
        param_name, annotation, default_value
    )
    return label_text, default_value, annotation


#: Parameters of ``view`` that the form offers, with their type and default.
VIEW_PARAMS = {
    "add_airy_disk": (bool, False),
    "cmap": (str, "inferno"),
    "normalize": (bool, True),
    "cross_section": (str, ""),
}


def get_analysis_params(analysis_class: type) -> tuple[dict, dict]:
    """Return the parameters of an analysis that the settings form offers.

    Args:
        analysis_class: The analysis class to inspect.

    Returns:
        The constructor parameters and the ``view`` parameters. Each maps a name
        to a dict with ``"default"`` and ``"annotation"``.
    """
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
        for arg, (arg_type, default) in VIEW_PARAMS.items():
            if arg in view_sig.parameters and arg not in init_params:
                view_params[arg] = {"default": default, "annotation": arg_type}

    return init_params, view_params


#: Parameters typed as ``x, y`` text, with the type of the two numbers.
PAIR_PARAMS = {"field": float, "pupil": float, "res": int, "px_size": int}


def _parse_pair(text: str, kind: type) -> tuple | None:
    """Return the two comma-separated numbers in *text*, or ``None``."""
    try:
        parts = tuple(map(kind, text.split(",")))
    except ValueError:
        return None
    return parts if len(parts) == 2 else None


def _parse_max_freq(text: str) -> int | str:
    """Parse a whole number; keep a keyword such as ``cutoff`` as text."""
    try:
        return int(text)
    except ValueError:
        return text


def _parse_cross_section(text: str) -> tuple[str, int] | str:
    """Parse text such as ``cross-x, 128``; keep any other text as it is."""
    parts = [p.strip() for p in text.split(",")]
    if len(parts) == 2 and parts[0].lower() in ["cross-x", "cross-y"]:
        try:
            return (parts[0].lower(), int(parts[1]))
        except ValueError:
            pass  # Fall through to return the original text
    return text


#: How to read the other parameters whose text is not used as it is.
_TEXT_PARSERS = {"max_freq": _parse_max_freq, "cross_section": _parse_cross_section}


def parse_param_text(param_name: str, text: str) -> Any:
    """Return the parameter value that the user typed as text.

    Args:
        param_name: Constructor or view parameter name.
        text: The text of the input.

    Returns:
        The value, or ``None`` for empty text and for an invalid pair.
    """
    text = text.strip()
    if not text:
        return None
    if param_name in PAIR_PARAMS:
        return _parse_pair(text, PAIR_PARAMS[param_name])
    parse = _TEXT_PARSERS.get(param_name)
    return text if parse is None else parse(text)


def pair_text_error(param_name: str, text: str) -> str | None:
    """Return why *text* is no valid value of a pair parameter.

    Args:
        param_name: A key of :data:`PAIR_PARAMS`.
        text: The text of the input.

    Returns:
        The error message, or ``None`` when the text is valid.
    """
    pair = parse_param_text(param_name, text)
    if pair is None:
        return f"Invalid '{param_name}'. Expected 'x, y' format."

    # Range check for normalized coords
    if param_name in ["field", "pupil"]:
        for v in pair:
            if not (-1.0001 <= v <= 1.0001):
                return f"'{param_name}' coord {v} outside [-1, 1]."
    return None
