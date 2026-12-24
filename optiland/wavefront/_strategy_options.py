"""Reports keyword arguments that a wavefront strategy does not use.

The strategy constructors accept and drop any keyword, so without this check a
misspelled argument of an analysis such as `OPD` has no effect and gives no message.

Kramer Harrison, 2026
"""

from __future__ import annotations

import inspect
import warnings
from typing import TYPE_CHECKING

from optiland._suggest import did_you_mean

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .strategy import ReferenceStrategy

# Arguments that every wavefront-based analysis takes. A misspelled one ends up in the
# strategy options, so it must be known here to be suggested.
_ANALYSIS_OPTIONS = ("afocal", "remove_tilt", "strategy")


def _strategy_options(strategy_class: type[ReferenceStrategy]) -> set[str]:
    """Return the names of the options that a strategy class uses.

    A constructor that forwards ``**kwargs`` also takes the options of its parent, so
    the signatures are collected up to the first one that does not forward.

    Args:
        strategy_class: The strategy class to inspect.

    Returns:
        The option names, without the arguments that `create_strategy` sets itself.
    """
    names: set[str] = set()
    for cls in strategy_class.__mro__:
        init = vars(cls).get("__init__")
        if init is None:
            continue
        parameters = inspect.signature(init).parameters.values()
        names.update(
            p.name
            for p in parameters
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        )
        if all(p.kind is not p.VAR_KEYWORD for p in parameters):
            break
    return names - {"self", "optic", "distribution", "reference_type"}


def warn_unknown_options(
    strategy_name: str, strategy_class: type[ReferenceStrategy], names: Iterable[str]
) -> None:
    """Warn about keyword arguments that the strategy does not use.

    Args:
        strategy_name: The strategy name that the caller chose.
        strategy_class: The class of that strategy.
        names: The names of the extra keyword arguments.
    """
    options = _strategy_options(strategy_class)
    unknown = [name for name in names if name not in options]
    if not unknown:
        return

    message = (
        f"Unknown keyword arguments ignored by wavefront strategy "
        f"'{strategy_name}': {', '.join(unknown)}."
    )
    for name in unknown:
        if name == "num_rings":
            message += (
                " Use num_rays instead of num_rings: it is the number of rings for "
                "the 'hexapolar' distribution."
            )
        else:
            message += did_you_mean(name, [*sorted(options), *_ANALYSIS_OPTIONS], n=1)

    warn_caller(message)


def warn_caller(message: str) -> None:
    """Give a `UserWarning` that points at the caller's own line.

    Args:
        message: The text of the warning.
    """
    # The depth of the call differs between the analyses, so look for the first line
    # outside the package: that is the one to look at.
    stacklevel = 1
    frame = inspect.currentframe()
    while frame and frame.f_globals.get("__name__", "").startswith("optiland."):
        frame = frame.f_back
        stacklevel += 1
    warnings.warn(message, UserWarning, stacklevel=stacklevel)
