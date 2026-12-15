"""Pure-Python QSS template rendering (no Qt imports).

The stylesheet template ``resources/styles/app.qss.tmpl`` uses ``${token}``
placeholders (rendered with :class:`string.Template`, so a missing token
raises) and two block markers for the few rules that differ per mode::

    /*@if dark*/ ... /*@endif*/
    /*@if light*/ ... /*@endif*/

Blocks for the other mode are removed before substitution. Markers do not nest.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from string import Template

from optiland_gui.theme import tokens as _tokens

TEMPLATE_PATH = (
    Path(__file__).resolve().parent.parent / "resources" / "styles" / "app.qss.tmpl"
)

_MODE_BLOCK = re.compile(r"/\*@if (dark|light)\*/(.*?)/\*@endif\*/", re.DOTALL)


class TokenTemplate(Template):
    """A :class:`string.Template` whose identifiers may contain hyphens."""

    idpattern = r"(?a:[_a-z][-_a-z0-9]*)"


@lru_cache(maxsize=1)
def _template_text() -> str:
    return TEMPLATE_PATH.read_text(encoding="utf-8")


def strip_mode_blocks(text: str, mode: str) -> str:
    """Keep ``/*@if <mode>*/`` blocks and drop the ones for the other mode.

    Args:
        text: Template text.
        mode: ``"dark"`` or ``"light"``.

    Returns:
        The text with mode markers resolved.
    """
    return _MODE_BLOCK.sub(lambda m: m.group(2) if m.group(1) == mode else "", text)


def render_qss_text(text: str, tokens: dict[str, str], mode: str) -> str:
    """Render template *text* for *mode* with *tokens*.

    Args:
        text: Template text.
        tokens: Token name to value map.
        mode: ``"dark"`` or ``"light"``.

    Returns:
        The rendered stylesheet.

    Raises:
        KeyError: If the template references a token that is not defined.
    """
    return TokenTemplate(strip_mode_blocks(text, mode)).substitute(tokens)


def render_mode_qss(
    mode: str,
    palette: str | None = None,
    density: str = _tokens.DEFAULT_DENSITY,
    reduce_motion: bool = False,
) -> str:
    """Render the application stylesheet without a theme engine.

    This is the helper tests and secondary application factories use.

    Args:
        mode: ``"dark"`` or ``"light"``.
        palette: ``"A"`` (the only palette); defaults to the default palette.
        density: ``"compact"`` or ``"comfortable"``.
        reduce_motion: Whether motion tokens are zero.

    Returns:
        The rendered QSS text.
    """
    tokens = _tokens.resolve_tokens(
        mode, palette or _tokens.DEFAULT_PALETTE, density, reduce_motion
    )
    return render_qss_text(_template_text(), tokens, mode)
