"""The Optiland MCP server.

Needs the optional extra: ``pip install optiland[mcp]``.

Kramer Harrison, 2026
"""

from __future__ import annotations

import contextlib
import functools
import sys
from typing import TYPE_CHECKING, Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from optiland.mcp.tools import LensSession

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_TOOLS = ("load_lens", "describe_lens", "check_lens", "first_order", "analyze")
# No tool writes files or reaches the network; lenses live in the session.
_ANNOTATIONS = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


def _quiet(tool: Callable[..., Any]) -> Callable[..., Any]:
    """Send anything a tool prints to stderr: stdout carries the protocol."""

    @functools.wraps(tool)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with contextlib.redirect_stdout(sys.stderr):
            return tool(*args, **kwargs)

    return wrapper


def create_server(root: str | Path) -> FastMCP:
    """Build the MCP server.

    Args:
        root: The only directory, including its subdirectories, that lens
            files may be loaded from.

    Returns:
        A server with the Optiland tools registered, not yet running.
    """
    session = LensSession(root)
    server = FastMCP("optiland")
    for name in _TOOLS:
        server.add_tool(_quiet(getattr(session, name)), annotations=_ANNOTATIONS)
    return server
