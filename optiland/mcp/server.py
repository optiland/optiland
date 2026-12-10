"""The Optiland MCP server.

Needs the optional extra: ``pip install optiland[mcp]``.

Kramer Harrison, 2026
"""

from __future__ import annotations

import contextlib
import functools
import sys
from typing import TYPE_CHECKING, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from optiland.mcp.tools import LensSession

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_TOOLS = ("load_lens", "describe_lens", "check_lens", "first_order", "analyze")
# No tool writes files or reaches the network; lenses live in the session.
_ANNOTATIONS = ToolAnnotations(read_only_hint=True, open_world_hint=False)


def _as_tool(tool: Callable[..., Any]) -> Callable[..., Any]:
    """Adapt a session method to run as an MCP tool.

    Anything the tool prints goes to stderr, since stdout carries the
    protocol. A ValueError, which Optiland raises for bad input, becomes a
    ToolError so that the client sees its message; the SDK hides the text of
    any other exception.
    """

    @functools.wraps(tool)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                return tool(*args, **kwargs)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    return wrapper


def create_server(root: str | Path) -> MCPServer:
    """Build the MCP server.

    Args:
        root: The only directory, including its subdirectories, that lens
            files may be loaded from.

    Returns:
        A server with the Optiland tools registered, not yet running.
    """
    session = LensSession(root)
    server = MCPServer("optiland")
    for name in _TOOLS:
        server.add_tool(_as_tool(getattr(session, name)), annotations=_ANNOTATIONS)
    return server
