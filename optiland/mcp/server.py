"""The Optiland MCP server.

Needs the optional extra: ``pip install optiland[mcp]``.

Kramer Harrison, 2026
"""

from __future__ import annotations

import contextlib
import functools
import sys
import threading
from typing import TYPE_CHECKING, Any

import anyio.to_thread
import matplotlib
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from optiland.mcp.design_tools import DesignSession
from optiland.optimization import CancelToken

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_TOOLS = (
    "load_lens",
    "describe_lens",
    "check_lens",
    "first_order",
    "analyze",
    "edit_surface",
    "insert_surface",
    "remove_surface",
    "edit_system",
    "render",
    "save_lens",
    "close_lens",
    "evaluate_spec",
    "optimize",
    "explore",
    "list_metrics",
)
# Lenses live in the session, and only save_lens writes one to a file. Only
# explore can reach the network: its first use may download model weights.
_ANNOTATIONS = ToolAnnotations(read_only_hint=True, open_world_hint=False)
_SEARCHES_ONLINE = ToolAnnotations(read_only_hint=True, open_world_hint=True)
_WRITES = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=True,
    idempotent_hint=False,
    open_world_hint=False,
)
_SPECIAL_ANNOTATIONS = {"save_lens": _WRITES, "explore": _SEARCHES_ONLINE}
# Tools run in worker threads, while redirect_stdout, Matplotlib and the
# session are shared by the whole process.
_LOCK = threading.Lock()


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
            with _LOCK, contextlib.redirect_stdout(sys.stderr):
                return tool(*args, **kwargs)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    return wrapper


def _as_image(tool: Callable[..., bytes]) -> Callable[..., Any]:
    """Send the PNG bytes a tool returns as an MCP image."""

    @functools.wraps(tool)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return Image(data=tool(*args, **kwargs), format="png")

    return wrapper


def _as_search(session: DesignSession, tool: Callable[..., Any]) -> Callable[..., Any]:
    """Adapt a session method that takes long, so that a client can cancel it.

    The SDK cannot stop a worker thread, which would hold the lock until the
    search ends. Cancelling the request sets the token the search looks at.
    """

    def start(token: CancelToken, *args: Any, **kwargs: Any) -> Any:
        session.cancel_token = token  # under the lock, so only for this call
        return tool(*args, **kwargs)

    run = _as_tool(start)

    @functools.wraps(tool)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        token = CancelToken()
        call = functools.partial(run, token, *args, **kwargs)
        try:
            return await anyio.to_thread.run_sync(call, abandon_on_cancel=True)
        finally:
            token.cancel()  # does nothing if the search has ended

    return wrapper


def create_server(root: str | Path) -> MCPServer:
    """Build the MCP server.

    Args:
        root: The only directory, including its subdirectories, that lens
            files may be loaded from or saved to.

    Returns:
        A server with the Optiland tools registered, not yet running.
    """
    # An interactive backend would build windows from a worker thread.
    matplotlib.use("Agg")
    session = DesignSession(root)
    server = MCPServer("optiland")
    for name in _TOOLS:
        method = getattr(session, name)
        annotations = _SPECIAL_ANNOTATIONS.get(name, _ANNOTATIONS)
        if name == "render":
            server.add_tool(
                _as_image(_as_tool(method)),
                annotations=annotations,
                structured_output=False,
            )
        elif name in ("optimize", "explore"):
            server.add_tool(_as_search(session, method), annotations=annotations)
        else:
            server.add_tool(_as_tool(method), annotations=annotations)
    return server
