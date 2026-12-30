"""Run the Optiland MCP server over stdio: ``python -m optiland.mcp``.

Kramer Harrison, 2026
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Start the server and serve until the client disconnects.

    Args:
        argv: Arguments without the program name. Defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code.
    """
    parser = argparse.ArgumentParser(
        prog="python -m optiland.mcp",
        description="Experimental MCP server for Optiland (stdio).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="directory lens files are loaded from and saved to (default: current)",
    )
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        parser.error(f"--root is not a directory: {args.root}")

    try:
        from optiland.mcp.server import create_server
    except ModuleNotFoundError as exc:
        if exc.name is None or exc.name.split(".")[0] != "mcp":
            raise
        print(
            'The MCP server needs an extra: pip install "optiland[mcp]"',
            file=sys.stderr,
        )
        return 1

    create_server(args.root).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
