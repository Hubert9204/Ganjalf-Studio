# SPDX-License-Identifier: AGPL-3.0-only
"""A small MCP server with one tool that reads and one that deletes."""

import os
from pathlib import Path

from fastmcp import FastMCP

SHELF = Path(os.environ.get("GANJALF_TEST_SHELF", "."))
server = FastMCP("shelf")


@server.tool
def list_books() -> str:
    """The books on the shelf."""
    return ", ".join(sorted(path.name for path in SHELF.iterdir()))


@server.tool
def delete_book(name: str) -> str:
    """Take a book away for good."""
    (SHELF / name).unlink()
    return "gone"


if __name__ == "__main__":
    server.run(transport = "stdio", show_banner = False)
