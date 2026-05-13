"""ctxmem MCP server (stdio)."""
from __future__ import annotations

from functools import cache

from mcp.server.mcpserver import MCPServer

server = MCPServer("ctxmem")


@cache
def _pager():
    from .db import connect
    from .ingest.embed import LocalEmbedder
    from .memory.pager import Pager
    conn = connect()
    conn.autocommit = True
    return Pager(conn, LocalEmbedder())


@server.tool()
def search(query: str, k: int = 8, scope: str = "current", project: str | None = None) -> str:
    """Search functions by natural language or pasted assembly."""
    return _pager().search(query, k=k, scope=scope, project=project)


@server.tool()
def expand(handle: str, level: str = "summary", max_lines: int = 40, pin: bool = False) -> str:
    """Page in detail for a handle (summary, code, or full)."""
    return _pager().expand(handle, level=level, max_lines=max_lines, pin=pin)


@server.tool()
def diff(handle_a: str, handle_b: str, max_lines: int = 60) -> str:
    """Unified diff between two code variants."""
    return _pager().diff(handle_a, handle_b, max_lines=max_lines)


@server.tool()
def working_set(release: list[str] | None = None) -> str:
    """List paged-in handles and mark released ones evictable."""
    return _pager().working_set(release=release)


@server.tool()
def changes_since(repin: bool = False) -> str:
    """Summarize index changes after the pinned snapshot."""
    return _pager().changes_since(repin=repin)


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
