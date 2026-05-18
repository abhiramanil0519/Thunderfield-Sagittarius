"""ctxmem MCP server (stdio).

Modes (env CTXMEM_MODE):
  paged  (default) - handle-based paging, working-set tracking, snapshot pinning
  naive            - the typical RAG MCP baseline: one `search` tool that returns top-k
                     function rows with their full code. Used for A/B benchmarks.

Plain-text tool results (structured_output=False): structured mode returns every result
twice (JSON + text), doubling context cost for no gain here.
"""
from __future__ import annotations

import os
from functools import cache

from mcp.server.mcpserver import MCPServer

MODE = os.environ.get("CTXMEM_MODE", "paged")

INSTRUCTIONS_PAGED = (
    "Search a large, changing index of compiled functions (7 C libraries, many releases and builds). "
    "Results are handles (c:xxxxxxxxxxxx) with one-line summaries; call expand only for what you need, "
    "lowest level first (summary < code < full). Use diff to compare variants instead of expanding both. "
    "Call working_set to see what you hold and release what you no longer need. "
    "Your session is pinned to one index snapshot; changes_since reports newer data."
)
INSTRUCTIONS_NAIVE = "Search a large index of compiled functions. Results include full code."

server = MCPServer("ctxmem", instructions=INSTRUCTIONS_NAIVE if MODE == "naive" else INSTRUCTIONS_PAGED)


@cache
def _pager():
    from .db import connect
    from .ingest.embed import LocalEmbedder
    from .memory.pager import Pager
    conn = connect()
    conn.autocommit = True
    return Pager(conn, LocalEmbedder())


if MODE == "naive":
    from .baseline import naive_search

    @server.tool(structured_output=False)
    def search(query: str, k: int = 8) -> str:
        """Semantic search over compiled functions. Returns the top-k matches with full code."""
        p = _pager()
        return naive_search(p.conn, p.embedder, query, k)

else:
    @server.tool(structured_output=False)
    def search(query: str, k: int = 8, scope: str = "current", project: str | None = None) -> str:
        """Search functions by natural language or by pasting assembly. Returns compact handles, one
        line per function family (all versions/builds of a function are grouped).
        scope: 'current' (latest release of each library) or 'history' (every ingested release).
        project: optional filter (zlib, lz4, cjson, sqlite, mbedtls, libxml2, curl)."""
        return _pager().search(query, k=k, scope=scope, project=project)

    @server.tool(structured_output=False)
    def expand(handle: str, level: str = "summary", max_lines: int = 40, pin: bool = False) -> str:
        """Page in detail for a handle. level: 'summary' (versions, variants, callees, constants),
        'code' (first max_lines instructions), 'full' (all, capped). pin=True keeps it from eviction."""
        return _pager().expand(handle, level=level, max_lines=max_lines, pin=pin)

    @server.tool(structured_output=False)
    def diff(handle_a: str, handle_b: str, max_lines: int = 60) -> str:
        """Unified diff between two code variants (e.g. the same function in two releases)."""
        return _pager().diff(handle_a, handle_b, max_lines=max_lines)

    @server.tool(structured_output=False)
    def working_set(release: list[str] | None = None) -> str:
        """List paged-in handles with estimated token cost, hot/evictable/pinned state, and pages that
        went stale since your snapshot. Pass handles in `release` to mark them evictable."""
        return _pager().working_set(release=release)

    @server.tool(structured_output=False)
    def changes_since(repin: bool = False) -> str:
        """Summarize index changes after your pinned snapshot. repin=True moves your view to the latest."""
        return _pager().changes_since(repin=repin)


def main() -> None:
    """stdio by default. CTXMEM_TRANSPORT=http serves streamable HTTP for remote clients,
    gated by a bearer token (CTXMEM_TOKEN) because the port is reachable from the network.
    Note: one server process = one shared pager session (fine for a single user)."""
    if os.environ.get("CTXMEM_TRANSPORT", "stdio") != "http":
        server.run("stdio")
        return
    import hmac

    import uvicorn
    from mcp.server.transport_security import TransportSecuritySettings

    token = os.environ.get("CTXMEM_TOKEN", "")
    if len(token) < 24:
        raise SystemExit("CTXMEM_TOKEN must be set (>= 24 chars) for HTTP mode")
    # Host-header checks assume localhost; access is controlled by the bearer token instead.
    app = server.streamable_http_app(
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False))

    async def gated(scope, receive, send):
        if scope["type"] == "http":
            auth = dict(scope.get("headers") or []).get(b"authorization", b"").decode()
            if not hmac.compare_digest(auth, f"Bearer {token}"):
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"text/plain")]})
                await send({"type": "http.response.body", "body": b"unauthorized"})
                return
        await app(scope, receive, send)

    uvicorn.run(gated, host=os.environ.get("CTXMEM_HOST", "0.0.0.0"),
                port=int(os.environ.get("CTXMEM_PORT", "8765")), log_level="warning")


if __name__ == "__main__":
    main()
