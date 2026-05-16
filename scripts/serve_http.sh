#!/usr/bin/env bash
# Serve the ctxmem MCP over HTTP for a remote Claude Code.
set -euo pipefail
TOKEN_FILE="$HOME/ctxmem/mcp.token"
[ -s "$TOKEN_FILE" ] || (umask 077; python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$TOKEN_FILE")
export CTXMEM_TOKEN="$(cat "$TOKEN_FILE")" CTXMEM_TRANSPORT=http CTXMEM_MODE="${CTXMEM_MODE:-paged}"
PORT="${CTXMEM_PORT:-8765}"
echo "ctxmem MCP ($CTXMEM_MODE) on port $PORT"
echo "  claude mcp add --transport http ctxmem http://HOST:$PORT/mcp --header \"Authorization: Bearer $CTXMEM_TOKEN\""
cd "$HOME/ctxmem"
exec "$HOME/ctxmem/.venv/bin/python" -m ctxmem.mcp_server
