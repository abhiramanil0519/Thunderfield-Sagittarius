#!/usr/bin/env bash
# Serve the ctxmem MCP over HTTP for a remote Claude Code. Creates a token on first run
# (~/ctxmem/mcp.token, chmod 600) and prints the `claude mcp add` command for the other machine.
set -euo pipefail
TOKEN_FILE="$HOME/ctxmem/mcp.token"
[ -s "$TOKEN_FILE" ] || (umask 077; python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$TOKEN_FILE")
export CTXMEM_TOKEN="$(cat "$TOKEN_FILE")" CTXMEM_TRANSPORT=http CTXMEM_MODE="${CTXMEM_MODE:-paged}"
export CTXMEM_EMBED_COLUMN="${CTXMEM_EMBED_COLUMN:-embedding}"
PORT="${CTXMEM_PORT:-8765}"
echo "ctxmem MCP ($CTXMEM_MODE, $CTXMEM_EMBED_COLUMN) on port $PORT"
echo "On the other laptop run (replace HOST with this laptop's IP):"
echo "  claude mcp add --transport http ctxmem http://HOST:$PORT/mcp --header \"Authorization: Bearer $CTXMEM_TOKEN\""
cd "$HOME/ctxmem"
exec "$HOME/ctxmem/.venv/bin/python" -m ctxmem.mcp_server
