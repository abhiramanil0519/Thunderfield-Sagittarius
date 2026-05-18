#!/usr/bin/env bash
# Self-test of HTTP mode: no token -> 401, token -> MCP initialize succeeds. Never prints the token.
set -u
T="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
cd "$HOME/ctxmem"
CTXMEM_TOKEN="$T" CTXMEM_TRANSPORT=http CTXMEM_PORT=8799 "$HOME/ctxmem/.venv/bin/python" -m ctxmem.mcp_server >/tmp/ctxmem_http.log 2>&1 &
PID=$!
for _ in $(seq 1 30); do curl -s -o /dev/null http://127.0.0.1:8799/mcp && break; sleep 0.5; done
echo "no token:   HTTP $(curl -s -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:8799/mcp)"
INIT='{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"selftest","version":"0"}}}'
R=$(curl -s -X POST http://127.0.0.1:8799/mcp -H "Authorization: Bearer $T" \
     -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' -d "$INIT")
echo "with token: $(echo "$R" | grep -o '"serverInfo":{[^}]*}' | head -1)"
kill $PID 2>/dev/null; wait $PID 2>/dev/null
grep -i error /tmp/ctxmem_http.log | head -3
