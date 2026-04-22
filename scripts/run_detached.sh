#!/usr/bin/env bash
# Run a ctxmem subcommand detached from the calling terminal, logging to ~/ctxmem/<name>.log/.err
# Usage: run_detached.sh <name> <ctxmem args...>
set -euo pipefail
name="$1"; shift
cd "$HOME/ctxmem"
setsid nohup "$HOME/ctxmem/.venv/bin/ctxmem" "$@" >"$HOME/ctxmem/$name.log" 2>"$HOME/ctxmem/$name.err" </dev/null &
echo "started $name (pid $!)"
