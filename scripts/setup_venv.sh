#!/usr/bin/env bash
# Create the ctxmem venv inside WSL and install editable package.
set -euo pipefail
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${CTXMEM_HOME:-$HOME/ctxmem}/.venv"
python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -e "$PROJ"
echo "venv: $VENV"
