#!/usr/bin/env bash
# Create the ctxmem venv inside WSL (not on OneDrive) and install the package in editable mode.
set -euo pipefail
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${CTXMEM_HOME:-$HOME/ctxmem}/.venv"
python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
# CPU-only torch: avoids multi-GB CUDA wheels (no GPU on this machine)
"$VENV/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu
"$VENV/bin/pip" install -q -e "$PROJ[dev]"
"$VENV/bin/python" -c "import torch, sentence_transformers, psycopg, pgvector, mcp, anthropic; print('venv ok, torch', torch.__version__)"
echo "venv: $VENV"
