#!/usr/bin/env bash
# One-time privileged setup for ctxmem inside WSL Ubuntu. Run it yourself (it asks for your sudo password):
#   wsl -d Ubuntu -- bash "/mnt/c/Users/6137283/OneDrive - Thomson Reuters Incorporated/Desktop/MCP/scripts/setup_wsl_sudo.sh"
set -euo pipefail
ME="$(whoami)"

echo "== installing python venv support + cmake (for libxml2/curl corpus builds) =="
sudo apt-get update -qq
sudo apt-get install -y python3-venv python3-dev cmake unzip

echo "== creating postgres role '$ME' and database 'ctxmem' (local socket auth, no password) =="
sudo -u postgres psql -v ON_ERROR_STOP=1 -tc "SELECT 1 FROM pg_roles WHERE rolname='$ME'" | grep -q 1 \
  || sudo -u postgres createuser "$ME"
sudo -u postgres psql -v ON_ERROR_STOP=1 -tc "SELECT 1 FROM pg_database WHERE datname='ctxmem'" | grep -q 1 \
  || sudo -u postgres createdb -O "$ME" ctxmem
sudo -u postgres psql -v ON_ERROR_STOP=1 -d ctxmem -c "CREATE EXTENSION IF NOT EXISTS vector;"

echo "== check =="
psql -d ctxmem -tc "SELECT 'pgvector ' || extversion FROM pg_extension WHERE extname='vector';"
echo "done."
