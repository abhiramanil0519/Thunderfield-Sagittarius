#!/usr/bin/env bash
# One-time privileged setup for ctxmem inside WSL Ubuntu.
set -euo pipefail
ME="$(whoami)"

sudo apt-get update -qq
sudo apt-get install -y python3-venv python3-dev

sudo -u postgres psql -v ON_ERROR_STOP=1 -tc "SELECT 1 FROM pg_roles WHERE rolname='$ME'" | grep -q 1 \
  || sudo -u postgres createuser "$ME"
sudo -u postgres psql -v ON_ERROR_STOP=1 -tc "SELECT 1 FROM pg_database WHERE datname='ctxmem'" | grep -q 1 \
  || sudo -u postgres createdb -O "$ME" ctxmem
sudo -u postgres psql -v ON_ERROR_STOP=1 -d ctxmem -c "CREATE EXTENSION IF NOT EXISTS vector;"
echo "done."
