#!/usr/bin/env bash
# Report which prerequisites for ctxmem exist inside WSL. Read-only.
for c in git gcc clang objdump readelf make cmake psql pg_ctlcluster uv; do
  printf '%-14s %s\n' "$c:" "$(command -v "$c" || echo MISSING)"
done
python3 -c 'import venv, ensurepip; print("python venv:   ok")' 2>/dev/null || echo "python venv:   MISSING (python3-venv)"
echo "postgres svc:  $(systemctl is-active postgresql 2>/dev/null || echo unknown)"
echo "pg versions:   $(ls /usr/lib/postgresql 2>/dev/null | tr '\n' ' ')"
if [ -f /usr/share/postgresql/18/extension/vector.control ]; then echo "pgvector:      installed"; else echo "pgvector:      MISSING"; fi
echo "mem:           $(free -g | awk '/Mem:/{print $2" GB"}')"
echo "user:          $(whoami)  home: $HOME"
