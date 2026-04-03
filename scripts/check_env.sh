#!/usr/bin/env bash
# Report which prerequisites for ctxmem exist inside WSL.
for c in git gcc clang objdump make psql; do
  printf '%-14s %s\n' "$c:" "$(command -v "$c" || echo MISSING)"
done
echo "postgres svc:  $(systemctl is-active postgresql 2>/dev/null || echo unknown)"
echo "user:          $(whoami)  home: $HOME"
