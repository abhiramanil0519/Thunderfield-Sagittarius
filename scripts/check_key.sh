#!/usr/bin/env bash
# Report whether an API key file exists, without printing the secret (prefix only).
f="$HOME/ctxmem/${1:-nvidia}.key"
if [ -s "$f" ]; then
  echo "key file: present, perms $(stat -c %a "$f"), $(tr -d '\n' < "$f" | wc -c) chars, prefix $(head -c 6 "$f")"
else
  echo "key file: MISSING or empty ($f)"
fi
