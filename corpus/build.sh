#!/usr/bin/env bash
set -euo pipefail

CTXMEM_HOME="${CTXMEM_HOME:-$HOME/ctxmem}"
SRC="$CTXMEM_HOME/src"
OUT="$CTXMEM_HOME/corpus"
mkdir -p "$SRC" "$OUT"

declare -A REPO VERS FILES EXTRA
REPO[zlib]="https://github.com/madler/zlib.git"
VERS[zlib]="1.2.11 1.2.12 1.2.13 1.3 1.3.1"
FILES[zlib]="adler32.c compress.c crc32.c deflate.c gzclose.c gzlib.c gzread.c gzwrite.c infback.c inffast.c inflate.c inftrees.c trees.c uncompr.c zutil.c"
EXTRA[zlib]="-DHAVE_UNISTD_H -DHAVE_STDARG_H -D_LARGEFILE64_SOURCE=1"

REPO[lz4]="https://github.com/lz4/lz4.git"
VERS[lz4]="1.9.2 1.9.3 1.9.4 1.10.0"
FILES[lz4]="lib/lz4.c lib/lz4hc.c lib/lz4frame.c lib/xxhash.c"

for p in zlib lz4; do
  bare="$SRC/$p.git"
  [ -d "$bare" ] || git clone --quiet --bare "${REPO[$p]}" "$bare"
  for v in ${VERS[$p]}; do
    tree="$SRC/$p-$v"
    if [ ! -d "$tree" ]; then
      mkdir -p "$tree"
      git --git-dir="$bare" archive "v$v" | tar -x -C "$tree"
    fi
    for cfg in gcc-O0 gcc-O2; do
      cc="${cfg%-*}"; opt="${cfg#*-}"
      dest="$OUT/$p/$v/$cfg"
      mkdir -p "$dest"
      srcs=()
      for f in ${FILES[$p]}; do srcs+=("$tree/$f"); done
      "$cc" -shared -fPIC -g "-$opt" -w ${EXTRA[$p]:-} -I"$tree" -I"$tree/lib" -o "$dest/lib$p.so" "${srcs[@]}"
      echo "built $p $v $cfg"
    done
  done
done
