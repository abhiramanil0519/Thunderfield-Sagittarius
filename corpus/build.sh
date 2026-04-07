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

REPO[cjson]="https://github.com/DaveGamble/cJSON.git"
VERS[cjson]="1.7.14 1.7.15 1.7.16 1.7.17 1.7.18"
FILES[cjson]="cJSON.c cJSON_Utils.c"

DEFAULT_CONFIGS="gcc-O0 gcc-O2 clang-O0 clang-O2"
projects=("$@")
[ ${#projects[@]} -eq 0 ] && projects=(zlib lz4 cjson)

for p in "${projects[@]}"; do
  bare="$SRC/$p.git"
  [ -d "$bare" ] || git clone --quiet --bare "${REPO[$p]}" "$bare"
  for v in ${VERS[$p]}; do
    tree="$SRC/$p-$v"
    if [ ! -d "$tree" ]; then
      mkdir -p "$tree"
      git --git-dir="$bare" archive "v$v" | tar -x -C "$tree"
    fi
    for cfg in ${CONFIGS:-$DEFAULT_CONFIGS}; do
      cc="${cfg%-*}"; opt="${cfg#*-}"
      dest="$OUT/$p/$v/$cfg"
      [ -f "$dest/build.json" ] && continue
      mkdir -p "$dest"
      srcs=(); incs=()
      for f in ${FILES[$p]}; do srcs+=("$tree/$f"); incs+=("-I$(dirname "$tree/$f")"); done
      if "$cc" -shared -fPIC -g "-$opt" -w ${EXTRA[$p]:-} $(printf '%s\n' "${incs[@]}" | sort -u) \
           -o "$dest/lib$p.so" "${srcs[@]}" >"$dest/build.log" 2>&1; then
        printf '{"project":"%s","version":"%s","compiler":"%s","opt":"%s","path":"%s"}\n' \
          "$p" "$v" "$cc" "$opt" "$dest/lib$p.so" > "$dest/build.json"
        echo "built $p $v $cfg"
      else
        echo "!! build failed: $p $v $cfg"
      fi
    done
  done
done
