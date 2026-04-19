#!/usr/bin/env bash
# Build the "huge + changing" corpus: many releases of several C libraries, each
# compiled under several compiler/optimization configs into a shared object with symbols.
#
# Usage:   corpus/build.sh [project ...]            (default: all projects)
# Env:     CONFIGS="gcc-O0 gcc-O2 ..."              (default: per-project, see CFG[])
#          VERSIONS_<project>="1.2 1.3"             (override a project's version list)
# Output:  $CTXMEM_HOME/corpus/<project>/<version>/<cc>-<opt>/lib<project>.so + build.json
set -euo pipefail

CTXMEM_HOME="${CTXMEM_HOME:-$HOME/ctxmem}"
SRC="$CTXMEM_HOME/src"
OUT="$CTXMEM_HOME/corpus"
JOBS="$(nproc)"
mkdir -p "$SRC" "$OUT"

declare -A KIND REPO VERS FILES EXTRA CFG CMAKE_ARGS

# kind=files: compile a fixed file list directly (no build system needed)
KIND[zlib]=files;  REPO[zlib]="https://github.com/madler/zlib.git"
VERS[zlib]="1.2.11 1.2.12 1.2.13 1.3 1.3.1"
FILES[zlib]="adler32.c compress.c crc32.c deflate.c gzclose.c gzlib.c gzread.c gzwrite.c infback.c inffast.c inflate.c inftrees.c trees.c uncompr.c zutil.c"
EXTRA[zlib]="-DHAVE_UNISTD_H -DHAVE_STDARG_H -D_LARGEFILE64_SOURCE=1"

KIND[lz4]=files;   REPO[lz4]="https://github.com/lz4/lz4.git"
VERS[lz4]="1.9.2 1.9.3 1.9.4 1.10.0"
FILES[lz4]="lib/lz4.c lib/lz4hc.c lib/lz4frame.c lib/xxhash.c"

KIND[cjson]=files; REPO[cjson]="https://github.com/DaveGamble/cJSON.git"
VERS[cjson]="1.7.14 1.7.15 1.7.16 1.7.17 1.7.18"
FILES[cjson]="cJSON.c cJSON_Utils.c"

# kind=glob: compile every library/*.c
KIND[mbedtls]=glob; REPO[mbedtls]="https://github.com/Mbed-TLS/mbedtls.git"
VERS[mbedtls]="3.0.0 3.2.1 3.3.0 3.4.1 3.5.0 3.5.2"
FILES[mbedtls]="library/*.c"
EXTRA[mbedtls]="-Iinclude -Ilibrary"

# kind=sqlite: official amalgamation zips (single sqlite3.c)
KIND[sqlite]=sqlite
VERS[sqlite]="3.40.0 3.43.0 3.45.0 3.47.0 3.49.0 3.50.0"
EXTRA[sqlite]="-DSQLITE_THREADSAFE=1"

# kind=cmake: upstream CMake build, shared lib, optional features off
KIND[libxml2]=cmake; REPO[libxml2]="https://github.com/GNOME/libxml2.git"
VERS[libxml2]="2.11.9 2.12.10 2.13.9 2.14.6"
CMAKE_ARGS[libxml2]="-DLIBXML2_WITH_PYTHON=OFF -DLIBXML2_WITH_ICONV=OFF -DLIBXML2_WITH_ICU=OFF -DLIBXML2_WITH_LZMA=OFF -DLIBXML2_WITH_ZLIB=OFF -DLIBXML2_WITH_TESTS=OFF -DLIBXML2_WITH_PROGRAMS=OFF -DLIBXML2_WITH_DOCS=OFF"

KIND[curl]=cmake; REPO[curl]="https://github.com/curl/curl.git"
# 8.14+ grow to 8-12.5k functions/build; capped here to keep the corpus <= 100k records
VERS[curl]="8.4.0 8.6.0 8.8.0 8.10.1 8.12.1"
CMAKE_ARGS[curl]="-DBUILD_CURL_EXE=OFF -DBUILD_TESTING=OFF -DCURL_ENABLE_SSL=OFF -DCURL_USE_OPENSSL=OFF -DCURL_ZLIB=OFF -DUSE_LIBIDN2=OFF -DCURL_USE_LIBPSL=OFF -DCURL_USE_LIBSSH2=OFF -DUSE_NGHTTP2=OFF -DCURL_BROTLI=OFF -DCURL_ZSTD=OFF -DENABLE_ARES=OFF -DCURL_DISABLE_LDAP=ON -DBUILD_LIBCURL_DOCS=OFF -DBUILD_MISC_DOCS=OFF -DENABLE_CURL_MANUAL=OFF -DCURL_USE_PKGCONFIG=OFF"

DEFAULT_CONFIGS="gcc-O0 gcc-O2 clang-O0 clang-O2"
# Large libraries get two configs (both compilers, both opt levels still represented)
# so the 100k-record budget goes to more *versions*, i.e. more change over time.
for big in sqlite mbedtls libxml2 curl; do CFG[$big]="gcc-O0 clang-O2"; done

tag_for() {  # project version -> git tag
  case "$1" in
    curl) echo "curl-${2//./_}" ;;
    *)    echo "v$2" ;;
  esac
}

fetch() {  # project version -> prints source tree path
  local p="$1" v="$2" tree="$SRC/$1-$2"
  if [ ! -d "$tree" ]; then
    if [ "${KIND[$p]}" = sqlite ]; then
      IFS=. read -r a b c <<<"$v"
      local num; num=$(printf '%d%02d%02d00' "$a" "$b" "$c")
      local year
      case "$b" in 40) year=2022;; 41|42|43|44) year=2023;; 45|46|47) year=2024;; *) year=2025;; esac
      local zip="$SRC/sqlite-$num.zip"
      [ -f "$zip" ] || curl -sSfL -o "$zip" "https://www.sqlite.org/$year/sqlite-amalgamation-$num.zip"
      mkdir -p "$tree"
      python3 - "$zip" "$tree" <<'PY'
import sys, zipfile, os
z = zipfile.ZipFile(sys.argv[1])
for n in z.namelist():
    if not n.endswith("/"):
        open(os.path.join(sys.argv[2], os.path.basename(n)), "wb").write(z.read(n))
PY
    else
      local bare="$SRC/$p.git"
      [ -d "$bare" ] || git clone --quiet --bare "${REPO[$p]}" "$bare"
      mkdir -p "$tree"
      git --git-dir="$bare" archive "$(tag_for "$p" "$v")" | tar -x -C "$tree"
    fi
  fi
  echo "$tree"
}

build_one() {  # project version cc opt tree dest
  local p="$1" v="$2" cc="$3" opt="$4" tree="$5" dest="$6" so="$6/lib$1.so"
  case "${KIND[$p]}" in
    files|glob)
      local srcs=() incs=()
      for f in ${FILES[$p]}; do
        for g in $tree/$f; do srcs+=("$g"); incs+=("-I$(dirname "$g")"); done
      done
      (cd "$tree" && "$cc" -shared -fPIC -g "-$opt" -w ${EXTRA[$p]:-} $(printf '%s\n' "${incs[@]}" | sort -u) \
         -o "$so" "${srcs[@]}") ;;
    sqlite)
      "$cc" -shared -fPIC -g "-$opt" -w ${EXTRA[$p]} -o "$so" "$tree/sqlite3.c" ;;
    cmake)
      local bdir="$dest/cmake-build"
      cmake -S "$tree" -B "$bdir" -DCMAKE_C_COMPILER="$cc" -DCMAKE_BUILD_TYPE=None \
        -DCMAKE_C_FLAGS="-$opt -g -w" -DBUILD_SHARED_LIBS=ON ${CMAKE_ARGS[$p]} >/dev/null
      cmake --build "$bdir" -j "$JOBS" >/dev/null
      local lib; lib=$(find "$bdir" -name "lib*.so*" -type f | grep -E "lib(xml2|curl)" | head -1)
      [ -n "$lib" ] && cp "$lib" "$so" && rm -rf "$bdir" ;;
  esac
  [ -f "$so" ]
}

projects=("$@")
[ ${#projects[@]} -eq 0 ] && projects=(zlib lz4 cjson sqlite mbedtls libxml2 curl)

for p in "${projects[@]}"; do
  vlist_var="VERSIONS_$p"; vlist="${!vlist_var:-${VERS[$p]}}"
  for v in $vlist; do
    tree=$(fetch "$p" "$v")
    for cfg in ${CONFIGS:-${CFG[$p]:-$DEFAULT_CONFIGS}}; do
      cc="${cfg%-*}"; opt="${cfg#*-}"
      dest="$OUT/$p/$v/$cfg"
      [ -f "$dest/build.json" ] && continue
      mkdir -p "$dest"
      if build_one "$p" "$v" "$cc" "$opt" "$tree" "$dest" >"$dest/build.log" 2>&1; then
        printf '{"project":"%s","version":"%s","compiler":"%s","opt":"%s","path":"%s"}\n' \
          "$p" "$v" "$cc" "$opt" "$dest/lib$p.so" > "$dest/build.json"
        echo "built $p $v $cfg"
      else
        echo "!! build failed: $p $v $cfg (see $dest/build.log)"
      fi
    done
  done
done
echo "corpus at $OUT"
