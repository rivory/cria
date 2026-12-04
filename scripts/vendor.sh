#!/usr/bin/env bash
# Vendor a trimmed, pinned llama.cpp into internal/llamacpp so that
# `go build` can compile it with cgo (no cmake, no submodule needed by consumers).
#
# Usage: scripts/vendor.sh            # uses the tag in ./VERSION
# Source: upstream ggml-org/llama.cpp, shallow-fetched at the tag into a local cache
# (no submodule). Override the cache with CRIA_LLAMACPP_CACHE.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAG="$(tr -d '[:space:]' < "$ROOT/VERSION")"
PKG="$ROOT/internal/llamacpp"
UP="$PKG/upstream"

SUB="${CRIA_LLAMACPP_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/cria/llama.cpp}"
[ -d "$SUB" ] || git init -q --bare "$SUB"
git -C "$SUB" rev-parse --verify -q "refs/tags/$TAG^{commit}" >/dev/null ||
  git -C "$SUB" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "refs/tags/$TAG:refs/tags/$TAG"
COMMIT="$(git -C "$SUB" rev-parse --short=7 "$TAG^{commit}")"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# --- 1. extract an explicit allowlist from the tag -------------------------
# ggml/src: allowlist = top-level files + ggml-cpu/ only (new upstream backends are never picked up).
GGML_TOP="$(git -C "$SUB" ls-tree "$TAG" ggml/src/ | awk '$2=="blob"{print $4}')"
# shellcheck disable=SC2086
git -C "$SUB" archive "$TAG" \
  LICENSE include src ggml/include ggml/src/ggml-cpu ggml/src/ggml-metal $GGML_TOP \
  | tar -x -C "$TMP"

# prune what the CPU-only build does not need
rm -rf "$TMP/ggml/src/ggml-cpu/"{kleidiai,spacemit,cmake}
for a in "$TMP/ggml/src/ggml-cpu/arch/"*; do
  case "$(basename "$a")" in x86|arm) ;; *) rm -rf "$a" ;; esac
done
find "$TMP" \( -name 'CMakeLists.txt' -o -name 'cpu-feats.cpp' -o -name '*.cmake' \) -delete

# --- 2. generate the two headers CMake would normally produce --------------
cmake_var() { git -C "$SUB" show "$TAG:$1" | sed -n "s/^set($2 *\([0-9]*\)).*/\1/p" | head -1; }
GGML_VER="$(cmake_var ggml/CMakeLists.txt GGML_VERSION_MAJOR).$(cmake_var ggml/CMakeLists.txt GGML_VERSION_MINOR).$(cmake_var ggml/CMakeLists.txt GGML_VERSION_PATCH)"
LLAMA_VER="$(cmake_var CMakeLists.txt LLAMA_VERSION_MAJOR).$(cmake_var CMakeLists.txt LLAMA_VERSION_MINOR).$(cmake_var CMakeLists.txt LLAMA_VERSION_PATCH)"
sed -e "s/@GGML_VERSION@/$GGML_VER/" -e "s/@GGML_BUILD_COMMIT@/$COMMIT/" \
    -e "s/@GGML_VERSION_MAJOR@/${GGML_VER%%.*}/" \
    -e "s/@GGML_VERSION_MINOR@/$(cut -d. -f2 <<<"$GGML_VER")/" \
    -e "s/@GGML_VERSION_PATCH@/${GGML_VER##*.}/" \
    "$TMP/ggml/src/ggml-version.h.in" > "$TMP/ggml/src/ggml-version.h"
sed -e "s/@LLAMA_VERSION@/$LLAMA_VER/" -e "s/@LLAMA_BUILD_COMMIT@/$COMMIT/" \
    "$TMP/src/llama-version.h.in" > "$TMP/src/llama-version.h"
rm -f "$TMP"/ggml/src/ggml-version.h.in "$TMP"/src/llama-version.h.in

# --- 3. atomically replace the vendored tree and regenerate stubs ----------
rm -rf "$PKG"
mkdir -p "$PKG"
mv "$TMP" "$UP"
trap - EXIT

# Stubs: cgo only compiles files in the package dir, and upstream has duplicate
# base names (ggml.c/ggml.cpp, quants.c, repack.cpp, src/llama.cpp vs src/models/llama.cpp),
# so each upstream source gets a uniquely named stub that #includes it.
#
# cmd/go compiles the C files of one package serially but builds packages in parallel, so the
# stubs are spread over several sibling packages that mirror the upstream layout:
#
#   ggml         ggml/src/*.c, *.cpp                      (core, gguf, backend registry)
#   ggmlcpu      ggml/src/ggml-cpu/** except arch/        (ops, vec, amx, llamafile, tiled)
#   ggmlcpuarch  ggml/src/ggml-cpu/arch/{x86,arm}/        (per-CPU quant/repack kernels)
#   llama_*      src/*.cpp                                (llama core)
#   models_*     src/models/*.cpp                         (one file per architecture)
#
# llama and models are too big for one package, so they are cut into contiguous filename ranges
# of roughly equal size; the package name says which range it holds (first three letters of the
# first and last file, ignoring the "llama-" prefix), e.g. llama_ada_kvc, models_afm_gem.
# Ranges depend only on file names/sizes, so a bump moves few files between packages.
# Override the number of ranges with CRIA_SPLIT="llama=3 models=3". All packages share the
# same cgo flags.
SPLIT="${CRIA_SPLIT:-llama=3 models=3}"
MODULE="$(sed -n 's/^module //p' "$ROOT/go.mod")"

cd "$UP"
LIST="$(mktemp)"
trap 'rm -f "$LIST"' EXIT
find . \( -name '*.c' -o -name '*.cpp' \) | sed 's#^\./##' | while IFS= read -r rel; do
  case "$rel" in
    ggml/src/ggml-cpu/arch/*) grp=ggmlcpuarch ;;
    ggml/src/ggml-cpu/*)      grp=ggmlcpu ;;
    ggml/src/ggml-metal/*)    continue ;; # opt-in backend, generated separately below
    ggml/src/*)               grp=ggml ;;
    src/models/*)             grp=models ;;
    src/*)                    grp=llama ;;
    *) echo "vendor.sh: source file outside known groups: $rel" >&2; exit 1 ;;
  esac
  echo "$grp $(wc -c < "$rel" | tr -d ' ') $rel"
done | LC_ALL=C sort -k1,1 -k3,3 > "$LIST"

ASSIGN="$(awk -v split_spec="$SPLIT" '
  function lab(path,   b) {
    b = path; sub(/^.*\//, "", b); sub(/\.[^.]*$/, "", b); sub(/^llama-/, "", b)
    gsub(/[^a-zA-Z0-9]/, "", b); return substr(tolower(b), 1, 3)
  }
  BEGIN { m = split(split_spec, kv, " "); for (i = 1; i <= m; i++) { split(kv[i], p, "="); parts[p[1]] = p[2] } }
  NR == FNR { tot[$1] += $2; next }
  {
    g = $1; k = (g in parts) ? parts[g] : 1
    c = int((cum[g] + $2 / 2) * k / tot[g]) + 1; if (c > k) c = k
    cum[g] += $2
    n++; grp[n] = g; path[n] = $3; chunk[n] = c
    if (!((g, c) in first)) first[g, c] = $3
    last[g, c] = $3
  }
  END {
    for (i = 1; i <= n; i++) {
      g = grp[i]; k = (g in parts) ? parts[g] : 1
      pkg = (k == 1) ? g : g "_" lab(first[g, chunk[i]]) "_" lab(last[g, chunk[i]])
      print pkg, path[i]
    }
  }' "$LIST" "$LIST")"
rm -f "$LIST"; trap - EXIT

PKGS="$(awk '{print $1}' <<<"$ASSIGN" | LC_ALL=C sort -u)"
for pkg in $PKGS; do
  mkdir -p "$PKG/$pkg"
  {
    printf '// Code generated by scripts/vendor.sh; DO NOT EDIT.\n\n'
    printf '// Package %s is one slice of the vendored llama.cpp (%s, %s), compiled via cgo.\n' "$pkg" "$TAG" "$COMMIT"
    printf 'package %s\n\n' "$pkg"
    cat <<'FLAGS'
// #cgo CFLAGS: -std=c11
// #cgo CXXFLAGS: -std=c++17
// #cgo CPPFLAGS: -I${SRCDIR}/../upstream/include -I${SRCDIR}/../upstream/ggml/include -I${SRCDIR}/../upstream/ggml/src -I${SRCDIR}/../upstream/ggml/src/ggml-cpu -I${SRCDIR}/../upstream/src
// #cgo CPPFLAGS: -DGGML_USE_CPU -DGGML_USE_LLAMAFILE -DGGML_SCHED_MAX_COPIES=4 -D_XOPEN_SOURCE=600 -DNDEBUG
// #cgo darwin CPPFLAGS: -D_DARWIN_C_SOURCE -DGGML_USE_ACCELERATE -DACCELERATE_NEW_LAPACK -DACCELERATE_LAPACK_ILP64
// #cgo darwin LDFLAGS: -framework Accelerate
// #cgo darwin,metal CPPFLAGS: -DGGML_USE_METAL
// #cgo linux CPPFLAGS: -D_GNU_SOURCE
// #cgo linux LDFLAGS: -lpthread -lm -ldl
// #cgo amd64 CFLAGS: -march=haswell
// #cgo amd64 CXXFLAGS: -march=haswell
import "C"
FLAGS
  } > "$PKG/$pkg/$pkg.go"
done

n=0
while IFS=' ' read -r pkg rel; do
  ext="${rel##*.}"
  base="${rel%.*}"
  name="$(tr '/' '_' <<<"$base")"
  suffix=""
  case "$rel" in
    ggml/src/ggml-cpu/arch/x86/*) suffix="_amd64" ;;
    ggml/src/ggml-cpu/arch/arm/*) suffix="_arm64" ;;
  esac
  printf '// Code generated by scripts/vendor.sh; DO NOT EDIT.\n#include "../upstream/%s"\n' "$rel" \
    > "$PKG/$pkg/${name}${suffix}.${ext}"
  n=$((n + 1))
done <<<"$ASSIGN"

{
  printf '// Code generated by scripts/vendor.sh; DO NOT EDIT.\n\n'
  printf '// Package llamacpp pulls in a trimmed copy of llama.cpp (%s, %s) compiled via cgo.\n' "$TAG" "$COMMIT"
  printf '// The sources are split over sibling packages (see scripts/vendor.sh) so that cmd/go builds them in parallel.\n'
  printf '// It is internal to %s and is not meant to be imported directly.\n' "$MODULE"
  printf 'package llamacpp\n\nimport (\n'
  for pkg in $PKGS; do printf '\t_ "%s/internal/llamacpp/%s"\n' "$MODULE" "$pkg"; done
  printf ')\n'
} > "$PKG/llamacpp.go"

# --- Metal backend: opt-in with `go build -tags metal` (darwin only) -------------------------
# One package, internal/llamacpp/metal, with every file constrained to `darwin && metal` so the
# default build never sees it. The kernels are embedded the way llama.cpp's CMake does it
# (GGML_METAL_EMBED_LIBRARY): per kernel kind, the shared headers and the kernel source are
# concatenated, the includes removed, ggml-common.h and ggml-metal-impl.h inlined, and the result is
# included into the binary between _ggml_metallib_<kind>_start and _end symbols. The device code
# compiles that source with newLibraryWithSource at run time, so there is no .metallib to ship.
METAL="$PKG/metal"
MSRC="$UP/ggml/src/ggml-metal"
METAL_TAG='//go:build darwin && metal'
METAL_SOURCES=" ggml-metal.cpp ggml-metal-device.m ggml-metal-device.cpp ggml-metal-common.cpp ggml-metal-context.m ggml-metal-fusion.cpp ggml-metal-ops.cpp ggml-metal-tuning.cpp "
mkdir -p "$METAL/embed"

for f in "$MSRC"/*.cpp "$MSRC"/*.m; do
  case "$METAL_SOURCES" in *" ${f##*/} "*) ;; *) echo "vendor.sh: unlisted Metal source ${f##*/}: add it to METAL_SOURCES" >&2; exit 1 ;; esac
done
for name in $METAL_SOURCES; do
  stem="${name%.*}"; ext="${name##*.}"
  printf '%s\n// Code generated by scripts/vendor.sh; DO NOT EDIT.\n#include "../upstream/ggml/src/ggml-metal/%s"\n' "$METAL_TAG" "$name" \
    > "$METAL/$(tr - _ <<<"$stem")_${ext}.${ext}"
done

nkernels=0
for src in "$MSRC"/kernels/*.metal; do
  kind="$(basename "$src" .metal)"
  case "$kind" in fa_common|fa_vec_common) continue ;; esac # shared headers, inlined where included
  headers=("$MSRC/kernels/common.h")
  grep -q '#include "dequantize.h"' "$src" && headers+=("$MSRC/kernels/dequantize.h")
  grep -q '#include "quantize.h"' "$src" && headers+=("$MSRC/kernels/quantize.h")
  grep -q '#include "fa_common.metal"' "$src" && headers+=("$MSRC/kernels/fa_common.metal")
  grep -q '#include "fa_vec_common.metal"' "$src" && headers+=("$MSRC/kernels/fa_vec_common.metal")
  cat "${headers[@]}" "$src" | awk -v common="$MSRC/../ggml-common.h" -v impl="$MSRC/ggml-metal-impl.h" '
    index($0, "#include \"common.h\"") || index($0, "#include \"dequantize.h\"") || index($0, "#include \"quantize.h\"") ||
    index($0, "#include \"fa_common.metal\"") || index($0, "#include \"fa_vec_common.metal\"") || index($0, "#pragma once") { next }
    /__embed_ggml-common.h__/ { while ((getline l < common) > 0) print l; close(common); next }
    index($0, "#include \"ggml-metal-impl.h\"") { while ((getline l < impl) > 0) print l; close(impl); next }
    { print }' > "$METAL/embed/ggml-metal-embed-$kind.metal"
  {
    printf '%s\n// Code generated by scripts/vendor.sh; DO NOT EDIT.\n' "$METAL_TAG"
    printf '.section __DATA,__ggml_metallib\n'
    printf '.globl _ggml_metallib_%s_start\n_ggml_metallib_%s_start:\n' "$kind" "$kind"
    printf '.incbin "embed/ggml-metal-embed-%s.metal"\n' "$kind"
    printf '.globl _ggml_metallib_%s_end\n_ggml_metallib_%s_end:\n' "$kind" "$kind"
  } > "$METAL/embed_${kind}_darwin.S"
  nkernels=$((nkernels + 1))
done

{
  printf '%s\n\n// Code generated by scripts/vendor.sh; DO NOT EDIT.\n\n' "$METAL_TAG"
  printf '// Package metal is the Metal GPU backend of the vendored llama.cpp (%s, %s). It is only built with\n' "$TAG" "$COMMIT"
  printf '// `go build -tags metal` on macOS; the root package imports it under that tag.\n'
  printf 'package metal\n\n'
  cat <<'FLAGS'
// #cgo CFLAGS: -std=c11
// #cgo CXXFLAGS: -std=c++17
// #cgo CPPFLAGS: -I${SRCDIR} -I${SRCDIR}/../upstream/include -I${SRCDIR}/../upstream/ggml/include -I${SRCDIR}/../upstream/ggml/src -I${SRCDIR}/../upstream/ggml/src/ggml-metal -I${SRCDIR}/../upstream/src
// #cgo CPPFLAGS: -DGGML_USE_CPU -DGGML_USE_METAL -DGGML_METAL_EMBED_LIBRARY=1 -DGGML_SCHED_MAX_COPIES=4 -D_XOPEN_SOURCE=600 -D_DARWIN_C_SOURCE -DNDEBUG
// #cgo CPPFLAGS: -DGGML_USE_ACCELERATE -DACCELERATE_NEW_LAPACK -DACCELERATE_LAPACK_ILP64
// #cgo LDFLAGS: -framework Metal -framework MetalKit -framework Foundation
import "C"
FLAGS
} > "$METAL/metal.go"

echo "vendored llama.cpp $TAG ($COMMIT): $n sources in $(wc -w <<<"$PKGS" | tr -d ' ') packages + metal ($nkernels kernels) -> ${PKG#$ROOT/}"
