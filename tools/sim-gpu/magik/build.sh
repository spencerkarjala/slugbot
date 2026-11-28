#!/usr/bin/env bash
# Build a private delegate without modifying the system library or source tree.
set -eu -o pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=${1:?usage: build.sh /path/to/liblqr-git-checkout [output-directory]}
out=${2:-"$here/../target/magik-cuda"}
"$here/build-native.sh" "$out"
revision=704a3194a9a0df7aaddbfa40306583b23407a88b  # liblqr v0.4.3
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
git -C "$src" archive "$revision" | tar -x -C "$build"
patch -s -d "$build" -p1 < "$here/liblqr.patch"
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$build"
# Use the normal C implementation for pixel formats, interpolation and transposes.
cc -std=gnu11 -O2 -fPIC -fvisibility=hidden -I. $(pkg-config --cflags glib-2.0) -c lqr/*.c
nvcc -O2 -ccbin "${CUDAHOSTCXX:-g++}" -arch="${CUDAARCH:-native}" --default-stream per-thread --fmad=false -Xcompiler=-fPIC \
    -c "$here/seams.cu" -o seams.o
nvcc -ccbin "${CUDAHOSTCXX:-g++}" -shared -Xlinker=-soname=liblqr-1.so.0 \
    ./*.o $(pkg-config --libs glib-2.0) -o liblqr-1.so.0
install -m 755 liblqr-1.so.0 "$out/"
libtool --quiet --tag=CC --mode=compile cc -std=gnu11 -O2 -fopenmp $(pkg-config --cflags MagickCore) \
    -c "$here/slugmagik.c" -o slugmagik.lo
libtool --quiet --tag=CC --mode=link cc -module -avoid-version -shared -rpath "$out" \
    slugmagik.lo -fopenmp $(pkg-config --libs MagickCore) -L"$out" -Wl,-l:liblqr-1.so.0 -o slugmagik.la
libtool --quiet --tag=CC --mode=install install -c slugmagik.la "$out/"
