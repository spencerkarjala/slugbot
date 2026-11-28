#!/usr/bin/env bash
# Build the direct RGBA interface without installing a system CUDA/IM plugin.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$here/../target/magik-cuda"}
mkdir -p "$out"
stage=$(mktemp -d "$out/.build-XXXXXX")
trap 'rm -rf "$stage"' EXIT

nvcc -O2 -ccbin "${CUDAHOSTCXX:-g++}" -arch="${CUDAARCH:-native}" --default-stream per-thread --fmad=false \
    -Xcompiler=-fPIC -shared "$here/seams.cu" "$here/rgba.cu" "$here/../cuda/resize.cu" \
    -Xlinker=-soname=libsim_magik.so -o "$stage/libsim_magik.so"
if pkg-config --atleast-version=7 MagickWand; then
    cc -std=c11 -O2 -fPIC -shared "$here/still.c" $(pkg-config --cflags --libs MagickWand) \
        -L"$stage" -lsim_magik -Wl,-rpath,'$ORIGIN' -pthread -o "$stage/libsim_magik_images.so"
fi
mv "$stage"/*.so "$out/"
