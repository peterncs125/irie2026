#!/usr/bin/env bash
# Build llama.cpp's server (tag b13019, the version used for the three larger rewriters) with CUDA.
# Needs git, cmake, a C++ compiler and the CUDA toolkit. About 10 to 20 minutes.
#   bash task1_final/build_llama.sh [install_dir]        -> <install_dir>/llama-server   (default: ./cache/llama)
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=b13019
DEST="${1:-cache/llama}"
mkdir -p "$DEST"
if [ -x "$DEST/llama-server" ]; then echo "llama-server already built: $DEST/llama-server"; exit 0; fi
SRC="$DEST/src"
[ -d "$SRC" ] || git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$SRC"
cmake -S "$SRC" -B "$SRC/build" -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$SRC/build" --target llama-server -j "$(nproc)"
cp "$SRC/build/bin/llama-server" "$DEST/llama-server"
"$DEST/llama-server" --version
