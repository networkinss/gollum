#!/bin/bash
# Build the llama-go C/C++ library (libbinding.a).
#
# Run this once after cloning, or after updating the llama-go submodule.
#
# Prerequisites: gcc, g++, make
#   sudo apt install build-essential
#
# Usage:
#   ./build-llm.sh              # build libbinding.a (CPU)
#   ./build-llm.sh clean        # remove build artifacts
#   ./build-llm.sh openblas     # build with OpenBLAS acceleration
#
# After this script completes, build with:
#   export LIBRARY_PATH=$PWD/third_party/llama-go C_INCLUDE_PATH=$PWD/third_party/llama-go
#   go build -tags llm

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LLAMA_DIR="${SCRIPT_DIR}/third_party/llama-go"

# Gollum pins llama-go to the networkinss fork (github.com/networkinss/llama-go,
# upstream liminalpurple/llama-go, formerly tcpipuk/llama-go). The fork exists
# because upstream rewrote its history and the old pin vanished (2026-12-06);
# its only change is the module path. Static linkage is the default since
# 2026-05-03; older commits link dynamically and the binary won't start (check
# with ldd). third_party/ is gitignored — this script clones it. Moving the pin
# forward may move the Go toolchain requirement too — check llama-go's own
# go.mod at the new pin before bumping LLAMA_PIN, and update go.mod's require
# line to the matching pseudo-version in the same change (see CLAUDE.md,
# "The llama-go pin").
LLAMA_REPO="https://github.com/networkinss/llama-go"
LLAMA_PIN="5ad4540"

if [ ! -d "$LLAMA_DIR" ]; then
  echo "Cloning llama-go @ ${LLAMA_PIN} into ${LLAMA_DIR}..."
  # main only: the pin must be on the fork's main branch (changes reach it by MR).
  git clone --quiet --branch main --single-branch "$LLAMA_REPO" "$LLAMA_DIR" || exit 1
  git -C "$LLAMA_DIR" checkout --quiet "$LLAMA_PIN" || exit 1
  git -C "$LLAMA_DIR" submodule update --init --recursive --quiet || exit 1
fi

actual="$(git -C "$LLAMA_DIR" rev-parse --short=7 HEAD 2>/dev/null || echo unknown)"
if [ "$actual" != "$LLAMA_PIN" ]; then
  echo "WARNING: llama-go checkout is at ${actual}, pin is ${LLAMA_PIN}"
  echo "  git -C ${LLAMA_DIR} checkout ${LLAMA_PIN} && git -C ${LLAMA_DIR} submodule update --init --recursive"
fi

if [ ! -d "${LLAMA_DIR}/llama.cpp" ] || [ -z "$(ls -A "${LLAMA_DIR}/llama.cpp" 2>/dev/null)" ]; then
  echo "llama.cpp submodule not initialized. Fetching..."
  cd "$LLAMA_DIR"
  git submodule update --init --recursive
  cd "$SCRIPT_DIR"
fi

if [ "$1" = "clean" ]; then
  echo "Cleaning build artifacts..."
  cd "$LLAMA_DIR"
  make clean
  echo "Done."
  exit 0
fi

echo "Building libbinding.a in ${LLAMA_DIR}..."

cd "$LLAMA_DIR"

BUILD_TYPE=""
if [ -n "$1" ]; then
  BUILD_TYPE="$1"
  echo "Build type: ${BUILD_TYPE}"
fi

# LLAMA_OPENSSL=OFF: llama.cpp builds cpp-httplib with OpenSSL when libssl-dev
# is installed, but llama-go's cgo LDFLAGS don't link -lssl/-lcrypto, so the
# Go link fails with undefined SSL_* symbols. gollum needs no HTTPS from it.
# The Makefile appends to CMAKE_ARGS from the environment.
CMAKE_ARGS="${CMAKE_ARGS} -DLLAMA_OPENSSL=OFF" BUILD_TYPE="${BUILD_TYPE}" make libbinding.a -j$(nproc)

if [ $? -ne 0 ]; then
  echo ""
  echo "Build failed. Make sure you have the required tools:"
  echo "  sudo apt install build-essential"
  exit 1
fi

echo ""
echo "libbinding.a built successfully."
echo "llama-go's cgo flags carry no -L path, so the Go linker needs LIBRARY_PATH."
echo "You can now build with LLM support:"
echo "  export LIBRARY_PATH=${LLAMA_DIR} C_INCLUDE_PATH=${LLAMA_DIR}"
echo "  go build -tags llm"
