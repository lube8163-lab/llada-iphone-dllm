#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="$ROOT_DIR/external/llama.cpp"
BUILD_DIR="$LLAMA_DIR/build"
JOBS="${JOBS:-4}"
LLAMA_CPP_REF="${LLAMA_CPP_REF:-665892536dfb1b7532161e3182304bd35c33e768}"

mkdir -p "$ROOT_DIR/external"

if [[ ! -d "$LLAMA_DIR/.git" ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi

git -C "$LLAMA_DIR" fetch --depth 1 origin "$LLAMA_CPP_REF"
git -C "$LLAMA_DIR" checkout --detach FETCH_HEAD

cmake -S "$LLAMA_DIR" -B "$BUILD_DIR" \
  -DGGML_METAL=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build "$BUILD_DIR" \
  --target llama-cli llama-diffusion-cli llama-bench \
  -j "$JOBS"

"$BUILD_DIR/bin/llama-cli" --version
"$BUILD_DIR/bin/llama-diffusion-cli" --help >/dev/null
"$BUILD_DIR/bin/llama-bench" --help >/dev/null
