#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_BIN="$ROOT_DIR/external/llama.cpp/build/bin"
MODEL_DIR="$ROOT_DIR/models/llada-moe-td-gguf"
QUANT="${1:-IQ4_XS}"

SEQ_LEN="${SEQ_LEN:-64}"
STEPS="${STEPS:-16}"
BLOCK_LENGTH="${BLOCK_LENGTH:-32}"
THREADS="${THREADS:-4}"
PROMPT="${PROMPT:-Explain why the sky is blue in one short paragraph.}"

MODEL="$MODEL_DIR/LLaDA-MoE-7B-A1B-Instruct-TD.$QUANT.gguf"

if [[ ! -x "$LLAMA_BIN/llama-bench" || ! -x "$LLAMA_BIN/llama-diffusion-cli" ]]; then
  echo "llama.cpp tools are missing. Run scripts/setup_llama_cpp.sh first." >&2
  exit 1
fi

if [[ ! -f "$MODEL" ]]; then
  echo "Model is missing: $MODEL" >&2
  echo "Run scripts/download_llada_moe_td_gguf.sh $QUANT first." >&2
  exit 1
fi

echo "== file =="
du -h "$MODEL"
shasum -a 256 "$MODEL" | cut -c1-100

echo "== llama-bench seq=$SEQ_LEN quant=$QUANT =="
/usr/bin/time -l "$LLAMA_BIN/llama-bench" \
  -m "$MODEL" \
  -p "$SEQ_LEN" -n 0 -r 3 \
  -b "$SEQ_LEN" -ub "$SEQ_LEN" \
  -t "$THREADS" -ngl -1 \
  -o json

echo "== llama-diffusion-cli seq=$SEQ_LEN steps=$STEPS block=$BLOCK_LENGTH quant=$QUANT =="
/usr/bin/time -l "$LLAMA_BIN/llama-diffusion-cli" \
  -m "$MODEL" \
  -p "$PROMPT" \
  -c "$SEQ_LEN" -b "$SEQ_LEN" -ub "$SEQ_LEN" \
  -t "$THREADS" -ngl -1 \
  --diffusion-block-length "$BLOCK_LENGTH" \
  --diffusion-steps "$STEPS" \
  --temp 0
