#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="$ROOT_DIR/models/llada-moe-td-gguf"
QUANT="${1:-IQ4_XS}"
REPO="mradermacher/LLaDA-MoE-7B-A1B-Instruct-TD-GGUF"
BASE_URL="https://huggingface.co/$REPO/resolve/main"

case "$QUANT" in
  IQ4_XS)
    FILE="LLaDA-MoE-7B-A1B-Instruct-TD.IQ4_XS.gguf"
    EXPECTED_BYTES="4057354432"
    EXPECTED_SHA256="0dc26805a5f54a40aee2c7dbfa06e27d83d1522aa602180af2a5d5162b5ab408"
    ;;
  Q3_K_M)
    FILE="LLaDA-MoE-7B-A1B-Instruct-TD.Q3_K_M.gguf"
    EXPECTED_BYTES="3622006976"
    EXPECTED_SHA256="a7a4125bafbe6827f8df8aea94cb9c36771ae4f099120ebf55609d321eb87a59"
    ;;
  *)
    echo "Unsupported quant: $QUANT" >&2
    echo "Supported: IQ4_XS, Q3_K_M" >&2
    exit 2
    ;;
esac

mkdir -p "$MODEL_DIR"

OUT="$MODEL_DIR/$FILE"
PART="$OUT.part"
URL="$BASE_URL/$FILE"

if [[ -f "$OUT" ]]; then
  actual_bytes="$(wc -c < "$OUT" | tr -d ' ')"
  actual_sha="$(shasum -a 256 "$OUT" | awk '{print $1}')"
  if [[ "$actual_bytes" == "$EXPECTED_BYTES" && "$actual_sha" == "$EXPECTED_SHA256" ]]; then
    echo "Model already present: $OUT"
    exit 0
  fi
  echo "Existing model failed verification: $OUT" >&2
  echo "bytes=$actual_bytes sha256=$actual_sha" >&2
  exit 1
fi

curl -L --retry 5 --retry-delay 5 --continue-at - --output "$PART" "$URL"

actual_bytes="$(wc -c < "$PART" | tr -d ' ')"
actual_sha="$(shasum -a 256 "$PART" | awk '{print $1}')"

if [[ "$actual_bytes" != "$EXPECTED_BYTES" ]]; then
  echo "Partial model has unexpected size: $actual_bytes; expected $EXPECTED_BYTES" >&2
  exit 1
fi

if [[ "$actual_sha" != "$EXPECTED_SHA256" ]]; then
  echo "Partial model has unexpected sha256: $actual_sha; expected $EXPECTED_SHA256" >&2
  exit 1
fi

mv "$PART" "$OUT"
echo "Downloaded: $OUT"
