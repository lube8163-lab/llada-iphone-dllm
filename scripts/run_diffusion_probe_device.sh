#!/usr/bin/env bash
set -euo pipefail

DEVICE="${DEVICE:-00008150-0014085C2133401C}"
BUNDLE_ID="${BUNDLE_ID:-lab.lube8163.DiffusionProbe}"
MODEL="${MODEL:-IQ4_XS}"
SEQ_LEN="${SEQ_LEN:-64}"
STEPS="${STEPS:-8}"
BLOCK_LENGTH="${BLOCK_LENGTH:-32}"
TEMPERATURE="${TEMPERATURE:-0.0}"
SEED="${SEED:-1234}"
REPEAT="${REPEAT:-1}"
PROMPT="${PROMPT:-Answer in one complete sentence: Can an iPhone run a diffusion language model locally?}"
CHAT_TURNS="${CHAT_TURNS:-}"
TIMEOUT="${TIMEOUT:-600}"

args=(
  xcrun devicectl --timeout "${TIMEOUT}" device process launch
  --device "${DEVICE}" \
  --terminate-existing \
  --console \
  "${BUNDLE_ID}" \
  --autorun \
  --auto-exit \
  "--repeat=${REPEAT}" \
  "--model=${MODEL}" \
  "--seq-len=${SEQ_LEN}" \
  "--steps=${STEPS}" \
  "--block-length=${BLOCK_LENGTH}" \
  "--temperature=${TEMPERATURE}" \
  "--seed=${SEED}" \
  "--prompt=${PROMPT}"
)

if [[ -n "${CHAT_TURNS}" ]]; then
  args+=("--chat-turns=${CHAT_TURNS}")
fi

"${args[@]}"
