#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QUANT="${1:-${QUANT:-IQ4_XS}}"
DEVICE="${DEVICE:-00008150-0014085C2133401C}"
BUNDLE_ID="${BUNDLE_ID:-lab.lube8163.DiffusionProbe}"
DESTINATION="${DESTINATION:-Documents}"
MODEL_DIR="${ROOT_DIR}/models/llada-moe-td-gguf"
MODEL_FILE="LLaDA-MoE-7B-A1B-Instruct-TD.${QUANT}.gguf"
MODEL_PATH="${MODEL_DIR}/${MODEL_FILE}"
STAGE_DIR="${TMPDIR:-/tmp}/llada-gguf-stage-${QUANT}"

if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "Missing ${MODEL_PATH}. Run scripts/download_llada_moe_td_gguf.sh ${QUANT} first." >&2
  exit 1
fi

rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}"
ln "${MODEL_PATH}" "${STAGE_DIR}/${MODEL_FILE}" 2>/dev/null || cp -p "${MODEL_PATH}" "${STAGE_DIR}/${MODEL_FILE}"

xcrun devicectl --timeout 1800 device copy to \
  --device "${DEVICE}" \
  --source "${STAGE_DIR}" \
  --destination "${DESTINATION}" \
  --domain-type appDataContainer \
  --domain-identifier "${BUNDLE_ID}"

xcrun devicectl device info files \
  --device "${DEVICE}" \
  --domain-type appDataContainer \
  --domain-identifier "${BUNDLE_ID}" \
  --subdirectory "${DESTINATION}" \
  --no-recurse \
  --columns '*'
