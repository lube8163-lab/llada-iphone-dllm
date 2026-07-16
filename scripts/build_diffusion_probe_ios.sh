#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT="${ROOT_DIR}/ios/DiffusionProbe/DiffusionProbe.xcodeproj"
SCHEME="DiffusionProbe"
CONFIGURATION="${CONFIGURATION:-Release}"
DESTINATION="${DESTINATION:-generic/platform=iOS}"
CODE_SIGNING_ALLOWED="${CODE_SIGNING_ALLOWED:-NO}"

if [[ "${SKIP_LLAMA_BUILD:-0}" != "1" ]]; then
  "${ROOT_DIR}/scripts/build_llada_ios_device_libs.sh"
fi

xcodebuild \
  -project "${PROJECT}" \
  -scheme "${SCHEME}" \
  -configuration "${CONFIGURATION}" \
  -sdk iphoneos \
  -destination "${DESTINATION}" \
  CODE_SIGNING_ALLOWED="${CODE_SIGNING_ALLOWED}" \
  build
