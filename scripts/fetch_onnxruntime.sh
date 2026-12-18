#!/usr/bin/env bash
# Fetch the official Linux x64 ONNX Runtime C++ package into third_party/onnxruntime.
# Override ONNXRUNTIME_VERSION or ONNXRUNTIME_URL if needed.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${ONNXRUNTIME_VERSION:-1.23.2}"
URL="${ONNXRUNTIME_URL:-https://github.com/microsoft/onnxruntime/releases/download/v${VERSION}/onnxruntime-linux-x64-${VERSION}.tgz}"
DEST="${ROOT}/third_party/onnxruntime"

if [[ -f "${DEST}/include/onnxruntime_cxx_api.h" ]]; then
  echo "onnxruntime already present at ${DEST}"
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT
curl -fL --retry 3 -o "${TMP}/onnxruntime.tgz" "${URL}"
tar -xzf "${TMP}/onnxruntime.tgz" -C "${TMP}"
rm -rf "${DEST}"
mkdir -p "${ROOT}/third_party"
mv "${TMP}/onnxruntime-linux-x64-${VERSION}" "${DEST}"
echo "onnxruntime ${VERSION} extracted to ${DEST}"
