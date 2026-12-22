#!/usr/bin/env bash
# Download the official Microsoft ONNX Runtime CPU build (Linux x64) into a local directory.
#
# The official build uses runtime CPU feature dispatch and works on older x86-64 CPUs
# without AVX/AVX2, unlike the statically linked pyke prebuilt that `ort`'s
# `download-binaries` feature uses.
set -euo pipefail

VERSION="${ORT_VERSION:-1.31.0}"
SHA256="${ORT_SHA256:-cc5c72baf5ae5c8238a6841f0897227be2d02826b9cf98eaf02fdefaeeb03a57}"
DEST="${1:-.onnxruntime}"
ARCHIVE="onnxruntime-linux-x64-${VERSION}.tgz"
URL="https://github.com/microsoft/onnxruntime/releases/download/v${VERSION}/${ARCHIVE}"
LIB="${DEST}/lib/libonnxruntime.so.${VERSION}"

if [[ -f "${LIB}" ]]; then
    echo "ONNX Runtime already present: ${LIB}"
    exit 0
fi

mkdir -p "${DEST}"
TMP="$(mktemp "${TMPDIR:-/tmp}/ort.XXXXXX.tgz")"
trap 'rm -f "${TMP}"' EXIT

echo "Downloading ${URL}"
curl -fsSL --retry 3 -o "${TMP}" "${URL}"
echo "${SHA256}  ${TMP}" | sha256sum -c -
tar -xzf "${TMP}" -C "${DEST}" --strip-components=1
echo "ONNX Runtime ${VERSION} installed to ${DEST}"
echo "ORT_DYLIB_PATH=${DEST}/lib/libonnxruntime.so.${VERSION}"
