#!/usr/bin/env bash
# Download pinned ONNX Runtime C API library into third_party/onnxruntime.
set -euo pipefail

ORT_VER="${1:-1.32.0}"
OUT_DIR="third_party/onnxruntime"

if [ -d "$OUT_DIR/include" ] && [ -d "$OUT_DIR/lib" ]; then
  echo "ONNX Runtime already installed at $OUT_DIR"
  exit 0
fi

OS="$(uname -s)"
ARCH="$(uname -m)"
case "$OS-$ARCH" in
  Linux-x86_64)  PKG="onnxruntime-linux-x64-${ORT_VER}" ;;
  Linux-aarch64) PKG="onnxruntime-linux-aarch64-${ORT_VER}" ;;
  Darwin-arm64)  PKG="onnxruntime-osx-arm64-${ORT_VER}" ;;
  *) echo "Unsupported platform: $OS-$ARCH" >&2; exit 1 ;;
esac

mkdir -p third_party
URL="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/${PKG}.tgz"
echo "Downloading $URL..."
curl -fsSL "$URL" -o "third_party/${PKG}.tgz"
tar -xzf "third_party/${PKG}.tgz" -C third_party
mv "third_party/${PKG}" "$OUT_DIR"
rm -f "third_party/${PKG}.tgz"
echo "Installed ONNX Runtime v${ORT_VER} to $OUT_DIR"
