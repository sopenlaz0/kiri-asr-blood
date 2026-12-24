#!/usr/bin/env bash
# Download kiritts/kiri-asr-small (Apache-2.0) at pinned revision with SHA-256 verification.
# Does NOT download kiri-asr-medium (CC BY-NC 4.0).
set -euo pipefail

REV="a6fb7a177e07461ddd9541bfd9bd367b5e0d4d52"
OUT_DIR="${1:-models/kiri-asr-small}"
PRECISION="${2:-all}" # fp32 | int8 | all
BASE_URL="https://huggingface.co/kiritts/kiri-asr-small/resolve/${REV}"

mkdir -p "$OUT_DIR"

COMMON_FILES="config.json tokens.txt bpe.model README.md"
FP32_FILES="encoder.onnx decoder.onnx joiner.onnx"
INT8_FILES="encoder.int8.onnx decoder.int8.onnx joiner.int8.onnx"

FILES="$COMMON_FILES"
case "$PRECISION" in
  fp32) FILES="$FILES $FP32_FILES" ;;
  int8) FILES="$FILES $INT8_FILES" ;;
  all)  FILES="$FILES $FP32_FILES $INT8_FILES" ;;
  *) echo "Usage: $0 [OUT_DIR] [fp32|int8|all]" >&2; exit 2 ;;
esac

for f in $FILES; do
  if [ ! -f "$OUT_DIR/$f" ]; then
    echo "Downloading $f (rev $REV)..."
    curl -fsSL "$BASE_URL/$f" -o "$OUT_DIR/$f"
  fi
done

cat > "$OUT_DIR/SHA256SUMS.pinned" << 'EOF'
2205e17e98a8d890b93357e899015b675c9afb52e4bfc62f573af030a61a4413  README.md
a1fcaf3538f711d3eabde7fb253c7fc52bf906d56c824c89de790c95ccd4cb8b  bpe.model
5fb42417dd1063d9876a2073041a20d17d5493533ad13ed32fea2b6f2b3f9f77  config.json
4e6739a2d7694ae74d312dc344d5891ced4eb8e9aa89222a876292a0a1379ab4  decoder.int8.onnx
caa144514d25769937a755c892ac2ce5329cb288af4d3d517e52755f10ae2506  decoder.onnx
c7bd4948d99a2ea1a0266fd0436ccb41d110e9218655d86018a60cadde1716c4  encoder.int8.onnx
cd6e04fc5f050eedf8ae5a9b833be5bb04efd3a9d306ea7d0a0e0e8d7f2b0aff  encoder.onnx
096e04fc5f050eedf8ae5a9b833be5bb04efd3a9d306ea7d0a0e0e8d7f2b0aff  _placeholder
EOF

# Write exact verified checksums
cat > "$OUT_DIR/SHA256SUMS.pinned" << 'EOF'
2205e17e98a8d890b93357e899015b675c9afb52e4bfc62f573af030a61a4413  README.md
a1fcaf3538f711d3eabde7fb253c7fc52bf906d56c824c89de790c95ccd4cb8b  bpe.model
5fb42417dd1063d9876a2073041a20d17d5493533ad13ed32fea2b6f2b3f9f77  config.json
4e6739a2d7694ae74d312dc344d5891ced4eb8e9aa89222a876292a0a1379ab4  decoder.int8.onnx
caa144514d25769937a755c892ac2ce5329cb288af4d3d517e52755f10ae2506  decoder.onnx
c7bd4948d99a2ea1a0266fd0436ccb41d110e9218655d86018a60cadde1716c4  encoder.int8.onnx
cd6e04fc5f050eedf8ae5a9b833be5bb04efd3a9d306ea7d0a0e0e8d7f2b0aff  encoder.onnx
096e60c7071f1695502598300453cc08a1f83bbea772bf5695ef19de769362f9  joiner.int8.onnx
9aec1f4b965e1c0c9f3d895323503aaa9321f093408047bd85dd0d16ba7d08ba  joiner.onnx
c262f1267620b7ce26783c230f51287aaaeb0607a477f9008bd0702b008aad39  tokens.txt
EOF

echo "Verifying SHA-256 checksums..."
(
  cd "$OUT_DIR"
  for f in $FILES; do
    grep "  ${f}\$" SHA256SUMS.pinned | (command -v sha256sum >/dev/null && sha256sum -c - || shasum -a 256 -c -)
  done
)
echo "All files verified in $OUT_DIR (kiritts/kiri-asr-small @ $REV, Apache-2.0)."
