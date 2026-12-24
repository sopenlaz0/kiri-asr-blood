# kiri-asr-blood

Native, offline Khmer & English streaming speech recognition engine written in **Blood (`v0.0.22`)** with **ONNX Runtime (`v1.32.0`)** C API integration.

- **Zero Python** in the production inference path (436 KB native binary).
- **Apache-2.0 licensed** default model (`kiritts/kiri-asr-small` @ `a6fb7a177e07461ddd9541bfd9bd367b5e0d4d52`). Does **not** bundle `kiri-asr-medium` (CC BY-NC 4.0).
- **13/13 exact transcript parity** with reference Python FP32 (`5.63%` Khmer CER on FLEURS test subset; `5.45%` Khmer CER in INT8).
- **5.87× lower Peak RSS** (104.3 MB vs 612.2 MB in INT8), **2.62× faster cold startup** (298.8 ms vs 782.0 ms), **566.6× faster 48→16 kHz resampling** (`std.simd.f32x8` polyphase FIR), and **22.36× real-time** single-core INT8 throughput (`RTF = 0.0447`).

## Quick Start

### 1. Prerequisites
- **Blood `v0.0.22`** (`toolchain: "0.0.22"` pinned in `package.blood`)
- **Clang 16+** (`clang-19` on Debian/Ubuntu, Xcode CLT 16.3+ on macOS Apple Silicon)

### 2. Setup ONNX Runtime & Model
```bash
# Install pinned ONNX Runtime v1.32.0 C library
bash scripts/setup_ort.sh 1.32.0

# Download pinned kiritts/kiri-asr-small (Apache-2.0) with SHA-256 verification
bash scripts/download_model.sh models/kiri-asr-small all
```

### 3. Build & Test
```bash
export BLOOD_CC=clang-19 # or clang on macOS
blood check --all-errors
blood test
blood build main --opt 3 --lto thin -o kiri-asr
```

### 4. CLI Usage
```bash
# Transcribe a WAV file (16 kHz or any sample rate; auto-resampled)
./kiri-asr transcribe input.wav --model models/kiri-asr-small --precision int8

# JSON output with stage profiling
./kiri-asr transcribe input.wav --json --profile --model models/kiri-asr-small

# Live streaming from stdin (raw 16-bit signed LE mono PCM)
tail -c +45 input.wav | ./kiri-asr stream --stdin --sample-rate 16000 --model models/kiri-asr-small --precision int8

# Benchmark a directory of WAV fixtures
./kiri-asr benchmark ./fixtures/bench --model models/kiri-asr-small --precision int8 --threads 1 --trials 3 --json
```

Environment variables:
- `KIRI_ASR_MODEL_DIR`: default model directory (default: `../models/kiri-asr-small`)
- `KIRI_ORT_LIB`: explicit path to `libonnxruntime.so` / `libonnxruntime.dylib` (auto-discovered from `third_party/onnxruntime/lib/` by default via `dlopen`)

## Benchmark Summary (Linux x86_64, Intel Xeon 6985P-C, 2 vCPU, ORT 1.32.0)

Evaluated on 13 real FLEURS `km_kh` / `en_us` + mixed/48 kHz/long fixtures (148.94 s total audio, greedy search, `threads=1`):

| Engine & Precision | Cold Start + Load | Warm RTF | Speed (× RT) | Peak RSS | Khmer CER | Parity vs Python |
|---|---:|---:|---:|---:|---:|---:|
| Python FP32 (`t1`) | 761.9 ms | 0.0810 | 12.35× | 484.0 MB | 5.63% | baseline |
| Python INT8 (`t1`) | 782.0 ms | 0.0529 | 18.89× | 612.2 MB | 5.45% | baseline |
| **Blood FP32 (`t1`)** | 666.6 ms | **0.0731** | **13.68×** | **158.9 MB** | **5.63%** | **13/13 exact** |
| **Blood INT8 (`t1`)** | **298.8 ms** | **0.0447** | **22.36×** | **104.3 MB** | **5.45%** | 10/13 exact* |

\*All Khmer CER values match identically (`5.45%` vs `5.45%`); the 3 minor INT8 text diffs arise from `ORT_DISABLE_ALL` vs `ORT_ENABLE_ALL` dynamic-quantization rounding on English/48 kHz clips.

Stage-level speedups on `km_01_48khz.wav` (8.76 s @ 48 kHz):
- **Resampling (48→16 kHz)**: `1,252.1 ms` (Python) → `2.21 ms` (Blood `std.simd.f32x8` polyphase FIR) = **566.6× faster**.
- **Log-Mel Fbank (876 frames)**: `18.03 ms` (Python FP32) / `12.81 ms` (Python INT8) → `4.81 ms` (Blood 256-pt real FFT) = **2.66×–3.75× faster**.

## Documentation
- [Architecture](docs/architecture.md)
- [Performance & Profiling](docs/performance.md)
- [Blood v0.0.22 Compiler & FFI Notes](docs/compiler-notes.md)
- [Third-Party Notices & License Audit](THIRD_PARTY_NOTICES.md)

## License
Apache License 2.0. See `LICENSE` and `THIRD_PARTY_NOTICES.md`.
