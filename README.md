# kiri-asr-blood

Native, offline Khmer & English streaming speech recognition engine written in **Blood (`v0.0.22`)** with **ONNX Runtime (`v1.32.0`)** C API, native **Apple Metal `MPSGraph`**, and **NVIDIA TensorRT / CUDA** GPU acceleration.

- **Zero Python** in the production inference path (~507 KB native binary).
- **Apache-2.0 licensed** default model (`kiritts/kiri-asr-small` @ `a6fb7a177e07461ddd9541bfd9bd367b5e0d4d52`). Explicitly excludes `kiri-asr-medium` (CC BY-NC 4.0).
- **13/13 exact transcript parity** with reference Python FP32 (`5.63%` Khmer CER on FLEURS test subset) across CPU FP32, CUDA FP32, TensorRT FP16, and TensorRT FP16 + CUDA Graphs.
- **Same-CPU gains vs upstream Python (`2-vCPU Xeon`)**: **6.49× faster cold start** (`120.5 ms` vs `782.0 ms`), **7.27× lower Peak RSS** (`84.2 MB` vs `612.2 MB`), **566.6× faster 48→16 kHz resampling**, and up to **62.9× RT** (`5.09×` faster than Python FP32).
- **GPU throughput**:
  - **Apple M1 Max (native Metal `MPSGraph` FP16)**: **988.8× RT** single-process end-to-end (`B=88`, `4.52 s` for `74.5 min` audio, **1,001–1,010× RT** encoder stage, `3.5 ms` visible fbank, **130/130 exact parity** vs CPU FP32; **983.4× RT** at `B=80` on `20×` and **985.9× RT** on `40×`).
  - **NVIDIA RTX 4070 (WSL2, TensorRT FP16 + GPU `IoBinding` + fixed-bank CUDA Graphs)**: **145.9× RT** single-stream (`B=1`), **2,529.1× RT** single-process (`B=128`), and **3,296.1× RT** peak (`P=4, B=128`, 100% peak GPU utilization — **267× faster** than single-core Python FP32 with **13/13 exact parity**).

## Quick Start

### 1. Prerequisites
- **Blood `v0.0.22`** (`toolchain: "0.0.22"` pinned in `package.blood`)
- **Clang 16+** (`clang-19` or `clang` on Linux; Xcode CLT 16.3+ on macOS Apple Silicon)
- *(Optional, Linux CPU/GPU)* `libopenblas0` for accelerated native speculative RNN-T greedy decoding (`OPENBLAS_NUM_THREADS=1`)
- *(Optional, NVIDIA GPU)* ONNX Runtime GPU `v1.32.0` (`onnxruntime-linux-x64-gpu_cuda12-1.32.0.tgz`) + CUDA 12 / cuDNN 9 / TensorRT 10 runtime libraries

### 2. Setup ONNX Runtime & Model
```bash
# Install pinned ONNX Runtime v1.32.0 C library (CPU; for NVIDIA GPU use the cuda12 GPU archive)
bash scripts/setup_ort.sh 1.32.0

# Download pinned kiritts/kiri-asr-small (Apache-2.0) with SHA-256 verification
bash scripts/download_model.sh models/kiri-asr-small all
```

### 3. Build & Test
```bash
export BLOOD_CC=clang-19 # or clang on macOS / Ubuntu 26.04
blood check --all-errors
blood test
blood build main --opt 3 --lto thin -o kiri-asr
```

*(Optional — Apple Silicon native Metal GPU)* Compile `libkiri_mps.dylib` and export `.mpsg` FP16 encoder graphs:
```bash
clang -O3 -shared -fPIC -fobjc-arc -framework Foundation -framework Metal \
  -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph \
  csrc/mps_encoder.m -o libkiri_mps.dylib
python3 scripts/export_mpsg.py models/kiri-asr-small
```

### 4. CLI Usage
```bash
# Transcribe one or more WAV files (auto-resampled to 16 kHz)
./kiri-asr transcribe input.wav --model models/kiri-asr-small --precision int8

# JSON output with per-stage profiling
./kiri-asr transcribe input.wav --json --profile --model models/kiri-asr-small

# Multi-core CPU batch transcription / single-file silence-split parallelism
./kiri-asr transcribe *.wav --model models/kiri-asr-small --precision int8 --workers auto --batch 4

# Live streaming from stdin (raw 16-bit signed LE mono PCM)
tail -c +45 input.wav | ./kiri-asr stream --stdin --sample-rate 16000 --model models/kiri-asr-small --precision int8

# Benchmark on Apple Silicon Metal GPU (overlapped GPU encode + AMX decode)
./kiri-asr benchmark ./fixtures/bench --model models/kiri-asr-small --precision int8 --provider metal --batch 32 --trials 3

# Benchmark on NVIDIA GPU with TensorRT FP16 + GPU IoBinding + Fixed-Bank CUDA Graphs
KIRI_TRT_CUDA_GRAPH=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ./kiri-asr benchmark ./fixtures/bench --model models/kiri-asr-small --precision fp32 --provider tensorrt --batch 128 --trials 3
```

### Environment Variables
- `KIRI_ASR_MODEL_DIR`: default model directory (default: `../models/kiri-asr-small`)
- `KIRI_ORT_LIB`: explicit path to `libonnxruntime.so` / `libonnxruntime.dylib` (auto-discovered from `third_party/onnxruntime/lib/` via `dlopen`)
- `KIRI_MPS_LIB`: explicit path to `libkiri_mps.dylib` on macOS Apple Silicon
- `KIRI_TRT_CUDA_GRAPH=1`: enable TensorRT CUDA Graph capture with fixed-bank device-to-device state copy (`--provider tensorrt`)
- `KIRI_TRT_CACHE_DIR`: TensorRT engine & timing cache directory (default: `/tmp/kiri_trt_cache`)
- `KIRI_TRT_OPT_LEVEL`: TensorRT builder optimization level (`0`–`5`, default: `3`)
- `KIRI_ENC_PATH`: override encoder ONNX path for custom/quantized graphs
- `OPENBLAS_NUM_THREADS=1`: recommended on Linux when using parallel native greedy decoding

## Benchmark Summary

### 1. Same-Hardware Comparison vs Upstream Python (`mrrtmob/kiri-asr`)
Evaluated on **Linux x86_64 (Intel Xeon 6985P-C, 2 vCPU, ORT 1.32.0)** across 13 real FLEURS `km_kh` / `en_us` + mixed/48 kHz/long clips (`148.94 s` audio, greedy search):

| Engine & Config | Cold Start + Load | Warm RTF | Speed (× RT) | Peak RSS | Khmer CER | Parity vs Python FP32 |
|---|---:|---:|---:|---:|---:|---:|
| Python FP32 (`t1`, upstream) | 761.9 ms | 0.0810 | 12.35× | 484.0 MB | 5.63% | baseline |
| Python INT8 (`t1`, upstream) | 782.0 ms | 0.0529 | 18.89× | 612.2 MB | 5.45% | baseline |
| Blood FP32 (`opt_n1`, `t1`) | 296.9 ms | 0.0695 | 14.40× | 178.5 MB | 5.63% | **13/13 exact** |
| Blood FP32 (`opt_dyn`, `b=4`) | 320.3 ms | 0.0402 | 24.90× | 205.0 MB | 5.63% | **13/13 exact** |
| **Blood INT8 (`opt_n1`, `t1`)** | **120.5 ms** | **0.0335** | **29.80×** | **84.2 MB** | **5.45%** | 12/13 vs Py INT8 |
| **Blood INT8 (`2w × b=4`)** | 167.2 ms | **0.0159** | **62.90×** | 128.8 MB/w | 5.45% | — |

Stage-level speedups on `km_01_48khz.wav` (`8.76 s` @ 48 kHz):
- **Resampling (48→16 kHz)**: `1,252.1 ms` (Python) → `2.21 ms` (Blood `std.simd.f32x8` polyphase FIR) = **566.6× faster**.
- **Log-Mel Fbank (876 frames)**: `18.03 ms` (Python FP32) / `12.81 ms` (Python INT8) → `4.81 ms` (Blood 256-pt real FFT) = **2.66×–3.75× faster** (and `< 0.4 ms/file` in multi-core parallel C fbank).

### 2. Apple M1 Max & NVIDIA RTX 4070 Hardware Scaling
Measured across expanded FLEURS corpora (`10×` = 130 files, `20×` = 260 files, warm `--trials 3`, zero CPU fallback warnings):

| Hardware & Backend | Config | Audio | Wall | RTF | Speed (× RT) | Peak RSS / VRAM | Parity vs CPU FP32 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Apple M1 Max** CPU INT8 | 1 proc (`W=10, B=4`) | 1,489.4 s | 6.44 s | 0.0043 | 231.4× RT | 1.18 GB RSS | — |
| **Apple M1 Max** CPU INT8 | 10 procs (`B=4`) | 1,489.4 s | 5.04 s | 0.0034 | 295.8× RT | ~1.93 GB RSS | — |
| **Apple M1 Max** Metal FP16 | 1 proc (`W=2, B=32`, 3-stage) | 1,489.4 s | 1.94 s | 0.0013 | **767.3× RT** | 837 MB RSS | **13/13 exact** |
| **Apple M1 Max** Metal FP16 | 1 proc (`W=1, B=80`, 3-stage) | 2,978.8 s | 3.03 s | 0.0010 | **983.4× RT** | 1.07 GB RSS | **130/130 exact** |
| **Apple M1 Max** Metal FP16 | **1 proc (`W=1, B=88`, 3-stage)** | **4,468.2 s** | **4.52 s** | **0.0010** | **988.8× RT** | **1.36 GB RSS** | **13/13 exact** |
| **Ryzen 7 7800X3D** CPU INT8 (WSL2) | 1 proc (`W=12, B=4`) | 1,732.8 s | 7.27 s | 0.0042 | 238.5× RT | 1.41 GB RSS | — |
| **RTX 4070** TRT FP16 + CUDA Graph | 1 proc (`B=1`, single-stream) | 173.3 s | 1.19 s | 0.0069 | **145.9× RT** | — | 12/13 exact |
| **RTX 4070** TRT FP16 + CUDA Graph | 1 proc (`B=64`, overlapped) | 3,465.6 s | 1.44 s | 0.0004 | **2,415.0× RT** | 1.91 GB / 1.76 GB VRAM | **13/13 exact** |
| **RTX 4070** TRT FP16 + CUDA Graph | 1 proc (`B=128`, overlapped) | 3,465.6 s | 1.37 s | 0.0004 | **2,529.1× RT** | 1.92 GB / 2.03 GB VRAM | **13/13 exact** |
| **RTX 4070** TRT FP16 + CUDA Graph | 2 procs (`B=128`, 99% GPU) | 6,931.2 s | 2.40 s | 0.0003 | **2,882.6× RT** | 3.81 GB / 3.35 GB VRAM | **13/13 exact** |
| **RTX 4070** TRT FP16 + CUDA Graph | **4 procs (`B=128`, 100% GPU)** | **13,862.4 s** | **4.21 s** | **0.0003** | **3,296.1× RT** | **7.62 GB / 5.98 GB VRAM** | **13/13 exact** |

## Documentation & Raw Benchmarks
- [Architecture](docs/architecture.md)
- [Performance & Profiling](docs/performance.md)
- [Apple M1 Max Metal GPU Verification](benchmarks/metal_m1_max_2026-12-25.md)
- [NVIDIA RTX 4070 WSL2 TensorRT + CUDA Graph Benchmarks](benchmarks/rtx4070_wsl_2026-12-25.md)
- [Blood v0.0.22 Compiler & FFI Notes](docs/compiler-notes.md)
- [Third-Party Notices & License Audit](THIRD_PARTY_NOTICES.md)

## License
Apache License 2.0. See `LICENSE` and `THIRD_PARTY_NOTICES.md`.
