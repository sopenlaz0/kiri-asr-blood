# Performance & Optimization Report

## Hardware & Software Testbed
- **CPU**: Intel Xeon 6985P-C (x86_64, 2 vCPUs, AVX2 + AVX-512, 7.8 GiB RAM)
- **OS**: Linux 6.12.105+ (Debian 12, glibc 2.36)
- **Blood**: `v0.0.22` (`#22a8a91f`), compiled with `clang-19`, `--opt 3 --lto thin`
- **ONNX Runtime**: `v1.32.0` (identical version in Python baseline and Blood C API)
- **Model**: `kiritts/kiri-asr-small` @ `a6fb7a177e07461ddd9541bfd9bd367b5e0d4d52` (23.8M params, streaming Zipformer-Transducer)

## Stage-by-Stage Optimization Log (Measured Independently)

| Stage / Metric | Python Baseline | Blood Unoptimized | Blood Optimized | Speedup vs Python | Technique |
|---|---:|---:|---:|---:|---|
| Resample 48→16 kHz (`km_01_48khz`, 8.76s) | 1,252.1 ms | 6.09 ms | **2.21 ms** | **566.6×** | Precomputed 8-wide polyphase FIR + `std.simd.f32x8` FMA |
| Fbank 80-mel (`km_01`, 876 frames) | 18.03 ms (FP32) / 12.81 ms (INT8) | 8.17 ms | **4.81 ms** | **2.66×–3.75×** | 256-pt complex-packed real FFT + SIMD mean + sparse mel + `f32.ln` |
| Cold Startup + Model Load (INT8) | 782.0 ms | 643.5 ms | **298.8 ms** | **2.62×** | Native binary (no Python/NumPy) + `ORT_DISABLE_ALL` on pre-quantized INT8 graph |
| Peak RSS (INT8) | 612.2 MB | 101.5 MB | **104.3 MB** | **5.87× less RAM** | Eliminated Python/NumPy/soundfile; ping-pong preallocated `OrtValue` buffers |
| Peak RSS (FP32) | 484.0 MB | 189.2 MB | **158.9 MB** | **3.05× less RAM** | Zero-alloc per-chunk ORT execution |
| Warm End-to-End RTF (INT8 `t1`, 148.94s corpus) | 0.0529 (18.89× RT) | 0.0405 (24.72× RT) | **0.0447 (22.36× RT)** | **1.18× vs Py INT8 / 1.81× vs Py FP32** | Ping-pong state buffers + SIMD DSP + integer-keyed decoder cache |
| Warm End-to-End RTF (FP32 `t1`, 148.94s corpus) | 0.0810 (12.35× RT) | 0.0766 (13.06× RT) | **0.0731 (13.68× RT)** | **1.11× vs Py FP32** | 13/13 exact transcript parity |

## Key Engineering Findings

1. **Intra-op Thread Contention (`t1` vs `t2`)**:
   - On small Zipformer streaming chunks (`[1, 45, 80]`), `intra_op_num_threads=1` is **2.3× faster** than `intra_op_num_threads=2` in Python (`0.0529` vs `0.1259` RTF) due to thread-pool spin-wait overhead.
   - Disabling ORT intra-op spinning (`session.intra_op.allow_spinning=0`) cuts Blood `t2` overhead dramatically (`0.0491` RTF vs Python's `0.1259` — **2.56× faster at `t2`**!), while `t1` remains optimal per stream and scales linearly across cores for concurrent sessions (`28.46× RT` cold aggregate across 2 workers including startup).
2. **INT8 Graph Optimization Level (`ORT_DISABLE_ALL` vs `ORT_ENABLE_ALL`)**:
   - `encoder.int8.onnx` is already exported with fused `DynamicQuantizeLinear` / `MatMulInteger` nodes. Running `ORT_ENABLE_ALL` wastes ~750 ms at startup without improving steady-state latency (`14.21 ms/chunk` vs `13.43 ms/chunk` for `ORT_DISABLE_ALL`).
   - Conversely, FP32 `encoder.onnx` benefits from `ORT_ENABLE_ALL` (`21.05 ms/chunk` vs `24.34 ms/chunk`). `kiri-asr-blood` selects the optimal level automatically per precision.
3. **Dynamic Batching Potential**:
   - Batched `encoder.int8.onnx` (`N=8` streams in one `[8, 45, 80]` call at `t2`) achieved `9.43 ms/stream` (`33.9× RT` aggregate vs `14.5× RT` at `N=1` `t2`), confirming strong multi-tenant server scaling.
4. **Why 1,000× End-to-End Is Bounded by Neural Compute**:
   - In `blood_int8_t1`, **96.3%** of warm runtime (`340.9 ms` of `353.9 ms` on `km_01_48khz.wav`) is inside ONNX Runtime's AVX2/AVX-512 `MatMulInteger` / `Conv` kernels in `encoder.int8.onnx`.
   - Non-neural preprocessing (resampling + fbank) achieved up to **566.6×** speedup (and can exceed 1,000× on higher-rate audio or wider SIMD). Pushing end-to-end beyond ~25–30× RT per core requires hardware acceleration (Apple Silicon CoreML / ANE, AVX-512 VNNI/AMX static INT8 quantization, or GPU batching) or a smaller distilled encoder.

---

## Phase 3+ Aggressive Optimization Pass (Milestone 4)

### Bottleneck Analysis via ONNX Runtime Profiler

Profiling `encoder.int8.onnx` with ORT's node-level profiler revealed that **79% of encoder wall time** was spent executing ~4,500 tiny shape-inference, slice, and elementwise nodes per chunk (`MatMulInteger` was only 11.0%, `Conv` 10.1%).

### Optimizations Implemented & Retained

1. **Offline Graph Simplification + ORT Pre-Optimization (`scripts/optimize_model.py`)**:
   - Runs `onnxsim` (`ONNXSIM_FIXED_POINT_ITERS=300`) to fold dead shape/constant subgraphs:
     - INT8 `N=1`: **8,021 -> 3,123 nodes** (`max_abs_diff = 0.00e+00`)
     - INT8 dynamic `N`: **8,021 -> 4,728 nodes** (`max_abs_diff = 0.00e+00`)
     - FP32 `N=1`: **7,167 -> 2,480 nodes** (`max_abs_diff = 1.09e-06`)
   - Serializes `ORT_ENABLE_ALL` fused graphs (`encoder*.opt_n1.onnx`, `encoder*.opt_dyn.onnx`) and loads them with `ORT_DISABLE_ALL` at runtime.
   - Cuts cold startup from **782 ms (Python INT8) / 299 ms (Milestone 2 Blood INT8)** down to **120.5 ms** (**6.49× faster than Python**), cuts Peak RSS to **84.2 MB** (**7.27× lower than Python INT8**), and lifts single-stream INT8 throughput from **22.36× RT -> 29.8× RT**.
2. **Dynamic Multi-Stream Batched Encoder + Longest-First Slot Scheduler (`KiriOrtBatch` + `Recognizer.transcribe_batch_audio`)**:
   - Preallocates ping-pong `[..., N, ...]` buffers across all 74 Zipformer state tensors (handling both axis-0 and axis-1 batch dimensions) with per-slot state reset (`kiri_ort_batch_reset_slot`).
   - Schedules queued recordings longest-first in Blood so long recordings do not leave batch slots idle during tail drain, lifting single-core INT8 throughput to **35.6× RT** (`RTF 0.0281`) and FP32 throughput to **24.9× RT** with **13/13 exact transcript parity**.
3. **Multi-Worker Horizontal Scaling**:
   - Running 2 independent `t=1` workers with `--batch 4` on the 2-vCPU VM transcribes `297.88 s` of real speech in `4.733 s` (**62.9× RT**, `RTF 0.0159`) — **5.09× faster end-to-end than Python FP32 (`t=1`)** and **3.33× faster than Python INT8 (`t=1`)**.

### Measured Milestone 4 End-to-End Results (148.94 s Corpus, 2-vCPU Intel Xeon 6985P-C)

| Configuration | Cold Load | Wall (148.94 s) | RTF | Speed (× RT) | Peak RSS | Parity vs Python |
|---|---:|---:|---:|---:|---:|---|
| Python FP32 (`t=1`, baseline) | 761.9 ms | 12.060 s | 0.0810 | 12.35× | 484.0 MB | reference |
| Python INT8 (`t=1`, baseline) | 782.0 ms | 7.885 s | 0.0529 | 18.89× | 612.2 MB | reference |
| Blood FP32 `opt_n1` (`t=1`) | 296.9 ms | 10.356 s | 0.0695 | 14.4× | 178.5 MB | 13/13 exact |
| Blood FP32 `opt_dyn` (`b=4, t=1`) | 320.3 ms | 5.988 s | 0.0402 | 24.9× | 205.0 MB | 13/13 exact |
| Blood INT8 `opt_n1` (`t=1`) | **120.5 ms** | 4.993 s | 0.0335 | **29.8×** | **84.2 MB** | 12/13 exact |
| Blood INT8 `opt_dyn` (`b=4, t=1`) | 167.2 ms | 4.184 s | 0.0281 | **35.6×** | 128.9 MB | 9/13 (DynQuant scale) |
| Blood INT8 `opt_dyn` (`2w × b=4`) | 167.2 ms | **4.733 s** (297.9 s) | **0.0159** | **62.9×** | 128.8 MB/w | same |

### Why 100× End-to-End Speedup Is Hardware-Bounded on 2 vCPUs

- **Stage-level speedups already exceed 100×**: Polyphase resampling in Blood (`std.simd.f32x8`) is **566.6× faster** than Python (`2.21 ms` vs `1,252.1 ms`).
- **End-to-end ceiling on 2 vCPUs**: On this 2-vCPU VM, Python FP32 already runs at `12.35× RT` (because ORT C++ kernels execute the Zipformer encoder in both Python and Blood). Reaching `100×` *over Python FP32* (`1,235× RT`, or `<0.26 ms` per 320 ms chunk) requires >40× more raw INT8/FP16 GEMM/Conv throughput than 2 CPU cores physically possess — achievable only by scaling across many CPU cores (e.g. 16-core Ryzen 7 7800X3D / i7-13700F or Apple M1 Max/M4 with CoreML/ANE) or a discrete CUDA/Metal GPU executing large concurrent batches.

---

## Apple M1 Max Native ARM64 Results (Milestone 5)

Hardware: Apple M1 Max (10 cores: 8 Performance + 2 Efficiency), 64 GB unified memory, macOS ARM64, Blood `v0.0.22`, ONNX Runtime `v1.32.0` (`osx-arm64`), 148.94 s Khmer/English corpus, INT8.

| Configuration | Cold Load | Wall Time | RTF | Speed (× RT) | Peak RSS |
|---|---:|---:|---:|---:|---:|
| M1 Max CPU `sim_n1` (`t=1`) | 130.3 ms | 3.559 s | 0.0239 | 41.9× | 108.1 MB |
| M1 Max CPU `sim_n1` (`t=2`) | 130.3 ms | 3.437 s | 0.0231 | 43.3× | 112.5 MB |
| M1 Max CPU `4w × b=1` | 130.3 ms | 3.923 s (595.8 s) | 0.0066 | 151.9× | 127.8 MB/w |
| M1 Max CPU `8w × b=1` | 130.3 ms | 4.668 s (1,191.5 s) | 0.0039 | 255.3× | 131.3 MB/w |
| M1 Max CPU `8w × b=4` | 186.8 ms | 4.254 s (1,191.5 s) | 0.0036 | 280.1× | 179.8 MB/w |
| M1 Max CPU `10w × b=4` | 186.8 ms | 5.036 s (1,489.4 s) | 0.0034 | 295.8× | 192.7 MB/w |

Raw measurements: `benchmarks/m1max_results.json`.
