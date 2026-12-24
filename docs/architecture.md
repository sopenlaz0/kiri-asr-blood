# Architecture

`kiri-asr-blood` is a native streaming Zipformer-Transducer ASR engine written in Blood (`v0.0.22`), with all DSP, orchestration, decoding, and Unicode text logic in Blood and a minimal C shim (`csrc/ort_shim.c`) for ONNX Runtime's C API vtable.

## Pipeline Overview

```
WAV / Raw PCM16 stdin
  │
  ▼  src/wav.blood (PCM16/24/32/Float32, stereo→mono downmix)
  │
  ▼  src/resample.blood (Polyphase windowed-sinc FIR, std.simd.f32x8 FMA, 6 zero-crossings)
  │
  ▼  src/fbank.blood (Kaldi 80-bin log-mel, 400-pt Povey, 256-pt complex-packed real FFT, sparse mel)
  │
  ▼  src/engine.blood (Chunking T=45, shift=32 -> 8 frames @ 40 ms)
  │    ├── Encoder: csrc/ort_shim.c (ping-pong preallocated 74-tensor OrtValue cache, zero alloc/chunk)
  │    ├── Decoder: stateless context_size=2 with Blood Map<u64, Vec<f32>> integer-keyed cache
  │    └── Joiner:  batch=1 zero-alloc fast path (greedy) / batch=K path (modified_beam_search)
  │
  ▼  src/tokens.blood & src/text.blood (SentencePiece ▁→space, UTF-8 Khmer-safe normalization, CER)
```

## Module Responsibilities

- **`src/wav.blood`**: Pure Blood RIFF/WAVE parser (PCM 16/24/32-bit, IEEE Float 32-bit, multi-channel averaging) and raw PCM16 LE converter for `stream --stdin`.
- **`src/resample.blood`**: Streaming Kaldi-compatible band-limited windowed-sinc resampler (`cutoff = 0.99 * 0.5 * min(r_in, r_out)`). For rational ratios with `up <= 1024` (e.g., 48→16 kHz = 1 phase, 44.1→16 kHz = 160 phases), precomputes 8-wide zero-padded FIR kernels and runs `std.simd.f32x8.fma` in the inner loop.
- **`src/fbank.blood`**: Exact Kaldi `snip_edges=false` 80-bin log-mel filterbank. Packs 512 real samples into a 256-point complex FFT (halving butterfly operations), computes power spectrum bins `0..256`, projects through a sparse mel filterbank (~6–15 non-zero bins per mel filter vs 256 dense), and applies `std.f32.ln`.
- **`src/ort.blood` & `csrc/ort_shim.c`**: Thin FFI boundary (`extern service Ort`). Dynamically loads `libonnxruntime` via `dlopen` (eliminating `LD_LIBRARY_PATH` requirements). Allocates two state banks (`state_vals[0]` and `state_vals[1]`) per `Stream` for Zipformer's 74 cached tensors and ping-pongs between them on each `Run()` call with zero per-chunk heap allocations.
- **`src/engine.blood`**: Reusable library API (`Recognizer`, `Stream`, `RecognizerConfig`, `TranscribeResult`). Every `Stream` owns an independent ORT state handle, resampler, online fbank, pending-frame cursor buffer, and hypothesis list, allowing arbitrary concurrent/interleaved sessions against one shared `Recognizer`.
- **`src/main.blood`**: CLI supporting `transcribe`, `stream --stdin`, and `benchmark`.
