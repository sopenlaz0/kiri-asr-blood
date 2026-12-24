# Third-Party Notices & Commercial Redistribution Audit

`kiri-asr-blood` is licensed under the **Apache License 2.0** (see `LICENSE`).
This project is designed for **commercial, offline redistribution**. All bundled/default runtime dependencies and the default model (`kiritts/kiri-asr-small`) have been audited at their pinned revisions.

## 1. Audited Dependencies & Pinned Revisions

| Component | Source / Pinned Revision | License | Commercial Use | Redistribution Requirements |
|---|---|---|---|---|
| **Kiri ASR (Python reference)** | `mrrtmob/kiri-asr` @ `ace80d5970b4e07a141a242e000e907b85ff41a4` | Apache-2.0 | Permitted | Retain upstream copyright, LICENSE, and NOTICE; mark modifications (`kiri-asr-blood` is an independent native Blood port). |
| **Kiri ASR Small (default model)** | `kiritts/kiri-asr-small` @ `a6fb7a177e07461ddd9541bfd9bd367b5e0d4d52` | Apache-2.0 | Permitted | Retain Apache-2.0 license notice when redistributing model weights. |
| **Kiri ASR Medium (EXCLUDED)** | `mrrtmob/kiri-asr-medium` | **CC BY-NC 4.0** | **NOT PERMITTED** | **Explicitly excluded** from `kiri-asr-blood` defaults and download scripts due to non-commercial restriction. |
| **Blood Compiler & Stdlib** | `anomalyco/blood` @ `v0.0.22` (`#22a8a91f`) | MIT | Permitted | Retain MIT copyright notice when redistributing Blood runtime components. Note: Blood is pre-alpha (`0.x`). |
| **ONNX Runtime C API** | `microsoft/onnxruntime` @ `v1.32.0` | MIT | Permitted | Retain MIT copyright notice alongside redistributed `libonnxruntime` shared library. |
| **Google FLEURS (test fixtures only)** | `google/fleurs` (`km_kh`, `en_us` test splits) | CC BY 4.0 | Permitted w/ attribution | Used only for local evaluation/benchmarking; not bundled in release binaries. Credit: Conneau et al., "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech". |

## 2. Upstream Attribution

- **Kiri ASR**: Copyright (c) Kiri TTS / `mrrtmob`. Licensed under the Apache License, Version 2.0.
- **Kiri ASR Small Model**: Copyright (c) Kiri TTS (`kiritts`). Licensed under the Apache License, Version 2.0.
- **Blood Programming Language**: Copyright (c) Anomaly Co. Licensed under the MIT License.
- **ONNX Runtime**: Copyright (c) Microsoft Corporation. Licensed under the MIT License.

## 3. Modifications Notice

`kiri-asr-blood` ports the Kiri ASR Zipformer transducer inference pipeline (WAV decoding, Kaldi-compatible windowed-sinc resampling, 80-bin log-mel filterbank, streaming encoder/decoder/joiner orchestration, greedy & modified beam search, SentencePiece Khmer decoding, and CLI) from Python/NumPy to native Blood (`v0.0.22`) with a minimal C shim (`csrc/ort_shim.c`) for ONNX Runtime's C API vtable.
