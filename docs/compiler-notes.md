# Blood `v0.0.22` Compiler & FFI Notes

This document records the concrete compiler behaviors and minimal interoperability patterns encountered while building `kiri-asr-blood` on Blood `v0.0.22` (`#22a8a91f`) with `clang-19`.

## 1. Why `csrc/ort_shim.c` Is Required
ONNX Runtime's C API (`onnxruntime_c_api.h`) exports only a single symbol (`OrtGetApiBase()`), which returns a struct of ~300 function pointers (`const OrtApi*`). Blood's `extern service` imports named C symbols directly rather than calling C struct-of-function-pointer vtables. `csrc/ort_shim.c` (~370 lines) provides flat C entry points (`kiri_ort_*`) and manages the preallocated ping-pong `OrtValue` arrays for Zipformer's 74 cached encoder state tensors.

## 2. Package Manifest (`package.blood`) Path & Linker Restrictions
- **In-package paths only**: `include_dirs` and `lib_dirs` reject parent-traversal paths (`../...`). ONNX Runtime headers are staged inside `third_party/onnxruntime/` within the package root.
- **Restricted `ld_flags`**: Custom `-Wl,-rpath,$ORIGIN/...` flags are rejected by Blood's `Link` validator (and `$` inside double-quoted strings triggers interpolation).
- **Clean solution (`dlopen`)**: Instead of hard-linking `-lonnxruntime` (which also caused `blood test` to disable verdict caching on the 34 MB `.so` and failed sandboxed pure unit tests that strip `LD_LIBRARY_PATH`), `csrc/ort_shim.c` dynamically loads `libonnxruntime` at runtime via `dlopen`/`dlsym("OrtGetApiBase")`. Result: zero `LD_LIBRARY_PATH` friction and 8/8 passing `blood test` runs with full verdict caching.

## 3. Language Patterns Verified on `v0.0.22`
- **No inherent `impl Type { ... }` blocks**: `impl` is strictly for traits; type methods are declared as top-level `pub fn Type.method(me: Type, ...)`.
- **`self` is a reserved keyword**: Receiver parameters use `me` (or `r#self`).
- **Pattern bindings cannot be `mut`**: Mutating an optional struct field in place (`if s.resampler is .Some(mut rs)`) is disallowed; storing the struct directly with a `has_resampler: bool` guard avoids cloning and satisfies Blood's lexical ownership checker cleanly.
- **Native SIMD (`std.simd.f32x8`)**: `load_slice`, `fma`, `add`, and `reduce_add` lower cleanly to AVX2 on x86_64 and NEON on ARM64, yielding a 2.75× speedup over scalar Blood (and 566.6× over Python NumPy) in the polyphase resampler.
