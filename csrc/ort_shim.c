// Minimal C interoperability shim between Blood (v0.0.22) and ONNX Runtime C API.
//
// Why this shim exists:
// ONNX Runtime exposes a single C symbol (`OrtGetApiBase()`) that returns a vtable
// struct of function pointers (`const OrtApi*`). Blood's `extern service` imports
// direct C symbols and does not call C struct-of-function-pointer vtables directly.
// This shim wraps the OrtApi vtable dispatch and manages preallocated ping-pong
// OrtValue buffers for Zipformer's 74 cached encoder state tensors (both single-stream
// and dynamic multi-stream batched execution) so each chunk runs with zero per-call
// heap allocations.

#include <onnxruntime_c_api.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/stat.h>

#define KIRI_MAX_STATE_TENSORS 128
#define KIRI_MAX_BEAM 16
#define KIRI_MAX_BATCH 256
#define KIRI_MAX_MPS_STREAMS 8
#define KIRI_MPS_RING 16
#define KIRI_SPEC_M 8

typedef struct {
    int32_t vocab_size;
    int32_t joiner_dim;
    int32_t context_size;
    float* dec_emb;      // [vocab_size, joiner_dim]
    float* dec_conv_w;   // [joiner_dim, 4, 2] (group=128)
    float* dec_proj_w;   // [joiner_dim, joiner_dim]
    float* dec_proj_b;   // [joiner_dim]
    float* join_w;       // [vocab_size, joiner_dim]
    float* join_b;       // [vocab_size]
} KiriNativeRnnt;

typedef struct {
    char* name;
    char* out_name;
    int64_t dims[8];
    size_t ndims;
    int batch_axis;          // axis with dynamic batch dim 'N' (0 or 1; -1 if static)
    ONNXTensorElementDataType elem_type;
    size_t num_elems;        // elements for batch=1
    size_t byte_size;        // bytes for batch=1
} StateSpec;

typedef struct {
    const OrtApi* api;
    OrtEnv* env;
    OrtMemoryInfo* mem_info;
} KiriOrtEnv;

typedef struct {
    KiriOrtEnv* env;
    OrtSession* enc_sess;
    OrtSession* dec_sess;
    OrtSession* join_sess;
    OrtSession* enc_pool[64];
    OrtSession* dec_pool[64];
    OrtSession* join_pool[64];
    int32_t enc_pool_size;
    int32_t dec_pool_size;
    int32_t join_pool_size;
    char* enc_path;
    char* dec_path;
    char* join_path;
    char* model_dir;
    int32_t provider_id;     // 0=cpu, 1=coreml, 2=cuda, 3=metal, 4=tensorrt, 5=hybrid
    int32_t cuda_ep_active;  // 1 if encoder session initialized with CUDA/TensorRT EP
    int32_t saved_threads;
    int32_t saved_spin;
    int32_t saved_opt;
    uint64_t mps_cache[KIRI_MAX_BATCH + 1];
    uint64_t mps_streams[KIRI_MAX_MPS_STREAMS];
    int32_t mps_stream_batch;
    pthread_mutex_t mps_mu;

    int32_t chunk_frames;    // T (e.g. 45)
    int32_t chunk_shift;     // decode_chunk_len (e.g. 32)
    int32_t enc_out_frames;  // e.g. 8
    int32_t context_size;    // e.g. 2
    int32_t vocab_size;      // e.g. 500
    int32_t joiner_dim;      // e.g. 512

    size_t num_states;       // 74 for kiri-asr-small
    StateSpec states[KIRI_MAX_STATE_TENSORS];

    const char* enc_in_names[KIRI_MAX_STATE_TENSORS + 1];
    const char* enc_out_names[KIRI_MAX_STATE_TENSORS + 1];
    char* enc_x_name;
    char* enc_out_name;
    char* dec_in_name;
    char* dec_out_name;
    char* join_enc_name;
    char* join_dec_name;
    char* join_out_name;
    KiriNativeRnnt* native_rnnt;
    float* scratch_samples;
    size_t scratch_samples_cap;
    float* scratch_feats;
    size_t scratch_feats_cap;
    float* scratch_enc_out;
    size_t scratch_enc_out_cap;

    char last_error[512];
} KiriOrtModel;

typedef struct {
    int active;
    OrtSession* sess;
    OrtMemoryInfo* mem_info;
    OrtAllocator* alloc;
    OrtIoBinding* bindings[2];
    OrtValue* gpu_x_val;
    OrtValue* gpu_out_val;
    void* gpu_x_ptr;
    void* gpu_out_ptr;
    size_t x_bytes;
    size_t out_bytes;
    int fixed_bank;
    size_t state_bytes[KIRI_MAX_STATE_TENSORS];
    void* gpu_ptrs[2][KIRI_MAX_STATE_TENSORS];
} KiriCudaIoState;

typedef struct {
    KiriOrtModel* model;
    uint64_t mps_handle;
    int mps_needs_reset;
    KiriCudaIoState cuda_io;
    void* state_bufs[2][KIRI_MAX_STATE_TENSORS];
    OrtValue* state_vals[2][KIRI_MAX_STATE_TENSORS];
    int active_bank;

    float* enc_x_buf;
    OrtValue* enc_x_val;
    float* enc_out_buf;
    OrtValue* enc_out_val;

    int64_t* dec_y_buf;
    OrtValue* dec_y_val;
    float* dec_out_buf;
    OrtValue* dec_out_val;

    float* join_enc_buf;
    float* join_dec_buf;
    float* join_out_buf;
    OrtValue* join_enc_val1;
    OrtValue* join_dec_val1;
    OrtValue* join_out_val1;

    char last_error[512];
} KiriOrtStream;

typedef struct {
    KiriOrtModel* model;
    int32_t batch_size;
    uint64_t mps_handle;
    KiriCudaIoState cuda_io;
    void* state_bufs[2][KIRI_MAX_STATE_TENSORS];
    OrtValue* state_vals[2][KIRI_MAX_STATE_TENSORS];
    int active_bank;

    float* enc_x_buf;
    OrtValue* enc_x_val;
    float* enc_out_buf;
    OrtValue* enc_out_val;

    char last_error[512];
} KiriOrtBatch;

static int check_status(const OrtApi* api, OrtStatus* st, char* err_buf, size_t err_cap) {
    if (st == NULL) return 0;
    const char* msg = api->GetErrorMessage(st);
    if (err_buf && err_cap > 0) {
        snprintf(err_buf, err_cap, "%s", msg ? msg : "unknown ORT error");
    }
    api->ReleaseStatus(st);
    return -1;
}

static size_t elem_size_of(ONNXTensorElementDataType t) {
    switch (t) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return 4;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return 8;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return 4;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return 8;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return 2;
        default: return 4;
    }
}

typedef const OrtApiBase* (ORT_API_CALL *OrtGetApiBaseFn)(void);
static void* g_ort_dl = NULL;
static OrtGetApiBaseFn g_ort_get_api_base = NULL;

static int load_ort_lib(void) {
    if (g_ort_get_api_base) return 0;
    const char* env_path = getenv("KIRI_ORT_LIB");
    const char* candidates[8];
    int nc = 0;
    if (env_path && env_path[0]) candidates[nc++] = env_path;
#if defined(__APPLE__)
    candidates[nc++] = "third_party/onnxruntime/lib/libonnxruntime.dylib";
    candidates[nc++] = "../third_party/onnxruntime/lib/libonnxruntime.dylib";
    candidates[nc++] = "/opt/homebrew/lib/libonnxruntime.dylib";
    candidates[nc++] = "libonnxruntime.dylib";
#else
    candidates[nc++] = "third_party/onnxruntime/lib/libonnxruntime.so";
    candidates[nc++] = "../third_party/onnxruntime/lib/libonnxruntime.so";
    candidates[nc++] = "/working_dir/c_78952ee56b6d2870/kiri-asr-blood/third_party/onnxruntime/lib/libonnxruntime.so";
    candidates[nc++] = "libonnxruntime.so.1";
    candidates[nc++] = "libonnxruntime.so";
#endif
    for (int i = 0; i < nc; i++) {
        g_ort_dl = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
        if (g_ort_dl) {
            g_ort_get_api_base = (OrtGetApiBaseFn)dlsym(g_ort_dl, "OrtGetApiBase");
            if (g_ort_get_api_base) return 0;
            dlclose(g_ort_dl);
            g_ort_dl = NULL;
        }
    }
    return -1;
}

// Optional native Apple Metal MPSGraph FP16 encoder library (libkiri_mps.dylib)
typedef int32_t (*MpsIsAvailableFn)(void);
typedef uint64_t (*MpsLoadFn)(const char*);
typedef uint64_t (*MpsCloneStreamFn)(uint64_t);
typedef void (*MpsDestroyFn)(uint64_t);
typedef int32_t (*MpsBatchSizeFn)(uint64_t);
typedef void (*MpsResetAllFn)(uint64_t);
typedef void (*MpsResetSlotFn)(uint64_t, int32_t);
typedef int32_t (*MpsEncodeChunkFn)(uint64_t, const float*, float*);
typedef int32_t (*MpsEncodeChunksKFn)(uint64_t, int32_t, const float*, float*);
typedef float* (*MpsGetXPtrFn)(uint64_t, int32_t, int32_t);
typedef const float* (*MpsGetOutPtrFn)(uint64_t, int32_t, int32_t);
typedef int32_t (*MpsSubmitHalfFn)(uint64_t, int32_t, int32_t);
typedef int32_t (*MpsSubmitHalfResetsFn)(uint64_t, int32_t, int32_t, const int32_t*, int32_t);
typedef int32_t (*MpsWaitHalfFn)(uint64_t, int32_t);
typedef int32_t (*MpsIsFp16IoFn)(uint64_t);

static void* g_mps_dl = NULL;
static int g_mps_load_attempted = 0;
static MpsIsAvailableFn g_mps_is_available = NULL;
static MpsLoadFn g_mps_load = NULL;
static MpsCloneStreamFn g_mps_clone_stream = NULL;
static MpsDestroyFn g_mps_destroy = NULL;
static MpsBatchSizeFn g_mps_batch_size = NULL;
static MpsResetAllFn g_mps_reset_all = NULL;
static MpsResetSlotFn g_mps_reset_slot = NULL;
static MpsEncodeChunkFn g_mps_encode_chunk = NULL;
static MpsEncodeChunksKFn g_mps_encode_chunks_k = NULL;
static MpsGetXPtrFn g_mps_get_x_ptr = NULL;
static MpsGetOutPtrFn g_mps_get_out_ptr = NULL;
static MpsSubmitHalfFn g_mps_submit_half = NULL;
static MpsSubmitHalfResetsFn g_mps_submit_half_resets = NULL;
static MpsWaitHalfFn g_mps_wait_half = NULL;
static MpsIsFp16IoFn g_mps_is_fp16_io = NULL;

static int load_mps_lib(void) {
#if defined(__APPLE__)
    if (g_mps_encode_chunk) return 0;
    if (g_mps_load_attempted) return -1;
    g_mps_load_attempted = 1;
    const char* env_path = getenv("KIRI_MPS_LIB");
    const char* candidates[6];
    int nc = 0;
    if (env_path && env_path[0]) candidates[nc++] = env_path;
    candidates[nc++] = "./libkiri_mps.dylib";
    candidates[nc++] = "libkiri_mps.dylib";
    candidates[nc++] = "../libkiri_mps.dylib";
    for (int i = 0; i < nc; i++) {
        g_mps_dl = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
        if (g_mps_dl) {
            g_mps_is_available = (MpsIsAvailableFn)dlsym(g_mps_dl, "kiri_mps_is_available");
            g_mps_load = (MpsLoadFn)dlsym(g_mps_dl, "kiri_mps_load");
            g_mps_clone_stream = (MpsCloneStreamFn)dlsym(g_mps_dl, "kiri_mps_clone_stream");
            g_mps_destroy = (MpsDestroyFn)dlsym(g_mps_dl, "kiri_mps_destroy");
            g_mps_batch_size = (MpsBatchSizeFn)dlsym(g_mps_dl, "kiri_mps_batch_size");
            g_mps_reset_all = (MpsResetAllFn)dlsym(g_mps_dl, "kiri_mps_reset_all");
            g_mps_reset_slot = (MpsResetSlotFn)dlsym(g_mps_dl, "kiri_mps_reset_slot");
            g_mps_encode_chunk = (MpsEncodeChunkFn)dlsym(g_mps_dl, "kiri_mps_encode_chunk");
            g_mps_encode_chunks_k = (MpsEncodeChunksKFn)dlsym(g_mps_dl, "kiri_mps_encode_chunks_k");
            g_mps_get_x_ptr = (MpsGetXPtrFn)dlsym(g_mps_dl, "kiri_mps_get_x_ptr");
            g_mps_get_out_ptr = (MpsGetOutPtrFn)dlsym(g_mps_dl, "kiri_mps_get_out_ptr");
            g_mps_submit_half = (MpsSubmitHalfFn)dlsym(g_mps_dl, "kiri_mps_submit_half");
            g_mps_submit_half_resets = (MpsSubmitHalfResetsFn)dlsym(g_mps_dl, "kiri_mps_submit_half_resets");
            g_mps_wait_half = (MpsWaitHalfFn)dlsym(g_mps_dl, "kiri_mps_wait_half");
            g_mps_is_fp16_io = (MpsIsFp16IoFn)dlsym(g_mps_dl, "kiri_mps_is_fp16_io");
            if (g_mps_is_available && g_mps_load && g_mps_destroy && g_mps_reset_all && g_mps_reset_slot && g_mps_encode_chunk) {
                return 0;
            }
            dlclose(g_mps_dl);
            g_mps_dl = NULL;
            g_mps_encode_chunk = NULL;
            g_mps_encode_chunks_k = NULL;
        }
    }
#endif
    return -1;
}

// Optional Apple Accelerate (AMX cblas_sgemm/cblas_sgemv + vForce vvtanhf/vvlogf)
typedef void (*CblasSgemmFn)(int, int, int, int, int, int, float, const float*, int, const float*, int, float, float*, int);
typedef void (*CblasSgemvFn)(int, int, int, int, float, const float*, int, const float*, int, float, float*, int);
typedef void (*VvUnaryFn)(float*, const float*, const int*);

static pthread_once_t g_accel_once = PTHREAD_ONCE_INIT;
static CblasSgemmFn g_cblas_sgemm = NULL;
static CblasSgemvFn g_cblas_sgemv = NULL;
static VvUnaryFn g_vvtanhf = NULL;
static VvUnaryFn g_vvlogf = NULL;

static void init_accel_lib_once(void) {
#if defined(__APPLE__)
    void* dl = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", RTLD_NOW | RTLD_LOCAL);
    if (dl) {
        g_cblas_sgemm = (CblasSgemmFn)dlsym(dl, "cblas_sgemm");
        g_cblas_sgemv = (CblasSgemvFn)dlsym(dl, "cblas_sgemv");
        g_vvtanhf = (VvUnaryFn)dlsym(dl, "vvtanhf");
        g_vvlogf = (VvUnaryFn)dlsym(dl, "vvlogf");
    }
#else
    const char* blas_libs[6] = {
        "libopenblas.so.0",
        "libopenblas.so",
        "libmkl_rt.so",
        "libcblas.so.3",
        "libblas.so.3",
        "libblas.so"
    };
    for (int i = 0; i < 6; i++) {
        void* dl = dlopen(blas_libs[i], RTLD_NOW | RTLD_LOCAL);
        if (dl) {
            CblasSgemmFn gemm = (CblasSgemmFn)dlsym(dl, "cblas_sgemm");
            CblasSgemvFn gemv = (CblasSgemvFn)dlsym(dl, "cblas_sgemv");
            if (gemm) {
                g_cblas_sgemm = gemm;
                g_cblas_sgemv = gemv;
                return;
            }
            dlclose(dl);
        }
    }
#endif
}

static void load_accel_lib(void) {
    pthread_once(&g_accel_once, init_accel_lib_once);
}

// Optional dynamic CUDA runtime loader (zero CUDA headers/libs at build time)
typedef int (*CudaMemsetFn)(void*, int, size_t);
typedef int (*CudaMemset2DFn)(void*, size_t, int, size_t, size_t);
typedef int (*CudaMemcpyFn)(void*, const void*, size_t, int);
typedef int (*CudaDeviceSynchronizeFn)(void);
typedef int (*CudaHostAllocFn)(void**, size_t, unsigned int);
typedef int (*CudaFreeHostFn)(void*);

static pthread_once_t g_cudart_once = PTHREAD_ONCE_INIT;
static void* g_cudart_dl = NULL;
static CudaMemsetFn g_cuda_memset = NULL;
static CudaMemset2DFn g_cuda_memset_2d = NULL;
static CudaMemcpyFn g_cuda_memcpy = NULL;
static CudaDeviceSynchronizeFn g_cuda_device_sync = NULL;
static CudaHostAllocFn g_cuda_host_alloc = NULL;
static CudaFreeHostFn g_cuda_free_host = NULL;

static void init_cudart_lib_once(void) {
#if !defined(__APPLE__)
    const char* candidates[2] = {"libcudart.so.12", "libcudart.so"};
    for (int i = 0; i < 2; i++) {
        void* dl = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
        if (dl) {
            CudaMemsetFn ms = (CudaMemsetFn)dlsym(dl, "cudaMemset");
            CudaMemcpyFn mc = (CudaMemcpyFn)dlsym(dl, "cudaMemcpy");
            if (ms && mc) {
                g_cudart_dl = dl;
                g_cuda_memset = ms;
                g_cuda_memset_2d = (CudaMemset2DFn)dlsym(dl, "cudaMemset2D");
                g_cuda_memcpy = mc;
                g_cuda_device_sync = (CudaDeviceSynchronizeFn)dlsym(dl, "cudaDeviceSynchronize");
                g_cuda_host_alloc = (CudaHostAllocFn)dlsym(dl, "cudaHostAlloc");
                g_cuda_free_host = (CudaFreeHostFn)dlsym(dl, "cudaFreeHost");
                return;
            }
            dlclose(dl);
        }
    }
#endif
}

static int load_cuda_rt(void) {
    pthread_once(&g_cudart_once, init_cudart_lib_once);
    return (g_cuda_memset && g_cuda_memcpy) ? 0 : -1;
}

// Minimal ONNX protobuf reader for FP32 decoder.onnx and joiner.onnx weights
static int pb_read_varint(const uint8_t* p, const uint8_t* end, uint64_t* out, const uint8_t** next) {
    uint64_t val = 0;
    int shift = 0;
    while (p < end && shift < 64) {
        uint8_t b = *p++;
        val |= (uint64_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) {
            *out = val;
            *next = p;
            return 0;
        }
        shift += 7;
    }
    return -1;
}

static int pb_skip_field(const uint8_t* p, const uint8_t* end, uint32_t wire, const uint8_t** next) {
    uint64_t v = 0;
    if (wire == 0) return pb_read_varint(p, end, &v, next);
    if (wire == 1) { if ((size_t)(end - p) < 8) return -1; *next = p + 8; return 0; }
    if (wire == 2) {
        if (pb_read_varint(p, end, &v, &p) != 0 || v > (uint64_t)(end - p)) return -1;
        *next = p + v;
        return 0;
    }
    if (wire == 5) { if ((size_t)(end - p) < 4) return -1; *next = p + 4; return 0; }
    return -1;
}

static int onnx_parse_tensor_f32(
    const uint8_t* tp, const uint8_t* tend,
    const char* target_name, size_t expected_elems,
    float** out_ptr
) {
    const uint8_t* p = tp;
    int64_t dtype = 0;
    const char* name_p = NULL;
    size_t name_len = 0;
    const uint8_t* raw_p = NULL;
    size_t raw_len = 0;
    const uint8_t* fdata_p = NULL;
    size_t fdata_len = 0;
    while (p < tend) {
        uint64_t tag = 0;
        if (pb_read_varint(p, tend, &tag, &p) != 0) return -1;
        uint32_t field = (uint32_t)(tag >> 3);
        uint32_t wire = (uint32_t)(tag & 7u);
        if (field == 2 && wire == 0) {
            uint64_t dv = 0;
            if (pb_read_varint(p, tend, &dv, &p) != 0) return -1;
            dtype = (int64_t)dv;
        } else if (field == 8 && wire == 2) {
            uint64_t slen = 0;
            if (pb_read_varint(p, tend, &slen, &p) != 0 || slen > (uint64_t)(tend - p)) return -1;
            name_p = (const char*)p;
            name_len = (size_t)slen;
            p += slen;
        } else if (field == 9 && wire == 2) {
            uint64_t rlen = 0;
            if (pb_read_varint(p, tend, &rlen, &p) != 0 || rlen > (uint64_t)(tend - p)) return -1;
            raw_p = p;
            raw_len = (size_t)rlen;
            p += rlen;
        } else if (field == 4 && wire == 2) {
            uint64_t flen = 0;
            if (pb_read_varint(p, tend, &flen, &p) != 0 || flen > (uint64_t)(tend - p)) return -1;
            fdata_p = p;
            fdata_len = (size_t)flen;
            p += flen;
        } else {
            if (pb_skip_field(p, tend, wire, &p) != 0) return -1;
        }
    }
    if (dtype != 1 || !name_p || name_len != strlen(target_name) || memcmp(name_p, target_name, name_len) != 0) {
        return 0;
    }
    size_t exp_bytes = expected_elems * sizeof(float);
    const uint8_t* src = NULL;
    if (raw_p && raw_len == exp_bytes) src = raw_p;
    else if (fdata_p && fdata_len == exp_bytes) src = fdata_p;
    else return -1;
    float* dst = (float*)malloc(exp_bytes);
    if (!dst) return -1;
    memcpy(dst, src, exp_bytes);
    *out_ptr = dst;
    return 1;
}

static uint8_t* read_entire_file(const char* path, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static int onnx_extract_f32_from_buf(
    const uint8_t* buf, size_t len,
    const char* target_name, size_t expected_elems,
    float** out_ptr
) {
    const uint8_t* p = buf;
    const uint8_t* end = buf + len;
    while (p < end) {
        uint64_t tag = 0;
        if (pb_read_varint(p, end, &tag, &p) != 0) return -1;
        uint32_t field = (uint32_t)(tag >> 3);
        uint32_t wire = (uint32_t)(tag & 7u);
        if (field == 7 && wire == 2) { // ModelProto.graph
            uint64_t glen = 0;
            if (pb_read_varint(p, end, &glen, &p) != 0 || glen > (uint64_t)(end - p)) return -1;
            const uint8_t* gp = p;
            const uint8_t* gend = p + glen;
            while (gp < gend) {
                uint64_t gtag = 0;
                if (pb_read_varint(gp, gend, &gtag, &gp) != 0) return -1;
                uint32_t gfield = (uint32_t)(gtag >> 3);
                uint32_t gwire = (uint32_t)(gtag & 7u);
                if (gfield == 5 && gwire == 2) { // GraphProto.initializer
                    uint64_t tlen = 0;
                    if (pb_read_varint(gp, gend, &tlen, &gp) != 0 || tlen > (uint64_t)(gend - gp)) return -1;
                    int found = onnx_parse_tensor_f32(gp, gp + tlen, target_name, expected_elems, out_ptr);
                    if (found != 0) return found;
                    gp += tlen;
                } else {
                    if (pb_skip_field(gp, gend, gwire, &gp) != 0) return -1;
                }
            }
            p = gend;
        } else {
            if (pb_skip_field(p, end, wire, &p) != 0) return -1;
        }
    }
    return 0;
}

static void free_native_rnnt(KiriNativeRnnt* nr) {
    if (!nr) return;
    free(nr->dec_emb);
    free(nr->dec_conv_w);
    free(nr->dec_proj_w);
    free(nr->dec_proj_b);
    free(nr->join_w);
    free(nr->join_b);
    free(nr);
}

static KiriNativeRnnt* load_native_rnnt(const char* model_dir, int32_t vocab_size, int32_t joiner_dim, int32_t context_size) {
    if (!model_dir || context_size != 2 || joiner_dim != 512 || vocab_size <= 0) return NULL;
    char dec_p[1024], join_p[1024];
    snprintf(dec_p, sizeof(dec_p), "%s/decoder.onnx", model_dir);
    snprintf(join_p, sizeof(join_p), "%s/joiner.onnx", model_dir);
    size_t dec_len = 0, join_len = 0;
    uint8_t* dec_buf = read_entire_file(dec_p, &dec_len);
    uint8_t* join_buf = read_entire_file(join_p, &join_len);
    if (!dec_buf || !join_buf) {
        free(dec_buf); free(join_buf);
        return NULL;
    }
    KiriNativeRnnt* nr = (KiriNativeRnnt*)calloc(1, sizeof(KiriNativeRnnt));
    if (!nr) { free(dec_buf); free(join_buf); return NULL; }
    nr->vocab_size = vocab_size;
    nr->joiner_dim = joiner_dim;
    nr->context_size = context_size;
    size_t V = (size_t)vocab_size;
    size_t D = (size_t)joiner_dim;
    int ok = 1;
    if (onnx_extract_f32_from_buf(dec_buf, dec_len, "decoder.embedding.weight", V * D, &nr->dec_emb) != 1) ok = 0;
    if (ok && onnx_extract_f32_from_buf(dec_buf, dec_len, "decoder.conv.weight", D * 4 * 2, &nr->dec_conv_w) != 1) ok = 0;
    if (ok && onnx_extract_f32_from_buf(dec_buf, dec_len, "decoder_proj.weight", D * D, &nr->dec_proj_w) != 1) ok = 0;
    if (ok && onnx_extract_f32_from_buf(dec_buf, dec_len, "decoder_proj.bias", D, &nr->dec_proj_b) != 1) ok = 0;
    if (ok && onnx_extract_f32_from_buf(join_buf, join_len, "output_linear.weight", V * D, &nr->join_w) != 1) ok = 0;
    if (ok && onnx_extract_f32_from_buf(join_buf, join_len, "output_linear.bias", V, &nr->join_b) != 1) ok = 0;
    free(dec_buf);
    free(join_buf);
    if (!ok) {
        free_native_rnnt(nr);
        return NULL;
    }
    return nr;
}

static uint64_t get_or_load_mps(KiriOrtModel* m, int32_t batch_size) {
    if (!m || (m->provider_id != 3 && m->provider_id != 5) || batch_size < 1 || batch_size > KIRI_MAX_BATCH) return 0;
    if (load_mps_lib() != 0) return 0;
    if (!g_mps_is_available()) return 0;
    pthread_mutex_lock(&m->mps_mu);
    uint64_t h = m->mps_cache[batch_size];
    if (!h && m->model_dir) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/encoder.n%d.mpsg", m->model_dir, batch_size);
        if (access(path, R_OK) == 0) {
            h = g_mps_load(path);
            if (h) {
                m->mps_cache[batch_size] = h;
            }
        } else {
            fprintf(stderr, "kiri-asr: Metal graph not found at %s (falling back to CPU)\n", path);
        }
    }
    pthread_mutex_unlock(&m->mps_mu);
    return h;
}

static uint64_t get_mps_stream(KiriOrtModel* m, int32_t batch_size, int32_t stream_idx) {
    uint64_t base = get_or_load_mps(m, batch_size);
    if (!base) return 0;
    if (stream_idx <= 0) return base;
    if (stream_idx >= KIRI_MAX_MPS_STREAMS) return 0;
    pthread_mutex_lock(&m->mps_mu);
    if (m->mps_stream_batch != batch_size) {
        for (int i = 1; i < KIRI_MAX_MPS_STREAMS; i++) {
            if (m->mps_streams[i] && g_mps_destroy) {
                g_mps_destroy(m->mps_streams[i]);
                m->mps_streams[i] = 0;
            }
        }
        m->mps_stream_batch = batch_size;
    }
    if (!m->mps_streams[stream_idx]) {
        // Load an independent MPSGraphExecutable per stream so concurrent GPU
        // worker threads never serialize on a shared MPSGraphExecutable mutex.
        uint64_t h = 0;
        if (m->model_dir && g_mps_load) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/encoder.n%d.mpsg", m->model_dir, batch_size);
            if (access(path, R_OK) == 0) {
                h = g_mps_load(path);
            }
        }
        if (!h && g_mps_clone_stream) {
            h = g_mps_clone_stream(base);
        }
        m->mps_streams[stream_idx] = h;
    }
    uint64_t out = m->mps_streams[stream_idx];
    pthread_mutex_unlock(&m->mps_mu);
    return out;
}

static char* extract_dirname(const char* path) {
    if (!path) return strdup(".");
    const char* slash = strrchr(path, '/');
    if (!slash) return strdup(".");
    size_t len = (size_t)(slash - path);
    if (len == 0) return strdup("/");
    char* out = (char*)malloc(len + 1);
    if (out) {
        memcpy(out, path, len);
        out[len] = '\0';
    }
    return out;
}

uint64_t kiri_ort_env_create(void) {
    if (load_ort_lib() != 0) return 0;
    const OrtApiBase* base = g_ort_get_api_base();
    if (!base) return 0;
    const OrtApi* api = base->GetApi(ORT_API_VERSION);
    if (!api) return 0;

    KiriOrtEnv* e = (KiriOrtEnv*)calloc(1, sizeof(KiriOrtEnv));
    if (!e) return 0;
    e->api = api;

    OrtStatus* st = api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "kiri-asr-blood", &e->env);
    if (st != NULL) {
        api->ReleaseStatus(st);
        free(e);
        return 0;
    }
    st = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &e->mem_info);
    if (st != NULL) {
        api->ReleaseStatus(st);
        api->ReleaseEnv(e->env);
        free(e);
        return 0;
    }
    return (uint64_t)(uintptr_t)e;
}

void kiri_ort_env_destroy(uint64_t env_h) {
    if (!env_h) return;
    KiriOrtEnv* e = (KiriOrtEnv*)(uintptr_t)env_h;
    if (e->mem_info) e->api->ReleaseMemoryInfo(e->mem_info);
    if (e->env) e->api->ReleaseEnv(e->env);
    free(e);
}

static char* dup_ort_str(OrtAllocator* alloc, char* s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char* out = (char*)malloc(n + 1);
    if (out) memcpy(out, s, n + 1);
    alloc->Free(alloc, s);
    return out;
}

static OrtStatus* append_cuda_ep_v2(const OrtApi* api, OrtSessionOptions* so, int full_opts) {
    OrtCUDAProviderOptionsV2* cuda_opts = NULL;
    OrtStatus* st = api->CreateCUDAProviderOptions(&cuda_opts);
    if (st) return st;
    if (full_opts) {
        const char* keys[4] = {
            "device_id",
            "arena_extend_strategy",
            "cudnn_conv_algo_search",
            "do_copy_in_default_stream"
        };
        const char* vals[4] = {
            "0",
            "kSameAsRequested",
            "HEURISTIC",
            "1"
        };
        st = api->UpdateCUDAProviderOptions(cuda_opts, keys, vals, 4);
    } else {
        const char* keys[1] = {"device_id"};
        const char* vals[1] = {"0"};
        st = api->UpdateCUDAProviderOptions(cuda_opts, keys, vals, 1);
    }
    if (!st) {
        st = api->SessionOptionsAppendExecutionProvider_CUDA_V2(so, cuda_opts);
    }
    api->ReleaseCUDAProviderOptions(cuda_opts);
    return st;
}

static OrtStatus* append_tensorrt_ep_v2(const OrtApi* api, OrtSessionOptions* so) {
    const char* cache_dir = getenv("KIRI_TRT_CACHE_DIR");
    if (!cache_dir || !cache_dir[0]) cache_dir = "/tmp/kiri_trt_cache";
    const char* opt_lvl = getenv("KIRI_TRT_OPT_LEVEL");
    if (!opt_lvl || !opt_lvl[0]) opt_lvl = "3";
    const char* int8_env = getenv("KIRI_TRT_INT8");
    const char* fp8_env = getenv("KIRI_TRT_FP8");
    const char* cg_env = getenv("KIRI_TRT_CUDA_GRAPH");
    mkdir(cache_dir, 0755);
    OrtTensorRTProviderOptionsV2* trt_opts = NULL;
    OrtStatus* st = api->CreateTensorRTProviderOptions(&trt_opts);
    if (st) return st;
    const char* trt_keys[12];
    const char* trt_vals[12];
    size_t nk = 0;
    trt_keys[nk] = "device_id";                      trt_vals[nk++] = "0";
    trt_keys[nk] = "trt_fp16_enable";                trt_vals[nk++] = "1";
    trt_keys[nk] = "trt_engine_cache_enable";        trt_vals[nk++] = "1";
    trt_keys[nk] = "trt_engine_cache_path";          trt_vals[nk++] = cache_dir;
    trt_keys[nk] = "trt_timing_cache_enable";        trt_vals[nk++] = "1";
    trt_keys[nk] = "trt_timing_cache_path";          trt_vals[nk++] = cache_dir;
    trt_keys[nk] = "trt_builder_optimization_level"; trt_vals[nk++] = opt_lvl;
    if (int8_env && int8_env[0] == '1') {
        trt_keys[nk] = "trt_int8_enable";            trt_vals[nk++] = "1";
    }
    if (fp8_env && fp8_env[0] == '1') {
        trt_keys[nk] = "trt_fp8_enable";             trt_vals[nk++] = "1";
    }
    if (cg_env && cg_env[0] == '1') {
        trt_keys[nk] = "trt_cuda_graph_enable";      trt_vals[nk++] = "1";
    }
    st = api->UpdateTensorRTProviderOptions(trt_opts, trt_keys, trt_vals, nk);
    if (!st) {
        st = api->SessionOptionsAppendExecutionProvider_TensorRT_V2(so, trt_opts);
    }
    api->ReleaseTensorRTProviderOptions(trt_opts);
    if (!st) {
        OrtStatus* cst = append_cuda_ep_v2(api, so, 0);
        if (cst) api->ReleaseStatus(cst);
    }
    return st;
}

uint64_t kiri_ort_model_load(
    uint64_t env_h,
    const char* enc_path,
    const char* dec_path,
    const char* join_path,
    int32_t num_threads,
    int32_t provider_id,
    int32_t disable_spinning,
    int32_t graph_opt_level
) {
    if (!env_h || !enc_path || !dec_path || !join_path) return 0;
    const char* enc_override = getenv("KIRI_ENC_PATH");
    if (enc_override && enc_override[0]) enc_path = enc_override;
    KiriOrtEnv* env = (KiriOrtEnv*)(uintptr_t)env_h;
    const OrtApi* api = env->api;

    KiriOrtModel* m = (KiriOrtModel*)calloc(1, sizeof(KiriOrtModel));
    if (!m) return 0;
    m->env = env;

    OrtSessionOptions* so = NULL;
    OrtAllocator* alloc = NULL;
    if (check_status(api, api->CreateSessionOptions(&so), m->last_error, sizeof(m->last_error)) != 0) goto fail;

    int threads = num_threads > 0 ? num_threads : 1;
    if (check_status(api, api->SetIntraOpNumThreads(so, threads), m->last_error, sizeof(m->last_error)) != 0) goto fail;
    if (check_status(api, api->SetInterOpNumThreads(so, 1), m->last_error, sizeof(m->last_error)) != 0) goto fail;
    GraphOptimizationLevel opt_lvl = ORT_ENABLE_ALL;
    if (graph_opt_level == 0) opt_lvl = ORT_DISABLE_ALL;
    else if (graph_opt_level == 1) opt_lvl = ORT_ENABLE_BASIC;
    else if (graph_opt_level == 2) opt_lvl = ORT_ENABLE_EXTENDED;
    if (check_status(api, api->SetSessionGraphOptimizationLevel(so, opt_lvl), m->last_error, sizeof(m->last_error)) != 0) goto fail;
    if (check_status(api, api->SetSessionLogSeverityLevel(so, 3), m->last_error, sizeof(m->last_error)) != 0) goto fail;
    if (disable_spinning) {
        OrtStatus* sp_st = api->AddSessionConfigEntry(so, "session.intra_op.allow_spinning", "0");
        if (sp_st) api->ReleaseStatus(sp_st);
    }
    m->provider_id = provider_id;
    m->model_dir = extract_dirname(enc_path);
    pthread_mutex_init(&m->mps_mu, NULL);

    OrtSessionOptions* enc_so = NULL;
    const char* ep_label = "CPU";
    if (provider_id == 1) {
#if defined(__APPLE__)
        ep_label = "CoreML";
        if (api->CloneSessionOptions(so, &enc_so) == NULL) {
            const char* keys[4] = {
                "ModelFormat",
                "MLComputeUnits",
                "AllowLowPrecisionAccumulationOnGPU",
                "ModelCacheDirectory"
            };
            const char* vals[4] = {
                "MLProgram",
                "ALL",
                "1",
                "/tmp/kiri_coreml_cache"
            };
            OrtStatus* cst = api->SessionOptionsAppendExecutionProvider(enc_so, "CoreML", keys, vals, 4);
            if (cst) {
                fprintf(stderr, "kiri-asr: CoreML EP init warning: %s (falling back to CPU)\n", api->GetErrorMessage(cst));
                api->ReleaseStatus(cst);
                api->ReleaseSessionOptions(enc_so);
                enc_so = NULL;
            }
        }
#endif
    } else if (provider_id == 2) {
        ep_label = "CUDA";
        if (api->CloneSessionOptions(so, &enc_so) == NULL) {
            OrtStatus* cst = append_cuda_ep_v2(api, enc_so, 1);
            if (cst) {
                fprintf(stderr, "kiri-asr: CUDA EP init warning: %s (falling back to CPU)\n", api->GetErrorMessage(cst));
                api->ReleaseStatus(cst);
                api->ReleaseSessionOptions(enc_so);
                enc_so = NULL;
            }
        }
    } else if (provider_id == 4) {
        ep_label = "TensorRT";
        if (api->CloneSessionOptions(so, &enc_so) == NULL) {
            OrtStatus* tst = append_tensorrt_ep_v2(api, enc_so);
            if (tst) {
                fprintf(stderr, "kiri-asr: TensorRT EP init warning: %s (falling back to CPU)\n", api->GetErrorMessage(tst));
                api->ReleaseStatus(tst);
                api->ReleaseSessionOptions(enc_so);
                enc_so = NULL;
            }
        }
    }

    if (enc_so != NULL) {
        OrtStatus* est = api->CreateSession(env->env, enc_path, enc_so, &m->enc_sess);
        api->ReleaseSessionOptions(enc_so);
        enc_so = NULL;
        if (est != NULL) {
            fprintf(stderr, "kiri-asr: %s encoder session failed: %s (falling back to CPU)\n", ep_label, api->GetErrorMessage(est));
            api->ReleaseStatus(est);
            if (check_status(api, api->CreateSession(env->env, enc_path, so, &m->enc_sess), m->last_error, sizeof(m->last_error)) != 0) goto fail;
        } else if (provider_id == 2 || provider_id == 4) {
            m->cuda_ep_active = 1;
        }
    } else {
        if (check_status(api, api->CreateSession(env->env, enc_path, so, &m->enc_sess), m->last_error, sizeof(m->last_error)) != 0) goto fail;
    }
    m->enc_pool[0] = m->enc_sess;
    m->enc_pool_size = 1;
    m->enc_path = strdup(enc_path);
    m->dec_path = strdup(dec_path);
    m->join_path = strdup(join_path);
    m->saved_threads = threads;
    m->saved_spin = disable_spinning;
    m->saved_opt = graph_opt_level;
    if (check_status(api, api->CreateSession(env->env, dec_path, so, &m->dec_sess), m->last_error, sizeof(m->last_error)) != 0) goto fail;
    if (check_status(api, api->CreateSession(env->env, join_path, so, &m->join_sess), m->last_error, sizeof(m->last_error)) != 0) goto fail;
    m->dec_pool[0] = m->dec_sess;
    m->dec_pool_size = 1;
    m->join_pool[0] = m->join_sess;
    m->join_pool_size = 1;

    if (check_status(api, api->GetAllocatorWithDefaultOptions(&alloc), m->last_error, sizeof(m->last_error)) != 0) goto fail;

    // Read encoder metadata: T and decode_chunk_len
    OrtModelMetadata* meta = NULL;
    if (check_status(api, api->SessionGetModelMetadata(m->enc_sess, &meta), m->last_error, sizeof(m->last_error)) != 0) goto fail;
    char* t_val = NULL;
    char* shift_val = NULL;
    if (check_status(api, api->ModelMetadataLookupCustomMetadataMap(meta, alloc, "T", &t_val), m->last_error, sizeof(m->last_error)) != 0 || !t_val) {
        api->ReleaseModelMetadata(meta);
        goto fail;
    }
    if (check_status(api, api->ModelMetadataLookupCustomMetadataMap(meta, alloc, "decode_chunk_len", &shift_val), m->last_error, sizeof(m->last_error)) != 0 || !shift_val) {
        alloc->Free(alloc, t_val);
        api->ReleaseModelMetadata(meta);
        goto fail;
    }
    m->chunk_frames = atoi(t_val);
    m->chunk_shift = atoi(shift_val);
    m->enc_out_frames = m->chunk_shift / 4;
    alloc->Free(alloc, t_val);
    alloc->Free(alloc, shift_val);
    api->ReleaseModelMetadata(meta);

    // Inspect encoder inputs & outputs
    size_t enc_in_count = 0, enc_out_count = 0;
    if (check_status(api, api->SessionGetInputCount(m->enc_sess, &enc_in_count), m->last_error, sizeof(m->last_error)) != 0) goto fail;
    if (check_status(api, api->SessionGetOutputCount(m->enc_sess, &enc_out_count), m->last_error, sizeof(m->last_error)) != 0) goto fail;
    if (enc_in_count < 2 || enc_in_count != enc_out_count || enc_in_count - 1 > KIRI_MAX_STATE_TENSORS) goto fail;

    m->num_states = enc_in_count - 1;
    size_t state_idx = 0;
    for (size_t i = 0; i < enc_in_count; i++) {
        char* raw_name = NULL;
        if (check_status(api, api->SessionGetInputName(m->enc_sess, i, alloc, &raw_name), m->last_error, sizeof(m->last_error)) != 0) goto fail;
        char* name = dup_ort_str(alloc, raw_name);

        if (strcmp(name, "x") == 0) {
            m->enc_x_name = name;
            m->enc_in_names[0] = name;
            continue;
        }

        OrtTypeInfo* ti = NULL;
        if (check_status(api, api->SessionGetInputTypeInfo(m->enc_sess, i, &ti), m->last_error, sizeof(m->last_error)) != 0) {
            free(name);
            goto fail;
        }
        const OrtTensorTypeAndShapeInfo* tsi = NULL;
        api->CastTypeInfoToTensorInfo(ti, &tsi);
        ONNXTensorElementDataType etype = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        api->GetTensorElementType(tsi, &etype);
        size_t ndims = 0;
        api->GetDimensionsCount(tsi, &ndims);
        int64_t dims[8] = {0};
        if (ndims > 8) ndims = 8;
        api->GetDimensions(tsi, dims, ndims);
        int batch_axis = -1;
        size_t num_elems = 1;
        for (size_t d = 0; d < ndims; d++) {
            if (dims[d] <= 0) {
                batch_axis = (int)d;
                dims[d] = 1;
            }
            num_elems *= (size_t)dims[d];
        }
        api->ReleaseTypeInfo(ti);

        StateSpec* sp = &m->states[state_idx];
        sp->name = name;
        sp->out_name = (char*)malloc(strlen(name) + 5);
        sprintf(sp->out_name, "new_%s", name);
        memcpy(sp->dims, dims, sizeof(dims));
        sp->ndims = ndims;
        sp->batch_axis = batch_axis;
        sp->elem_type = etype;
        sp->num_elems = num_elems;
        sp->byte_size = num_elems * elem_size_of(etype);

        m->enc_in_names[state_idx + 1] = sp->name;
        m->enc_out_names[state_idx + 1] = sp->out_name;
        state_idx++;
    }

    // Encoder output 0 name ("encoder_out")
    {
        char* raw_out0 = NULL;
        if (check_status(api, api->SessionGetOutputName(m->enc_sess, 0, alloc, &raw_out0), m->last_error, sizeof(m->last_error)) != 0) goto fail;
        m->enc_out_name = dup_ort_str(alloc, raw_out0);
        m->enc_out_names[0] = m->enc_out_name;
    }

    // Inspect decoder I/O
    {
        char* raw_in = NULL;
        char* raw_out = NULL;
        if (check_status(api, api->SessionGetInputName(m->dec_sess, 0, alloc, &raw_in), m->last_error, sizeof(m->last_error)) != 0) goto fail;
        if (check_status(api, api->SessionGetOutputName(m->dec_sess, 0, alloc, &raw_out), m->last_error, sizeof(m->last_error)) != 0) goto fail;
        m->dec_in_name = dup_ort_str(alloc, raw_in);
        m->dec_out_name = dup_ort_str(alloc, raw_out);

        OrtTypeInfo* ti = NULL;
        api->SessionGetInputTypeInfo(m->dec_sess, 0, &ti);
        const OrtTensorTypeAndShapeInfo* tsi = NULL;
        api->CastTypeInfoToTensorInfo(ti, &tsi);
        int64_t dims[4] = {0};
        api->GetDimensions(tsi, dims, 2);
        m->context_size = (int32_t)(dims[1] > 0 ? dims[1] : 2);
        api->ReleaseTypeInfo(ti);

        OrtTypeInfo* oti = NULL;
        api->SessionGetOutputTypeInfo(m->dec_sess, 0, &oti);
        const OrtTensorTypeAndShapeInfo* otsi = NULL;
        api->CastTypeInfoToTensorInfo(oti, &otsi);
        int64_t odims[4] = {0};
        api->GetDimensions(otsi, odims, 2);
        m->joiner_dim = (int32_t)(odims[1] > 0 ? odims[1] : 512);
        api->ReleaseTypeInfo(oti);
    }

    // Inspect joiner I/O
    {
        char* r0 = NULL;
        char* r1 = NULL;
        char* ro = NULL;
        if (check_status(api, api->SessionGetInputName(m->join_sess, 0, alloc, &r0), m->last_error, sizeof(m->last_error)) != 0) goto fail;
        if (check_status(api, api->SessionGetInputName(m->join_sess, 1, alloc, &r1), m->last_error, sizeof(m->last_error)) != 0) goto fail;
        if (check_status(api, api->SessionGetOutputName(m->join_sess, 0, alloc, &ro), m->last_error, sizeof(m->last_error)) != 0) goto fail;
        m->join_enc_name = dup_ort_str(alloc, r0);
        m->join_dec_name = dup_ort_str(alloc, r1);
        m->join_out_name = dup_ort_str(alloc, ro);

        OrtTypeInfo* oti = NULL;
        api->SessionGetOutputTypeInfo(m->join_sess, 0, &oti);
        const OrtTensorTypeAndShapeInfo* otsi = NULL;
        api->CastTypeInfoToTensorInfo(oti, &otsi);
        int64_t odims[4] = {0};
        api->GetDimensions(otsi, odims, 2);
        m->vocab_size = (int32_t)(odims[1] > 0 ? odims[1] : 500);
        api->ReleaseTypeInfo(oti);
    }

    load_accel_lib();
    m->native_rnnt = load_native_rnnt(m->model_dir, m->vocab_size, m->joiner_dim, m->context_size);
    api->ReleaseSessionOptions(so);
    return (uint64_t)(uintptr_t)m;

fail:
    if (so) api->ReleaseSessionOptions(so);
    if (m->enc_sess) api->ReleaseSession(m->enc_sess);
    if (m->dec_sess) api->ReleaseSession(m->dec_sess);
    if (m->join_sess) api->ReleaseSession(m->join_sess);
    free_native_rnnt(m->native_rnnt);
    free(m->enc_x_name);
    free(m->enc_out_name);
    free(m->dec_in_name);
    free(m->dec_out_name);
    free(m->join_enc_name);
    free(m->join_dec_name);
    free(m->join_out_name);
    for (size_t i = 0; i < m->num_states; i++) {
        free(m->states[i].name);
        free(m->states[i].out_name);
    }
    free(m->scratch_samples);
    free(m->scratch_feats);
    free(m->scratch_enc_out);
    free(m);
    return 0;
}

void kiri_ort_model_destroy(uint64_t model_h) {
    if (!model_h) return;
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)model_h;
    const OrtApi* api = m->env->api;
    free_native_rnnt(m->native_rnnt);
    for (int32_t i = 1; i < KIRI_MAX_MPS_STREAMS; i++) {
        if (m->mps_streams[i] && g_mps_destroy) {
            g_mps_destroy(m->mps_streams[i]);
            m->mps_streams[i] = 0;
        }
    }
    for (int32_t i = 1; i <= KIRI_MAX_BATCH; i++) {
        if (m->mps_cache[i] && g_mps_destroy) {
            g_mps_destroy(m->mps_cache[i]);
            m->mps_cache[i] = 0;
        }
    }
    pthread_mutex_destroy(&m->mps_mu);
    free(m->model_dir);
    for (int32_t i = 1; i < m->enc_pool_size; i++) {
        if (m->enc_pool[i]) api->ReleaseSession(m->enc_pool[i]);
    }
    for (int32_t i = 1; i < m->dec_pool_size; i++) {
        if (m->dec_pool[i]) api->ReleaseSession(m->dec_pool[i]);
    }
    for (int32_t i = 1; i < m->join_pool_size; i++) {
        if (m->join_pool[i]) api->ReleaseSession(m->join_pool[i]);
    }
    free(m->enc_path);
    free(m->dec_path);
    free(m->join_path);
    if (m->enc_sess) api->ReleaseSession(m->enc_sess);
    if (m->dec_sess) api->ReleaseSession(m->dec_sess);
    if (m->join_sess) api->ReleaseSession(m->join_sess);
    free(m->enc_x_name);
    free(m->enc_out_name);
    free(m->dec_in_name);
    free(m->dec_out_name);
    free(m->join_enc_name);
    free(m->join_dec_name);
    free(m->join_out_name);
    for (size_t i = 0; i < m->num_states; i++) {
        free(m->states[i].name);
        free(m->states[i].out_name);
    }
    free(m->scratch_samples);
    free(m->scratch_feats);
    free(m->scratch_enc_out);
    free(m);
}

int32_t kiri_ort_model_chunk_frames(uint64_t h) { return h ? ((KiriOrtModel*)(uintptr_t)h)->chunk_frames : 0; }
int32_t kiri_ort_model_chunk_shift(uint64_t h)  { return h ? ((KiriOrtModel*)(uintptr_t)h)->chunk_shift : 0; }
int32_t kiri_ort_model_enc_out_frames(uint64_t h) { return h ? ((KiriOrtModel*)(uintptr_t)h)->enc_out_frames : 0; }
int32_t kiri_ort_model_context_size(uint64_t h) { return h ? ((KiriOrtModel*)(uintptr_t)h)->context_size : 0; }
int32_t kiri_ort_model_vocab_size(uint64_t h)   { return h ? ((KiriOrtModel*)(uintptr_t)h)->vocab_size : 0; }
int32_t kiri_ort_model_joiner_dim(uint64_t h)   { return h ? ((KiriOrtModel*)(uintptr_t)h)->joiner_dim : 0; }

static void cuda_io_destroy(
    KiriCudaIoState* cio,
    const OrtApi* api,
    size_t num_states,
    OrtValue* state_vals[2][KIRI_MAX_STATE_TENSORS]
) {
    if (!cio) return;
    for (int b = 0; b < 2; b++) {
        if (cio->bindings[b]) {
            api->ReleaseIoBinding(cio->bindings[b]);
            cio->bindings[b] = NULL;
        }
    }
    if (cio->gpu_out_val) {
        api->ReleaseValue(cio->gpu_out_val);
        cio->gpu_out_val = NULL;
    }
    if (cio->gpu_x_val) {
        api->ReleaseValue(cio->gpu_x_val);
        cio->gpu_x_val = NULL;
    }
    cio->gpu_x_ptr = NULL;
    cio->gpu_out_ptr = NULL;
    for (int b = 0; b < 2; b++) {
        for (size_t i = 0; i < num_states; i++) {
            if (state_vals[b][i]) {
                api->ReleaseValue(state_vals[b][i]);
                state_vals[b][i] = NULL;
            }
            cio->gpu_ptrs[b][i] = NULL;
        }
    }
    if (cio->alloc) {
        api->ReleaseAllocator(cio->alloc);
        cio->alloc = NULL;
    }
    if (cio->mem_info) {
        api->ReleaseMemoryInfo(cio->mem_info);
        cio->mem_info = NULL;
    }
    cio->sess = NULL;
    cio->active = 0;
}

static int cuda_io_init(
    KiriCudaIoState* cio,
    KiriOrtModel* m,
    OrtSession* sess,
    int32_t batch_size,
    OrtValue* state_vals[2][KIRI_MAX_STATE_TENSORS]
) {
    if (!cio || !m || !sess) return -1;
    if (load_cuda_rt() != 0) return -1;
    const OrtApi* api = m->env->api;
    memset(cio, 0, sizeof(*cio));

    OrtStatus* st = api->CreateMemoryInfo("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault, &cio->mem_info);
    if (st != NULL) { api->ReleaseStatus(st); goto fail; }

    st = api->CreateAllocator(sess, cio->mem_info, &cio->alloc);
    if (st != NULL) { api->ReleaseStatus(st); goto fail; }

    {
        int64_t x_dims[3] = {batch_size, m->chunk_frames, 80};
        cio->x_bytes = (size_t)batch_size * (size_t)m->chunk_frames * 80 * sizeof(float);
        st = api->CreateTensorAsOrtValue(cio->alloc, x_dims, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &cio->gpu_x_val);
        if (st != NULL) { api->ReleaseStatus(st); goto fail; }
        st = api->GetTensorMutableData(cio->gpu_x_val, &cio->gpu_x_ptr);
        if (st != NULL || !cio->gpu_x_ptr) { if (st) api->ReleaseStatus(st); goto fail; }

        int64_t out_dims[3] = {batch_size, m->enc_out_frames, m->joiner_dim};
        cio->out_bytes = (size_t)batch_size * (size_t)m->enc_out_frames * (size_t)m->joiner_dim * sizeof(float);
        st = api->CreateTensorAsOrtValue(cio->alloc, out_dims, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &cio->gpu_out_val);
        if (st != NULL) { api->ReleaseStatus(st); goto fail; }
        st = api->GetTensorMutableData(cio->gpu_out_val, &cio->gpu_out_ptr);
        if (st != NULL || !cio->gpu_out_ptr) { if (st) api->ReleaseStatus(st); goto fail; }
    }

    for (int b = 0; b < 2; b++) {
        for (size_t i = 0; i < m->num_states; i++) {
            StateSpec* sp = &m->states[i];
            int64_t dims[8];
            memcpy(dims, sp->dims, sizeof(dims));
            if (batch_size > 1) {
                int axis = sp->batch_axis >= 0 ? sp->batch_axis : 0;
                dims[axis] = (int64_t)batch_size;
            }
            size_t total_bytes = sp->byte_size * (size_t)(batch_size > 1 ? batch_size : 1);
            st = api->CreateTensorAsOrtValue(
                cio->alloc, dims, sp->ndims, sp->elem_type, &state_vals[b][i]
            );
            if (st != NULL) { api->ReleaseStatus(st); goto fail; }

            void* dev_ptr = NULL;
            st = api->GetTensorMutableData(state_vals[b][i], &dev_ptr);
            if (st != NULL || !dev_ptr) {
                if (st) api->ReleaseStatus(st);
                goto fail;
            }
            if (g_cuda_memset(dev_ptr, 0, total_bytes) != 0) goto fail;
            cio->gpu_ptrs[b][i] = dev_ptr;
            cio->state_bytes[i] = total_bytes;
        }
    }
    if (g_cuda_device_sync) g_cuda_device_sync();
    {
        const char* cg_env = getenv("KIRI_TRT_CUDA_GRAPH");
        cio->fixed_bank = (m->provider_id == 4 && cg_env && cg_env[0] == '1') ? 1 : 0;
    }

    for (int b = 0; b < 2; b++) {
        int cur = b;
        int nxt = b ^ 1;
        st = api->CreateIoBinding(sess, &cio->bindings[b]);
        if (st != NULL) { api->ReleaseStatus(st); goto fail; }

        st = api->BindInput(cio->bindings[b], m->enc_x_name, cio->gpu_x_val);
        if (st != NULL) { api->ReleaseStatus(st); goto fail; }
        st = api->BindOutput(cio->bindings[b], m->enc_out_name, cio->gpu_out_val);
        if (st != NULL) { api->ReleaseStatus(st); goto fail; }

        for (size_t i = 0; i < m->num_states; i++) {
            st = api->BindInput(cio->bindings[b], m->enc_in_names[i + 1], state_vals[cur][i]);
            if (st != NULL) { api->ReleaseStatus(st); goto fail; }
            st = api->BindOutput(cio->bindings[b], m->enc_out_names[i + 1], state_vals[nxt][i]);
            if (st != NULL) { api->ReleaseStatus(st); goto fail; }
        }
    }

    cio->sess = sess;
    cio->active = 1;
    return 0;

fail:
    cuda_io_destroy(cio, api, m->num_states, state_vals);
    return -1;
}

static uint64_t kiri_ort_stream_create_with_sess(uint64_t model_h, OrtSession* enc_sess) {
    if (!model_h) return 0;
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)model_h;
    const OrtApi* api = m->env->api;
    OrtMemoryInfo* mem = m->env->mem_info;
    if (!enc_sess) enc_sess = m->enc_sess;

    KiriOrtStream* s = (KiriOrtStream*)calloc(1, sizeof(KiriOrtStream));
    if (!s) return 0;
    s->model = m;
    s->active_bank = 0;

    {
        size_t x_elems = (size_t)m->chunk_frames * 80;
        s->enc_x_buf = (float*)calloc(x_elems, sizeof(float));
        int64_t x_dims[3] = {1, m->chunk_frames, 80};
        OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
            mem, s->enc_x_buf, x_elems * sizeof(float), x_dims, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &s->enc_x_val
        );
        if (st != NULL) { api->ReleaseStatus(st); goto fail; }

        size_t out_elems = (size_t)m->enc_out_frames * (size_t)m->joiner_dim;
        s->enc_out_buf = (float*)calloc(out_elems, sizeof(float));
        int64_t out_dims[3] = {1, m->enc_out_frames, m->joiner_dim};
        st = api->CreateTensorWithDataAsOrtValue(
            mem, s->enc_out_buf, out_elems * sizeof(float), out_dims, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &s->enc_out_val
        );
        if (st != NULL) { api->ReleaseStatus(st); goto fail; }
    }

    int cuda_ok = 0;
    if ((m->provider_id == 2 || m->provider_id == 4) && m->cuda_ep_active && enc_sess) {
        cuda_ok = (cuda_io_init(&s->cuda_io, m, enc_sess, 1, s->state_vals) == 0);
    }
    if (!cuda_ok) {
        for (int b = 0; b < 2; b++) {
            for (size_t i = 0; i < m->num_states; i++) {
                StateSpec* sp = &m->states[i];
                void* buf = calloc(1, sp->byte_size);
                if (!buf) goto fail;
                s->state_bufs[b][i] = buf;
                OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
                    mem, buf, sp->byte_size, sp->dims, sp->ndims, sp->elem_type, &s->state_vals[b][i]
                );
                if (st != NULL) { api->ReleaseStatus(st); goto fail; }
            }
        }
    }

    {
        s->dec_y_buf = (int64_t*)calloc((size_t)m->context_size, sizeof(int64_t));
        int64_t y_dims[2] = {1, m->context_size};
        OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
            mem, s->dec_y_buf, (size_t)m->context_size * sizeof(int64_t), y_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &s->dec_y_val
        );
        if (st != NULL) { api->ReleaseStatus(st); goto fail; }

        s->dec_out_buf = (float*)calloc((size_t)m->joiner_dim, sizeof(float));
        int64_t do_dims[2] = {1, m->joiner_dim};
        st = api->CreateTensorWithDataAsOrtValue(
            mem, s->dec_out_buf, (size_t)m->joiner_dim * sizeof(float), do_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &s->dec_out_val
        );
        if (st != NULL) { api->ReleaseStatus(st); goto fail; }
    }

    {
        s->join_enc_buf = (float*)calloc((size_t)KIRI_MAX_BEAM * (size_t)m->joiner_dim, sizeof(float));
        s->join_dec_buf = (float*)calloc((size_t)KIRI_MAX_BEAM * (size_t)m->joiner_dim, sizeof(float));
        s->join_out_buf = (float*)calloc((size_t)KIRI_MAX_BEAM * (size_t)m->vocab_size, sizeof(float));
        int64_t je_dims[2] = {1, m->joiner_dim};
        int64_t jo_dims[2] = {1, m->vocab_size};
        OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
            mem, s->join_enc_buf, (size_t)m->joiner_dim * sizeof(float), je_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &s->join_enc_val1
        );
        if (st != NULL) { api->ReleaseStatus(st); goto fail; }
        st = api->CreateTensorWithDataAsOrtValue(
            mem, s->join_dec_buf, (size_t)m->joiner_dim * sizeof(float), je_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &s->join_dec_val1
        );
        if (st != NULL) { api->ReleaseStatus(st); goto fail; }
        st = api->CreateTensorWithDataAsOrtValue(
            mem, s->join_out_buf, (size_t)m->vocab_size * sizeof(float), jo_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &s->join_out_val1
        );
        if (st != NULL) { api->ReleaseStatus(st); goto fail; }
    }

    return (uint64_t)(uintptr_t)s;

fail:
    if (s->join_out_val1) api->ReleaseValue(s->join_out_val1);
    if (s->join_dec_val1) api->ReleaseValue(s->join_dec_val1);
    if (s->join_enc_val1) api->ReleaseValue(s->join_enc_val1);
    free(s->join_out_buf);
    free(s->join_dec_buf);
    free(s->join_enc_buf);
    if (s->dec_out_val) api->ReleaseValue(s->dec_out_val);
    if (s->dec_y_val) api->ReleaseValue(s->dec_y_val);
    free(s->dec_out_buf);
    free(s->dec_y_buf);
    if (s->cuda_io.active) {
        cuda_io_destroy(&s->cuda_io, api, m->num_states, s->state_vals);
    } else {
        for (int b = 0; b < 2; b++) {
            for (size_t i = 0; i < m->num_states; i++) {
                if (s->state_vals[b][i]) api->ReleaseValue(s->state_vals[b][i]);
                free(s->state_bufs[b][i]);
            }
        }
    }
    if (s->enc_out_val) api->ReleaseValue(s->enc_out_val);
    if (s->enc_x_val) api->ReleaseValue(s->enc_x_val);
    free(s->enc_out_buf);
    free(s->enc_x_buf);
    free(s);
    return 0;
}

uint64_t kiri_ort_stream_create(uint64_t model_h) {
    if (!model_h) return 0;
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)model_h;
    return kiri_ort_stream_create_with_sess(model_h, m->enc_sess);
}

void kiri_ort_stream_reset(uint64_t stream_h) {
    if (!stream_h) return;
    KiriOrtStream* s = (KiriOrtStream*)(uintptr_t)stream_h;
    KiriOrtModel* m = s->model;
    s->mps_needs_reset = 1;
    if (s->mps_handle && g_mps_reset_all) {
        pthread_mutex_lock(&m->mps_mu);
        g_mps_reset_all(s->mps_handle);
        pthread_mutex_unlock(&m->mps_mu);
        s->mps_needs_reset = 0;
    }
    s->active_bank = 0;
    if (s->cuda_io.active) {
        for (size_t i = 0; i < m->num_states; i++) {
            g_cuda_memset(s->cuda_io.gpu_ptrs[0][i], 0, m->states[i].byte_size);
        }
        if (g_cuda_device_sync) g_cuda_device_sync();
    } else {
        for (size_t i = 0; i < m->num_states; i++) {
            memset(s->state_bufs[0][i], 0, m->states[i].byte_size);
        }
    }
}

void kiri_ort_stream_destroy(uint64_t stream_h) {
    if (!stream_h) return;
    KiriOrtStream* s = (KiriOrtStream*)(uintptr_t)stream_h;
    KiriOrtModel* m = s->model;
    const OrtApi* api = m->env->api;
    if (s->join_out_val1) api->ReleaseValue(s->join_out_val1);
    if (s->join_dec_val1) api->ReleaseValue(s->join_dec_val1);
    if (s->join_enc_val1) api->ReleaseValue(s->join_enc_val1);
    free(s->join_out_buf);
    free(s->join_dec_buf);
    free(s->join_enc_buf);
    if (s->dec_out_val) api->ReleaseValue(s->dec_out_val);
    if (s->dec_y_val) api->ReleaseValue(s->dec_y_val);
    free(s->dec_out_buf);
    free(s->dec_y_buf);
    if (s->cuda_io.active) {
        cuda_io_destroy(&s->cuda_io, api, m->num_states, s->state_vals);
    } else {
        for (int b = 0; b < 2; b++) {
            for (size_t i = 0; i < m->num_states; i++) {
                if (s->state_vals[b][i]) api->ReleaseValue(s->state_vals[b][i]);
                free(s->state_bufs[b][i]);
            }
        }
    }
    if (s->enc_out_val) api->ReleaseValue(s->enc_out_val);
    if (s->enc_x_val) api->ReleaseValue(s->enc_x_val);
    free(s->enc_out_buf);
    free(s->enc_x_buf);
    free(s);
}

static int32_t stream_encode_chunk_with_sess(
    uint64_t stream_h,
    OrtSession* sess,
    const float* feats, size_t feats_len,
    float* enc_out, size_t enc_out_len
) {
    if (!stream_h || !sess || !feats || !enc_out) return -1;
    KiriOrtStream* s = (KiriOrtStream*)(uintptr_t)stream_h;
    KiriOrtModel* m = s->model;
    const OrtApi* api = m->env->api;

    size_t expected_in = (size_t)m->chunk_frames * 80;
    size_t expected_out = (size_t)m->enc_out_frames * (size_t)m->joiner_dim;
    if (feats_len < expected_in || enc_out_len < expected_out) return -2;

    if (m->provider_id == 3) {
        if (!s->mps_handle) {
            s->mps_handle = get_or_load_mps(m, 1);
            s->mps_needs_reset = 1;
        }
        if (s->mps_handle && g_mps_encode_chunk) {
            pthread_mutex_lock(&m->mps_mu);
            if (s->mps_needs_reset && g_mps_reset_all) {
                g_mps_reset_all(s->mps_handle);
                s->mps_needs_reset = 0;
            }
            int32_t rc = g_mps_encode_chunk(s->mps_handle, feats, enc_out);
            pthread_mutex_unlock(&m->mps_mu);
            return rc >= 0 ? m->enc_out_frames : -3;
        }
    }

    int cur = s->active_bank;
    int nxt = cur ^ 1;
    if (s->cuda_io.active && sess == s->cuda_io.sess) {
        if (g_cuda_memcpy(s->cuda_io.gpu_x_ptr, feats, expected_in * sizeof(float), 1) != 0) return -3;
        int bind_idx = s->cuda_io.fixed_bank ? 0 : cur;
        OrtIoBinding* io = s->cuda_io.bindings[bind_idx];
        OrtStatus* st = api->RunWithBinding(sess, NULL, io);
        if (check_status(api, st, s->last_error, sizeof(s->last_error)) != 0) return -3;
        st = api->SynchronizeBoundOutputs(io);
        if (check_status(api, st, s->last_error, sizeof(s->last_error)) != 0) return -3;
        if (g_cuda_memcpy(enc_out, s->cuda_io.gpu_out_ptr, expected_out * sizeof(float), 2) != 0) return -3;
        if (s->cuda_io.fixed_bank) {
            for (size_t i = 0; i < m->num_states; i++) {
                if (g_cuda_memcpy(s->cuda_io.gpu_ptrs[0][i], s->cuda_io.gpu_ptrs[1][i], s->cuda_io.state_bytes[i], 3) != 0) return -3;
            }
            if (g_cuda_device_sync) g_cuda_device_sync();
            s->active_bank = 0;
        } else {
            s->active_bank = nxt;
        }
        return m->enc_out_frames;
    } else {
        memcpy(s->enc_x_buf, feats, expected_in * sizeof(float));
        const OrtValue* inputs[KIRI_MAX_STATE_TENSORS + 1];
        OrtValue* outputs[KIRI_MAX_STATE_TENSORS + 1];

        inputs[0] = s->enc_x_val;
        outputs[0] = s->enc_out_val;
        for (size_t i = 0; i < m->num_states; i++) {
            inputs[i + 1] = s->state_vals[cur][i];
            outputs[i + 1] = s->state_vals[nxt][i];
        }

        OrtStatus* st = api->Run(
            sess, NULL,
            m->enc_in_names, inputs, m->num_states + 1,
            m->enc_out_names, m->num_states + 1, outputs
        );
        if (check_status(api, st, s->last_error, sizeof(s->last_error)) != 0) return -3;
        memcpy(enc_out, s->enc_out_buf, expected_out * sizeof(float));
    }

    s->active_bank = nxt;
    return m->enc_out_frames;
}

int32_t kiri_ort_stream_encode_chunk(
    uint64_t stream_h,
    const float* feats, size_t feats_len,
    float* enc_out, size_t enc_out_len
) {
    if (!stream_h) return -1;
    KiriOrtStream* s = (KiriOrtStream*)(uintptr_t)stream_h;
    return stream_encode_chunk_with_sess(stream_h, s->model->enc_sess, feats, feats_len, enc_out, enc_out_len);
}

// ============================================================================
// Dynamic multi-stream batched encoder (N concurrent streams per ORT Run call)
// ============================================================================

static uint64_t kiri_ort_batch_create_with_sess(
    uint64_t model_h,
    int32_t batch_size,
    int32_t force_cpu,
    OrtSession* enc_sess
) {
    if (!model_h || batch_size <= 0 || batch_size > KIRI_MAX_BATCH) return 0;
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)model_h;
    const OrtApi* api = m->env->api;
    OrtMemoryInfo* mem = m->env->mem_info;
    if (!enc_sess) enc_sess = m->enc_sess;

    KiriOrtBatch* bt = (KiriOrtBatch*)calloc(1, sizeof(KiriOrtBatch));
    if (!bt) return 0;
    bt->model = m;
    bt->batch_size = batch_size;
    bt->active_bank = 0;
    if (!force_cpu && (m->provider_id == 3 || m->provider_id == 5)) {
        bt->mps_handle = get_or_load_mps(m, batch_size);
        if (bt->mps_handle && g_mps_reset_all) {
            pthread_mutex_lock(&m->mps_mu);
            g_mps_reset_all(bt->mps_handle);
            pthread_mutex_unlock(&m->mps_mu);
            return (uint64_t)(uintptr_t)bt;
        }
    }

    {
        size_t x_elems = (size_t)batch_size * (size_t)m->chunk_frames * 80;
        bt->enc_x_buf = (float*)calloc(x_elems, sizeof(float));
        int64_t x_dims[3] = {batch_size, m->chunk_frames, 80};
        OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
            mem, bt->enc_x_buf, x_elems * sizeof(float), x_dims, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &bt->enc_x_val
        );
        if (st != NULL) { api->ReleaseStatus(st); goto fail; }

        size_t out_elems = (size_t)batch_size * (size_t)m->enc_out_frames * (size_t)m->joiner_dim;
        bt->enc_out_buf = (float*)calloc(out_elems, sizeof(float));
        int64_t out_dims[3] = {batch_size, m->enc_out_frames, m->joiner_dim};
        st = api->CreateTensorWithDataAsOrtValue(
            mem, bt->enc_out_buf, out_elems * sizeof(float), out_dims, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &bt->enc_out_val
        );
        if (st != NULL) { api->ReleaseStatus(st); goto fail; }
    }

    int cuda_ok = 0;
    if (!force_cpu && (m->provider_id == 2 || m->provider_id == 4) && m->cuda_ep_active && enc_sess) {
        cuda_ok = (cuda_io_init(&bt->cuda_io, m, enc_sess, batch_size, bt->state_vals) == 0);
    }
    if (!cuda_ok) {
        for (int b = 0; b < 2; b++) {
            for (size_t i = 0; i < m->num_states; i++) {
                StateSpec* sp = &m->states[i];
                int64_t dims[8];
                memcpy(dims, sp->dims, sizeof(dims));
                int axis = sp->batch_axis >= 0 ? sp->batch_axis : 0;
                dims[axis] = (int64_t)batch_size;
                size_t total_bytes = sp->byte_size * (size_t)batch_size;
                void* buf = calloc(1, total_bytes);
                if (!buf) goto fail;
                bt->state_bufs[b][i] = buf;
                OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
                    mem, buf, total_bytes, dims, sp->ndims, sp->elem_type, &bt->state_vals[b][i]
                );
                if (st != NULL) { api->ReleaseStatus(st); goto fail; }
            }
        }
    }

    return (uint64_t)(uintptr_t)bt;

fail:
    if (bt->cuda_io.active) {
        cuda_io_destroy(&bt->cuda_io, api, m->num_states, bt->state_vals);
    } else {
        for (int b = 0; b < 2; b++) {
            for (size_t i = 0; i < m->num_states; i++) {
                if (bt->state_vals[b][i]) api->ReleaseValue(bt->state_vals[b][i]);
                free(bt->state_bufs[b][i]);
            }
        }
    }
    if (bt->enc_out_val) api->ReleaseValue(bt->enc_out_val);
    if (bt->enc_x_val) api->ReleaseValue(bt->enc_x_val);
    free(bt->enc_out_buf);
    free(bt->enc_x_buf);
    free(bt);
    return 0;
}

uint64_t kiri_ort_batch_create(uint64_t model_h, int32_t batch_size) {
    if (!model_h) return 0;
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)model_h;
    return kiri_ort_batch_create_with_sess(model_h, batch_size, 0, m->enc_sess);
}

static void batch_reset_slot_internal(KiriOrtBatch* bt, int32_t slot_idx, int sync_cuda) {
    if (!bt || slot_idx < 0 || slot_idx >= bt->batch_size) return;
    KiriOrtModel* m = bt->model;
    if (bt->mps_handle && g_mps_reset_slot) {
        pthread_mutex_lock(&m->mps_mu);
        g_mps_reset_slot(bt->mps_handle, slot_idx);
        pthread_mutex_unlock(&m->mps_mu);
        return;
    }
    int cur = bt->active_bank;
    size_t N = (size_t)bt->batch_size;
    size_t slot = (size_t)slot_idx;

    for (size_t i = 0; i < m->num_states; i++) {
        StateSpec* sp = &m->states[i];
        int axis = sp->batch_axis >= 0 ? sp->batch_axis : 0;
        size_t esz = elem_size_of(sp->elem_type);
        size_t outer = 1;
        for (int d = 0; d < axis; d++) outer *= (size_t)sp->dims[d];
        size_t inner = 1;
        for (size_t d = (size_t)axis + 1; d < sp->ndims; d++) inner *= (size_t)sp->dims[d];
        size_t inner_bytes = inner * esz;
        if (bt->cuda_io.active) {
            uint8_t* base = (uint8_t*)bt->cuda_io.gpu_ptrs[cur][i];
            if (outer == 1) {
                g_cuda_memset(base + slot * inner_bytes, 0, inner_bytes);
            } else if (g_cuda_memset_2d) {
                g_cuda_memset_2d(base + slot * inner_bytes, N * inner_bytes, 0, inner_bytes, outer);
            } else {
                for (size_t o = 0; o < outer; o++) {
                    g_cuda_memset(base + (o * N + slot) * inner_bytes, 0, inner_bytes);
                }
            }
        } else {
            uint8_t* base = (uint8_t*)bt->state_bufs[cur][i];
            for (size_t o = 0; o < outer; o++) {
                memset(base + (o * N + slot) * inner_bytes, 0, inner_bytes);
            }
        }
    }
    if (sync_cuda && bt->cuda_io.active && g_cuda_device_sync) {
        g_cuda_device_sync();
    }
}

void kiri_ort_batch_reset_slot(uint64_t batch_h, int32_t slot_idx) {
    if (!batch_h) return;
    batch_reset_slot_internal((KiriOrtBatch*)(uintptr_t)batch_h, slot_idx, 1);
}

void kiri_ort_batch_destroy(uint64_t batch_h) {
    if (!batch_h) return;
    KiriOrtBatch* bt = (KiriOrtBatch*)(uintptr_t)batch_h;
    KiriOrtModel* m = bt->model;
    const OrtApi* api = m->env->api;
    if (bt->cuda_io.active) {
        cuda_io_destroy(&bt->cuda_io, api, m->num_states, bt->state_vals);
    } else {
        for (int b = 0; b < 2; b++) {
            for (size_t i = 0; i < m->num_states; i++) {
                if (bt->state_vals[b][i]) api->ReleaseValue(bt->state_vals[b][i]);
                free(bt->state_bufs[b][i]);
            }
        }
    }
    if (bt->enc_out_val) api->ReleaseValue(bt->enc_out_val);
    if (bt->enc_x_val) api->ReleaseValue(bt->enc_x_val);
    free(bt->enc_out_buf);
    free(bt->enc_x_buf);
    free(bt);
}

static int32_t batch_encode_chunk_with_sess(
    uint64_t batch_h,
    OrtSession* sess,
    const float* feats, size_t feats_len,
    float* enc_out, size_t enc_out_len
) {
    if (!batch_h || !sess || !feats || !enc_out) return -1;
    KiriOrtBatch* bt = (KiriOrtBatch*)(uintptr_t)batch_h;
    KiriOrtModel* m = bt->model;
    const OrtApi* api = m->env->api;

    size_t N = (size_t)bt->batch_size;
    size_t expected_in = N * (size_t)m->chunk_frames * 80;
    size_t expected_out = N * (size_t)m->enc_out_frames * (size_t)m->joiner_dim;
    if (feats_len < expected_in || enc_out_len < expected_out) return -2;

    if (bt->mps_handle && g_mps_encode_chunk) {
        pthread_mutex_lock(&m->mps_mu);
        int32_t rc = g_mps_encode_chunk(bt->mps_handle, feats, enc_out);
        pthread_mutex_unlock(&m->mps_mu);
        return rc >= 0 ? m->enc_out_frames : -3;
    }

    int cur = bt->active_bank;
    int nxt = cur ^ 1;
    if (bt->cuda_io.active && sess == bt->cuda_io.sess) {
        if (g_cuda_memcpy(bt->cuda_io.gpu_x_ptr, feats, expected_in * sizeof(float), 1) != 0) return -3;
        int bind_idx = bt->cuda_io.fixed_bank ? 0 : cur;
        OrtIoBinding* io = bt->cuda_io.bindings[bind_idx];
        OrtStatus* st = api->RunWithBinding(sess, NULL, io);
        if (check_status(api, st, bt->last_error, sizeof(bt->last_error)) != 0) return -3;
        st = api->SynchronizeBoundOutputs(io);
        if (check_status(api, st, bt->last_error, sizeof(bt->last_error)) != 0) return -3;
        if (g_cuda_memcpy(enc_out, bt->cuda_io.gpu_out_ptr, expected_out * sizeof(float), 2) != 0) return -3;
        if (bt->cuda_io.fixed_bank) {
            for (size_t i = 0; i < m->num_states; i++) {
                if (g_cuda_memcpy(bt->cuda_io.gpu_ptrs[0][i], bt->cuda_io.gpu_ptrs[1][i], bt->cuda_io.state_bytes[i], 3) != 0) return -3;
            }
            if (g_cuda_device_sync) g_cuda_device_sync();
            bt->active_bank = 0;
        } else {
            bt->active_bank = nxt;
        }
        return m->enc_out_frames;
    } else {
        memcpy(bt->enc_x_buf, feats, expected_in * sizeof(float));
        const OrtValue* inputs[KIRI_MAX_STATE_TENSORS + 1];
        OrtValue* outputs[KIRI_MAX_STATE_TENSORS + 1];

        inputs[0] = bt->enc_x_val;
        outputs[0] = bt->enc_out_val;
        for (size_t i = 0; i < m->num_states; i++) {
            inputs[i + 1] = bt->state_vals[cur][i];
            outputs[i + 1] = bt->state_vals[nxt][i];
        }

        OrtStatus* st = api->Run(
            sess, NULL,
            m->enc_in_names, inputs, m->num_states + 1,
            m->enc_out_names, m->num_states + 1, outputs
        );
        if (check_status(api, st, bt->last_error, sizeof(bt->last_error)) != 0) return -3;
    }

    bt->active_bank = nxt;
    memcpy(enc_out, bt->enc_out_buf, expected_out * sizeof(float));
    return m->enc_out_frames;
}

int32_t kiri_ort_batch_encode_chunk(
    uint64_t batch_h,
    const float* feats, size_t feats_len,
    float* enc_out, size_t enc_out_len
) {
    if (!batch_h) return -1;
    KiriOrtBatch* bt = (KiriOrtBatch*)(uintptr_t)batch_h;
    return batch_encode_chunk_with_sess(batch_h, bt->model->enc_sess, feats, feats_len, enc_out, enc_out_len);
}

int32_t kiri_ort_stream_decode(
    uint64_t stream_h,
    const int64_t* y, size_t y_len,
    float* dec_out, size_t dec_out_len
) {
    if (!stream_h || !y || !dec_out) return -1;
    KiriOrtStream* s = (KiriOrtStream*)(uintptr_t)stream_h;
    KiriOrtModel* m = s->model;
    const OrtApi* api = m->env->api;

    if (y_len < (size_t)m->context_size || dec_out_len < (size_t)m->joiner_dim) return -2;
    memcpy(s->dec_y_buf, y, (size_t)m->context_size * sizeof(int64_t));

    const char* in_names[1] = { m->dec_in_name };
    const char* out_names[1] = { m->dec_out_name };
    const OrtValue* inputs[1] = { s->dec_y_val };
    OrtValue* outputs[1] = { s->dec_out_val };

    OrtStatus* st = api->Run(m->dec_sess, NULL, in_names, inputs, 1, out_names, 1, outputs);
    if (check_status(api, st, s->last_error, sizeof(s->last_error)) != 0) return -3;

    memcpy(dec_out, s->dec_out_buf, (size_t)m->joiner_dim * sizeof(float));
    return m->joiner_dim;
}

int32_t kiri_ort_stream_join(
    uint64_t stream_h,
    const float* enc_frame, size_t enc_len,
    const float* dec_batch, size_t dec_len,
    int32_t batch_n,
    float* logits_out, size_t logits_len
) {
    if (!stream_h || !enc_frame || !dec_batch || !logits_out || batch_n <= 0 || batch_n > KIRI_MAX_BEAM) return -1;
    KiriOrtStream* s = (KiriOrtStream*)(uintptr_t)stream_h;
    KiriOrtModel* m = s->model;
    const OrtApi* api = m->env->api;
    size_t d = (size_t)m->joiner_dim;
    size_t v = (size_t)m->vocab_size;

    if (enc_len < d || dec_len < (size_t)batch_n * d || logits_len < (size_t)batch_n * v) return -2;

    const char* in_names[2] = { m->join_enc_name, m->join_dec_name };
    const char* out_names[1] = { m->join_out_name };

    if (batch_n == 1) {
        memcpy(s->join_enc_buf, enc_frame, d * sizeof(float));
        memcpy(s->join_dec_buf, dec_batch, d * sizeof(float));
        const OrtValue* inputs[2] = { s->join_enc_val1, s->join_dec_val1 };
        OrtValue* outputs[1] = { s->join_out_val1 };
        OrtStatus* st = api->Run(m->join_sess, NULL, in_names, inputs, 2, out_names, 1, outputs);
        if (check_status(api, st, s->last_error, sizeof(s->last_error)) != 0) return -3;
        memcpy(logits_out, s->join_out_buf, v * sizeof(float));
        return (int32_t)v;
    }

    for (int32_t b = 0; b < batch_n; b++) {
        memcpy(s->join_enc_buf + (size_t)b * d, enc_frame, d * sizeof(float));
    }
    memcpy(s->join_dec_buf, dec_batch, (size_t)batch_n * d * sizeof(float));

    OrtMemoryInfo* mem = m->env->mem_info;
    int64_t in_dims[2] = { batch_n, (int64_t)d };
    int64_t out_dims[2] = { batch_n, (int64_t)v };
    OrtValue* je = NULL;
    OrtValue* jd = NULL;
    OrtValue* jo = NULL;
    OrtStatus* st = api->CreateTensorWithDataAsOrtValue(mem, s->join_enc_buf, (size_t)batch_n * d * sizeof(float), in_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &je);
    if (st) { api->ReleaseStatus(st); return -4; }
    st = api->CreateTensorWithDataAsOrtValue(mem, s->join_dec_buf, (size_t)batch_n * d * sizeof(float), in_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &jd);
    if (st) { api->ReleaseValue(je); api->ReleaseStatus(st); return -4; }
    st = api->CreateTensorWithDataAsOrtValue(mem, s->join_out_buf, (size_t)batch_n * v * sizeof(float), out_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &jo);
    if (st) { api->ReleaseValue(je); api->ReleaseValue(jd); api->ReleaseStatus(st); return -4; }

    const OrtValue* inputs[2] = { je, jd };
    OrtValue* outputs[1] = { jo };
    st = api->Run(m->join_sess, NULL, in_names, inputs, 2, out_names, 1, outputs);
    int rc = check_status(api, st, s->last_error, sizeof(s->last_error));
    api->ReleaseValue(je);
    api->ReleaseValue(jd);
    api->ReleaseValue(jo);
    if (rc != 0) return -3;

    memcpy(logits_out, s->join_out_buf, (size_t)batch_n * v * sizeof(float));
    return batch_n * (int32_t)v;
}

uint64_t kiri_ort_get_peak_rss_kb(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0;
#if defined(__APPLE__)
    return (uint64_t)(ru.ru_maxrss / 1024);
#else
    return (uint64_t)ru.ru_maxrss;
#endif
}

uint64_t kiri_ort_get_cpu_time_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int32_t kiri_ort_num_cpus(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int32_t)n : 1;
}

static OrtSession* create_extra_session(KiriOrtModel* m, const char* path, int32_t num_threads) {
    if (!path) return NULL;
    const OrtApi* api = m->env->api;
    OrtSessionOptions* so = NULL;
    if (api->CreateSessionOptions(&so) != NULL) return NULL;
    api->SetIntraOpNumThreads(so, num_threads > 0 ? num_threads : 1);
    api->SetInterOpNumThreads(so, 1);
    GraphOptimizationLevel opt_lvl = ORT_ENABLE_ALL;
    if (m->saved_opt == 0) opt_lvl = ORT_DISABLE_ALL;
    else if (m->saved_opt == 1) opt_lvl = ORT_ENABLE_BASIC;
    else if (m->saved_opt == 2) opt_lvl = ORT_ENABLE_EXTENDED;
    api->SetSessionGraphOptimizationLevel(so, opt_lvl);
    api->SetSessionLogSeverityLevel(so, 3);
    if (m->saved_spin) {
        OrtStatus* sp_st = api->AddSessionConfigEntry(so, "session.intra_op.allow_spinning", "0");
        if (sp_st) api->ReleaseStatus(sp_st);
    }
    OrtSession* sess = NULL;
    OrtStatus* st = api->CreateSession(m->env->env, path, so, &sess);
    api->ReleaseSessionOptions(so);
    if (st != NULL) {
        api->ReleaseStatus(st);
        return NULL;
    }
    return sess;
}

static OrtSession* create_extra_enc_session_ex(KiriOrtModel* m, int force_cpu) {
    if (!m || !m->enc_path) return NULL;
    if (force_cpu || (m->provider_id != 2 && m->provider_id != 4)) {
        return create_extra_session(m, m->enc_path, m->saved_threads);
    }
    const OrtApi* api = m->env->api;
    OrtSessionOptions* so = NULL;
    if (api->CreateSessionOptions(&so) != NULL) return NULL;
    api->SetIntraOpNumThreads(so, m->saved_threads > 0 ? m->saved_threads : 1);
    api->SetInterOpNumThreads(so, 1);
    GraphOptimizationLevel opt_lvl = ORT_ENABLE_ALL;
    if (m->saved_opt == 0) opt_lvl = ORT_DISABLE_ALL;
    else if (m->saved_opt == 1) opt_lvl = ORT_ENABLE_BASIC;
    else if (m->saved_opt == 2) opt_lvl = ORT_ENABLE_EXTENDED;
    api->SetSessionGraphOptimizationLevel(so, opt_lvl);
    api->SetSessionLogSeverityLevel(so, 3);
    if (m->saved_spin) {
        OrtStatus* sp_st = api->AddSessionConfigEntry(so, "session.intra_op.allow_spinning", "0");
        if (sp_st) api->ReleaseStatus(sp_st);
    }
    OrtStatus* ep_st = (m->provider_id == 2)
        ? append_cuda_ep_v2(api, so, 1)
        : append_tensorrt_ep_v2(api, so);
    if (ep_st) {
        api->ReleaseStatus(ep_st);
    }
    OrtSession* sess = NULL;
    OrtStatus* st = api->CreateSession(m->env->env, m->enc_path, so, &sess);
    api->ReleaseSessionOptions(so);
    if (st != NULL) {
        api->ReleaseStatus(st);
        return create_extra_session(m, m->enc_path, m->saved_threads);
    }
    return sess;
}

static OrtSession* create_extra_enc_session(KiriOrtModel* m) {
    return create_extra_enc_session_ex(m, 0);
}

typedef struct {
    KiriOrtModel* m;
    float blank_penalty;
    const float* all_enc_out;
    const uint64_t* out_offsets;
    const uint64_t* n_out_frames;
    int64_t* out_tokens;
    uint64_t* out_tok_lens;
    uint64_t max_toks_per_stream;

    size_t* items;
    size_t cap;
    size_t head;
    size_t tail;
    int done;
    int32_t error_code;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} ReadyDecodeQueue;

static void ready_q_push(ReadyDecodeQueue* q, size_t stream_idx) {
    if (!q) return;
    pthread_mutex_lock(&q->mu);
    if (q->tail < q->cap) {
        q->items[q->tail++] = stream_idx;
    }
    pthread_cond_signal(&q->cv);
    pthread_mutex_unlock(&q->mu);
}

static void ready_q_finish(ReadyDecodeQueue* q) {
    if (!q) return;
    pthread_mutex_lock(&q->mu);
    q->done = 1;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
}

typedef struct {
    uint64_t model_h;
    const float* all_feats;
    const uint64_t* feat_offsets;
    const uint64_t* n_frames;
    float* all_enc_out;
    const uint64_t* out_offsets;
    size_t n_streams;
    size_t next_stream;
    size_t tail_stream;
    pthread_mutex_t sched_mu;
    int32_t error_code;
    ReadyDecodeQueue* decode_q;
    const uint64_t* fbank_ready_frames;
} ParallelEncodeCtx;

static inline void wait_fbank_frames(ParallelEncodeCtx* ctx, size_t idx, size_t need_frames) {
    if (!ctx->fbank_ready_frames) return;
    while (__atomic_load_n(&ctx->fbank_ready_frames[idx], __ATOMIC_ACQUIRE) < (uint64_t)need_frames) {
        sched_yield();
    }
}

static int claim_next_stream(ParallelEncodeCtx* ctx, int from_tail, size_t* out_idx) {
    pthread_mutex_lock(&ctx->sched_mu);
    if (ctx->next_stream >= ctx->tail_stream) {
        pthread_mutex_unlock(&ctx->sched_mu);
        return 0;
    }
    if (from_tail) {
        ctx->tail_stream--;
        *out_idx = ctx->tail_stream;
    } else {
        *out_idx = ctx->next_stream++;
    }
    pthread_mutex_unlock(&ctx->sched_mu);
    return 1;
}

static size_t remaining_unclaimed_streams(ParallelEncodeCtx* ctx) {
    pthread_mutex_lock(&ctx->sched_mu);
    size_t rem = (ctx->tail_stream > ctx->next_stream) ? (ctx->tail_stream - ctx->next_stream) : 0;
    pthread_mutex_unlock(&ctx->sched_mu);
    return rem;
}

typedef struct {
    ParallelEncodeCtx* ctx;
    int32_t worker_id;
} ParallelWorkerArg;

static void* parallel_encode_worker(void* arg) {
    ParallelWorkerArg* wa = (ParallelWorkerArg*)arg;
    ParallelEncodeCtx* ctx = wa->ctx;
    int32_t wid = wa->worker_id;
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)ctx->model_h;
    if (wid > 0 && wid < 64 && m->enc_pool[wid] == NULL) {
        m->enc_pool[wid] = create_extra_enc_session(m);
    }
    OrtSession* sess = (wid >= 0 && wid < 64 && m->enc_pool[wid]) ? m->enc_pool[wid] : m->enc_sess;
    uint64_t sh = kiri_ort_stream_create_with_sess(ctx->model_h, sess);
    if (!sh) {
        __atomic_store_n(&ctx->error_code, -10, __ATOMIC_RELAXED);
        return NULL;
    }
    size_t cf = (size_t)m->chunk_frames;
    size_t cs = (size_t)m->chunk_shift;
    size_t chunk_in_elems = cf * 80;
    size_t chunk_out_elems = (size_t)m->enc_out_frames * (size_t)m->joiner_dim;

    while (1) {
        size_t s = __atomic_fetch_add(&ctx->next_stream, 1, __ATOMIC_RELAXED);
        if (s >= ctx->n_streams) break;
        if (__atomic_load_n(&ctx->error_code, __ATOMIC_RELAXED) != 0) break;

        kiri_ort_stream_reset(sh);
        size_t nf = (size_t)ctx->n_frames[s];
        const float* fbase = ctx->all_feats + ctx->feat_offsets[s];
        float* obase = ctx->all_enc_out + ctx->out_offsets[s];
        size_t head = 0;
        size_t chunk_idx = 0;
        while (nf >= cf && head + cf <= nf) {
            int32_t rc = stream_encode_chunk_with_sess(
                sh, sess,
                fbase + head * 80, chunk_in_elems,
                obase + chunk_idx * chunk_out_elems, chunk_out_elems
            );
            if (rc < 0) {
                __atomic_store_n(&ctx->error_code, rc, __ATOMIC_RELAXED);
                break;
            }
            head += cs;
            chunk_idx++;
        }
    }
    kiri_ort_stream_destroy(sh);
    return NULL;
}

int32_t kiri_ort_parallel_encode_streams(
    uint64_t model_h,
    int32_t num_workers,
    const float* all_feats, size_t all_feats_len,
    const uint64_t* feat_offsets, size_t n_streams,
    const uint64_t* n_frames, size_t n_frames_len,
    float* all_enc_out, size_t all_enc_out_len,
    const uint64_t* out_offsets, size_t out_offsets_len
) {
    (void)all_feats_len;
    (void)all_enc_out_len;
    if (!model_h || !all_feats || !feat_offsets || !n_frames || !all_enc_out || !out_offsets) return -1;
    if (n_streams == 0) return 0;
    if (n_frames_len < n_streams || out_offsets_len < n_streams) return -2;

    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)model_h;
    int32_t w = num_workers > 0 ? num_workers : kiri_ort_num_cpus();
    if ((size_t)w > n_streams) w = (int32_t)n_streams;
    if (w > 64) w = 64;

    if (w > m->enc_pool_size) {
        m->enc_pool_size = w;
    }

    ParallelEncodeCtx ctx;
    ctx.model_h = model_h;
    ctx.all_feats = all_feats;
    ctx.feat_offsets = feat_offsets;
    ctx.n_frames = n_frames;
    ctx.all_enc_out = all_enc_out;
    ctx.out_offsets = out_offsets;
    ctx.n_streams = n_streams;
    ctx.next_stream = 0;
    ctx.error_code = 0;

    ParallelWorkerArg wargs[64];
    if (w <= 1) {
        wargs[0].ctx = &ctx;
        wargs[0].worker_id = 0;
        parallel_encode_worker(&wargs[0]);
        return ctx.error_code;
    }

    pthread_t threads[64];
    int32_t spawned = 0;
    for (int32_t i = 0; i < w; i++) {
        wargs[i].ctx = &ctx;
        wargs[i].worker_id = i;
        if (pthread_create(&threads[i], NULL, parallel_encode_worker, &wargs[i]) == 0) {
            spawned++;
        }
    }
    for (int32_t i = 0; i < spawned; i++) {
        pthread_join(threads[i], NULL);
    }
    return ctx.error_code;
}

typedef struct {
    ParallelEncodeCtx* ctx;
    int32_t worker_id;
    int32_t batch_size;
    int32_t force_cpu;
    int32_t from_tail;
    uint64_t mps_h;
} ParallelBatchedWorkerArg;

static void* mps_batched_encode_worker(void* arg) {
    ParallelBatchedWorkerArg* wa = (ParallelBatchedWorkerArg*)arg;
    ParallelEncodeCtx* ctx = wa->ctx;
    int32_t B = wa->batch_size;
    uint64_t mps_h = wa->mps_h;
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)ctx->model_h;
    if (!mps_h || !g_mps_encode_chunk || !g_mps_reset_all || !g_mps_reset_slot) {
        __atomic_store_n(&ctx->error_code, -12, __ATOMIC_RELAXED);
        return NULL;
    }
    g_mps_reset_all(mps_h);

    size_t cf = (size_t)m->chunk_frames;
    size_t cs = (size_t)m->chunk_shift;
    size_t chunk_in_elems = cf * 80;
    size_t chunk_out_elems = (size_t)m->enc_out_frames * (size_t)m->joiner_dim;
    int use_async = (g_mps_get_x_ptr && g_mps_get_out_ptr && g_mps_submit_half && g_mps_wait_half) ? 1 : 0;
#if defined(__APPLE__) && defined(__aarch64__)
    int use_fp16_io = (use_async && g_mps_is_fp16_io && g_mps_is_fp16_io(mps_h)) ? 1 : 0;
#else
    int use_fp16_io = 0;
#endif
    size_t ring = (use_async || g_mps_encode_chunks_k) ? (size_t)KIRI_MPS_RING : 1;
    float* bx = NULL;
    float* bo = NULL;
    if (!use_async) {
        bx = (float*)calloc(ring * (size_t)B * chunk_in_elems, sizeof(float));
        bo = (float*)calloc(ring * (size_t)B * chunk_out_elems, sizeof(float));
        if (!bx || !bo) {
            free(bx); free(bo);
            __atomic_store_n(&ctx->error_code, -11, __ATOMIC_RELAXED);
            return NULL;
        }
    }

    int64_t slot_stream[KIRI_MAX_BATCH];
    size_t slot_head[KIRI_MAX_BATCH];
    size_t slot_chunk[KIRI_MAX_BATCH];
    int32_t active = 0;

    for (int32_t s = 0; s < B; s++) {
        slot_stream[s] = -1;
        slot_head[s] = 0;
        slot_chunk[s] = 0;
        while (1) {
            size_t idx = 0;
            if (!claim_next_stream(ctx, 0, &idx)) break;
            if ((size_t)ctx->n_frames[idx] >= cf) {
                slot_stream[s] = (int64_t)idx;
                active++;
                break;
            }
        }
    }

    int32_t refill_thresh = g_mps_submit_half_resets ? 1 : (B / 8);
    if (refill_thresh < 1) refill_thresh = 1;

    // Async double-buffered Metal command-buffer pipeline state
    int pend_valid = 0;
    int32_t pend_half = 0;
    int32_t pend_K = 0;
    int64_t pend_stream[KIRI_MAX_BATCH];
    size_t pend_head[KIRI_MAX_BATCH];
    size_t pend_chunk[KIRI_MAX_BATCH];
    int32_t next_resets[KIRI_MAX_BATCH];
    int32_t n_next_resets = 0;
    int32_t next_half = 0;
    int32_t burst_idx = 0;

    while (active > 0 && __atomic_load_n(&ctx->error_code, __ATOMIC_RELAXED) == 0) {
        int32_t K = 1;
        if (ring > 1) {
            size_t max_rem = 0;
            int32_t finish_by_k[KIRI_MPS_RING + 1];
            memset(finish_by_k, 0, sizeof(finish_by_k));
            for (int32_t s = 0; s < B; s++) {
                if (slot_stream[s] < 0) continue;
                size_t idx = (size_t)slot_stream[s];
                size_t nf = (size_t)ctx->n_frames[idx];
                size_t rem = (nf >= slot_head[s] + cf) ? (1 + (nf - slot_head[s] - cf) / cs) : 0;
                if (rem > max_rem) max_rem = rem;
                if (rem >= 1 && rem <= ring) {
                    finish_by_k[rem]++;
                }
            }
            size_t cap_k = max_rem < ring ? max_rem : ring;
            if (cap_k < 1) cap_k = 1;
            if (remaining_unclaimed_streams(ctx) == 0) {
                K = (int32_t)cap_k;
            } else {
                int32_t cum = 0;
                K = (int32_t)cap_k;
                for (size_t k = 1; k <= cap_k; k++) {
                    cum += finish_by_k[k];
                    if (cum >= refill_thresh) {
                        K = (int32_t)k;
                        break;
                    }
                }
            }
            // On Burst 0 with streaming fbank, launch immediately with K<=4 chunks (141 frames)
            // so GPU starts ~4ms into the call while background CPU cores finish the rest of fbank.
            if (burst_idx == 0 && ctx->fbank_ready_frames && K > 4) {
                K = 4;
            }
        }
        burst_idx++;

        if (use_async) {
            int32_t cur_half = next_half;
            next_half ^= 1;

            // Zero-copy pack straight into Metal shared MTLBuffers for cur_half
            for (int32_t r = 0; r < K; r++) {
                void* bx_raw = (void*)g_mps_get_x_ptr(mps_h, cur_half, r);
                for (int32_t s = 0; s < B; s++) {
                    if (slot_stream[s] >= 0) {
                        size_t idx = (size_t)slot_stream[s];
                        size_t hpos = slot_head[s] + (size_t)r * cs;
                        if (hpos + cf <= (size_t)ctx->n_frames[idx]) {
                            wait_fbank_frames(ctx, idx, hpos + cf);
                            const float* src = ctx->all_feats + ctx->feat_offsets[idx] + hpos * 80;
#if defined(__APPLE__) && defined(__aarch64__)
                            if (use_fp16_io) {
                                __fp16* dst16 = ((__fp16*)bx_raw) + (size_t)s * chunk_in_elems;
                                for (size_t j = 0; j < chunk_in_elems; j++) dst16[j] = (__fp16)src[j];
                                continue;
                            }
#endif
                            memcpy(((float*)bx_raw) + (size_t)s * chunk_in_elems, src, chunk_in_elems * sizeof(float));
                            continue;
                        }
                    }
#if defined(__APPLE__) && defined(__aarch64__)
                    if (use_fp16_io) {
                        memset(((__fp16*)bx_raw) + (size_t)s * chunk_in_elems, 0, chunk_in_elems * sizeof(__fp16));
                        continue;
                    }
#endif
                    memset(((float*)bx_raw) + (size_t)s * chunk_in_elems, 0, chunk_in_elems * sizeof(float));
                }
            }

            // Submit cur_half (with optional GPU blit slot resets) BEFORE waiting on pend_half!
            int32_t rc = g_mps_submit_half_resets
                ? g_mps_submit_half_resets(mps_h, cur_half, K, next_resets, n_next_resets)
                : g_mps_submit_half(mps_h, cur_half, K);
            n_next_resets = 0;
            if (rc < 0) {
                __atomic_store_n(&ctx->error_code, rc, __ATOMIC_RELAXED);
                break;
            }

            // Drain previous half while cur_half is already executing on Metal GPU
            if (pend_valid) {
                g_mps_wait_half(mps_h, pend_half);
                for (int32_t s = 0; s < B; s++) {
                    if (pend_stream[s] < 0) continue;
                    size_t idx = (size_t)pend_stream[s];
                    size_t nf = (size_t)ctx->n_frames[idx];
                    size_t valid_r = 0;
                    for (int32_t r = 0; r < pend_K; r++) {
                        size_t hpos = pend_head[s] + (size_t)r * cs;
                        if (hpos + cf > nf) break;
                        const void* bo_raw = (const void*)g_mps_get_out_ptr(mps_h, pend_half, r);
                        float* obase = ctx->all_enc_out + ctx->out_offsets[idx] + (pend_chunk[s] + (size_t)r) * chunk_out_elems;
#if defined(__APPLE__) && defined(__aarch64__)
                        if (use_fp16_io) {
                            const __fp16* src16 = ((const __fp16*)bo_raw) + (size_t)s * chunk_out_elems;
                            for (size_t j = 0; j < chunk_out_elems; j++) obase[j] = (float)src16[j];
                        } else
#endif
                        {
                            memcpy(obase, ((const float*)bo_raw) + (size_t)s * chunk_out_elems, chunk_out_elems * sizeof(float));
                        }
                        valid_r++;
                    }
                    if (pend_head[s] + valid_r * cs + cf > nf) {
                        ready_q_push(ctx->decode_q, idx);
                    }
                }
                pend_valid = 0;
            }

            // Snapshot cur_half metadata and advance slot positions
            int any_finished = 0;
            for (int32_t s = 0; s < B; s++) {
                pend_stream[s] = slot_stream[s];
                pend_head[s] = slot_head[s];
                pend_chunk[s] = slot_chunk[s];
                if (slot_stream[s] < 0) continue;
                size_t idx = (size_t)slot_stream[s];
                size_t nf = (size_t)ctx->n_frames[idx];
                size_t valid_r = 0;
                for (int32_t r = 0; r < K; r++) {
                    if (slot_head[s] + (size_t)r * cs + cf > nf) break;
                    valid_r++;
                }
                slot_head[s] += valid_r * cs;
                slot_chunk[s] += valid_r;
                if (slot_head[s] + cf > nf) {
                    any_finished = 1;
                }
            }
            pend_valid = 1;
            pend_half = cur_half;
            pend_K = K;

            if (any_finished) {
                if (g_mps_submit_half_resets) {
                    // Zero-drain path: claim next streams immediately and defer slot resets
                    // to the GPU MTLBlitCommandEncoder at the start of the next command buffer!
                    for (int32_t s = 0; s < B; s++) {
                        if (slot_stream[s] < 0) continue;
                        size_t idx = (size_t)slot_stream[s];
                        if (slot_head[s] + cf > (size_t)ctx->n_frames[idx]) {
                            slot_stream[s] = -1;
                            slot_head[s] = 0;
                            slot_chunk[s] = 0;
                            while (1) {
                                size_t nidx = 0;
                                if (!claim_next_stream(ctx, 0, &nidx)) {
                                    active--;
                                    break;
                                }
                                if ((size_t)ctx->n_frames[nidx] >= cf) {
                                    slot_stream[s] = (int64_t)nidx;
                                    next_resets[n_next_resets++] = s;
                                    break;
                                }
                            }
                        }
                    }
                } else if (remaining_unclaimed_streams(ctx) > 0) {
                    g_mps_wait_half(mps_h, pend_half);
                    for (int32_t s = 0; s < B; s++) {
                        if (pend_stream[s] < 0) continue;
                        size_t idx = (size_t)pend_stream[s];
                        size_t nf = (size_t)ctx->n_frames[idx];
                        size_t valid_r = 0;
                        for (int32_t r = 0; r < pend_K; r++) {
                            size_t hpos = pend_head[s] + (size_t)r * cs;
                            if (hpos + cf > nf) break;
                            const float* bo_r = g_mps_get_out_ptr(mps_h, pend_half, r);
                            float* obase = ctx->all_enc_out + ctx->out_offsets[idx] + (pend_chunk[s] + (size_t)r) * chunk_out_elems;
                            memcpy(obase, bo_r + (size_t)s * chunk_out_elems, chunk_out_elems * sizeof(float));
                            valid_r++;
                        }
                        if (pend_head[s] + valid_r * cs + cf > nf) {
                            ready_q_push(ctx->decode_q, idx);
                            slot_stream[s] = -1;
                            slot_head[s] = 0;
                            slot_chunk[s] = 0;
                            while (1) {
                                size_t nidx = 0;
                                if (!claim_next_stream(ctx, 0, &nidx)) {
                                    active--;
                                    break;
                                }
                                if ((size_t)ctx->n_frames[nidx] >= cf) {
                                    slot_stream[s] = (int64_t)nidx;
                                    g_mps_reset_slot(mps_h, s);
                                    break;
                                }
                            }
                        }
                    }
                    pend_valid = 0;
                } else {
                    for (int32_t s = 0; s < B; s++) {
                        if (slot_stream[s] < 0) continue;
                        size_t idx = (size_t)slot_stream[s];
                        if (slot_head[s] + cf > (size_t)ctx->n_frames[idx]) {
                            slot_stream[s] = -1;
                            slot_head[s] = 0;
                            slot_chunk[s] = 0;
                            active--;
                        }
                    }
                }
            }
            continue;
        }

        for (int32_t r = 0; r < K; r++) {
            float* bx_r = bx + (size_t)r * (size_t)B * chunk_in_elems;
            for (int32_t s = 0; s < B; s++) {
                float* dst = bx_r + (size_t)s * chunk_in_elems;
                if (slot_stream[s] >= 0) {
                    size_t idx = (size_t)slot_stream[s];
                    size_t hpos = slot_head[s] + (size_t)r * cs;
                    if (hpos + cf <= (size_t)ctx->n_frames[idx]) {
                        wait_fbank_frames(ctx, idx, hpos + cf);
                        const float* src = ctx->all_feats + ctx->feat_offsets[idx] + hpos * 80;
                        memcpy(dst, src, chunk_in_elems * sizeof(float));
                    } else {
                        memset(dst, 0, chunk_in_elems * sizeof(float));
                    }
                } else {
                    memset(dst, 0, chunk_in_elems * sizeof(float));
                }
            }
        }

        int32_t rc = (K > 1 && g_mps_encode_chunks_k)
            ? g_mps_encode_chunks_k(mps_h, K, bx, bo)
            : g_mps_encode_chunk(mps_h, bx, bo);
        if (rc < 0) {
            __atomic_store_n(&ctx->error_code, rc, __ATOMIC_RELAXED);
            break;
        }

        for (int32_t s = 0; s < B; s++) {
            if (slot_stream[s] < 0) continue;
            size_t idx = (size_t)slot_stream[s];
            size_t nf = (size_t)ctx->n_frames[idx];
            size_t valid_r = 0;
            for (int32_t r = 0; r < K; r++) {
                size_t hpos = slot_head[s] + (size_t)r * cs;
                if (hpos + cf > nf) break;
                float* obase = ctx->all_enc_out + ctx->out_offsets[idx] + (slot_chunk[s] + (size_t)r) * chunk_out_elems;
                const float* src = bo + ((size_t)r * (size_t)B + (size_t)s) * chunk_out_elems;
                memcpy(obase, src, chunk_out_elems * sizeof(float));
                valid_r++;
            }
            slot_head[s] += valid_r * cs;
            slot_chunk[s] += valid_r;
            if (slot_head[s] + cf > nf) {
                ready_q_push(ctx->decode_q, idx);
                slot_stream[s] = -1;
                slot_head[s] = 0;
                slot_chunk[s] = 0;
                while (1) {
                    size_t nidx = 0;
                    if (!claim_next_stream(ctx, 0, &nidx)) {
                        active--;
                        break;
                    }
                    if ((size_t)ctx->n_frames[nidx] >= cf) {
                        slot_stream[s] = (int64_t)nidx;
                        g_mps_reset_slot(mps_h, s);
                        break;
                    }
                }
            }
        }
    }

    if (use_async && pend_valid) {
        g_mps_wait_half(mps_h, pend_half);
        if (__atomic_load_n(&ctx->error_code, __ATOMIC_RELAXED) == 0) {
            for (int32_t s = 0; s < B; s++) {
                if (pend_stream[s] < 0) continue;
                size_t idx = (size_t)pend_stream[s];
                size_t nf = (size_t)ctx->n_frames[idx];
                size_t valid_r = 0;
                for (int32_t r = 0; r < pend_K; r++) {
                    size_t hpos = pend_head[s] + (size_t)r * cs;
                    if (hpos + cf > nf) break;
                    const void* bo_raw = (const void*)g_mps_get_out_ptr(mps_h, pend_half, r);
                    float* obase = ctx->all_enc_out + ctx->out_offsets[idx] + (pend_chunk[s] + (size_t)r) * chunk_out_elems;
#if defined(__APPLE__) && defined(__aarch64__)
                    if (use_fp16_io) {
                        const __fp16* src16 = ((const __fp16*)bo_raw) + (size_t)s * chunk_out_elems;
                        for (size_t j = 0; j < chunk_out_elems; j++) obase[j] = (float)src16[j];
                    } else
#endif
                    {
                        memcpy(obase, ((const float*)bo_raw) + (size_t)s * chunk_out_elems, chunk_out_elems * sizeof(float));
                    }
                    valid_r++;
                }
                if (pend_head[s] + valid_r * cs + cf > nf) {
                    ready_q_push(ctx->decode_q, idx);
                }
            }
        }
    }

    free(bx);
    free(bo);
    return NULL;
}

static void* parallel_batched_encode_worker(void* arg) {
    ParallelBatchedWorkerArg* wa = (ParallelBatchedWorkerArg*)arg;
    ParallelEncodeCtx* ctx = wa->ctx;
    int32_t wid = wa->worker_id;
    int32_t B = wa->batch_size;
    int32_t from_tail = wa->from_tail;
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)ctx->model_h;
    if (wid > 0 && wid < 64 && m->enc_pool[wid] == NULL) {
        m->enc_pool[wid] = create_extra_enc_session_ex(m, wa->force_cpu);
    }
    OrtSession* sess = (wid >= 0 && wid < 64 && m->enc_pool[wid]) ? m->enc_pool[wid] : m->enc_sess;
    uint64_t bh = kiri_ort_batch_create_with_sess(ctx->model_h, B, wa->force_cpu, sess);
    if (!bh) {
        __atomic_store_n(&ctx->error_code, -10, __ATOMIC_RELAXED);
        return NULL;
    }
    size_t cf = (size_t)m->chunk_frames;
    size_t cs = (size_t)m->chunk_shift;
    size_t chunk_in_elems = cf * 80;
    size_t chunk_out_elems = (size_t)m->enc_out_frames * (size_t)m->joiner_dim;
    KiriOrtBatch* bt_ptr = (KiriOrtBatch*)(uintptr_t)bh;
    size_t bx_bytes = (size_t)B * chunk_in_elems * sizeof(float);
    size_t bo_bytes = (size_t)B * chunk_out_elems * sizeof(float);
    float* bx = NULL;
    float* bo = NULL;
    int pinned = 0;
    if (bt_ptr->cuda_io.active && g_cuda_host_alloc && g_cuda_free_host) {
        if (g_cuda_host_alloc((void**)&bx, bx_bytes, 0) == 0 &&
            g_cuda_host_alloc((void**)&bo, bo_bytes, 0) == 0) {
            memset(bx, 0, bx_bytes);
            memset(bo, 0, bo_bytes);
            pinned = 1;
        } else {
            if (bx) g_cuda_free_host(bx);
            if (bo) g_cuda_free_host(bo);
            bx = NULL; bo = NULL;
        }
    }
    if (!pinned) {
        bx = (float*)calloc((size_t)B * chunk_in_elems, sizeof(float));
        bo = (float*)calloc((size_t)B * chunk_out_elems, sizeof(float));
    }
    if (!bx || !bo) {
        if (pinned) { g_cuda_free_host(bx); g_cuda_free_host(bo); }
        else { free(bx); free(bo); }
        kiri_ort_batch_destroy(bh);
        __atomic_store_n(&ctx->error_code, -11, __ATOMIC_RELAXED);
        return NULL;
    }

    int64_t slot_stream[KIRI_MAX_BATCH];
    size_t slot_head[KIRI_MAX_BATCH];
    size_t slot_chunk[KIRI_MAX_BATCH];
    int32_t active = 0;

    for (int32_t s = 0; s < B; s++) {
        slot_stream[s] = -1;
        slot_head[s] = 0;
        slot_chunk[s] = 0;
        while (1) {
            size_t idx = 0;
            if (!claim_next_stream(ctx, from_tail, &idx)) break;
            if ((size_t)ctx->n_frames[idx] >= cf) {
                slot_stream[s] = (int64_t)idx;
                active++;
                break;
            }
        }
    }

    while (active > 0 && __atomic_load_n(&ctx->error_code, __ATOMIC_RELAXED) == 0) {
        for (int32_t s = 0; s < B; s++) {
            float* dst = bx + (size_t)s * chunk_in_elems;
            if (slot_stream[s] >= 0) {
                size_t idx = (size_t)slot_stream[s];
                wait_fbank_frames(ctx, idx, slot_head[s] + cf);
                const float* src = ctx->all_feats + ctx->feat_offsets[idx] + slot_head[s] * 80;
                memcpy(dst, src, chunk_in_elems * sizeof(float));
            } else {
                memset(dst, 0, chunk_in_elems * sizeof(float));
            }
        }
        int32_t rc = batch_encode_chunk_with_sess(
            bh, sess,
            bx, (size_t)B * chunk_in_elems,
            bo, (size_t)B * chunk_out_elems
        );
        if (rc < 0) {
            __atomic_store_n(&ctx->error_code, rc, __ATOMIC_RELAXED);
            break;
        }
        int any_reset = 0;
        for (int32_t s = 0; s < B; s++) {
            if (slot_stream[s] < 0) continue;
            size_t idx = (size_t)slot_stream[s];
            float* obase = ctx->all_enc_out + ctx->out_offsets[idx] + slot_chunk[s] * chunk_out_elems;
            memcpy(obase, bo + (size_t)s * chunk_out_elems, chunk_out_elems * sizeof(float));
            slot_head[s] += cs;
            slot_chunk[s]++;
            if (slot_head[s] + cf > (size_t)ctx->n_frames[idx]) {
                ready_q_push(ctx->decode_q, idx);
                slot_stream[s] = -1;
                slot_head[s] = 0;
                slot_chunk[s] = 0;
                while (1) {
                    size_t nidx = 0;
                    if (!claim_next_stream(ctx, from_tail, &nidx)) {
                        active--;
                        break;
                    }
                    if ((size_t)ctx->n_frames[nidx] >= cf) {
                        slot_stream[s] = (int64_t)nidx;
                        batch_reset_slot_internal(bt_ptr, s, 0);
                        any_reset = 1;
                        break;
                    }
                }
            }
        }
        if (any_reset && bt_ptr->cuda_io.active && g_cuda_device_sync) {
            g_cuda_device_sync();
        }
    }

    if (pinned) {
        g_cuda_free_host(bx);
        g_cuda_free_host(bo);
    } else {
        free(bx);
        free(bo);
    }
    kiri_ort_batch_destroy(bh);
    return NULL;
}

static int32_t parallel_encode_batched_core(
    uint64_t model_h,
    int32_t num_workers,
    int32_t batch_size,
    const float* all_feats, size_t all_feats_len,
    const uint64_t* feat_offsets, size_t n_streams,
    const uint64_t* n_frames, size_t n_frames_len,
    float* all_enc_out, size_t all_enc_out_len,
    const uint64_t* out_offsets, size_t out_offsets_len,
    ReadyDecodeQueue* decode_q,
    const uint64_t* fbank_ready_frames
) {
    if (batch_size <= 1) {
        return kiri_ort_parallel_encode_streams(
            model_h, num_workers,
            all_feats, all_feats_len, feat_offsets, n_streams,
            n_frames, n_frames_len, all_enc_out, all_enc_out_len, out_offsets, out_offsets_len
        );
    }
    (void)all_feats_len;
    (void)all_enc_out_len;
    if (!model_h || !all_feats || !feat_offsets || !n_frames || !all_enc_out || !out_offsets) return -1;
    if (n_streams == 0) return 0;
    if (n_frames_len < n_streams || out_offsets_len < n_streams) return -2;
    if (batch_size > KIRI_MAX_BATCH) batch_size = KIRI_MAX_BATCH;

    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)model_h;
    int32_t w = num_workers > 0 ? num_workers : kiri_ort_num_cpus();
    if (w > 64) w = 64;

    ParallelEncodeCtx ctx;
    ctx.model_h = model_h;
    ctx.all_feats = all_feats;
    ctx.feat_offsets = feat_offsets;
    ctx.n_frames = n_frames;
    ctx.all_enc_out = all_enc_out;
    ctx.out_offsets = out_offsets;
    ctx.n_streams = n_streams;
    ctx.next_stream = 0;
    ctx.tail_stream = n_streams;
    pthread_mutex_init(&ctx.sched_mu, NULL);
    ctx.error_code = 0;
    ctx.decode_q = decode_q;
    ctx.fbank_ready_frames = fbank_ready_frames;

    // Multi-stream lock-free Metal GPU (provider=3) and Hybrid Metal GPU + CPU INT8 (provider=5)
    if ((m->provider_id == 3 || m->provider_id == 5) && get_or_load_mps(m, batch_size) != 0) {
        int32_t max_gpu = (m->provider_id == 5) ? 1 : (num_workers > 0 ? KIRI_MAX_MPS_STREAMS : 2);
        if (m->provider_id == 5) {
            const char* hg = getenv("KIRI_HYBRID_GPU");
            if (hg && hg[0]) {
                int v = atoi(hg);
                if (v >= 1 && v <= KIRI_MAX_MPS_STREAMS) max_gpu = v;
            }
        } else {
            const char* mg = getenv("KIRI_METAL_STREAMS");
            if (mg && mg[0]) {
                int v = atoi(mg);
                if (v >= 1 && v <= KIRI_MAX_MPS_STREAMS) max_gpu = v;
            }
        }
        int32_t G = (m->provider_id == 5) ? max_gpu : (w < max_gpu ? w : max_gpu);
        int32_t max_useful = (int32_t)((n_streams + (size_t)batch_size - 1) / (size_t)batch_size);
        if (G > max_useful) G = max_useful;
        if (G < 1) G = 1;

        uint64_t gpu_handles[KIRI_MAX_MPS_STREAMS];
        int32_t actual_G = 0;
        for (int32_t g = 0; g < G; g++) {
            uint64_t gh = get_mps_stream(m, batch_size, g);
            if (gh) gpu_handles[actual_G++] = gh;
        }
        if (actual_G > 0) {
            int32_t W_cpu = 0;
            if (m->provider_id == 5 && n_streams > (size_t)batch_size) {
                const char* hc = getenv("KIRI_HYBRID_CPU");
                if (hc && hc[0]) {
                    int v = atoi(hc);
                    if (v >= 0) W_cpu = v;
                } else if (w > actual_G) {
                    W_cpu = w - actual_G;
                    if (W_cpu > 2) W_cpu = 2;
                }
                if (W_cpu > 32) W_cpu = 32;
                if (W_cpu > m->enc_pool_size) m->enc_pool_size = W_cpu;
            }
            int32_t total_t = actual_G + W_cpu;
            ParallelBatchedWorkerArg wargs[64];
            if (total_t == 1) {
                wargs[0].ctx = &ctx;
                wargs[0].worker_id = 0;
                wargs[0].batch_size = batch_size;
                wargs[0].force_cpu = 0;
                wargs[0].from_tail = 0;
                wargs[0].mps_h = gpu_handles[0];
                mps_batched_encode_worker(&wargs[0]);
                pthread_mutex_destroy(&ctx.sched_mu);
                return ctx.error_code;
            }
            pthread_t threads[64];
            int32_t spawned = 0;
            for (int32_t g = 0; g < actual_G; g++) {
                wargs[spawned].ctx = &ctx;
                wargs[spawned].worker_id = g;
                wargs[spawned].batch_size = batch_size;
                wargs[spawned].force_cpu = 0;
                wargs[spawned].from_tail = 0;
                wargs[spawned].mps_h = gpu_handles[g];
                if (pthread_create(&threads[spawned], NULL, mps_batched_encode_worker, &wargs[spawned]) == 0) {
                    spawned++;
                }
            }
            int32_t cpu_batch = batch_size >= 4 ? 4 : batch_size;
            const char* hcb = getenv("KIRI_HYBRID_CPU_BATCH");
            if (hcb && hcb[0]) {
                int v = atoi(hcb);
                if (v >= 1 && v <= KIRI_MAX_BATCH) cpu_batch = v;
            }
            for (int32_t c = 0; c < W_cpu; c++) {
                wargs[spawned].ctx = &ctx;
                wargs[spawned].worker_id = c;
                wargs[spawned].batch_size = cpu_batch;
                wargs[spawned].force_cpu = 1;
                wargs[spawned].from_tail = 1; // Shortest recordings first: zero CPU tail stragglers
                wargs[spawned].mps_h = 0;
                if (pthread_create(&threads[spawned], NULL, parallel_batched_encode_worker, &wargs[spawned]) == 0) {
                    spawned++;
                }
            }
            for (int32_t i = 0; i < spawned; i++) {
                pthread_join(threads[i], NULL);
            }
            pthread_mutex_destroy(&ctx.sched_mu);
            return ctx.error_code;
        }
    }

    if ((size_t)w > n_streams) w = (int32_t)n_streams;
    if (w > m->enc_pool_size) m->enc_pool_size = w;
    int32_t use_force_cpu = (m->provider_id == 2 || m->provider_id == 4) ? 0 : 1;

    ParallelBatchedWorkerArg wargs[64];
    if (w <= 1) {
        wargs[0].ctx = &ctx;
        wargs[0].worker_id = 0;
        wargs[0].batch_size = batch_size;
        wargs[0].force_cpu = use_force_cpu;
        wargs[0].from_tail = 0;
        wargs[0].mps_h = 0;
        parallel_batched_encode_worker(&wargs[0]);
        pthread_mutex_destroy(&ctx.sched_mu);
        return ctx.error_code;
    }

    pthread_t threads[64];
    int32_t spawned = 0;
    for (int32_t i = 0; i < w; i++) {
        wargs[i].ctx = &ctx;
        wargs[i].worker_id = i;
        wargs[i].batch_size = batch_size;
        wargs[i].force_cpu = use_force_cpu;
        wargs[i].from_tail = 0;
        wargs[i].mps_h = 0;
        if (pthread_create(&threads[i], NULL, parallel_batched_encode_worker, &wargs[i]) == 0) {
            spawned++;
        }
    }
    for (int32_t i = 0; i < spawned; i++) {
        pthread_join(threads[i], NULL);
    }
    pthread_mutex_destroy(&ctx.sched_mu);
    return ctx.error_code;
}

void kiri_ort_copy_f32(float* dst, size_t dst_len, uint64_t dst_off, const float* src, size_t src_len) {
    if (!dst || !src || src_len == 0) return;
    if ((size_t)dst_off >= dst_len) return;
    size_t n = src_len;
    if ((size_t)dst_off + n > dst_len) n = dst_len - (size_t)dst_off;
    memcpy(dst + dst_off, src, n * sizeof(float));
}

int32_t kiri_ort_model_alloc_samples(uint64_t model_h, uint64_t total_samples) {
    if (!model_h) return -1;
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)model_h;
    size_t req = (size_t)(total_samples > 0 ? total_samples : 1);
    if (req > m->scratch_samples_cap) {
        float* ns = (float*)realloc(m->scratch_samples, req * sizeof(float));
        if (!ns) return -11;
        m->scratch_samples = ns;
        m->scratch_samples_cap = req;
    }
    return 0;
}

void kiri_ort_model_copy_samples(
    uint64_t model_h,
    uint64_t dst_off,
    const float* src, size_t src_len,
    uint64_t tail_zeros
) {
    if (!model_h) return;
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)model_h;
    if (!m->scratch_samples || (size_t)dst_off >= m->scratch_samples_cap) return;
    size_t avail = m->scratch_samples_cap - (size_t)dst_off;
    size_t n = src_len < avail ? src_len : avail;
    if (src && n > 0) {
        memcpy(m->scratch_samples + dst_off, src, n * sizeof(float));
    }
    size_t z = (size_t)tail_zeros;
    if (z > avail - n) z = avail - n;
    if (z > 0) {
        memset(m->scratch_samples + dst_off + n, 0, z * sizeof(float));
    }
}

// Fast exact Kaldi Hann-windowed sinc resampler (matches src/resample.blood) directly into m->scratch_samples.
uint64_t kiri_ort_model_resample_into_samples(
    uint64_t model_h,
    uint64_t dst_off,
    const float* src, size_t src_len,
    uint64_t rate_in,
    uint64_t rate_out,
    uint64_t tail_zeros
) {
    if (!model_h || !src || rate_in == 0 || rate_out == 0) return 0;
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)model_h;
    uint64_t n_in = (uint64_t)src_len + tail_zeros;
    uint64_t n_out = (uint64_t)floor(((double)n_in * (double)rate_out) / (double)rate_in);
    if (!m->scratch_samples || (size_t)dst_off >= m->scratch_samples_cap) return n_out;
    size_t avail = m->scratch_samples_cap - (size_t)dst_off;
    if ((size_t)n_out > avail) n_out = (uint64_t)avail;
    float* dst = m->scratch_samples + dst_off;

    const double zeros = 6.0;
    uint64_t min_r = rate_in < rate_out ? rate_in : rate_out;
    double cutoff = 0.99 * 0.5 * (double)min_r;
    double width = zeros / (2.0 * cutoff);
    int64_t half = (int64_t)ceil(width * (double)rate_in);
    uint64_t taps = (uint64_t)(2 * half + 2);
    uint64_t a = rate_in, b = rate_out;
    while (b != 0) { uint64_t t = a % b; a = b; b = t; }
    uint64_t up = rate_out / a;

    const double pi = 3.14159265358979323846;
    const double r_in_f = (double)rate_in;
    const double r_out_f = (double)rate_out;
    const double ratio = r_in_f / r_out_f;

    if (up <= 1024) {
        float* poly = (float*)malloc((size_t)(up * taps) * sizeof(float));
        if (!poly) return 0;
        for (uint64_t phase = 0; phase < up; phase++) {
            double t = (double)phase / r_out_f;
            int64_t centre = (int64_t)floor(t * r_in_f);
            float* wp = poly + phase * taps;
            for (uint64_t ti = 0; ti < taps; ti++) {
                int64_t idx = centre + (int64_t)ti - half;
                double dt = t - (double)idx / r_in_f;
                double adt = dt < 0.0 ? -dt : dt;
                if (adt >= width) {
                    wp[ti] = 0.0f;
                } else {
                    double x = 2.0 * cutoff * dt;
                    double ax = x < 0.0 ? -x : x;
                    double s = (ax < 1e-12) ? 1.0 : (sin(pi * x) / (pi * x));
                    double hann = 0.5 * (1.0 + cos(pi * dt / width));
                    wp[ti] = (float)((2.0 * cutoff * s * hann) / r_in_f);
                }
            }
        }
        int64_t src_len_i = (int64_t)src_len;
        for (uint64_t k = 0; k < n_out; k++) {
            int64_t centre = (int64_t)floor((double)k * ratio);
            const float* wp = poly + (k % up) * taps;
            int64_t base = centre - half;
            float acc = 0.0f;
            if (base >= 0 && base + (int64_t)taps <= src_len_i) {
                const float* sp = src + base;
                for (uint64_t ti = 0; ti < taps; ti++) acc += sp[ti] * wp[ti];
            } else {
                for (uint64_t ti = 0; ti < taps; ti++) {
                    int64_t pos = base + (int64_t)ti;
                    if (pos >= 0 && pos < src_len_i) acc += src[pos] * wp[ti];
                }
            }
            dst[k] = acc;
        }
        free(poly);
    } else {
        int64_t src_len_i = (int64_t)src_len;
        for (uint64_t k = 0; k < n_out; k++) {
            double t = (double)k / r_out_f;
            int64_t centre = (int64_t)floor(t * r_in_f);
            double acc = 0.0;
            for (uint64_t ti = 0; ti < taps; ti++) {
                int64_t pos = centre + (int64_t)ti - half;
                if (pos >= 0 && pos < src_len_i) {
                    double dt = t - (double)pos / r_in_f;
                    double adt = dt < 0.0 ? -dt : dt;
                    if (adt < width) {
                        double x = 2.0 * cutoff * dt;
                        double ax = x < 0.0 ? -x : x;
                        double s = (ax < 1e-12) ? 1.0 : (sin(pi * x) / (pi * x));
                        double hann = 0.5 * (1.0 + cos(pi * dt / width));
                        acc += (double)src[pos] * ((2.0 * cutoff * s * hann) / r_in_f);
                    }
                }
            }
            dst[k] = (float)acc;
        }
    }
    return n_out;
}

// ============================================================================
// Multi-core parallel Kaldi 80-bin fbank (exact match to src/fbank.blood)
// ============================================================================

typedef struct {
    const float* all_samples;
    const uint64_t* sample_offsets;
    const uint64_t* sample_lens;
    const uint64_t* n_frames;
    const uint64_t* feat_offsets;
    float* all_feats;
    const float* window;
    const uint64_t* bit_rev256;
    const float* tw256_re;
    const float* tw256_im;
    const float* unp_re;
    const float* unp_im;
    const uint64_t* mel_start;
    const uint64_t* mel_off;
    const float* mel_w;
    size_t n_streams;
    size_t end_stream;
    size_t next_stream;
    size_t bg_w1_next;
    size_t bg_w1_end;
    uint64_t frame_start;
    uint64_t frame_limit;
    uint64_t* ready_frames;
} ParallelFbankCtx;

static inline uint64_t fbank_reflect_idx(int64_t idx, int64_t n) {
    if (idx < 0) idx = -idx - 1;
    if (idx >= n) idx = 2 * n - 1 - idx;
    if (idx < 0) return 0;
    if (idx >= n) return (uint64_t)(n - 1);
    return (uint64_t)idx;
}

static void fbank_compute_stream_range(
    const ParallelFbankCtx* ctx,
    size_t s,
    uint64_t f_start,
    uint64_t f_end,
    float frame_buf[400],
    float fft_re[256],
    float fft_im[256],
    float power[256]
) {
    const float preemph = 0.97f;
    const float log_eps = 1.1920929e-7f;
    const float* samples = ctx->all_samples + ctx->sample_offsets[s];
    int64_t n = (int64_t)ctx->sample_lens[s];
    uint64_t nf = ctx->n_frames[s];
    float* dst_base = ctx->all_feats + ctx->feat_offsets[s];
    if (n <= 0 || nf == 0) {
        if (ctx->ready_frames) __atomic_store_n(&ctx->ready_frames[s], nf, __ATOMIC_RELEASE);
        return;
    }
    if (f_end == 0 || f_end > nf) f_end = nf;
    if (f_start >= f_end) {
        if (ctx->ready_frames) __atomic_store_n(&ctx->ready_frames[s], nf, __ATOMIC_RELEASE);
        return;
    }
    for (uint64_t f = f_start; f < f_end; f++) {
        int64_t start = (int64_t)(f * 160ULL) + 80 - 200;
        float sum = 0.0f;
        if (start >= 0 && start + 400 <= n) {
            const float* sp = samples + start;
            for (int i = 0; i < 400; i++) {
                float v = sp[i];
                frame_buf[i] = v;
                sum += v;
            }
        } else {
            for (int i = 0; i < 400; i++) {
                float v = samples[fbank_reflect_idx(start + i, n)];
                frame_buf[i] = v;
                sum += v;
            }
        }
        float mean = sum * (1.0f / 400.0f);

        for (int k = 200; k < 256; k++) {
            uint64_t br = ctx->bit_rev256[k];
            fft_re[br] = 0.0f;
            fft_im[br] = 0.0f;
        }

        float prev = frame_buf[0] - mean;
        float x0 = prev * (1.0f - preemph) * ctx->window[0];
        float cur1 = frame_buf[1] - mean;
        float x1 = (cur1 - preemph * prev) * ctx->window[1];
        prev = cur1;
        uint64_t br0 = ctx->bit_rev256[0];
        fft_re[br0] = x0;
        fft_im[br0] = x1;

        for (int k = 1; k < 200; k++) {
            int idx = k * 2;
            float c_even = frame_buf[idx] - mean;
            float v_even = (c_even - preemph * prev) * ctx->window[idx];
            float c_odd = frame_buf[idx + 1] - mean;
            float v_odd = (c_odd - preemph * c_even) * ctx->window[idx + 1];
            prev = c_odd;
            uint64_t br = ctx->bit_rev256[k];
            fft_re[br] = v_even;
            fft_im[br] = v_odd;
        }

        for (int len = 2; len <= 256; len <<= 1) {
            int half = len >> 1;
            int step = 256 / len;
            for (int i = 0; i < 256; i += len) {
                int k = 0;
                for (int j = 0; j < half; j++) {
                    float wr = ctx->tw256_re[k];
                    float wi = ctx->tw256_im[k];
                    int idx1 = i + j;
                    int idx2 = idx1 + half;
                    float tr = fft_re[idx2] * wr - fft_im[idx2] * wi;
                    float ti = fft_re[idx2] * wi + fft_im[idx2] * wr;
                    float ur = fft_re[idx1];
                    float ui = fft_im[idx1];
                    fft_re[idx1] = ur + tr;
                    fft_im[idx1] = ui + ti;
                    fft_re[idx2] = ur - tr;
                    fft_im[idx2] = ui - ti;
                    k += step;
                }
            }
        }

        float dc = fft_re[0] + fft_im[0];
        power[0] = dc * dc;
        for (int k = 1; k < 128; k++) {
            int nk = 256 - k;
            float zk_r = fft_re[k], zk_i = fft_im[k];
            float zn_r = fft_re[nk], zn_i = fft_im[nk];
            float er = 0.5f * (zk_r + zn_r);
            float ei = 0.5f * (zk_i - zn_i);
            float or_ = 0.5f * (zk_i + zn_i);
            float oi = -0.5f * (zk_r - zn_r);
            float wr = ctx->unp_re[k], wi = ctx->unp_im[k];
            float tr = or_ * wr - oi * wi;
            float ti = or_ * wi + oi * wr;
            float xk_r = er + tr, xk_i = ei + ti;
            power[k] = xk_r * xk_r + xk_i * xk_i;
            float xnk_r = er - tr, xnk_i = -(ei - ti);
            power[nk] = xnk_r * xnk_r + xnk_i * xnk_i;
        }
        float r128 = fft_re[128], i128 = fft_im[128];
        power[128] = r128 * r128 + i128 * i128;

        float* out_row = dst_base + f * 80ULL;
        for (int m = 0; m < 80; m++) {
            uint64_t b = ctx->mel_start[m];
            uint64_t w0 = ctx->mel_off[m];
            uint64_t w1 = ctx->mel_off[m + 1];
            float energy = 0.0f;
            for (uint64_t wi = w0; wi < w1; wi++) {
                energy += power[b] * ctx->mel_w[wi];
                b++;
            }
            out_row[m] = energy < log_eps ? log_eps : energy;
        }
        if (g_vvlogf) {
            int n80 = 80;
            g_vvlogf(out_row, out_row, &n80);
        } else {
            for (int m = 0; m < 80; m++) out_row[m] = logf(out_row[m]);
        }
        if (ctx->ready_frames && ((f & 63ULL) == 63ULL)) {
            __atomic_store_n(&ctx->ready_frames[s], f + 1, __ATOMIC_RELEASE);
        }
    }
    if (ctx->ready_frames) {
        __atomic_store_n(&ctx->ready_frames[s], f_end, __ATOMIC_RELEASE);
    }
}

static void* parallel_fbank_worker(void* arg) {
    ParallelFbankCtx* ctx = (ParallelFbankCtx*)arg;
    float frame_buf[400];
    float fft_re[256];
    float fft_im[256];
    float power[256];

    while (1) {
        size_t s = __atomic_fetch_add(&ctx->next_stream, 1, __ATOMIC_RELAXED);
        if (s >= ctx->end_stream) break;
        fbank_compute_stream_range(ctx, s, ctx->frame_start, ctx->frame_limit, frame_buf, fft_re, fft_im, power);
    }
    return NULL;
}

static void* parallel_fbank_bg_worker(void* arg) {
    ParallelFbankCtx* ctx = (ParallelFbankCtx*)arg;
    float frame_buf[400];
    float fft_re[256];
    float fft_im[256];
    float power[256];

    // Phase 2a: finish remaining frames (frame_start..nf) of Wave-1 streams first
    while (1) {
        size_t s = __atomic_fetch_add(&ctx->bg_w1_next, 1, __ATOMIC_RELAXED);
        if (s >= ctx->bg_w1_end) break;
        fbank_compute_stream_range(ctx, s, ctx->frame_start, 0, frame_buf, fft_re, fft_im, power);
    }
    // Phase 2b: compute all frames (0..nf) of Wave-2..N streams
    while (1) {
        size_t s = __atomic_fetch_add(&ctx->next_stream, 1, __ATOMIC_RELAXED);
        if (s >= ctx->end_stream) break;
        fbank_compute_stream_range(ctx, s, 0, 0, frame_buf, fft_re, fft_im, power);
    }
    return NULL;
}

int32_t kiri_ort_parallel_fbank(
    int32_t num_workers,
    const float* all_samples, size_t all_samples_len,
    const uint64_t* sample_offsets, size_t n_streams,
    const uint64_t* sample_lens, size_t sample_lens_len,
    const uint64_t* n_frames, size_t n_frames_len,
    const uint64_t* feat_offsets, size_t feat_offsets_len,
    float* all_feats, size_t all_feats_len,
    const float* window, size_t window_len,
    const uint64_t* bit_rev256, size_t bit_rev_len,
    const float* tw256_re, size_t tw_re_len,
    const float* tw256_im, size_t tw_im_len,
    const float* unp_re, size_t unp_re_len,
    const float* unp_im, size_t unp_im_len,
    const uint64_t* mel_start, size_t mel_start_len,
    const uint64_t* mel_off, size_t mel_off_len,
    const float* mel_w, size_t mel_w_len
) {
    (void)all_samples_len; (void)all_feats_len; (void)mel_w_len;
    if (!all_samples || !sample_offsets || !sample_lens || !n_frames || !feat_offsets || !all_feats) return -1;
    if (n_streams == 0) return 0;
    if (sample_lens_len < n_streams || n_frames_len < n_streams || feat_offsets_len < n_streams) return -2;
    if (window_len < 400 || bit_rev_len < 256 || tw_re_len < 128 || tw_im_len < 128 ||
        unp_re_len < 129 || unp_im_len < 129 || mel_start_len < 80 || mel_off_len < 81) return -3;
    load_accel_lib();

    int32_t w = num_workers > 0 ? num_workers : kiri_ort_num_cpus();
    if (w > 64) w = 64;
    if ((size_t)w > n_streams) w = (int32_t)n_streams;

    ParallelFbankCtx ctx;
    ctx.all_samples = all_samples;
    ctx.sample_offsets = sample_offsets;
    ctx.sample_lens = sample_lens;
    ctx.n_frames = n_frames;
    ctx.feat_offsets = feat_offsets;
    ctx.all_feats = all_feats;
    ctx.window = window;
    ctx.bit_rev256 = bit_rev256;
    ctx.tw256_re = tw256_re;
    ctx.tw256_im = tw256_im;
    ctx.unp_re = unp_re;
    ctx.unp_im = unp_im;
    ctx.mel_start = mel_start;
    ctx.mel_off = mel_off;
    ctx.mel_w = mel_w;
    ctx.n_streams = n_streams;
    ctx.end_stream = n_streams;
    ctx.next_stream = 0;
    ctx.bg_w1_next = 0;
    ctx.bg_w1_end = 0;
    ctx.frame_start = 0;
    ctx.frame_limit = 0;
    ctx.ready_frames = NULL;

    if (w <= 1) {
        parallel_fbank_worker(&ctx);
        return 0;
    }
    pthread_t threads[64];
    int32_t spawned = 0;
    for (int32_t i = 0; i < w; i++) {
        if (pthread_create(&threads[i], NULL, parallel_fbank_worker, &ctx) == 0) spawned++;
    }
    for (int32_t i = 0; i < spawned; i++) pthread_join(threads[i], NULL);
    return 0;
}

// ============================================================================
// Multi-core parallel greedy RNN-T decoder + joiner with thread-local dec cache
// ============================================================================

#define KIRI_DEC_CACHE_SIZE 4096
#define KIRI_DEC_CACHE_MASK 4095

typedef struct {
    KiriOrtModel* m;
    float blank_penalty;
    const float* all_enc_out;
    const uint64_t* out_offsets;
    const uint64_t* n_out_frames;
    int64_t* out_tokens;
    uint64_t* out_tok_lens;
    uint64_t max_toks_per_stream;
    size_t n_streams;
    size_t next_stream;
    int32_t error_code;
} ParallelGreedyCtx;

typedef struct {
    ParallelGreedyCtx* ctx;
    int32_t worker_id;
} ParallelGreedyArg;

static void native_decoder_eval(const KiriNativeRnnt* nr, int64_t y0, int64_t y1, float* out_dec) {
    const float* e0 = (y0 >= 0 && y0 < nr->vocab_size) ? (nr->dec_emb + (size_t)y0 * 512) : NULL;
    const float* e1 = (y1 >= 0 && y1 < nr->vocab_size) ? (nr->dec_emb + (size_t)y1 * 512) : NULL;
    float conv_out[512];
    const float* cw = nr->dec_conv_w;
    for (int co = 0; co < 512; co++) {
        int ci_base = (co >> 2) << 2;
        const float* w = cw + (size_t)co * 8;
        float acc = 0.0f;
        if (e0) {
            acc += e0[ci_base + 0] * w[0] + e0[ci_base + 1] * w[2]
                 + e0[ci_base + 2] * w[4] + e0[ci_base + 3] * w[6];
        }
        if (e1) {
            acc += e1[ci_base + 0] * w[1] + e1[ci_base + 1] * w[3]
                 + e1[ci_base + 2] * w[5] + e1[ci_base + 3] * w[7];
        }
        conv_out[co] = acc > 0.0f ? acc : 0.0f;
    }
    memcpy(out_dec, nr->dec_proj_b, 512 * sizeof(float));
    if (g_cblas_sgemv) {
        g_cblas_sgemv(101, 111, 512, 512, 1.0f, nr->dec_proj_w, 512, conv_out, 1, 1.0f, out_dec, 1);
    } else {
        for (int o = 0; o < 512; o++) {
            const float* row = nr->dec_proj_w + (size_t)o * 512;
            float s = out_dec[o];
            for (int k = 0; k < 512; k++) s += row[k] * conv_out[k];
            out_dec[o] = s;
        }
    }
}

static void* parallel_greedy_worker_native(void* arg) {
    ParallelGreedyArg* wa = (ParallelGreedyArg*)arg;
    ParallelGreedyCtx* ctx = wa->ctx;
    const KiriNativeRnnt* nr = ctx->m->native_rnnt;
    const size_t D = (size_t)nr->joiner_dim;
    const size_t V = (size_t)nr->vocab_size;

    uint64_t* cache_keys = (uint64_t*)malloc(KIRI_DEC_CACHE_SIZE * sizeof(uint64_t));
    float* cache_vecs = (float*)malloc(KIRI_DEC_CACHE_SIZE * D * sizeof(float));
    float* spec_in = (float*)malloc((size_t)KIRI_SPEC_M * D * sizeof(float));
    float* logits = (float*)malloc((size_t)KIRI_SPEC_M * V * sizeof(float));
    float dec_vec[512];
    if (!cache_keys || !cache_vecs || !spec_in || !logits) {
        free(cache_keys); free(cache_vecs); free(spec_in); free(logits);
        __atomic_store_n(&ctx->error_code, -11, __ATOMIC_RELAXED);
        return NULL;
    }
    memset(cache_keys, 0xFF, KIRI_DEC_CACHE_SIZE * sizeof(uint64_t));

    while (1) {
        size_t s = __atomic_fetch_add(&ctx->next_stream, 1, __ATOMIC_RELAXED);
        if (s >= ctx->n_streams) break;
        if (__atomic_load_n(&ctx->error_code, __ATOMIC_RELAXED) != 0) break;

        uint64_t nf = ctx->n_out_frames[s];
        int64_t* dst_toks = ctx->out_tokens + s * ctx->max_toks_per_stream;
        uint64_t tok_len = 0;
        if (nf == 0) {
            ctx->out_tok_lens[s] = 0;
            continue;
        }

        int64_t y0 = -1, y1 = 0;
        uint64_t cur_key = ((uint64_t)(y0 + 1) << 16) | (uint64_t)(y1 + 1);
        size_t slot = (size_t)(cur_key & KIRI_DEC_CACHE_MASK);
        if (cache_keys[slot] == cur_key) {
            memcpy(dec_vec, cache_vecs + slot * D, D * sizeof(float));
        } else {
            native_decoder_eval(nr, y0, y1, dec_vec);
            cache_keys[slot] = cur_key;
            memcpy(cache_vecs + slot * D, dec_vec, D * sizeof(float));
        }

        const float* enc_base = ctx->all_enc_out + ctx->out_offsets[s];
        uint64_t fi = 0;
        while (fi < nf) {
            int M = (int)(nf - fi < (uint64_t)KIRI_SPEC_M ? (nf - fi) : (uint64_t)KIRI_SPEC_M);
            for (int r = 0; r < M; r++) {
                const float* ef = enc_base + (fi + (uint64_t)r) * D;
                float* dst = spec_in + (size_t)r * D;
                for (size_t j = 0; j < D; j++) dst[j] = ef[j] + dec_vec[j];
            }
            int md = M * (int)D;
            if (g_vvtanhf) {
                g_vvtanhf(spec_in, spec_in, &md);
            } else {
                for (int i = 0; i < md; i++) spec_in[i] = tanhf(spec_in[i]);
            }
            for (int r = 0; r < M; r++) {
                memcpy(logits + (size_t)r * V, nr->join_b, V * sizeof(float));
            }
            if (g_cblas_sgemm) {
                g_cblas_sgemm(101, 111, 112, M, (int)V, (int)D, 1.0f, spec_in, (int)D, nr->join_w, (int)D, 1.0f, logits, (int)V);
            } else {
                const float* restrict W = nr->join_w;
                for (int r = 0; r < M; r++) {
                    const float* restrict a = spec_in + (size_t)r * D;
                    float* restrict c = logits + (size_t)r * V;
                    size_t y = 0;
                    for (; y + 3 < V; y += 4) {
                        const float* restrict b0 = W + (y + 0) * D;
                        const float* restrict b1 = W + (y + 1) * D;
                        const float* restrict b2 = W + (y + 2) * D;
                        const float* restrict b3 = W + (y + 3) * D;
                        float s0 = c[y + 0], s1 = c[y + 1], s2 = c[y + 2], s3 = c[y + 3];
                        for (size_t j = 0; j < D; j++) {
                            float aj = a[j];
                            s0 += aj * b0[j];
                            s1 += aj * b1[j];
                            s2 += aj * b2[j];
                            s3 += aj * b3[j];
                        }
                        c[y + 0] = s0; c[y + 1] = s1; c[y + 2] = s2; c[y + 3] = s3;
                    }
                    for (; y < V; y++) {
                        const float* restrict b = W + y * D;
                        float acc = c[y];
                        for (size_t j = 0; j < D; j++) acc += a[j] * b[j];
                        c[y] = acc;
                    }
                }
            }

            for (int r = 0; r < M; r++) {
                float* row = logits + (size_t)r * V;
                if (ctx->blank_penalty != 0.0f) row[0] -= ctx->blank_penalty;
                int64_t best_y = 0;
                float best_v = row[0];
                for (size_t y = 1; y < V; y++) {
                    if (row[y] > best_v) {
                        best_v = row[y];
                        best_y = (int64_t)y;
                    }
                }
                fi++;
                if (best_y != 0) {
                    if (tok_len < ctx->max_toks_per_stream) dst_toks[tok_len++] = best_y;
                    y0 = y1;
                    y1 = best_y;
                    cur_key = ((uint64_t)(y0 + 1) << 16) | (uint64_t)(y1 + 1);
                    slot = (size_t)(cur_key & KIRI_DEC_CACHE_MASK);
                    if (cache_keys[slot] == cur_key) {
                        memcpy(dec_vec, cache_vecs + slot * D, D * sizeof(float));
                    } else {
                        native_decoder_eval(nr, y0, y1, dec_vec);
                        cache_keys[slot] = cur_key;
                        memcpy(cache_vecs + slot * D, dec_vec, D * sizeof(float));
                    }
                    break; // Re-speculate remaining frames with updated decoder vector
                }
            }
        }
        ctx->out_tok_lens[s] = tok_len;
    }

    free(cache_keys); free(cache_vecs); free(spec_in); free(logits);
    return NULL;
}

static void* parallel_greedy_worker(void* arg) {
    ParallelGreedyArg* wa = (ParallelGreedyArg*)arg;
    ParallelGreedyCtx* ctx = wa->ctx;
    if (ctx->m->native_rnnt) {
        return parallel_greedy_worker_native(arg);
    }
    int32_t wid = wa->worker_id;
    KiriOrtModel* m = ctx->m;
    const OrtApi* api = m->env->api;
    OrtMemoryInfo* mem = m->env->mem_info;

    if (wid > 0 && wid < 64) {
        if (m->dec_pool[wid] == NULL) m->dec_pool[wid] = create_extra_session(m, m->dec_path, 1);
        if (m->join_pool[wid] == NULL) m->join_pool[wid] = create_extra_session(m, m->join_path, 1);
    }
    OrtSession* dec_sess = (wid >= 0 && wid < 64 && m->dec_pool[wid]) ? m->dec_pool[wid] : m->dec_sess;
    OrtSession* join_sess = (wid >= 0 && wid < 64 && m->join_pool[wid]) ? m->join_pool[wid] : m->join_sess;

    size_t cs = (size_t)m->context_size;
    size_t d = (size_t)m->joiner_dim;
    size_t v = (size_t)m->vocab_size;

    int64_t* dec_y = (int64_t*)calloc(cs, sizeof(int64_t));
    float* dec_out = (float*)calloc(d, sizeof(float));
    float* join_enc = (float*)calloc(d, sizeof(float));
    float* join_dec = (float*)calloc(d, sizeof(float));
    float* join_out = (float*)calloc(v, sizeof(float));
    uint64_t* cache_keys = (uint64_t*)malloc(KIRI_DEC_CACHE_SIZE * sizeof(uint64_t));
    float* cache_vecs = (float*)malloc(KIRI_DEC_CACHE_SIZE * d * sizeof(float));
    if (!dec_y || !dec_out || !join_enc || !join_dec || !join_out || !cache_keys || !cache_vecs) {
        free(dec_y); free(dec_out); free(join_enc); free(join_dec); free(join_out);
        free(cache_keys); free(cache_vecs);
        __atomic_store_n(&ctx->error_code, -11, __ATOMIC_RELAXED);
        return NULL;
    }
    memset(cache_keys, 0xFF, KIRI_DEC_CACHE_SIZE * sizeof(uint64_t));

    int64_t y_dims[2] = {1, (int64_t)cs};
    int64_t d_dims[2] = {1, (int64_t)d};
    int64_t v_dims[2] = {1, (int64_t)v};
    OrtValue *dec_y_val = NULL, *dec_out_val = NULL, *je_val = NULL, *jd_val = NULL, *jo_val = NULL;
    if (api->CreateTensorWithDataAsOrtValue(mem, dec_y, cs * sizeof(int64_t), y_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &dec_y_val) != NULL ||
        api->CreateTensorWithDataAsOrtValue(mem, dec_out, d * sizeof(float), d_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &dec_out_val) != NULL ||
        api->CreateTensorWithDataAsOrtValue(mem, join_enc, d * sizeof(float), d_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &je_val) != NULL ||
        api->CreateTensorWithDataAsOrtValue(mem, join_dec, d * sizeof(float), d_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &jd_val) != NULL ||
        api->CreateTensorWithDataAsOrtValue(mem, join_out, v * sizeof(float), v_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &jo_val) != NULL) {
        __atomic_store_n(&ctx->error_code, -12, __ATOMIC_RELAXED);
        goto cleanup;
    }

    const char* dec_in_names[1] = { m->dec_in_name };
    const char* dec_out_names[1] = { m->dec_out_name };
    const char* join_in_names[2] = { m->join_enc_name, m->join_dec_name };
    const char* join_out_names[1] = { m->join_out_name };

    while (1) {
        size_t s = __atomic_fetch_add(&ctx->next_stream, 1, __ATOMIC_RELAXED);
        if (s >= ctx->n_streams) break;
        if (__atomic_load_n(&ctx->error_code, __ATOMIC_RELAXED) != 0) break;

        uint64_t nf = ctx->n_out_frames[s];
        int64_t* dst_toks = ctx->out_tokens + s * ctx->max_toks_per_stream;
        uint64_t tok_len = 0;
        if (nf == 0) {
            ctx->out_tok_lens[s] = 0;
            continue;
        }

        for (size_t i = 0; i + 1 < cs; i++) dec_y[i] = -1;
        dec_y[cs - 1] = 0;

        uint64_t cur_key = (cs == 2) ? (((uint64_t)(dec_y[0] + 1) << 16) | (uint64_t)(dec_y[1] + 1)) : UINT64_MAX;
        size_t slot = (size_t)(cur_key & KIRI_DEC_CACHE_MASK);
        if (cur_key != UINT64_MAX && cache_keys[slot] == cur_key) {
            memcpy(join_dec, cache_vecs + slot * d, d * sizeof(float));
        } else {
            const OrtValue* di[1] = { dec_y_val };
            OrtValue* do_[1] = { dec_out_val };
            OrtStatus* st = api->Run(dec_sess, NULL, dec_in_names, di, 1, dec_out_names, 1, do_);
            if (st != NULL) { api->ReleaseStatus(st); __atomic_store_n(&ctx->error_code, -13, __ATOMIC_RELAXED); break; }
            memcpy(join_dec, dec_out, d * sizeof(float));
            if (cur_key != UINT64_MAX) {
                cache_keys[slot] = cur_key;
                memcpy(cache_vecs + slot * d, dec_out, d * sizeof(float));
            }
        }

        const float* enc_base = ctx->all_enc_out + ctx->out_offsets[s];
        for (uint64_t fi = 0; fi < nf; fi++) {
            memcpy(join_enc, enc_base + fi * d, d * sizeof(float));
            const OrtValue* ji[2] = { je_val, jd_val };
            OrtValue* jo[1] = { jo_val };
            OrtStatus* st = api->Run(join_sess, NULL, join_in_names, ji, 2, join_out_names, 1, jo);
            if (st != NULL) { api->ReleaseStatus(st); __atomic_store_n(&ctx->error_code, -14, __ATOMIC_RELAXED); break; }
            if (ctx->blank_penalty != 0.0f) join_out[0] -= ctx->blank_penalty;
            int64_t best_y = 0;
            float best_v = join_out[0];
            for (size_t y = 1; y < v; y++) {
                if (join_out[y] > best_v) {
                    best_v = join_out[y];
                    best_y = (int64_t)y;
                }
            }
            if (best_y != 0) {
                if (tok_len < ctx->max_toks_per_stream) {
                    dst_toks[tok_len++] = best_y;
                }
                for (size_t i = 0; i + 1 < cs; i++) dec_y[i] = dec_y[i + 1];
                dec_y[cs - 1] = best_y;
                cur_key = (cs == 2) ? (((uint64_t)(dec_y[0] + 1) << 16) | (uint64_t)(dec_y[1] + 1)) : UINT64_MAX;
                slot = (size_t)(cur_key & KIRI_DEC_CACHE_MASK);
                if (cur_key != UINT64_MAX && cache_keys[slot] == cur_key) {
                    memcpy(join_dec, cache_vecs + slot * d, d * sizeof(float));
                } else {
                    const OrtValue* di[1] = { dec_y_val };
                    OrtValue* do_[1] = { dec_out_val };
                    st = api->Run(dec_sess, NULL, dec_in_names, di, 1, dec_out_names, 1, do_);
                    if (st != NULL) { api->ReleaseStatus(st); __atomic_store_n(&ctx->error_code, -13, __ATOMIC_RELAXED); break; }
                    memcpy(join_dec, dec_out, d * sizeof(float));
                    if (cur_key != UINT64_MAX) {
                        cache_keys[slot] = cur_key;
                        memcpy(cache_vecs + slot * d, dec_out, d * sizeof(float));
                    }
                }
            }
        }
        ctx->out_tok_lens[s] = tok_len;
    }

cleanup:
    if (jo_val) api->ReleaseValue(jo_val);
    if (jd_val) api->ReleaseValue(jd_val);
    if (je_val) api->ReleaseValue(je_val);
    if (dec_out_val) api->ReleaseValue(dec_out_val);
    if (dec_y_val) api->ReleaseValue(dec_y_val);
    free(dec_y); free(dec_out); free(join_enc); free(join_dec); free(join_out);
    free(cache_keys); free(cache_vecs);
    return NULL;
}

int32_t kiri_ort_parallel_greedy_decode(
    uint64_t model_h,
    int32_t num_workers,
    float blank_penalty,
    const float* all_enc_out, size_t all_enc_out_len,
    const uint64_t* out_offsets, size_t n_streams,
    const uint64_t* n_out_frames, size_t n_out_frames_len,
    int64_t* out_tokens, size_t out_tokens_len,
    uint64_t* out_tok_lens, size_t out_tok_lens_len,
    uint64_t max_toks_per_stream
) {
    (void)all_enc_out_len; (void)out_tokens_len;
    if (!model_h || !all_enc_out || !out_offsets || !n_out_frames || !out_tokens || !out_tok_lens) return -1;
    if (n_streams == 0) return 0;
    if (n_out_frames_len < n_streams || out_tok_lens_len < n_streams) return -2;

    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)model_h;
    int32_t w = num_workers > 0 ? num_workers : kiri_ort_num_cpus();
    if (w > 64) w = 64;
    if ((size_t)w > n_streams) w = (int32_t)n_streams;
    if (!m->native_rnnt) {
        if (w > m->dec_pool_size) m->dec_pool_size = w;
        if (w > m->join_pool_size) m->join_pool_size = w;
    }

    ParallelGreedyCtx ctx;
    ctx.m = m;
    ctx.blank_penalty = blank_penalty;
    ctx.all_enc_out = all_enc_out;
    ctx.out_offsets = out_offsets;
    ctx.n_out_frames = n_out_frames;
    ctx.out_tokens = out_tokens;
    ctx.out_tok_lens = out_tok_lens;
    ctx.max_toks_per_stream = max_toks_per_stream;
    ctx.n_streams = n_streams;
    ctx.next_stream = 0;
    ctx.error_code = 0;

    ParallelGreedyArg wargs[64];
    if (w <= 1) {
        wargs[0].ctx = &ctx;
        wargs[0].worker_id = 0;
        parallel_greedy_worker(&wargs[0]);
        return ctx.error_code;
    }
    pthread_t threads[64];
    int32_t spawned = 0;
    for (int32_t i = 0; i < w; i++) {
        wargs[i].ctx = &ctx;
        wargs[i].worker_id = i;
        if (pthread_create(&threads[i], NULL, parallel_greedy_worker, &wargs[i]) == 0) spawned++;
    }
    for (int32_t i = 0; i < spawned; i++) pthread_join(threads[i], NULL);
    return ctx.error_code;
}

static void native_decode_one_stream(
    const KiriNativeRnnt* nr,
    float blank_penalty,
    const float* enc_base,
    uint64_t nf,
    int64_t* dst_toks,
    uint64_t max_toks,
    uint64_t* out_tok_len,
    uint64_t* cache_keys,
    float* cache_vecs,
    float* spec_in,
    float* logits
) {
    const size_t D = (size_t)nr->joiner_dim;
    const size_t V = (size_t)nr->vocab_size;
    if (nf == 0) {
        *out_tok_len = 0;
        return;
    }
    float dec_vec[512];
    uint64_t tok_len = 0;
    int64_t y0 = -1, y1 = 0;
    uint64_t cur_key = ((uint64_t)(y0 + 1) << 16) | (uint64_t)(y1 + 1);
    size_t slot = (size_t)(cur_key & KIRI_DEC_CACHE_MASK);
    if (cache_keys[slot] == cur_key) {
        memcpy(dec_vec, cache_vecs + slot * D, D * sizeof(float));
    } else {
        native_decoder_eval(nr, y0, y1, dec_vec);
        cache_keys[slot] = cur_key;
        memcpy(cache_vecs + slot * D, dec_vec, D * sizeof(float));
    }

    uint64_t fi = 0;
    while (fi < nf) {
        int M = (int)(nf - fi < (uint64_t)KIRI_SPEC_M ? (nf - fi) : (uint64_t)KIRI_SPEC_M);
        for (int r = 0; r < M; r++) {
            const float* ef = enc_base + (fi + (uint64_t)r) * D;
            float* dst = spec_in + (size_t)r * D;
            for (size_t j = 0; j < D; j++) dst[j] = ef[j] + dec_vec[j];
        }
        int md = M * (int)D;
        if (g_vvtanhf) {
            g_vvtanhf(spec_in, spec_in, &md);
        } else {
            for (int i = 0; i < md; i++) spec_in[i] = tanhf(spec_in[i]);
        }
        for (int r = 0; r < M; r++) {
            memcpy(logits + (size_t)r * V, nr->join_b, V * sizeof(float));
        }
        if (g_cblas_sgemm) {
            g_cblas_sgemm(101, 111, 112, M, (int)V, (int)D, 1.0f, spec_in, (int)D, nr->join_w, (int)D, 1.0f, logits, (int)V);
        } else {
            const float* restrict W = nr->join_w;
            for (int r = 0; r < M; r++) {
                const float* restrict a = spec_in + (size_t)r * D;
                float* restrict c = logits + (size_t)r * V;
                size_t y = 0;
                for (; y + 3 < V; y += 4) {
                    const float* restrict b0 = W + (y + 0) * D;
                    const float* restrict b1 = W + (y + 1) * D;
                    const float* restrict b2 = W + (y + 2) * D;
                    const float* restrict b3 = W + (y + 3) * D;
                    float s0 = c[y + 0], s1 = c[y + 1], s2 = c[y + 2], s3 = c[y + 3];
                    for (size_t j = 0; j < D; j++) {
                        float aj = a[j];
                        s0 += aj * b0[j];
                        s1 += aj * b1[j];
                        s2 += aj * b2[j];
                        s3 += aj * b3[j];
                    }
                    c[y + 0] = s0; c[y + 1] = s1; c[y + 2] = s2; c[y + 3] = s3;
                }
                for (; y < V; y++) {
                    const float* restrict b = W + y * D;
                    float acc = c[y];
                    for (size_t j = 0; j < D; j++) acc += a[j] * b[j];
                    c[y] = acc;
                }
            }
        }

        for (int r = 0; r < M; r++) {
            float* row = logits + (size_t)r * V;
            if (blank_penalty != 0.0f) row[0] -= blank_penalty;
            int64_t best_y = 0;
            float best_v = row[0];
            for (size_t y = 1; y < V; y++) {
                if (row[y] > best_v) {
                    best_v = row[y];
                    best_y = (int64_t)y;
                }
            }
            fi++;
            if (best_y != 0) {
                if (tok_len < max_toks) dst_toks[tok_len++] = best_y;
                y0 = y1;
                y1 = best_y;
                cur_key = ((uint64_t)(y0 + 1) << 16) | (uint64_t)(y1 + 1);
                slot = (size_t)(cur_key & KIRI_DEC_CACHE_MASK);
                if (cache_keys[slot] == cur_key) {
                    memcpy(dec_vec, cache_vecs + slot * D, D * sizeof(float));
                } else {
                    native_decoder_eval(nr, y0, y1, dec_vec);
                    cache_keys[slot] = cur_key;
                    memcpy(cache_vecs + slot * D, dec_vec, D * sizeof(float));
                }
                break;
            }
        }
    }
    *out_tok_len = tok_len;
}

static void* overlapped_greedy_worker(void* arg) {
    ReadyDecodeQueue* q = (ReadyDecodeQueue*)arg;
    const KiriNativeRnnt* nr = q->m->native_rnnt;
    const size_t D = (size_t)nr->joiner_dim;
    const size_t V = (size_t)nr->vocab_size;

    uint64_t* cache_keys = (uint64_t*)malloc(KIRI_DEC_CACHE_SIZE * sizeof(uint64_t));
    float* cache_vecs = (float*)malloc(KIRI_DEC_CACHE_SIZE * D * sizeof(float));
    float* spec_in = (float*)malloc((size_t)KIRI_SPEC_M * D * sizeof(float));
    float* logits = (float*)malloc((size_t)KIRI_SPEC_M * V * sizeof(float));
    if (!cache_keys || !cache_vecs || !spec_in || !logits) {
        free(cache_keys); free(cache_vecs); free(spec_in); free(logits);
        __atomic_store_n(&q->error_code, -11, __ATOMIC_RELAXED);
        return NULL;
    }
    memset(cache_keys, 0xFF, KIRI_DEC_CACHE_SIZE * sizeof(uint64_t));

    while (1) {
        pthread_mutex_lock(&q->mu);
        while (q->head == q->tail && !q->done) {
            pthread_cond_wait(&q->cv, &q->mu);
        }
        if (q->head == q->tail && q->done) {
            pthread_mutex_unlock(&q->mu);
            break;
        }
        size_t s = q->items[q->head++];
        pthread_mutex_unlock(&q->mu);

        if (__atomic_load_n(&q->error_code, __ATOMIC_RELAXED) != 0) continue;
        native_decode_one_stream(
            nr, q->blank_penalty,
            q->all_enc_out + q->out_offsets[s], q->n_out_frames[s],
            q->out_tokens + s * q->max_toks_per_stream, q->max_toks_per_stream,
            &q->out_tok_lens[s],
            cache_keys, cache_vecs, spec_in, logits
        );
    }

    free(cache_keys); free(cache_vecs); free(spec_in); free(logits);
    return NULL;
}

int32_t kiri_ort_parallel_encode_batched(
    uint64_t model_h,
    int32_t num_workers,
    int32_t batch_size,
    const float* all_feats, size_t all_feats_len,
    const uint64_t* feat_offsets, size_t n_streams,
    const uint64_t* n_frames, size_t n_frames_len,
    float* all_enc_out, size_t all_enc_out_len,
    const uint64_t* out_offsets, size_t out_offsets_len
) {
    return parallel_encode_batched_core(
        model_h, num_workers, batch_size,
        all_feats, all_feats_len, feat_offsets, n_streams,
        n_frames, n_frames_len, all_enc_out, all_enc_out_len, out_offsets, out_offsets_len,
        NULL, NULL
    );
}

int32_t kiri_ort_parallel_encode_decode_batched(
    uint64_t model_h,
    int32_t enc_workers,
    int32_t dec_workers,
    int32_t batch_size,
    float blank_penalty,
    const float* all_feats, size_t all_feats_len,
    const uint64_t* feat_offsets, size_t n_streams,
    const uint64_t* n_frames, size_t n_frames_len,
    float* all_enc_out, size_t all_enc_out_len,
    const uint64_t* out_offsets, size_t out_offsets_len,
    const uint64_t* n_out_frames, size_t n_out_frames_len,
    int64_t* out_tokens, size_t out_tokens_len,
    uint64_t* out_tok_lens, size_t out_tok_lens_len,
    uint64_t max_toks_per_stream
) {
    if (!model_h || !all_feats || !feat_offsets || !n_frames || !all_enc_out || !out_offsets ||
        !n_out_frames || !out_tokens || !out_tok_lens) return -1;
    if (n_streams == 0) return 0;
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)model_h;

    if (batch_size <= 1 || !m->native_rnnt) {
        int32_t rc = parallel_encode_batched_core(
            model_h, enc_workers, batch_size,
            all_feats, all_feats_len, feat_offsets, n_streams,
            n_frames, n_frames_len, all_enc_out, all_enc_out_len, out_offsets, out_offsets_len,
            NULL, NULL
        );
        if (rc < 0) return rc;
        return kiri_ort_parallel_greedy_decode(
            model_h, dec_workers, blank_penalty,
            all_enc_out, all_enc_out_len, out_offsets, n_streams,
            n_out_frames, n_out_frames_len,
            out_tokens, out_tokens_len, out_tok_lens, out_tok_lens_len,
            max_toks_per_stream
        );
    }

    ReadyDecodeQueue dq;
    memset(&dq, 0, sizeof(dq));
    dq.m = m;
    dq.blank_penalty = blank_penalty;
    dq.all_enc_out = all_enc_out;
    dq.out_offsets = out_offsets;
    dq.n_out_frames = n_out_frames;
    dq.out_tokens = out_tokens;
    dq.out_tok_lens = out_tok_lens;
    dq.max_toks_per_stream = max_toks_per_stream;
    dq.cap = n_streams;
    dq.items = (size_t*)malloc(n_streams * sizeof(size_t));
    if (!dq.items) return -11;
    pthread_mutex_init(&dq.mu, NULL);
    pthread_cond_init(&dq.cv, NULL);

    int32_t dw = dec_workers > 0 ? dec_workers : kiri_ort_num_cpus();
    if (dw > 1 && enc_workers > 0) dw = dw > 2 ? dw - 1 : 1;
    if (dw > 16) dw = 16;
    if ((size_t)dw > n_streams) dw = (int32_t)n_streams;

    pthread_t dthreads[16];
    int32_t dspawned = 0;
    for (int32_t i = 0; i < dw; i++) {
        if (pthread_create(&dthreads[i], NULL, overlapped_greedy_worker, &dq) == 0) {
            dspawned++;
        }
    }

    int32_t enc_rc = parallel_encode_batched_core(
        model_h, enc_workers, batch_size,
        all_feats, all_feats_len, feat_offsets, n_streams,
        n_frames, n_frames_len, all_enc_out, all_enc_out_len, out_offsets, out_offsets_len,
        &dq, NULL
    );

    ready_q_finish(&dq);
    for (int32_t i = 0; i < dspawned; i++) {
        pthread_join(dthreads[i], NULL);
    }

    int32_t dec_rc = dq.error_code;
    pthread_cond_destroy(&dq.cv);
    pthread_mutex_destroy(&dq.mu);
    free(dq.items);
    if (enc_rc < 0) return enc_rc;
    return dec_rc;
}

static uint64_t kiri_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

// Fully overlapped 3-stage pipeline:
//   Stage 1 (sync): Wave-1 fbank (first B streams) on all CPU cores (~20ms)
//   Stage 2 (async): Wave-2..N fbank on background CPU cores + GPU encoder + AMX/BLAS greedy decode
// Reuses model-cached scratch buffers for all_feats and all_enc_out (zero per-call mmap/page-faults).
int32_t kiri_ort_parallel_fbank_encode_decode_batched(
    uint64_t model_h,
    int32_t enc_workers,
    int32_t cpu_workers,
    int32_t batch_size,
    float blank_penalty,
    const float* all_samples, size_t all_samples_len,
    const uint64_t* sample_offsets, size_t n_streams,
    const uint64_t* sample_lens, size_t sample_lens_len,
    const uint64_t* n_frames, size_t n_frames_len,
    const uint64_t* feat_offsets, size_t feat_offsets_len,
    uint64_t total_feat_elems,
    const uint64_t* out_offsets, size_t out_offsets_len,
    const uint64_t* n_out_frames, size_t n_out_frames_len,
    uint64_t total_out_elems,
    const float* window, size_t window_len,
    const uint64_t* bit_rev256, size_t bit_rev_len,
    const float* tw256_re, size_t tw_re_len,
    const float* tw256_im, size_t tw_im_len,
    const float* unp_re, size_t unp_re_len,
    const float* unp_im, size_t unp_im_len,
    const uint64_t* mel_start, size_t mel_start_len,
    const uint64_t* mel_off, size_t mel_off_len,
    const float* mel_w, size_t mel_w_len,
    int64_t* out_tokens, size_t out_tokens_len,
    uint64_t* out_tok_lens, size_t out_tok_lens_len,
    uint64_t max_toks_per_stream,
    uint64_t* out_timings_ns, size_t out_timings_len
) {
    (void)mel_w_len;
    if (!model_h || !sample_offsets || !sample_lens || !n_frames || !feat_offsets ||
        !out_offsets || !n_out_frames || !out_tokens || !out_tok_lens) return -1;
    if (n_streams == 0) return 0;
    if (sample_lens_len < n_streams || n_frames_len < n_streams || feat_offsets_len < n_streams ||
        out_offsets_len < n_streams || n_out_frames_len < n_streams || out_tok_lens_len < n_streams) return -2;
    if (window_len < 400 || bit_rev_len < 256 || tw_re_len < 128 || tw_im_len < 128 ||
        unp_re_len < 129 || unp_im_len < 129 || mel_start_len < 80 || mel_off_len < 81) return -3;

    load_accel_lib();
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)model_h;

    size_t req_feats = (size_t)(total_feat_elems > 0 ? total_feat_elems : 1);
    size_t req_out = (size_t)(total_out_elems > 0 ? total_out_elems : 1);
    if (req_feats > m->scratch_feats_cap) {
        float* nf = (float*)realloc(m->scratch_feats, req_feats * sizeof(float));
        if (!nf) return -11;
        m->scratch_feats = nf;
        m->scratch_feats_cap = req_feats;
    }
    if (req_out > m->scratch_enc_out_cap) {
        float* no = (float*)realloc(m->scratch_enc_out, req_out * sizeof(float));
        if (!no) return -11;
        m->scratch_enc_out = no;
        m->scratch_enc_out_cap = req_out;
    }

    const float* samples_ptr = (all_samples && all_samples_len > 0) ? all_samples : m->scratch_samples;
    if (!samples_ptr) return -1;

    int32_t cw = cpu_workers > 0 ? cpu_workers : kiri_ort_num_cpus();
    if (cw > 64) cw = 64;

    uint64_t* ready_frames = (uint64_t*)calloc(n_streams, sizeof(uint64_t));
    if (!ready_frames) return -11;

    // Stream fbank in two phases on GPU providers:
    //   Phase 1 (sync, ~4ms): first 145 frames (4 chunks) of Wave-1 (0..B-1) across all CPU cores
    //   Phase 2 (async): finish remaining Wave-1 frames + all Wave-2..N streams while GPU runs!
    int can_stream_fbank = (batch_size > 1 && m->native_rnnt != NULL &&
                            (m->provider_id == 2 || m->provider_id == 3 || m->provider_id == 4)) ? 1 : 0;
    size_t init_n = can_stream_fbank ? ((size_t)batch_size < n_streams ? (size_t)batch_size : n_streams) : n_streams;
    uint64_t init_frames = can_stream_fbank ? (uint64_t)(m->chunk_frames + 3 * m->chunk_shift + 4) : 0;

    ParallelFbankCtx fb_ctx;
    fb_ctx.all_samples = samples_ptr;
    fb_ctx.sample_offsets = sample_offsets;
    fb_ctx.sample_lens = sample_lens;
    fb_ctx.n_frames = n_frames;
    fb_ctx.feat_offsets = feat_offsets;
    fb_ctx.all_feats = m->scratch_feats;
    fb_ctx.window = window;
    fb_ctx.bit_rev256 = bit_rev256;
    fb_ctx.tw256_re = tw256_re;
    fb_ctx.tw256_im = tw256_im;
    fb_ctx.unp_re = unp_re;
    fb_ctx.unp_im = unp_im;
    fb_ctx.mel_start = mel_start;
    fb_ctx.mel_off = mel_off;
    fb_ctx.mel_w = mel_w;
    fb_ctx.n_streams = n_streams;
    fb_ctx.end_stream = init_n;
    fb_ctx.next_stream = 0;
    fb_ctx.bg_w1_next = 0;
    fb_ctx.bg_w1_end = 0;
    fb_ctx.frame_start = 0;
    fb_ctx.frame_limit = init_frames;
    fb_ctx.ready_frames = ready_frames;

    // Stage 1: Sync Burst-0 fbank across all CPU cores (~4ms on M1 Max)
    uint64_t t_fb0 = kiri_now_ns();
    int32_t fb_w = (size_t)cw > init_n ? (int32_t)init_n : cw;
    if (fb_w <= 1) {
        parallel_fbank_worker(&fb_ctx);
    } else {
        pthread_t fb_threads[64];
        int32_t spawned = 0;
        for (int32_t i = 0; i < fb_w; i++) {
            if (pthread_create(&fb_threads[i], NULL, parallel_fbank_worker, &fb_ctx) == 0) spawned++;
        }
        for (int32_t i = 0; i < spawned; i++) pthread_join(fb_threads[i], NULL);
    }
    uint64_t fb_ns = kiri_now_ns() - t_fb0;

    // Stage 2: Launch background fbank threads concurrently with GPU encode + greedy decode
    pthread_t bg_fb_threads[16];
    int32_t bg_fb_spawned = 0;
    if (can_stream_fbank) {
        fb_ctx.bg_w1_next = 0;
        fb_ctx.bg_w1_end = init_n;
        fb_ctx.frame_start = init_frames;
        fb_ctx.frame_limit = 0;
        fb_ctx.next_stream = init_n;
        fb_ctx.end_stream = n_streams;
        int32_t bg_w = cw > 2 ? cw - 2 : 1;
        if (bg_w > 8) bg_w = 8;
        for (int32_t i = 0; i < bg_w; i++) {
            if (pthread_create(&bg_fb_threads[i], NULL, parallel_fbank_bg_worker, &fb_ctx) == 0) bg_fb_spawned++;
        }
    }

    uint64_t t_enc0 = kiri_now_ns();
    int32_t rc = 0;
    if (batch_size <= 1 || !m->native_rnnt) {
        rc = parallel_encode_batched_core(
            model_h, enc_workers, batch_size,
            m->scratch_feats, req_feats, feat_offsets, n_streams,
            n_frames, n_frames_len, m->scratch_enc_out, req_out, out_offsets, out_offsets_len,
            NULL, ready_frames
        );
        if (rc >= 0) {
            rc = kiri_ort_parallel_greedy_decode(
                model_h, cw, blank_penalty,
                m->scratch_enc_out, req_out, out_offsets, n_streams,
                n_out_frames, n_out_frames_len,
                out_tokens, out_tokens_len, out_tok_lens, out_tok_lens_len,
                max_toks_per_stream
            );
        }
    } else {
        ReadyDecodeQueue dq;
        memset(&dq, 0, sizeof(dq));
        dq.m = m;
        dq.blank_penalty = blank_penalty;
        dq.all_enc_out = m->scratch_enc_out;
        dq.out_offsets = out_offsets;
        dq.n_out_frames = n_out_frames;
        dq.out_tokens = out_tokens;
        dq.out_tok_lens = out_tok_lens;
        dq.max_toks_per_stream = max_toks_per_stream;
        dq.cap = n_streams;
        dq.items = (size_t*)malloc(n_streams * sizeof(size_t));
        if (!dq.items) {
            rc = -11;
        } else {
            pthread_mutex_init(&dq.mu, NULL);
            pthread_cond_init(&dq.cv, NULL);
            int32_t dw = cw > 2 ? cw - 1 : 1;
            if (dw > 16) dw = 16;
            if ((size_t)dw > n_streams) dw = (int32_t)n_streams;
            pthread_t dthreads[16];
            int32_t dspawned = 0;
            for (int32_t i = 0; i < dw; i++) {
                if (pthread_create(&dthreads[i], NULL, overlapped_greedy_worker, &dq) == 0) dspawned++;
            }
            int32_t enc_rc = parallel_encode_batched_core(
                model_h, enc_workers, batch_size,
                m->scratch_feats, req_feats, feat_offsets, n_streams,
                n_frames, n_frames_len, m->scratch_enc_out, req_out, out_offsets, out_offsets_len,
                &dq, ready_frames
            );
            ready_q_finish(&dq);
            for (int32_t i = 0; i < dspawned; i++) pthread_join(dthreads[i], NULL);
            rc = (enc_rc < 0) ? enc_rc : dq.error_code;
            pthread_cond_destroy(&dq.cv);
            pthread_mutex_destroy(&dq.mu);
            free(dq.items);
        }
    }
    uint64_t enc_ns = kiri_now_ns() - t_enc0;

    for (int32_t i = 0; i < bg_fb_spawned; i++) pthread_join(bg_fb_threads[i], NULL);
    free(ready_frames);

    if (out_timings_ns && out_timings_len >= 2) {
        out_timings_ns[0] = fb_ns;
        out_timings_ns[1] = enc_ns;
    }
    return rc;
}
