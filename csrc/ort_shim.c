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
#include <time.h>
#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/resource.h>

#define KIRI_MAX_STATE_TENSORS 128
#define KIRI_MAX_BEAM 16
#define KIRI_MAX_BATCH 64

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
    int32_t enc_pool_size;
    char* enc_path;
    char* model_dir;
    int32_t provider_id;     // 0=cpu, 1=coreml, 2=cuda, 3=metal, 4=tensorrt
    int32_t saved_threads;
    int32_t saved_spin;
    int32_t saved_opt;
    uint64_t mps_cache[KIRI_MAX_BATCH + 1];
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

    char last_error[512];
} KiriOrtModel;

typedef struct {
    KiriOrtModel* model;
    uint64_t mps_handle;
    int mps_needs_reset;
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
typedef void (*MpsDestroyFn)(uint64_t);
typedef int32_t (*MpsBatchSizeFn)(uint64_t);
typedef void (*MpsResetAllFn)(uint64_t);
typedef void (*MpsResetSlotFn)(uint64_t, int32_t);
typedef int32_t (*MpsEncodeChunkFn)(uint64_t, const float*, float*);

static void* g_mps_dl = NULL;
static int g_mps_load_attempted = 0;
static MpsIsAvailableFn g_mps_is_available = NULL;
static MpsLoadFn g_mps_load = NULL;
static MpsDestroyFn g_mps_destroy = NULL;
static MpsBatchSizeFn g_mps_batch_size = NULL;
static MpsResetAllFn g_mps_reset_all = NULL;
static MpsResetSlotFn g_mps_reset_slot = NULL;
static MpsEncodeChunkFn g_mps_encode_chunk = NULL;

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
            g_mps_destroy = (MpsDestroyFn)dlsym(g_mps_dl, "kiri_mps_destroy");
            g_mps_batch_size = (MpsBatchSizeFn)dlsym(g_mps_dl, "kiri_mps_batch_size");
            g_mps_reset_all = (MpsResetAllFn)dlsym(g_mps_dl, "kiri_mps_reset_all");
            g_mps_reset_slot = (MpsResetSlotFn)dlsym(g_mps_dl, "kiri_mps_reset_slot");
            g_mps_encode_chunk = (MpsEncodeChunkFn)dlsym(g_mps_dl, "kiri_mps_encode_chunk");
            if (g_mps_is_available && g_mps_load && g_mps_destroy && g_mps_reset_all && g_mps_reset_slot && g_mps_encode_chunk) {
                return 0;
            }
            dlclose(g_mps_dl);
            g_mps_dl = NULL;
            g_mps_encode_chunk = NULL;
        }
    }
#endif
    return -1;
}

static uint64_t get_or_load_mps(KiriOrtModel* m, int32_t batch_size) {
    if (!m || m->provider_id != 3 || batch_size < 1 || batch_size > KIRI_MAX_BATCH) return 0;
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
            OrtStatus* cst = api->SessionOptionsAppendExecutionProvider(enc_so, "CUDA", keys, vals, 4);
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
            const char* trt_keys[4] = {
                "device_id",
                "trt_fp16_enable",
                "trt_engine_cache_enable",
                "trt_engine_cache_path"
            };
            const char* trt_vals[4] = {
                "0",
                "1",
                "1",
                "/tmp/kiri_trt_cache"
            };
            OrtStatus* tst = api->SessionOptionsAppendExecutionProvider(enc_so, "TensorRT", trt_keys, trt_vals, 4);
            if (tst) {
                fprintf(stderr, "kiri-asr: TensorRT EP init warning: %s (falling back to CPU)\n", api->GetErrorMessage(tst));
                api->ReleaseStatus(tst);
                api->ReleaseSessionOptions(enc_so);
                enc_so = NULL;
            } else {
                const char* ckeys[1] = {"device_id"};
                const char* cvals[1] = {"0"};
                OrtStatus* cst = api->SessionOptionsAppendExecutionProvider(enc_so, "CUDA", ckeys, cvals, 1);
                if (cst) api->ReleaseStatus(cst);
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
        }
    } else {
        if (check_status(api, api->CreateSession(env->env, enc_path, so, &m->enc_sess), m->last_error, sizeof(m->last_error)) != 0) goto fail;
    }
    m->enc_pool[0] = m->enc_sess;
    m->enc_pool_size = 1;
    m->enc_path = strdup(enc_path);
    m->saved_threads = threads;
    m->saved_spin = disable_spinning;
    m->saved_opt = graph_opt_level;
    if (check_status(api, api->CreateSession(env->env, dec_path, so, &m->dec_sess), m->last_error, sizeof(m->last_error)) != 0) goto fail;
    if (check_status(api, api->CreateSession(env->env, join_path, so, &m->join_sess), m->last_error, sizeof(m->last_error)) != 0) goto fail;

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

    api->ReleaseSessionOptions(so);
    return (uint64_t)(uintptr_t)m;

fail:
    if (so) api->ReleaseSessionOptions(so);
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
    free(m);
    return 0;
}

void kiri_ort_model_destroy(uint64_t model_h) {
    if (!model_h) return;
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)model_h;
    const OrtApi* api = m->env->api;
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
    free(m->enc_path);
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
    free(m);
}

int32_t kiri_ort_model_chunk_frames(uint64_t h) { return h ? ((KiriOrtModel*)(uintptr_t)h)->chunk_frames : 0; }
int32_t kiri_ort_model_chunk_shift(uint64_t h)  { return h ? ((KiriOrtModel*)(uintptr_t)h)->chunk_shift : 0; }
int32_t kiri_ort_model_enc_out_frames(uint64_t h) { return h ? ((KiriOrtModel*)(uintptr_t)h)->enc_out_frames : 0; }
int32_t kiri_ort_model_context_size(uint64_t h) { return h ? ((KiriOrtModel*)(uintptr_t)h)->context_size : 0; }
int32_t kiri_ort_model_vocab_size(uint64_t h)   { return h ? ((KiriOrtModel*)(uintptr_t)h)->vocab_size : 0; }
int32_t kiri_ort_model_joiner_dim(uint64_t h)   { return h ? ((KiriOrtModel*)(uintptr_t)h)->joiner_dim : 0; }

uint64_t kiri_ort_stream_create(uint64_t model_h) {
    if (!model_h) return 0;
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)model_h;
    const OrtApi* api = m->env->api;
    OrtMemoryInfo* mem = m->env->mem_info;

    KiriOrtStream* s = (KiriOrtStream*)calloc(1, sizeof(KiriOrtStream));
    if (!s) return 0;
    s->model = m;
    s->active_bank = 0;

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
    if (s->enc_out_val) api->ReleaseValue(s->enc_out_val);
    if (s->enc_x_val) api->ReleaseValue(s->enc_x_val);
    free(s->enc_out_buf);
    free(s->enc_x_buf);
    for (int b = 0; b < 2; b++) {
        for (size_t i = 0; i < m->num_states; i++) {
            if (s->state_vals[b][i]) api->ReleaseValue(s->state_vals[b][i]);
            free(s->state_bufs[b][i]);
        }
    }
    free(s);
    return 0;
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
    for (size_t i = 0; i < m->num_states; i++) {
        memset(s->state_bufs[0][i], 0, m->states[i].byte_size);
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
    if (s->enc_out_val) api->ReleaseValue(s->enc_out_val);
    if (s->enc_x_val) api->ReleaseValue(s->enc_x_val);
    free(s->enc_out_buf);
    free(s->enc_x_buf);
    for (int b = 0; b < 2; b++) {
        for (size_t i = 0; i < m->num_states; i++) {
            if (s->state_vals[b][i]) api->ReleaseValue(s->state_vals[b][i]);
            free(s->state_bufs[b][i]);
        }
    }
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

    memcpy(s->enc_x_buf, feats, expected_in * sizeof(float));

    int cur = s->active_bank;
    int nxt = cur ^ 1;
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

    s->active_bank = nxt;
    memcpy(enc_out, s->enc_out_buf, expected_out * sizeof(float));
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

uint64_t kiri_ort_batch_create(uint64_t model_h, int32_t batch_size) {
    if (!model_h || batch_size <= 0 || batch_size > KIRI_MAX_BATCH) return 0;
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)model_h;
    const OrtApi* api = m->env->api;
    OrtMemoryInfo* mem = m->env->mem_info;

    KiriOrtBatch* bt = (KiriOrtBatch*)calloc(1, sizeof(KiriOrtBatch));
    if (!bt) return 0;
    bt->model = m;
    bt->batch_size = batch_size;
    bt->active_bank = 0;
    if (m->provider_id == 3) {
        bt->mps_handle = get_or_load_mps(m, batch_size);
        if (bt->mps_handle && g_mps_reset_all) {
            pthread_mutex_lock(&m->mps_mu);
            g_mps_reset_all(bt->mps_handle);
            pthread_mutex_unlock(&m->mps_mu);
            return (uint64_t)(uintptr_t)bt;
        }
    }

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

    return (uint64_t)(uintptr_t)bt;

fail:
    if (bt->enc_out_val) api->ReleaseValue(bt->enc_out_val);
    if (bt->enc_x_val) api->ReleaseValue(bt->enc_x_val);
    free(bt->enc_out_buf);
    free(bt->enc_x_buf);
    for (int b = 0; b < 2; b++) {
        for (size_t i = 0; i < m->num_states; i++) {
            if (bt->state_vals[b][i]) api->ReleaseValue(bt->state_vals[b][i]);
            free(bt->state_bufs[b][i]);
        }
    }
    free(bt);
    return 0;
}

void kiri_ort_batch_reset_slot(uint64_t batch_h, int32_t slot_idx) {
    if (!batch_h) return;
    KiriOrtBatch* bt = (KiriOrtBatch*)(uintptr_t)batch_h;
    if (slot_idx < 0 || slot_idx >= bt->batch_size) return;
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
        uint8_t* base = (uint8_t*)bt->state_bufs[cur][i];
        for (size_t o = 0; o < outer; o++) {
            memset(base + (o * N + slot) * inner_bytes, 0, inner_bytes);
        }
    }
}

void kiri_ort_batch_destroy(uint64_t batch_h) {
    if (!batch_h) return;
    KiriOrtBatch* bt = (KiriOrtBatch*)(uintptr_t)batch_h;
    KiriOrtModel* m = bt->model;
    const OrtApi* api = m->env->api;
    if (bt->enc_out_val) api->ReleaseValue(bt->enc_out_val);
    if (bt->enc_x_val) api->ReleaseValue(bt->enc_x_val);
    free(bt->enc_out_buf);
    free(bt->enc_x_buf);
    for (int b = 0; b < 2; b++) {
        for (size_t i = 0; i < m->num_states; i++) {
            if (bt->state_vals[b][i]) api->ReleaseValue(bt->state_vals[b][i]);
            free(bt->state_bufs[b][i]);
        }
    }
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

    memcpy(bt->enc_x_buf, feats, expected_in * sizeof(float));

    int cur = bt->active_bank;
    int nxt = cur ^ 1;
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

static OrtSession* create_extra_enc_session(KiriOrtModel* m) {
    const OrtApi* api = m->env->api;
    OrtSessionOptions* so = NULL;
    if (api->CreateSessionOptions(&so) != NULL) return NULL;
    api->SetIntraOpNumThreads(so, m->saved_threads);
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
    OrtStatus* st = api->CreateSession(m->env->env, m->enc_path, so, &sess);
    api->ReleaseSessionOptions(so);
    if (st != NULL) {
        api->ReleaseStatus(st);
        return NULL;
    }
    return sess;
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
    int32_t error_code;
} ParallelEncodeCtx;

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
    uint64_t sh = kiri_ort_stream_create(ctx->model_h);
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

    // Workers lazily initialize their own lock-free OrtSession concurrently on first call.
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
} ParallelBatchedWorkerArg;

static void* parallel_batched_encode_worker(void* arg) {
    ParallelBatchedWorkerArg* wa = (ParallelBatchedWorkerArg*)arg;
    ParallelEncodeCtx* ctx = wa->ctx;
    int32_t wid = wa->worker_id;
    int32_t B = wa->batch_size;
    KiriOrtModel* m = (KiriOrtModel*)(uintptr_t)ctx->model_h;
    if (wid > 0 && wid < 64 && m->enc_pool[wid] == NULL) {
        m->enc_pool[wid] = create_extra_enc_session(m);
    }
    OrtSession* sess = (wid >= 0 && wid < 64 && m->enc_pool[wid]) ? m->enc_pool[wid] : m->enc_sess;
    uint64_t bh = kiri_ort_batch_create(ctx->model_h, B);
    if (!bh) {
        __atomic_store_n(&ctx->error_code, -10, __ATOMIC_RELAXED);
        return NULL;
    }
    size_t cf = (size_t)m->chunk_frames;
    size_t cs = (size_t)m->chunk_shift;
    size_t chunk_in_elems = cf * 80;
    size_t chunk_out_elems = (size_t)m->enc_out_frames * (size_t)m->joiner_dim;
    float* bx = (float*)calloc((size_t)B * chunk_in_elems, sizeof(float));
    float* bo = (float*)calloc((size_t)B * chunk_out_elems, sizeof(float));
    if (!bx || !bo) {
        free(bx); free(bo); kiri_ort_batch_destroy(bh);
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
            size_t idx = __atomic_fetch_add(&ctx->next_stream, 1, __ATOMIC_RELAXED);
            if (idx >= ctx->n_streams) break;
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
        for (int32_t s = 0; s < B; s++) {
            if (slot_stream[s] < 0) continue;
            size_t idx = (size_t)slot_stream[s];
            float* obase = ctx->all_enc_out + ctx->out_offsets[idx] + slot_chunk[s] * chunk_out_elems;
            memcpy(obase, bo + (size_t)s * chunk_out_elems, chunk_out_elems * sizeof(float));
            slot_head[s] += cs;
            slot_chunk[s]++;
            if (slot_head[s] + cf > (size_t)ctx->n_frames[idx]) {
                slot_stream[s] = -1;
                slot_head[s] = 0;
                slot_chunk[s] = 0;
                while (1) {
                    size_t nidx = __atomic_fetch_add(&ctx->next_stream, 1, __ATOMIC_RELAXED);
                    if (nidx >= ctx->n_streams) {
                        active--;
                        break;
                    }
                    if ((size_t)ctx->n_frames[nidx] >= cf) {
                        slot_stream[s] = (int64_t)nidx;
                        kiri_ort_batch_reset_slot(bh, s);
                        break;
                    }
                }
            }
        }
    }

    free(bx);
    free(bo);
    kiri_ort_batch_destroy(bh);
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
    if ((size_t)w > n_streams) w = (int32_t)n_streams;
    if (w > m->enc_pool_size) m->enc_pool_size = w;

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

    ParallelBatchedWorkerArg wargs[64];
    if (w <= 1) {
        wargs[0].ctx = &ctx;
        wargs[0].worker_id = 0;
        wargs[0].batch_size = batch_size;
        parallel_batched_encode_worker(&wargs[0]);
        return ctx.error_code;
    }

    pthread_t threads[64];
    int32_t spawned = 0;
    for (int32_t i = 0; i < w; i++) {
        wargs[i].ctx = &ctx;
        wargs[i].worker_id = i;
        wargs[i].batch_size = batch_size;
        if (pthread_create(&threads[i], NULL, parallel_batched_encode_worker, &wargs[i]) == 0) {
            spawned++;
        }
    }
    for (int32_t i = 0; i < spawned; i++) {
        pthread_join(threads[i], NULL);
    }
    return ctx.error_code;
}
