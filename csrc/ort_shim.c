// Minimal C interoperability shim between Blood (v0.0.22) and ONNX Runtime C API.
//
// Why this shim exists:
// ONNX Runtime exposes a single C symbol (`OrtGetApiBase()`) that returns a vtable
// struct of function pointers (`const OrtApi*`). Blood's `extern service` imports
// direct C symbols and does not call C struct-of-function-pointer vtables directly.
// This shim wraps the OrtApi vtable dispatch and manages preallocated ping-pong
// OrtValue buffers for Zipformer's 74 cached encoder state tensors so each chunk
// runs with zero per-call heap allocations.

#include <onnxruntime_c_api.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <dlfcn.h>

#if defined(__APPLE__)
#include <sys/resource.h>
#else
#include <sys/resource.h>
#endif

#define KIRI_MAX_STATE_TENSORS 128
#define KIRI_MAX_BEAM 16

typedef struct {
    char* name;
    char* out_name;
    int64_t dims[8];
    size_t ndims;
    ONNXTensorElementDataType elem_type;
    size_t num_elems;
    size_t byte_size;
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

    int32_t chunk_frames;    // T (e.g. 45)
    int32_t chunk_shift;     // decode_chunk_len (e.g. 32)
    int32_t enc_out_frames;  // e.g. 8
    int32_t context_size;    // e.g. 2
    int32_t vocab_size;      // e.g. 500
    int32_t joiner_dim;      // e.g. 512

    size_t num_states;       // 74 for kiri-asr-small
    StateSpec states[KIRI_MAX_STATE_TENSORS];

    // Name arrays for ORT Run()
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
    // Ping-pong state buffers: bank 0 and bank 1
    void* state_bufs[2][KIRI_MAX_STATE_TENSORS];
    OrtValue* state_vals[2][KIRI_MAX_STATE_TENSORS];
    int active_bank;

    // Preallocated encoder I/O buffers & OrtValues
    float* enc_x_buf;
    OrtValue* enc_x_val;
    float* enc_out_buf;
    OrtValue* enc_out_val;

    // Preallocated decoder I/O buffers & OrtValues
    int64_t* dec_y_buf;
    OrtValue* dec_y_val;
    float* dec_out_buf;
    OrtValue* dec_out_val;

    // Preallocated joiner I/O buffers for batch=1 fast path & beam path
    float* join_enc_buf;     // [KIRI_MAX_BEAM * joiner_dim]
    float* join_dec_buf;     // [KIRI_MAX_BEAM * joiner_dim]
    float* join_out_buf;     // [KIRI_MAX_BEAM * vocab_size]
    OrtValue* join_enc_val1; // batch=1 preallocated
    OrtValue* join_dec_val1; // batch=1 preallocated
    OrtValue* join_out_val1; // batch=1 preallocated

    char last_error[512];
} KiriOrtStream;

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
    (void)provider_id; // CPUExecutionProvider is default; CoreML/CUDA are optional compile-time providers

    if (check_status(api, api->CreateSession(env->env, enc_path, so, &m->enc_sess), m->last_error, sizeof(m->last_error)) != 0) goto fail;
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
    m->enc_out_frames = m->chunk_shift / 4; // Zipformer 4x subsampling -> 8 frames for 32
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
        size_t num_elems = 1;
        for (size_t d = 0; d < ndims; d++) {
            if (dims[d] <= 0) dims[d] = 1; // batch dim 'N' -> 1
            num_elems *= (size_t)dims[d];
        }
        api->ReleaseTypeInfo(ti);

        StateSpec* sp = &m->states[state_idx];
        sp->name = name;
        // Output name is "new_" + name
        sp->out_name = (char*)malloc(strlen(name) + 5);
        sprintf(sp->out_name, "new_%s", name);
        memcpy(sp->dims, dims, sizeof(dims));
        sp->ndims = ndims;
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

    // Allocate ping-pong state buffers & zero-copy OrtValues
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

    // Encoder x [1, chunk_frames, 80] & encoder_out [1, enc_out_frames, joiner_dim]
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

    // Decoder y [1, context_size] & decoder_out [1, joiner_dim]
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

    // Joiner buffers & batch=1 fast-path OrtValues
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
    // Cleanup on failure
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

// Run one encoder chunk with ping-pong preallocated state tensors (zero heap allocs).
int32_t kiri_ort_stream_encode_chunk(
    uint64_t stream_h,
    const float* feats, size_t feats_len,
    float* enc_out, size_t enc_out_len
) {
    if (!stream_h || !feats || !enc_out) return -1;
    KiriOrtStream* s = (KiriOrtStream*)(uintptr_t)stream_h;
    KiriOrtModel* m = s->model;
    const OrtApi* api = m->env->api;

    size_t expected_in = (size_t)m->chunk_frames * 80;
    size_t expected_out = (size_t)m->enc_out_frames * (size_t)m->joiner_dim;
    if (feats_len < expected_in || enc_out_len < expected_out) return -2;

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
        m->enc_sess, NULL,
        m->enc_in_names, inputs, m->num_states + 1,
        m->enc_out_names, m->num_states + 1, outputs
    );
    if (check_status(api, st, s->last_error, sizeof(s->last_error)) != 0) return -3;

    s->active_bank = nxt;
    memcpy(enc_out, s->enc_out_buf, expected_out * sizeof(float));
    return m->enc_out_frames;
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
        // Zero-allocation fast path for greedy search / beam=1
        memcpy(s->join_enc_buf, enc_frame, d * sizeof(float));
        memcpy(s->join_dec_buf, dec_batch, d * sizeof(float));
        const OrtValue* inputs[2] = { s->join_enc_val1, s->join_dec_val1 };
        OrtValue* outputs[1] = { s->join_out_val1 };
        OrtStatus* st = api->Run(m->join_sess, NULL, in_names, inputs, 2, out_names, 1, outputs);
        if (check_status(api, st, s->last_error, sizeof(s->last_error)) != 0) return -3;
        memcpy(logits_out, s->join_out_buf, v * sizeof(float));
        return (int32_t)v;
    }

    // Batched path for modified_beam_search (batch_n > 1)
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
