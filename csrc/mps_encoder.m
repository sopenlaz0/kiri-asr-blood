// Native Apple Metal MPSGraph FP16 Zipformer Encoder for kiri-asr-blood.
// Compiles all ~2,430 static-shape Zipformer ops into ONE fused MPSGraphExecutable
// on Apple Silicon's Metal GPU (zero CPU<->GPU syncs per chunk, unified memory
// ping-pong state buffers, FP16 compute with F32 I/O boundary).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define MPSG_MAX_IO 128
#define KIRI_MPS_RING 16
#define KIRI_MPS_HALVES 2

enum {
    DT_F16 = 0,
    DT_F32 = 1,
    DT_I64 = 2,
    DT_I32 = 3,
    DT_BOOL = 4
};

static MPSDataType to_mps_dtype(uint32_t dt) {
    switch (dt) {
        case DT_F16:  return MPSDataTypeFloat16;
        case DT_F32:  return MPSDataTypeFloat32;
        case DT_I64:  return MPSDataTypeInt64;
        case DT_I32:  return MPSDataTypeInt32;
        case DT_BOOL: return MPSDataTypeBool;
        default:      return MPSDataTypeFloat32;
    }
}

static size_t dtype_bytes(uint32_t dt) {
    switch (dt) {
        case DT_F16:  return 2;
        case DT_F32:  return 4;
        case DT_I64:  return 8;
        case DT_I32:  return 4;
        case DT_BOOL: return 1;
        default:      return 4;
    }
}

static NSArray<NSNumber*>* make_shape(const int64_t* dims, uint32_t ndims) {
    if (ndims == 0) return @[@1];
    NSMutableArray<NSNumber*>* arr = [NSMutableArray arrayWithCapacity:ndims];
    for (uint32_t i = 0; i < ndims; i++) {
        [arr addObject:@(dims[i])];
    }
    return arr;
}

typedef struct {
    uint32_t tid;
    uint32_t dtype;
    int32_t batch_axis;
    uint32_t ndims;
    int64_t dims[8];
    size_t num_elems;
    size_t byte_size;
} IoSpec;

typedef struct {
    uint32_t opcode;
    uint32_t nin;
    uint32_t out_id;
    uint32_t nattrs;
    uint32_t* in_ids;
    int64_t* attrs;
} MpsgOp;

typedef struct {
    uint32_t tid;
    uint32_t dt;
    uint32_t ndims;
    int64_t dims[8];
} MpsgInitMeta;

@interface KiriMpsHandle : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    MPSGraph* graph;
    MPSGraphExecutable* executable;
    MPSGraph* graph2;
    MPSGraphExecutable* executable2;
    uint32_t batch_size;
    uint32_t num_inputs;
    uint32_t num_outputs;
    IoSpec in_specs[MPSG_MAX_IO];
    IoSpec out_specs[MPSG_MAX_IO];

    // Double-buffered async rings (2 halves x KIRI_MPS_RING=16 consecutive chunks)
    // plus ping-pong MTLBuffers (bank 0 and bank 1) for the 74 cached states,
    // and pre-built NSArray input/output lists (1-chunk and 2-chunk unrolled).
    id<MTLBuffer> x_bufs[KIRI_MPS_HALVES][KIRI_MPS_RING];
    MPSGraphTensorData* x_tds[KIRI_MPS_HALVES][KIRI_MPS_RING];
    id<MTLBuffer> out_bufs[KIRI_MPS_HALVES][KIRI_MPS_RING];
    MPSGraphTensorData* out_tds[KIRI_MPS_HALVES][KIRI_MPS_RING];

    id<MTLBuffer> state_bufs[2][MPSG_MAX_IO];
    MPSGraphTensorData* state_tds[2][MPSG_MAX_IO];
    NSArray<MPSGraphTensorData*>* in_arr[KIRI_MPS_HALVES][2][KIRI_MPS_RING];
    NSArray<MPSGraphTensorData*>* out_arr[KIRI_MPS_HALVES][2][KIRI_MPS_RING];
    NSArray<MPSGraphTensorData*>* in_arr2[KIRI_MPS_HALVES][2][KIRI_MPS_RING / 2];
    NSArray<MPSGraphTensorData*>* out_arr2[KIRI_MPS_HALVES][2][KIRI_MPS_RING / 2];
    int32_t feed2_map[MPSG_MAX_IO + 2];
    uint32_t feed2_count;
    MPSCommandBuffer* pending_cb[KIRI_MPS_HALVES];
    int active_bank;
}
@end

@implementation KiriMpsHandle
@end

void kiri_mps_reset_all(uint64_t handle);

static int lower_mpsg_ops(MPSGraph* g, const MpsgOp* ops, uint32_t num_ops, NSMutableArray* tensors) {
    for (uint32_t oi = 0; oi < num_ops; oi++) {
        uint32_t opcode = ops[oi].opcode;
        uint32_t nin = ops[oi].nin;
        uint32_t out_id = ops[oi].out_id;
        uint32_t nattrs = ops[oi].nattrs;
        const uint32_t* in_ids = ops[oi].in_ids;
        const int64_t* attrs = ops[oi].attrs;

        MPSGraphTensor* t0 = nin >= 1 ? tensors[in_ids[0]] : nil;
        MPSGraphTensor* t1 = nin >= 2 ? tensors[in_ids[1]] : nil;
        MPSGraphTensor* t2 = nin >= 3 ? tensors[in_ids[2]] : nil;
        MPSGraphTensor* out = nil;

        switch (opcode) {
            case 1: out = [g additionWithPrimaryTensor:t0 secondaryTensor:t1 name:nil]; break;
            case 2: out = [g subtractionWithPrimaryTensor:t0 secondaryTensor:t1 name:nil]; break;
            case 3: out = [g multiplicationWithPrimaryTensor:t0 secondaryTensor:t1 name:nil]; break;
            case 4:
                out = [g matrixMultiplicationWithPrimaryTensor:t0 secondaryTensor:t1 name:nil];
                if (t2) out = [g additionWithPrimaryTensor:out secondaryTensor:t2 name:nil];
                break;
            case 5: out = [g matrixMultiplicationWithPrimaryTensor:t0 secondaryTensor:t1 name:nil]; break;
            case 6: {
                NSUInteger grp = (NSUInteger)attrs[0];
                NSUInteger sh  = (NSUInteger)attrs[1];
                NSUInteger sw  = (NSUInteger)attrs[2];
                NSUInteger pt  = (NSUInteger)attrs[3];
                NSUInteger pb  = (NSUInteger)attrs[4];
                NSUInteger pl  = (NSUInteger)attrs[5];
                NSUInteger pr  = (NSUInteger)attrs[6];
                int is_1d      = (int)attrs[7];
                MPSGraphTensor* src = t0;
                MPSGraphTensor* wgt = t1;
                if (is_1d) {
                    src = [g expandDimsOfTensor:src axis:2 name:nil];
                    wgt = [g expandDimsOfTensor:wgt axis:2 name:nil];
                }
                MPSGraphConvolution2DOpDescriptor* desc = [MPSGraphConvolution2DOpDescriptor
                    descriptorWithStrideInX:sw strideInY:sh
                    dilationRateInX:1 dilationRateInY:1
                    groups:grp
                    paddingLeft:pl paddingRight:pr paddingTop:pt paddingBottom:pb
                    paddingStyle:MPSGraphPaddingStyleExplicit
                    dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                    weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
                out = [g convolution2DWithSourceTensor:src weightsTensor:wgt descriptor:desc name:nil];
                if (t2) {
                    MPSGraphTensor* b4 = [g reshapeTensor:t2 withShape:@[@1, @(-1), @1, @1] name:nil];
                    out = [g additionWithPrimaryTensor:out secondaryTensor:b4 name:nil];
                }
                if (is_1d) out = [g squeezeTensor:out axis:2 name:nil];
                break;
            }
            case 7: out = [g reshapeTensor:t0 withShape:make_shape(attrs, nattrs) name:nil]; break;
            case 8: out = [g transposeTensor:t0 permutation:make_shape(attrs, nattrs) name:nil]; break;
            case 9: {
                uint32_t K = (uint32_t)attrs[0];
                const int64_t* starts = attrs + 1;
                const int64_t* ends   = attrs + 1 + K;
                const int64_t* axes   = attrs + 1 + 2 * K;
                const int64_t* steps  = attrs + 1 + 3 * K;
                NSUInteger rank = t0.shape.count;
                NSMutableArray<NSNumber*>* stArr = [NSMutableArray arrayWithCapacity:rank];
                NSMutableArray<NSNumber*>* enArr = [NSMutableArray arrayWithCapacity:rank];
                NSMutableArray<NSNumber*>* spArr = [NSMutableArray arrayWithCapacity:rank];
                for (NSUInteger r = 0; r < rank; r++) {
                    [stArr addObject:@0];
                    [enArr addObject:t0.shape[r]];
                    [spArr addObject:@1];
                }
                for (uint32_t k = 0; k < K; k++) {
                    int64_t ax = axes[k];
                    if (ax < 0) ax += (int64_t)rank;
                    int64_t dim = t0.shape[(NSUInteger)ax].longLongValue;
                    int64_t s = starts[k];
                    int64_t e = ends[k];
                    int reverse_end = steps[k] < 0 && e < -dim;
                    if (s < 0) s += dim;
                    if (s < 0) s = 0;
                    if (s > dim) s = dim;
                    if (reverse_end) e = -dim - 1;
                    else if (e < 0) e += dim;
                    if (!reverse_end && e < -1) e = -1;
                    if (e > dim) e = dim;
                    stArr[(NSUInteger)ax] = @(s);
                    enArr[(NSUInteger)ax] = @(e);
                    spArr[(NSUInteger)ax] = @(steps[k]);
                }
                out = [g sliceTensor:t0 starts:stArr ends:enArr strides:spArr startMask:0 endMask:0 squeezeMask:0 name:nil];
                break;
            }
            case 10: {
                NSMutableArray<MPSGraphTensor*>* arr = [NSMutableArray arrayWithCapacity:nin];
                for (uint32_t j = 0; j < nin; j++) [arr addObject:tensors[in_ids[j]]];
                out = [g concatTensors:arr dimension:(NSInteger)attrs[0] name:nil];
                break;
            }
            case 11: out = [g expandDimsOfTensor:t0 axes:make_shape(attrs, nattrs) name:nil]; break;
            case 12: out = [g broadcastTensor:t0 toShape:make_shape(attrs, nattrs) name:nil]; break;
            case 13: out = [g tileTensor:t0 withMultiplier:make_shape(attrs, nattrs) name:nil]; break;
            case 14: out = [g exponentWithTensor:t0 name:nil]; break;
            case 15: out = [g logarithmWithTensor:t0 name:nil]; break;
            case 16: out = [g powerWithPrimaryTensor:t0 secondaryTensor:t1 name:nil]; break;
            case 17: out = [g sigmoidWithTensor:t0 name:nil]; break;
            case 18: out = [g tanhWithTensor:t0 name:nil]; break;
            case 19: out = [g softMaxWithTensor:t0 axis:(NSInteger)attrs[0] name:nil]; break;
            case 20: {
                int kd = (int)attrs[0];
                NSArray<NSNumber*>* ax = make_shape(attrs + 1, nattrs - 1);
                out = [g meanOfTensor:t0 axes:ax name:nil];
                if (!kd) out = [g squeezeTensor:out axes:ax name:nil];
                break;
            }
            case 21: {
                int kd = (int)attrs[0];
                NSArray<NSNumber*>* ax = make_shape(attrs + 1, nattrs - 1);
                out = [g reductionSumWithTensor:t0 axes:ax name:nil];
                if (!kd) out = [g squeezeTensor:out axes:ax name:nil];
                break;
            }
            case 22: out = [g maximumWithPrimaryTensor:t0 secondaryTensor:t1 name:nil]; break;
            case 23: out = [g absoluteWithTensor:t0 name:nil]; break;
            case 24: out = [g negativeWithTensor:t0 name:nil]; break;
            case 25: out = [g equalWithPrimaryTensor:t0 secondaryTensor:t1 name:nil]; break;
            case 26: out = [g lessThanOrEqualToWithPrimaryTensor:t0 secondaryTensor:t1 name:nil]; break;
            case 27: out = [g selectWithPredicateTensor:t0 truePredicateTensor:t1 falsePredicateTensor:t2 name:nil]; break;
            case 28: out = [g castTensor:t0 toType:to_mps_dtype((uint32_t)attrs[0]) name:nil]; break;
            case 29: out = [g gatherAlongAxis:(NSInteger)attrs[0] withUpdatesTensor:t0 indicesTensor:t1 name:nil]; break;
            default:
                fprintf(stderr, "kiri-asr: unknown MPSG opcode %u\n", opcode);
                return -1;
        }
        if (!out) {
            fprintf(stderr, "kiri-asr: MPSGraph op %u (idx %u) returned nil\n", opcode, oi);
            return -1;
        }
        tensors[out_id] = out;
    }
    return 0;
}

static void kiri_mps_build_io_arrays(KiriMpsHandle* h) {
    for (int half = 0; half < KIRI_MPS_HALVES; half++) {
        for (int bank = 0; bank < 2; bank++) {
            int nxt = bank ^ 1;
            for (int r = 0; r < KIRI_MPS_RING; r++) {
                NSMutableArray<MPSGraphTensorData*>* ins = [NSMutableArray arrayWithCapacity:h->num_inputs];
                NSMutableArray<MPSGraphTensorData*>* outs = [NSMutableArray arrayWithCapacity:h->num_outputs];
                [ins addObject:h->x_tds[half][r]];
                [outs addObject:h->out_tds[half][r]];
                for (uint32_t i = 1; i < h->num_inputs; i++) {
                    [ins addObject:h->state_tds[bank][i]];
                    [outs addObject:h->state_tds[nxt][i]];
                }
                h->in_arr[half][bank][r] = [ins copy];
                h->out_arr[half][bank][r] = [outs copy];
            }
            if (h->executable2 && h->feed2_count > 0) {
                for (int p = 0; p < KIRI_MPS_RING / 2; p++) {
                    NSMutableArray<MPSGraphTensorData*>* ins2 = [NSMutableArray arrayWithCapacity:h->feed2_count];
                    for (uint32_t fi = 0; fi < h->feed2_count; fi++) {
                        int32_t code = h->feed2_map[fi];
                        if (code == -2) [ins2 addObject:h->x_tds[half][2 * p]];
                        else if (code == -1) [ins2 addObject:h->x_tds[half][2 * p + 1]];
                        else [ins2 addObject:h->state_tds[bank][(uint32_t)code]];
                    }
                    NSMutableArray<MPSGraphTensorData*>* outs2 = [NSMutableArray arrayWithCapacity:h->num_outputs + 1];
                    [outs2 addObject:h->out_tds[half][2 * p]];
                    [outs2 addObject:h->out_tds[half][2 * p + 1]];
                    for (uint32_t i = 1; i < h->num_outputs; i++) {
                        [outs2 addObject:h->state_tds[nxt][i]];
                    }
                    h->in_arr2[half][bank][p] = [ins2 copy];
                    h->out_arr2[half][bank][p] = [outs2 copy];
                }
            }
        }
    }
}

static int read_exact(FILE* f, void* dst, size_t n) {
    return (n == 0 || fread(dst, 1, n, f) == n) ? 0 : -1;
}

int32_t kiri_mps_is_available(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return dev != nil ? 1 : 0;
    }
}

uint64_t kiri_mps_load(const char* mpsg_path) {
    if (!mpsg_path) return 0;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "kiri-asr: Metal GPU device not available\n");
            return 0;
        }
        FILE* f = fopen(mpsg_path, "rb");
        if (!f) {
            fprintf(stderr, "kiri-asr: failed to open MPSG file: %s\n", mpsg_path);
            return 0;
        }

        char magic[4];
        uint32_t hdr[7];
        if (read_exact(f, magic, 4) != 0 || memcmp(magic, "MPSG", 4) != 0 ||
            read_exact(f, hdr, sizeof(hdr)) != 0) {
            fclose(f);
            fprintf(stderr, "kiri-asr: invalid MPSG header\n");
            return 0;
        }
        uint32_t version     = hdr[0];
        uint32_t batch_size  = hdr[1];
        uint32_t num_tensors = hdr[2];
        uint32_t num_inputs  = hdr[3];
        uint32_t num_outputs = hdr[4];
        uint32_t num_inits   = hdr[5];
        uint32_t num_ops     = hdr[6];
        if (version != 1 || num_inputs > MPSG_MAX_IO || num_outputs > MPSG_MAX_IO) {
            fclose(f);
            return 0;
        }

        KiriMpsHandle* h = [[KiriMpsHandle alloc] init];
        h->device = dev;
        h->queue = [dev newCommandQueue];
        h->graph = [[MPSGraph alloc] init];
        h->batch_size = batch_size;
        h->num_inputs = num_inputs;
        h->num_outputs = num_outputs;
        h->active_bank = 0;

        MPSGraph* g = h->graph;
        NSMutableArray* tensors = [NSMutableArray arrayWithCapacity:num_tensors];
        for (uint32_t i = 0; i < num_tensors; i++) {
            [tensors addObject:[NSNull null]];
        }

        NSMutableArray<MPSGraphTensor*>* feed_placeholders = [NSMutableArray arrayWithCapacity:num_inputs];
        NSMutableDictionary<MPSGraphTensor*, MPSGraphShapedType*>* feeds_map = [NSMutableDictionary dictionaryWithCapacity:num_inputs];

        // 1. Read inputs & create placeholders
        for (uint32_t i = 0; i < num_inputs; i++) {
            uint32_t tid, dt, ndims;
            int32_t baxis;
            if (read_exact(f, &tid, 4) != 0 || read_exact(f, &dt, 4) != 0 ||
                read_exact(f, &baxis, 4) != 0 || read_exact(f, &ndims, 4) != 0 || ndims > 8) {
                fclose(f); return 0;
            }
            IoSpec* sp = &h->in_specs[i];
            sp->tid = tid;
            sp->dtype = dt;
            sp->batch_axis = baxis;
            sp->ndims = ndims;
            size_t elems = 1;
            if (ndims > 0 && read_exact(f, sp->dims, ndims * sizeof(int64_t)) != 0) {
                fclose(f); return 0;
            }
            for (uint32_t d = 0; d < ndims; d++) elems *= (size_t)sp->dims[d];
            sp->num_elems = elems;

            // Native boundary dtype (FP16 when model is FP16: zero GPU F32<->F16 casts, 2x less I/O bandwidth)
            sp->byte_size = elems * dtype_bytes(dt);

            NSArray<NSNumber*>* shp = make_shape(sp->dims, ndims);
            MPSDataType mdt = to_mps_dtype(dt);
            MPSGraphTensor* ph = [g placeholderWithShape:shp dataType:mdt name:[NSString stringWithFormat:@"in_%u", i]];
            [feed_placeholders addObject:ph];
            feeds_map[ph] = [[MPSGraphShapedType alloc] initWithShape:shp dataType:mdt];
            tensors[tid] = ph;
        }

        // 2. Read output specs (resolved after ops are built)
        for (uint32_t i = 0; i < num_outputs; i++) {
            uint32_t tid, dt, ndims;
            if (read_exact(f, &tid, 4) != 0 || read_exact(f, &dt, 4) != 0 ||
                read_exact(f, &ndims, 4) != 0 || ndims > 8) {
                fclose(f); return 0;
            }
            IoSpec* sp = &h->out_specs[i];
            sp->tid = tid;
            sp->dtype = dt;
            sp->ndims = ndims;
            size_t elems = 1;
            if (ndims > 0 && read_exact(f, sp->dims, ndims * sizeof(int64_t)) != 0) {
                fclose(f); return 0;
            }
            for (uint32_t d = 0; d < ndims; d++) elems *= (size_t)sp->dims[d];
            sp->num_elems = elems;
            sp->byte_size = elems * dtype_bytes(dt);
        }

        // 3. Read initializers (retain NSData so optional 2-chunk unrolled graph shares weights)
        MpsgInitMeta* init_meta = (MpsgInitMeta*)calloc(num_inits > 0 ? num_inits : 1, sizeof(MpsgInitMeta));
        NSMutableArray<NSData*>* init_datas = [NSMutableArray arrayWithCapacity:num_inits];
        for (uint32_t i = 0; i < num_inits; i++) {
            uint32_t tid, dt, ndims;
            if (read_exact(f, &tid, 4) != 0 || read_exact(f, &dt, 4) != 0 ||
                read_exact(f, &ndims, 4) != 0 || ndims > 8) {
                free(init_meta); fclose(f); return 0;
            }
            int64_t dims[8] = {0};
            if (ndims > 0 && read_exact(f, dims, ndims * sizeof(int64_t)) != 0) {
                free(init_meta); fclose(f); return 0;
            }
            uint64_t nbytes = 0;
            if (read_exact(f, &nbytes, 8) != 0) { free(init_meta); fclose(f); return 0; }
            void* raw = malloc((size_t)(nbytes > 0 ? nbytes : 1));
            if (!raw || read_exact(f, raw, (size_t)nbytes) != 0) {
                free(raw); free(init_meta); fclose(f); return 0;
            }
            NSData* data = [NSData dataWithBytesNoCopy:raw length:(NSUInteger)nbytes freeWhenDone:YES];
            [init_datas addObject:data];
            init_meta[i].tid = tid;
            init_meta[i].dt = dt;
            init_meta[i].ndims = ndims;
            memcpy(init_meta[i].dims, dims, sizeof(dims));
            NSArray<NSNumber*>* shp = make_shape(dims, ndims);
            MPSGraphTensor* ct = [g constantWithData:data shape:shp dataType:to_mps_dtype(dt)];
            tensors[tid] = ct;
        }

        // 4. Read ops into memory & lower 1-chunk graph
        MpsgOp* ops = (MpsgOp*)calloc(num_ops > 0 ? num_ops : 1, sizeof(MpsgOp));
        for (uint32_t oi = 0; oi < num_ops; oi++) {
            uint32_t opcode, nin, out_id, nattrs;
            if (read_exact(f, &opcode, 4) != 0 || read_exact(f, &nin, 4) != 0 || nin > 64) {
                for (uint32_t k = 0; k < oi; k++) { free(ops[k].in_ids); free(ops[k].attrs); }
                free(ops); free(init_meta); fclose(f); return 0;
            }
            ops[oi].opcode = opcode;
            ops[oi].nin = nin;
            if (nin > 0) {
                ops[oi].in_ids = (uint32_t*)malloc(nin * 4);
                if (!ops[oi].in_ids || read_exact(f, ops[oi].in_ids, nin * 4) != 0) {
                    for (uint32_t k = 0; k <= oi; k++) { free(ops[k].in_ids); free(ops[k].attrs); }
                    free(ops); free(init_meta); fclose(f); return 0;
                }
            }
            if (read_exact(f, &out_id, 4) != 0 || read_exact(f, &nattrs, 4) != 0 || nattrs > 128) {
                for (uint32_t k = 0; k <= oi; k++) { free(ops[k].in_ids); free(ops[k].attrs); }
                free(ops); free(init_meta); fclose(f); return 0;
            }
            ops[oi].out_id = out_id;
            ops[oi].nattrs = nattrs;
            if (nattrs > 0) {
                ops[oi].attrs = (int64_t*)malloc(nattrs * 8);
                if (!ops[oi].attrs || read_exact(f, ops[oi].attrs, nattrs * 8) != 0) {
                    for (uint32_t k = 0; k <= oi; k++) { free(ops[k].in_ids); free(ops[k].attrs); }
                    free(ops); free(init_meta); fclose(f); return 0;
                }
            }
        }
        fclose(f);

        if (lower_mpsg_ops(g, ops, num_ops, tensors) != 0) {
            for (uint32_t k = 0; k < num_ops; k++) { free(ops[k].in_ids); free(ops[k].attrs); }
            free(ops); free(init_meta); return 0;
        }

        // 5. Target outputs (native FP16 when model is FP16; zero GPU cast kernels)
        NSMutableArray<MPSGraphTensor*>* targets = [NSMutableArray arrayWithCapacity:num_outputs];
        for (uint32_t i = 0; i < num_outputs; i++) {
            [targets addObject:tensors[h->out_specs[i].tid]];
        }

        // 6. Compile entire 2,430-op Zipformer encoder into ONE fused Metal executable
        MPSGraphDevice* gdev = [MPSGraphDevice deviceWithMTLDevice:dev];
        MPSGraphCompilationDescriptor* cdesc = [[MPSGraphCompilationDescriptor alloc] init];
        cdesc.optimizationLevel = MPSGraphOptimizationLevel1;
        const char* fm_env = getenv("KIRI_MPS_FAST_MATH");
        int use_fast_math = (!fm_env || atoi(fm_env) != 0) ? 1 : 0;
        if (use_fast_math) {
#if defined(__MAC_26_0)
            if (@available(macOS 26.0, *)) {
                cdesc.reducedPrecisionFastMath = MPSGraphReducedPrecisionFastMathAllowFP16Intermediates;
            }
#endif
        }
        h->executable = [g compileWithDevice:gdev
                                       feeds:feeds_map
                               targetTensors:targets
                            targetOperations:nil
                       compilationDescriptor:cdesc];
        if (!h->executable) {
            for (uint32_t k = 0; k < num_ops; k++) { free(ops[k].in_ids); free(ops[k].attrs); }
            free(ops); free(init_meta);
            fprintf(stderr, "kiri-asr: MPSGraph compileWithDevice failed\n");
            return 0;
        }

        // 6b. Optional 2-chunk unrolled MPSGraphExecutable (opt-in via KIRI_MPS_UNROLL=2)
        const char* unroll_env = getenv("KIRI_MPS_UNROLL");
        int want_unroll2 = (unroll_env && unroll_env[0]) ? (atoi(unroll_env) >= 2) : 0;
        if (want_unroll2) {
            MPSGraph* g2 = [[MPSGraph alloc] init];
            NSMutableArray* t2_base = [NSMutableArray arrayWithCapacity:num_tensors];
            for (uint32_t i = 0; i < num_tensors; i++) [t2_base addObject:[NSNull null]];
            for (uint32_t i = 0; i < num_inits; i++) {
                NSArray<NSNumber*>* shp = make_shape(init_meta[i].dims, init_meta[i].ndims);
                t2_base[init_meta[i].tid] = [g2 constantWithData:init_datas[i]
                                                           shape:shp
                                                        dataType:to_mps_dtype(init_meta[i].dt)];
            }
            NSMutableDictionary<MPSGraphTensor*, MPSGraphShapedType*>* feeds2 =
                [NSMutableDictionary dictionaryWithCapacity:num_inputs + 1];
            NSArray<NSNumber*>* x0_shp = make_shape(h->in_specs[0].dims, h->in_specs[0].ndims);
            MPSDataType x0_mdt = to_mps_dtype(h->in_specs[0].dtype);
            MPSGraphTensor* ph_x0 = [g2 placeholderWithShape:x0_shp dataType:x0_mdt name:@"u2_x0"];
            MPSGraphTensor* ph_x1 = [g2 placeholderWithShape:x0_shp dataType:x0_mdt name:@"u2_x1"];
            feeds2[ph_x0] = [[MPSGraphShapedType alloc] initWithShape:x0_shp dataType:x0_mdt];
            feeds2[ph_x1] = [[MPSGraphShapedType alloc] initWithShape:x0_shp dataType:x0_mdt];

            NSMutableArray* t_c0 = [t2_base mutableCopy];
            t_c0[h->in_specs[0].tid] = ph_x0;
            NSMutableArray<MPSGraphTensor*>* ph_states = [NSMutableArray arrayWithCapacity:num_inputs];
            [ph_states addObject:ph_x0];
            for (uint32_t i = 1; i < num_inputs; i++) {
                IoSpec* sp = &h->in_specs[i];
                NSArray<NSNumber*>* shp = make_shape(sp->dims, sp->ndims);
                MPSDataType mdt = to_mps_dtype(sp->dtype);
                MPSGraphTensor* ph = [g2 placeholderWithShape:shp dataType:mdt name:[NSString stringWithFormat:@"u2_s_%u", i]];
                feeds2[ph] = [[MPSGraphShapedType alloc] initWithShape:shp dataType:mdt];
                [ph_states addObject:ph];
                t_c0[sp->tid] = ph;
            }
            if (lower_mpsg_ops(g2, ops, num_ops, t_c0) == 0) {
                MPSGraphTensor* out0 = t_c0[h->out_specs[0].tid];
                NSMutableArray* t_c1 = [t2_base mutableCopy];
                t_c1[h->in_specs[0].tid] = ph_x1;
                for (uint32_t i = 1; i < num_inputs; i++) {
                    t_c1[h->in_specs[i].tid] = t_c0[h->out_specs[i].tid];
                }
                if (lower_mpsg_ops(g2, ops, num_ops, t_c1) == 0) {
                    NSMutableArray<MPSGraphTensor*>* targets2 = [NSMutableArray arrayWithCapacity:num_outputs + 1];
                    [targets2 addObject:out0];
                    [targets2 addObject:t_c1[h->out_specs[0].tid]];
                    for (uint32_t i = 1; i < num_outputs; i++) {
                        [targets2 addObject:t_c1[h->out_specs[i].tid]];
                    }
                    MPSGraphExecutable* ex2 = [g2 compileWithDevice:gdev
                                                              feeds:feeds2
                                                      targetTensors:targets2
                                                   targetOperations:nil
                                              compilationDescriptor:cdesc];
                    if (ex2) {
                        NSArray<MPSGraphTensor*>* fts = ex2.feedTensors;
                        if (fts && fts.count == num_inputs + 1) {
                            int ok_map = 1;
                            for (uint32_t fi = 0; fi < (uint32_t)fts.count; fi++) {
                                MPSGraphTensor* ft = fts[fi];
                                if (ft == ph_x0) h->feed2_map[fi] = -2;
                                else if (ft == ph_x1) h->feed2_map[fi] = -1;
                                else {
                                    int found = -100;
                                    for (uint32_t i = 1; i < num_inputs; i++) {
                                        if (ft == ph_states[i]) { found = (int)i; break; }
                                    }
                                    if (found < 0) { ok_map = 0; break; }
                                    h->feed2_map[fi] = found;
                                }
                            }
                            if (ok_map) {
                                h->feed2_count = (uint32_t)fts.count;
                                h->graph2 = g2;
                                h->executable2 = ex2;
                            }
                        }
                    }
                }
            }
        }

        for (uint32_t k = 0; k < num_ops; k++) { free(ops[k].in_ids); free(ops[k].attrs); }
        free(ops);
        free(init_meta);

        // 7. Allocate unified-memory I/O MTLBuffers (WriteCombined inputs, Shared outputs)
        //    + GPU-private ping-pong state buffers (lossless compression, zero CPU snooping).
        NSArray<NSNumber*>* x_shp = make_shape(h->in_specs[0].dims, h->in_specs[0].ndims);
        NSArray<NSNumber*>* out_shp = make_shape(h->out_specs[0].dims, h->out_specs[0].ndims);
        MPSDataType x_mdt = to_mps_dtype(h->in_specs[0].dtype);
        MPSDataType out_mdt = to_mps_dtype(h->out_specs[0].dtype);
        MTLResourceOptions x_opts = MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined;
        for (int half = 0; half < KIRI_MPS_HALVES; half++) {
            h->pending_cb[half] = nil;
            for (int r = 0; r < KIRI_MPS_RING; r++) {
                h->x_bufs[half][r] = [dev newBufferWithLength:h->in_specs[0].byte_size options:x_opts];
                h->x_tds[half][r] = [[MPSGraphTensorData alloc] initWithMTLBuffer:h->x_bufs[half][r]
                                                                            shape:x_shp
                                                                         dataType:x_mdt];
                h->out_bufs[half][r] = [dev newBufferWithLength:h->out_specs[0].byte_size options:MTLResourceStorageModeShared];
                h->out_tds[half][r] = [[MPSGraphTensorData alloc] initWithMTLBuffer:h->out_bufs[half][r]
                                                                              shape:out_shp
                                                                           dataType:out_mdt];
            }
        }
        for (int b = 0; b < 2; b++) {
            for (uint32_t i = 1; i < num_inputs; i++) {
                IoSpec* sp = &h->in_specs[i];
                size_t nb = sp->byte_size > 0 ? sp->byte_size : 4;
                id<MTLBuffer> buf = [dev newBufferWithLength:nb options:MTLResourceStorageModePrivate];
                h->state_bufs[b][i] = buf;
                h->state_tds[b][i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf
                                                                             shape:make_shape(sp->dims, sp->ndims)
                                                                          dataType:to_mps_dtype(sp->dtype)];
            }
        }
        kiri_mps_build_io_arrays(h);
        uint64_t out_h = (uint64_t)(uintptr_t)CFBridgingRetain(h);
        kiri_mps_reset_all(out_h);
        return out_h;
    }
}

uint64_t kiri_mps_clone_stream(uint64_t base_handle) {
    if (!base_handle) return 0;
    @autoreleasepool {
        KiriMpsHandle* src = (__bridge KiriMpsHandle*)(void*)(uintptr_t)base_handle;
        KiriMpsHandle* h = [[KiriMpsHandle alloc] init];
        h->device = src->device;
        h->queue = [src->device newCommandQueue];
        h->graph = src->graph;
        h->executable = src->executable;
        h->graph2 = src->graph2;
        h->executable2 = src->executable2;
        h->feed2_count = src->feed2_count;
        memcpy(h->feed2_map, src->feed2_map, sizeof(h->feed2_map));
        h->batch_size = src->batch_size;
        h->num_inputs = src->num_inputs;
        h->num_outputs = src->num_outputs;
        memcpy(h->in_specs, src->in_specs, sizeof(h->in_specs));
        memcpy(h->out_specs, src->out_specs, sizeof(h->out_specs));
        h->active_bank = 0;

        NSArray<NSNumber*>* x_shp = make_shape(h->in_specs[0].dims, h->in_specs[0].ndims);
        NSArray<NSNumber*>* out_shp = make_shape(h->out_specs[0].dims, h->out_specs[0].ndims);
        MPSDataType x_mdt = to_mps_dtype(h->in_specs[0].dtype);
        MPSDataType out_mdt = to_mps_dtype(h->out_specs[0].dtype);
        MTLResourceOptions x_opts = MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined;
        for (int half = 0; half < KIRI_MPS_HALVES; half++) {
            h->pending_cb[half] = nil;
            for (int r = 0; r < KIRI_MPS_RING; r++) {
                h->x_bufs[half][r] = [h->device newBufferWithLength:h->in_specs[0].byte_size options:x_opts];
                h->x_tds[half][r] = [[MPSGraphTensorData alloc] initWithMTLBuffer:h->x_bufs[half][r]
                                                                            shape:x_shp
                                                                         dataType:x_mdt];
                h->out_bufs[half][r] = [h->device newBufferWithLength:h->out_specs[0].byte_size options:MTLResourceStorageModeShared];
                h->out_tds[half][r] = [[MPSGraphTensorData alloc] initWithMTLBuffer:h->out_bufs[half][r]
                                                                              shape:out_shp
                                                                           dataType:out_mdt];
            }
        }
        for (int b = 0; b < 2; b++) {
            for (uint32_t i = 1; i < h->num_inputs; i++) {
                IoSpec* sp = &h->in_specs[i];
                size_t nb = sp->byte_size > 0 ? sp->byte_size : 4;
                id<MTLBuffer> buf = [h->device newBufferWithLength:nb options:MTLResourceStorageModePrivate];
                h->state_bufs[b][i] = buf;
                h->state_tds[b][i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf
                                                                             shape:make_shape(sp->dims, sp->ndims)
                                                                          dataType:to_mps_dtype(sp->dtype)];
            }
        }
        kiri_mps_build_io_arrays(h);
        uint64_t out_h = (uint64_t)(uintptr_t)CFBridgingRetain(h);
        kiri_mps_reset_all(out_h);
        return out_h;
    }
}

void kiri_mps_destroy(uint64_t handle) {
    if (!handle) return;
    @autoreleasepool {
        KiriMpsHandle* h = (KiriMpsHandle*)CFBridgingRelease((void*)(uintptr_t)handle);
        for (int half = 0; half < KIRI_MPS_HALVES; half++) {
            if (h->pending_cb[half]) {
                [h->pending_cb[half] waitUntilCompleted];
                h->pending_cb[half] = nil;
            }
        }
        (void)h;
    }
}

int32_t kiri_mps_batch_size(uint64_t handle) {
    if (!handle) return 0;
    KiriMpsHandle* h = (__bridge KiriMpsHandle*)(void*)(uintptr_t)handle;
    return (int32_t)h->batch_size;
}

void kiri_mps_reset_all(uint64_t handle) {
    if (!handle) return;
    @autoreleasepool {
        KiriMpsHandle* h = (__bridge KiriMpsHandle*)(void*)(uintptr_t)handle;
        for (int half = 0; half < KIRI_MPS_HALVES; half++) {
            if (h->pending_cb[half]) {
                [h->pending_cb[half] waitUntilCompleted];
                h->pending_cb[half] = nil;
            }
        }
        h->active_bank = 0;
        id<MTLCommandBuffer> cb = [h->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (uint32_t i = 1; i < h->num_inputs; i++) {
            size_t nb = h->in_specs[i].byte_size > 0 ? h->in_specs[i].byte_size : 4;
            [blit fillBuffer:h->state_bufs[0][i] range:NSMakeRange(0, nb) value:0];
        }
        [blit endEncoding];
        [cb commit];
    }
}

void kiri_mps_reset_slot(uint64_t handle, int32_t slot_idx) {
    if (!handle) return;
    @autoreleasepool {
        KiriMpsHandle* h = (__bridge KiriMpsHandle*)(void*)(uintptr_t)handle;
        if (slot_idx < 0 || (uint32_t)slot_idx >= h->batch_size) return;
        int cur = h->active_bank;
        size_t N = (size_t)h->batch_size;
        size_t slot = (size_t)slot_idx;

        id<MTLCommandBuffer> cb = [h->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (uint32_t i = 1; i < h->num_inputs; i++) {
            IoSpec* sp = &h->in_specs[i];
            int axis = sp->batch_axis >= 0 ? sp->batch_axis : 0;
            if ((uint32_t)axis >= sp->ndims || sp->dims[axis] != (int64_t)N) {
                for (uint32_t d = 0; d < sp->ndims; d++) {
                    if (sp->dims[d] == (int64_t)N) { axis = (int)d; break; }
                }
            }
            size_t esz = dtype_bytes(sp->dtype);
            size_t outer = 1;
            for (int d = 0; d < axis; d++) outer *= (size_t)sp->dims[d];
            size_t inner = 1;
            for (uint32_t d = (uint32_t)axis + 1; d < sp->ndims; d++) inner *= (size_t)sp->dims[d];
            size_t inner_bytes = inner * esz;
            id<MTLBuffer> buf = h->state_bufs[cur][i];
            for (size_t o = 0; o < outer; o++) {
                [blit fillBuffer:buf range:NSMakeRange((o * N + slot) * inner_bytes, inner_bytes) value:0];
            }
        }
        [blit endEncoding];
        [cb commit];
    }
}

int32_t kiri_mps_is_fp16_io(uint64_t handle) {
    if (!handle) return 0;
    KiriMpsHandle* h = (__bridge KiriMpsHandle*)(void*)(uintptr_t)handle;
    return (h->in_specs[0].dtype == DT_F16 && h->out_specs[0].dtype == DT_F16) ? 1 : 0;
}

float* kiri_mps_get_x_ptr(uint64_t handle, int32_t half, int32_t r) {
    if (!handle || half < 0 || half >= KIRI_MPS_HALVES || r < 0 || r >= KIRI_MPS_RING) return NULL;
    KiriMpsHandle* h = (__bridge KiriMpsHandle*)(void*)(uintptr_t)handle;
    return (float*)h->x_bufs[half][r].contents;
}

const float* kiri_mps_get_out_ptr(uint64_t handle, int32_t half, int32_t r) {
    if (!handle || half < 0 || half >= KIRI_MPS_HALVES || r < 0 || r >= KIRI_MPS_RING) return NULL;
    KiriMpsHandle* h = (__bridge KiriMpsHandle*)(void*)(uintptr_t)handle;
    return (const float*)h->out_bufs[half][r].contents;
}

int32_t kiri_mps_submit_half_resets(
    uint64_t handle,
    int32_t half,
    int32_t k_chunks,
    const int32_t* reset_slots,
    int32_t n_resets
) {
    if (!handle || half < 0 || half >= KIRI_MPS_HALVES || k_chunks <= 0) return -1;
    if (k_chunks > KIRI_MPS_RING) k_chunks = KIRI_MPS_RING;
    @autoreleasepool {
        KiriMpsHandle* h = (__bridge KiriMpsHandle*)(void*)(uintptr_t)handle;
        if (h->pending_cb[half]) {
            [h->pending_cb[half] waitUntilCompleted];
            h->pending_cb[half] = nil;
        }
        MPSCommandBuffer* mcb = [MPSCommandBuffer commandBufferFromCommandQueue:h->queue];
        if (!mcb) return -1;

        if (n_resets > 0 && reset_slots) {
            int cur = h->active_bank;
            size_t N = (size_t)h->batch_size;
            id<MTLBlitCommandEncoder> blit = [mcb blitCommandEncoder];
            if (!blit) return -1;
            for (int32_t ri = 0; ri < n_resets; ri++) {
                int32_t slot_idx = reset_slots[ri];
                if (slot_idx < 0 || (uint32_t)slot_idx >= h->batch_size) continue;
                size_t slot = (size_t)slot_idx;
                for (uint32_t i = 1; i < h->num_inputs; i++) {
                    IoSpec* sp = &h->in_specs[i];
                    int axis = sp->batch_axis >= 0 ? sp->batch_axis : 0;
                    if ((uint32_t)axis >= sp->ndims || sp->dims[axis] != (int64_t)N) {
                        for (uint32_t d = 0; d < sp->ndims; d++) {
                            if (sp->dims[d] == (int64_t)N) { axis = (int)d; break; }
                        }
                    }
                    size_t esz = dtype_bytes(sp->dtype);
                    size_t outer = 1;
                    for (int d = 0; d < axis; d++) outer *= (size_t)sp->dims[d];
                    size_t inner = 1;
                    for (uint32_t d = (uint32_t)axis + 1; d < sp->ndims; d++) inner *= (size_t)sp->dims[d];
                    size_t inner_bytes = inner * esz;
                    id<MTLBuffer> buf = h->state_bufs[cur][i];
                    for (size_t o = 0; o < outer; o++) {
                        NSRange rng = NSMakeRange((o * N + slot) * inner_bytes, inner_bytes);
                        [blit fillBuffer:buf range:rng value:0];
                    }
                }
            }
            [blit endEncoding];
        }

        int32_t r = 0;
        if (h->executable2) {
            for (; r + 1 < k_chunks; r += 2) {
                int cur = h->active_bank;
                [h->executable2 encodeToCommandBuffer:mcb
                                          inputsArray:h->in_arr2[half][cur][r / 2]
                                         resultsArray:h->out_arr2[half][cur][r / 2]
                                  executionDescriptor:nil];
                h->active_bank = cur ^ 1;
            }
        }
        for (; r < k_chunks; r++) {
            int cur = h->active_bank;
            [h->executable encodeToCommandBuffer:mcb
                                     inputsArray:h->in_arr[half][cur][r]
                                    resultsArray:h->out_arr[half][cur][r]
                             executionDescriptor:nil];
            h->active_bank = cur ^ 1;
        }
        [mcb commit];
        h->pending_cb[half] = mcb;
        return (int32_t)(h->out_specs[0].dims[1]);
    }
}

int32_t kiri_mps_submit_half(uint64_t handle, int32_t half, int32_t k_chunks) {
    return kiri_mps_submit_half_resets(handle, half, k_chunks, NULL, 0);
}

int32_t kiri_mps_wait_half(uint64_t handle, int32_t half) {
    if (!handle || half < 0 || half >= KIRI_MPS_HALVES) return -1;
    @autoreleasepool {
        KiriMpsHandle* h = (__bridge KiriMpsHandle*)(void*)(uintptr_t)handle;
        if (h->pending_cb[half]) {
            [h->pending_cb[half] waitUntilCompleted];
            h->pending_cb[half] = nil;
        }
        return 0;
    }
}

int32_t kiri_mps_encode_chunks_k(
    uint64_t handle,
    int32_t k_chunks,
    const float* x_f32,
    float* out_f32
) {
    if (!handle || !x_f32 || !out_f32 || k_chunks <= 0) return -1;
    if (k_chunks > KIRI_MPS_RING) k_chunks = KIRI_MPS_RING;
    KiriMpsHandle* h = (__bridge KiriMpsHandle*)(void*)(uintptr_t)handle;
    size_t exp_in = h->in_specs[0].num_elems;
    size_t exp_out = h->out_specs[0].num_elems;
    int fp16 = (h->in_specs[0].dtype == DT_F16 && h->out_specs[0].dtype == DT_F16) ? 1 : 0;

    for (int32_t r = 0; r < k_chunks; r++) {
        const float* src = x_f32 + (size_t)r * exp_in;
        if (fp16) {
            __fp16* dst16 = (__fp16*)h->x_bufs[0][r].contents;
            for (size_t i = 0; i < exp_in; i++) dst16[i] = (__fp16)src[i];
        } else {
            memcpy(h->x_bufs[0][r].contents, src, exp_in * sizeof(float));
        }
    }
    int32_t rc = kiri_mps_submit_half(handle, 0, k_chunks);
    if (rc < 0) return rc;
    kiri_mps_wait_half(handle, 0);
    for (int32_t r = 0; r < k_chunks; r++) {
        float* dst = out_f32 + (size_t)r * exp_out;
        if (fp16) {
            const __fp16* src16 = (const __fp16*)h->out_bufs[0][r].contents;
            for (size_t i = 0; i < exp_out; i++) dst[i] = (float)src16[i];
        } else {
            memcpy(dst, h->out_bufs[0][r].contents, exp_out * sizeof(float));
        }
    }
    return rc;
}

int32_t kiri_mps_encode_chunk(
    uint64_t handle,
    const float* x_f32,
    float* out_f32
) {
    return kiri_mps_encode_chunks_k(handle, 1, x_f32, out_f32);
}
