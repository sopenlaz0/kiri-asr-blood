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
#define KIRI_MPS_RING 8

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

@interface KiriMpsHandle : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    MPSGraph* graph;
    MPSGraphExecutable* executable;
    uint32_t batch_size;
    uint32_t num_inputs;
    uint32_t num_outputs;
    IoSpec in_specs[MPSG_MAX_IO];
    IoSpec out_specs[MPSG_MAX_IO];

    // Ring buffers (up to KIRI_MPS_RING=8 consecutive chunks in ONE MPSCommandBuffer)
    // plus ping-pong MTLBuffers (bank 0 and bank 1) for the 74 cached states.
    id<MTLBuffer> x_bufs[KIRI_MPS_RING];
    MPSGraphTensorData* x_tds[KIRI_MPS_RING];
    id<MTLBuffer> out_bufs[KIRI_MPS_RING];
    MPSGraphTensorData* out_tds[KIRI_MPS_RING];

    id<MTLBuffer> state_bufs[2][MPSG_MAX_IO];
    MPSGraphTensorData* state_tds[2][MPSG_MAX_IO];
    int active_bank;
}
@end

@implementation KiriMpsHandle
@end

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

            // Keep input 0 ('x') as F32 at boundary and cast to F16 on GPU if model is F16
            uint32_t ext_dt = (i == 0 && dt == DT_F16) ? DT_F32 : dt;
            sp->byte_size = elems * dtype_bytes(ext_dt);

            NSArray<NSNumber*>* shp = make_shape(sp->dims, ndims);
            MPSDataType mdt = to_mps_dtype(ext_dt);
            MPSGraphTensor* ph = [g placeholderWithShape:shp dataType:mdt name:[NSString stringWithFormat:@"in_%u", i]];
            [feed_placeholders addObject:ph];
            feeds_map[ph] = [[MPSGraphShapedType alloc] initWithShape:shp dataType:mdt];

            if (i == 0 && dt == DT_F16) {
                tensors[tid] = [g castTensor:ph toType:MPSDataTypeFloat16 name:@"x_f16"];
            } else {
                tensors[tid] = ph;
            }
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
            uint32_t ext_dt = (i == 0 && dt == DT_F16) ? DT_F32 : dt;
            sp->byte_size = elems * dtype_bytes(ext_dt);
        }

        // 3. Read initializers
        for (uint32_t i = 0; i < num_inits; i++) {
            uint32_t tid, dt, ndims;
            if (read_exact(f, &tid, 4) != 0 || read_exact(f, &dt, 4) != 0 ||
                read_exact(f, &ndims, 4) != 0 || ndims > 8) {
                fclose(f); return 0;
            }
            int64_t dims[8] = {0};
            if (ndims > 0 && read_exact(f, dims, ndims * sizeof(int64_t)) != 0) {
                fclose(f); return 0;
            }
            uint64_t nbytes = 0;
            if (read_exact(f, &nbytes, 8) != 0) { fclose(f); return 0; }
            void* raw = malloc((size_t)(nbytes > 0 ? nbytes : 1));
            if (!raw || read_exact(f, raw, (size_t)nbytes) != 0) {
                free(raw); fclose(f); return 0;
            }
            NSData* data = [NSData dataWithBytesNoCopy:raw length:(NSUInteger)nbytes freeWhenDone:YES];
            NSArray<NSNumber*>* shp = make_shape(dims, ndims);
            MPSGraphTensor* ct = [g constantWithData:data shape:shp dataType:to_mps_dtype(dt)];
            tensors[tid] = ct;
        }

        // 4. Read & lower ops
        uint32_t in_ids[64];
        int64_t attrs[128];
        for (uint32_t oi = 0; oi < num_ops; oi++) {
            uint32_t opcode, nin, out_id, nattrs;
            if (read_exact(f, &opcode, 4) != 0 || read_exact(f, &nin, 4) != 0 || nin > 64) {
                fclose(f); return 0;
            }
            if (nin > 0 && read_exact(f, in_ids, nin * 4) != 0) { fclose(f); return 0; }
            if (read_exact(f, &out_id, 4) != 0 || read_exact(f, &nattrs, 4) != 0 || nattrs > 128) {
                fclose(f); return 0;
            }
            if (nattrs > 0 && read_exact(f, attrs, nattrs * 8) != 0) { fclose(f); return 0; }

            MPSGraphTensor* t0 = nin >= 1 ? tensors[in_ids[0]] : nil;
            MPSGraphTensor* t1 = nin >= 2 ? tensors[in_ids[1]] : nil;
            MPSGraphTensor* t2 = nin >= 3 ? tensors[in_ids[2]] : nil;
            MPSGraphTensor* out = nil;

            switch (opcode) {
                case 1: // Add
                    out = [g additionWithPrimaryTensor:t0 secondaryTensor:t1 name:nil];
                    break;
                case 2: // Sub
                    out = [g subtractionWithPrimaryTensor:t0 secondaryTensor:t1 name:nil];
                    break;
                case 3: // Mul
                    out = [g multiplicationWithPrimaryTensor:t0 secondaryTensor:t1 name:nil];
                    break;
                case 4: // Gemm (alpha=1, beta=1, transA=0, transB=0)
                    out = [g matrixMultiplicationWithPrimaryTensor:t0 secondaryTensor:t1 name:nil];
                    if (t2) out = [g additionWithPrimaryTensor:out secondaryTensor:t2 name:nil];
                    break;
                case 5: // MatMul
                    out = [g matrixMultiplicationWithPrimaryTensor:t0 secondaryTensor:t1 name:nil];
                    break;
                case 6: { // Conv: [group, sh, sw, pt, pb, pl, pr, is_1d]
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
                        // [N, C, L] -> [N, C, 1, L]; [Cout, Cin/g, K] -> [Cout, Cin/g, 1, K]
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
                    if (is_1d) {
                        out = [g squeezeTensor:out axis:2 name:nil];
                    }
                    break;
                }
                case 7: { // Reshape
                    NSArray<NSNumber*>* shp = make_shape(attrs, nattrs);
                    out = [g reshapeTensor:t0 withShape:shp name:nil];
                    break;
                }
                case 8: { // Transpose
                    NSArray<NSNumber*>* perm = make_shape(attrs, nattrs);
                    out = [g transposeTensor:t0 permutation:perm name:nil];
                    break;
                }
                case 9: { // Slice: [K, starts..., ends..., axes..., steps...]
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
                        if (reverse_end) e = -dim - 1; // ONNX reverse slice ends before index 0.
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
                case 10: { // Concat
                    NSMutableArray<MPSGraphTensor*>* arr = [NSMutableArray arrayWithCapacity:nin];
                    for (uint32_t j = 0; j < nin; j++) [arr addObject:tensors[in_ids[j]]];
                    out = [g concatTensors:arr dimension:(NSInteger)attrs[0] name:nil];
                    break;
                }
                case 11: { // Unsqueeze
                    NSArray<NSNumber*>* ax = make_shape(attrs, nattrs);
                    out = [g expandDimsOfTensor:t0 axes:ax name:nil];
                    break;
                }
                case 12: { // Expand
                    NSArray<NSNumber*>* shp = make_shape(attrs, nattrs);
                    out = [g broadcastTensor:t0 toShape:shp name:nil];
                    break;
                }
                case 13: { // Tile
                    NSArray<NSNumber*>* reps = make_shape(attrs, nattrs);
                    out = [g tileTensor:t0 withMultiplier:reps name:nil];
                    break;
                }
                case 14: out = [g exponentWithTensor:t0 name:nil]; break;
                case 15: out = [g logarithmWithTensor:t0 name:nil]; break;
                case 16: out = [g powerWithPrimaryTensor:t0 secondaryTensor:t1 name:nil]; break;
                case 17: out = [g sigmoidWithTensor:t0 name:nil]; break;
                case 18: out = [g tanhWithTensor:t0 name:nil]; break;
                case 19: out = [g softMaxWithTensor:t0 axis:(NSInteger)attrs[0] name:nil]; break;
                case 20: { // ReduceMean: [keepdims, axes...]
                    int kd = (int)attrs[0];
                    NSArray<NSNumber*>* ax = make_shape(attrs + 1, nattrs - 1);
                    out = [g meanOfTensor:t0 axes:ax name:nil];
                    if (!kd) out = [g squeezeTensor:out axes:ax name:nil];
                    break;
                }
                case 21: { // ReduceSum: [keepdims, axes...]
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
                    fclose(f);
                    return 0;
            }
            if (!out) {
                fprintf(stderr, "kiri-asr: MPSGraph op %u (idx %u) returned nil\n", opcode, oi);
                fclose(f);
                return 0;
            }
            tensors[out_id] = out;
        }
        fclose(f);

        // 5. Target outputs (cast output 0 'encoder_out' back to F32 on GPU)
        NSMutableArray<MPSGraphTensor*>* targets = [NSMutableArray arrayWithCapacity:num_outputs];
        for (uint32_t i = 0; i < num_outputs; i++) {
            MPSGraphTensor* ot = tensors[h->out_specs[i].tid];
            if (i == 0 && h->out_specs[i].dtype == DT_F16) {
                ot = [g castTensor:ot toType:MPSDataTypeFloat32 name:@"enc_out_f32"];
            }
            [targets addObject:ot];
        }

        // 6. Compile entire 2,430-op Zipformer encoder into ONE fused Metal executable
        MPSGraphDevice* gdev = [MPSGraphDevice deviceWithMTLDevice:dev];
        MPSGraphCompilationDescriptor* cdesc = [[MPSGraphCompilationDescriptor alloc] init];
        cdesc.optimizationLevel = MPSGraphOptimizationLevel1;
        h->executable = [g compileWithDevice:gdev
                                       feeds:feeds_map
                               targetTensors:targets
                            targetOperations:nil
                       compilationDescriptor:cdesc];
        if (!h->executable) {
            fprintf(stderr, "kiri-asr: MPSGraph compileWithDevice failed\n");
            return 0;
        }

        // 7. Allocate shared unified-memory MTLBuffers (KIRI_MPS_RING I/O + ping-pong states)
        NSArray<NSNumber*>* x_shp = make_shape(h->in_specs[0].dims, h->in_specs[0].ndims);
        NSArray<NSNumber*>* out_shp = make_shape(h->out_specs[0].dims, h->out_specs[0].ndims);
        for (int r = 0; r < KIRI_MPS_RING; r++) {
            h->x_bufs[r] = [dev newBufferWithLength:h->in_specs[0].byte_size options:MTLResourceStorageModeShared];
            h->x_tds[r] = [[MPSGraphTensorData alloc] initWithMTLBuffer:h->x_bufs[r]
                                                                  shape:x_shp
                                                               dataType:MPSDataTypeFloat32];
            h->out_bufs[r] = [dev newBufferWithLength:h->out_specs[0].byte_size options:MTLResourceStorageModeShared];
            h->out_tds[r] = [[MPSGraphTensorData alloc] initWithMTLBuffer:h->out_bufs[r]
                                                                    shape:out_shp
                                                                 dataType:MPSDataTypeFloat32];
        }
        for (int b = 0; b < 2; b++) {
            for (uint32_t i = 1; i < num_inputs; i++) {
                IoSpec* sp = &h->in_specs[i];
                size_t nb = sp->byte_size > 0 ? sp->byte_size : 4;
                id<MTLBuffer> buf = [dev newBufferWithLength:nb options:MTLResourceStorageModeShared];
                memset(buf.contents, 0, nb);
                h->state_bufs[b][i] = buf;
                h->state_tds[b][i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf
                                                                             shape:make_shape(sp->dims, sp->ndims)
                                                                          dataType:to_mps_dtype(sp->dtype)];
            }
        }

        return (uint64_t)(uintptr_t)CFBridgingRetain(h);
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
        h->batch_size = src->batch_size;
        h->num_inputs = src->num_inputs;
        h->num_outputs = src->num_outputs;
        memcpy(h->in_specs, src->in_specs, sizeof(h->in_specs));
        memcpy(h->out_specs, src->out_specs, sizeof(h->out_specs));
        h->active_bank = 0;

        NSArray<NSNumber*>* x_shp = make_shape(h->in_specs[0].dims, h->in_specs[0].ndims);
        NSArray<NSNumber*>* out_shp = make_shape(h->out_specs[0].dims, h->out_specs[0].ndims);
        for (int r = 0; r < KIRI_MPS_RING; r++) {
            h->x_bufs[r] = [h->device newBufferWithLength:h->in_specs[0].byte_size options:MTLResourceStorageModeShared];
            h->x_tds[r] = [[MPSGraphTensorData alloc] initWithMTLBuffer:h->x_bufs[r]
                                                                  shape:x_shp
                                                               dataType:MPSDataTypeFloat32];
            h->out_bufs[r] = [h->device newBufferWithLength:h->out_specs[0].byte_size options:MTLResourceStorageModeShared];
            h->out_tds[r] = [[MPSGraphTensorData alloc] initWithMTLBuffer:h->out_bufs[r]
                                                                    shape:out_shp
                                                                 dataType:MPSDataTypeFloat32];
        }
        for (int b = 0; b < 2; b++) {
            for (uint32_t i = 1; i < h->num_inputs; i++) {
                IoSpec* sp = &h->in_specs[i];
                size_t nb = sp->byte_size > 0 ? sp->byte_size : 4;
                id<MTLBuffer> buf = [h->device newBufferWithLength:nb options:MTLResourceStorageModeShared];
                memset(buf.contents, 0, nb);
                h->state_bufs[b][i] = buf;
                h->state_tds[b][i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf
                                                                             shape:make_shape(sp->dims, sp->ndims)
                                                                          dataType:to_mps_dtype(sp->dtype)];
            }
        }
        return (uint64_t)(uintptr_t)CFBridgingRetain(h);
    }
}

void kiri_mps_destroy(uint64_t handle) {
    if (!handle) return;
    @autoreleasepool {
        KiriMpsHandle* h = (KiriMpsHandle*)CFBridgingRelease((void*)(uintptr_t)handle);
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
    KiriMpsHandle* h = (__bridge KiriMpsHandle*)(void*)(uintptr_t)handle;
    h->active_bank = 0;
    for (uint32_t i = 1; i < h->num_inputs; i++) {
        memset(h->state_bufs[0][i].contents, 0, h->in_specs[i].byte_size);
    }
}

void kiri_mps_reset_slot(uint64_t handle, int32_t slot_idx) {
    if (!handle) return;
    KiriMpsHandle* h = (__bridge KiriMpsHandle*)(void*)(uintptr_t)handle;
    if (slot_idx < 0 || (uint32_t)slot_idx >= h->batch_size) return;
    int cur = h->active_bank;
    size_t N = (size_t)h->batch_size;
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
        uint8_t* base = (uint8_t*)h->state_bufs[cur][i].contents;
        for (size_t o = 0; o < outer; o++) {
            memset(base + (o * N + slot) * inner_bytes, 0, inner_bytes);
        }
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
    @autoreleasepool {
        KiriMpsHandle* h = (__bridge KiriMpsHandle*)(void*)(uintptr_t)handle;
        size_t exp_in = h->in_specs[0].num_elems;
        size_t exp_out = h->out_specs[0].num_elems;

        for (int32_t r = 0; r < k_chunks; r++) {
            memcpy(h->x_bufs[r].contents, x_f32 + (size_t)r * exp_in, exp_in * sizeof(float));
        }

        MPSCommandBuffer* mcb = [MPSCommandBuffer commandBufferFromCommandQueue:h->queue];
        if (!mcb) return -1;

        for (int32_t r = 0; r < k_chunks; r++) {
            int cur = h->active_bank;
            int nxt = cur ^ 1;
            NSMutableArray<MPSGraphTensorData*>* inputs = [NSMutableArray arrayWithCapacity:h->num_inputs];
            NSMutableArray<MPSGraphTensorData*>* outputs = [NSMutableArray arrayWithCapacity:h->num_outputs];

            [inputs addObject:h->x_tds[r]];
            [outputs addObject:h->out_tds[r]];
            for (uint32_t i = 1; i < h->num_inputs; i++) {
                [inputs addObject:h->state_tds[cur][i]];
                [outputs addObject:h->state_tds[nxt][i]];
            }

            [h->executable encodeToCommandBuffer:mcb
                                     inputsArray:inputs
                                    resultsArray:outputs
                             executionDescriptor:nil];
            h->active_bank = nxt;
        }

        [mcb commit];
        [mcb waitUntilCompleted];

        for (int32_t r = 0; r < k_chunks; r++) {
            memcpy(out_f32 + (size_t)r * exp_out, h->out_bufs[r].contents, exp_out * sizeof(float));
        }
        return (int32_t)(h->out_specs[0].dims[1]); // enc_out_frames (8)
    }
}

int32_t kiri_mps_encode_chunk(
    uint64_t handle,
    const float* x_f32,
    float* out_f32
) {
    return kiri_mps_encode_chunks_k(handle, 1, x_f32, out_f32);
}
