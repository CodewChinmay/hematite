// Square f32 products with MPSMatrixMultiplication. Buffers are shared, as in blood-gpu.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

@interface HematiteMPS : NSObject {
@public
    id<MTLCommandQueue> queue;
    id<MTLBuffer> data[3];
    MPSMatrix *matrix[3];
    MPSMatrixMultiplication *product;
    size_t bytes;
}
@end
@implementation HematiteMPS
@end

void *hematite_mps_open(size_t n) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || !MPSSupportsMTLDevice(device)) return NULL;
        HematiteMPS *ctx = [HematiteMPS new];
        ctx->queue = [device newCommandQueue];
        ctx->bytes = n * n * sizeof(float);
        MPSMatrixDescriptor *shape = [MPSMatrixDescriptor matrixDescriptorWithRows:n columns:n
                                         rowBytes:n * sizeof(float) dataType:MPSDataTypeFloat32];
        for (int i = 0; i < 3; ++i) {
            ctx->data[i] = [device newBufferWithLength:ctx->bytes options:MTLResourceStorageModeShared];
            if (!ctx->data[i]) return NULL;
            ctx->matrix[i] = [[MPSMatrix alloc] initWithBuffer:ctx->data[i] descriptor:shape];
        }
        ctx->product = [[MPSMatrixMultiplication alloc] initWithDevice:device
                           resultRows:n resultColumns:n interiorColumns:n];
        return (__bridge_retained void *)ctx;
    }
}

void hematite_mps_close(void *handle) {
    @autoreleasepool { CFBridgingRelease(handle); }
}

// Each returns 0, or 1 when the size is wrong or the GPU reports an error.
int32_t hematite_mps_upload(void *handle, const float *a, size_t na, const float *b, size_t nb) {
    HematiteMPS *ctx = (__bridge HematiteMPS *)handle;
    if (na * sizeof(float) != ctx->bytes || nb * sizeof(float) != ctx->bytes) return 1;
    memcpy(ctx->data[0].contents, a, ctx->bytes);
    memcpy(ctx->data[1].contents, b, ctx->bytes);
    return 0;
}

int32_t hematite_mps_multiply(void *handle) {
    @autoreleasepool {
        HematiteMPS *ctx = (__bridge HematiteMPS *)handle;
        id<MTLCommandBuffer> batch = [ctx->queue commandBuffer];
        [ctx->product encodeToCommandBuffer:batch leftMatrix:ctx->matrix[0]
                                rightMatrix:ctx->matrix[1] resultMatrix:ctx->matrix[2]];
        [batch commit];
        [batch waitUntilCompleted];
        return batch.status == MTLCommandBufferStatusCompleted ? 0 : 1;
    }
}

int32_t hematite_mps_download(void *handle, float *c, size_t nc) {
    HematiteMPS *ctx = (__bridge HematiteMPS *)handle;
    if (nc * sizeof(float) != ctx->bytes) return 1;
    memcpy(c, ctx->data[2].contents, ctx->bytes);
    return 0;
}
