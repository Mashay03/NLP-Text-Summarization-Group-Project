#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <Accelerate/Accelerate.h>
#include "vram16.h"
static void *manager;
static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeline;
static id<MTLComputePipelineState> groupedProjection, quantProjection, quantGrouped, quantWide, quantHalf, quantFast, quantBlock, quantBlockVec;
static unsigned quantRows = 0, quantHalfRows = 0;
static unsigned quantFastMode = 0;
static double headGpuSeconds;
static bool directWeights;
static bool streamWeights;
static NSMutableArray<id<MTLBuffer>> *directBuffers;
static void *acquire_weights(void *mgr, void **handles, unsigned count,
    const void *textures, const uint32_t *mips, const bool *fallback, unsigned textureCount,
    const uint64_t *mutableIds, unsigned mutableCount, void **buffers, void **outTextures) {
    if (!directWeights) return vram16_acquire_resident_resources(mgr,handles,count,nullptr,nullptr,
        nullptr,0,nullptr,0,buffers,nullptr);
    for(unsigned i=0;i<count;i++) buffers[i]=handles[i];
    return (void *)1;
}
static void release_weights(void *lease) {
    if (!directWeights) vram16_lease_release(lease);
}
extern "C" const char *setup(bool maximum) {
 @autoreleasepool {
    directWeights=getenv("VRAM16_DIRECT") != nullptr;
    streamWeights=getenv("VRAM16_STREAM") != nullptr;
    if(directWeights) directBuffers=[NSMutableArray array];
    uint64_t hotMiB=maximum ? 4096 : 2400;
    if(const char *budget=getenv("VRAM16_HOT_MIB")) {
        unsigned long value=strtoul(budget,nullptr,10);
        if(value>=512 && value<=4096) hotMiB=value;
    }
    manager = vram16_create(hotMiB<<20,0,128ULL<<20,true);
    if (!manager) return nullptr;
    gpu = (__bridge id<MTLDevice>)vram16_get_mtl_device(manager);
    queue = (__bridge id<MTLCommandQueue>)vram16_get_compute_queue(manager);
    NSString *source = @R"metal(
#include <metal_stdlib>
using namespace metal;
kernel void project(device const ushort4 *w [[buffer(0)]],
 device const float4 *x [[buffer(1)]], device float *y [[buffer(2)]],
 constant uint3 &shape [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
 uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]]) {
    uint row=group.x, first=group.y*4, stride=shape.x/4;
    float4 sums=0;
    for(uint i=lane;i<stride;i+=width){
        float4 weight=as_type<float4>(uint4(w[row*stride+i])<<16);
        for(uint t=0;t<4;t++)
            if(first+t<shape.z) sums[t]+=dot(weight,x[(first+t)*stride+i]);
    }
    for(uint t=0;t<4;t++){
        float total=simd_sum(sums[t]);
        if(lane==0 && first+t<shape.z) y[(first+t)*shape.y+row]=total;
    }
}
kernel void grouped(device const ushort4 *w [[buffer(0)]],
 device const float4 *x [[buffer(1)]], device float *y [[buffer(2)]],
 constant uint4 &shape [[buffer(3)]], threadgroup float4 *tile [[threadgroup(0)]],
 uint group [[threadgroup_position_in_grid]],
 uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
 uint tid [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]]) {
    uint stride=shape.x/4, row=group*shape.w+simd;
    if(shape.z != 0) {
        for(uint i=tid;i<stride;i+=width*shape.w) tile[i]=x[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(row>=shape.y) return;
    float4 acc0=0, acc1=0, acc2=0, acc3=0;
    for(uint i=lane;i<stride;i+=width*4){
        for(uint j=0;j<4;j++){
            uint at=i+j*width;
            if(at<stride){
                float4 weight=as_type<float4>(uint4(w[row*stride+at])<<16);
                float4 input=shape.z != 0 ? tile[at] : x[at];
                float value=dot(weight,input);
                if(j==0) acc0.x+=value;
                if(j==1) acc1.x+=value;
                if(j==2) acc2.x+=value;
                if(j==3) acc3.x+=value;
            }
        }
    }
    float sum=simd_sum((acc0.x+acc1.x)+(acc2.x+acc3.x));
    if(lane==0) y[row]=sum;
}
// One scale per 64 BF16-derived weights. Each row stores packed nibbles then scales.
inline float quant_dot(device const uchar *row, device const float4 *x, uint i, uint k) {
    device const ushort *packed = (device const ushort *)row;
    device const float *scales = (device const float *)(row + k/2);
    uint bits = packed[i];
    int4 q = int4((uint4(bits) >> uint4(0,4,8,12)) & 15u) - 8;
    return dot(float4(q), x[i]) * scales[i/16];
}
kernel void quant_project(device const uchar *w [[buffer(0)]],
 device const float4 *x [[buffer(1)]], device float *y [[buffer(2)]],
 constant uint4 &shape [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
 uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]]) {
    uint k=shape.x, row=group.x, first=group.y*4, stride=k/4;
    device const uchar *weights=w+row*(k/2+k/64*4);
    float4 sums=0;
    for(uint i=lane;i<stride;i+=width)
        for(uint t=0;t<4;t++)
            if(first+t<shape.z) sums[t]+=quant_dot(weights,x+(first+t)*stride,i,k);
    for(uint t=0;t<4;t++){
        float sum=simd_sum(sums[t]);
        if(lane==0 && first+t<shape.z) y[(first+t)*shape.y+row]=sum;
    }
}
kernel void quant_grouped(device const uchar *w [[buffer(0)]],
 device const float4 *x [[buffer(1)]], device float *y [[buffer(2)]],
 constant uint4 &shape [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
 uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
 uint width [[threads_per_simdgroup]]) {
    uint k=shape.x, row=group*shape.w+simd;
    if(row>=shape.y) return;
    device const uchar *weights=w+row*(k/2+k/64*4);
    float4 acc=0;
    for(uint i=lane;i<k/4;i+=width*4)
        for(uint j=0;j<4;j++){
            uint at=i+j*width;
            if(at<k/4) acc[j]+=quant_dot(weights,x,at,k);
        }
    float sum=simd_sum((acc.x+acc.y)+(acc.z+acc.w));
    if(lane==0) y[row]=sum;
}

// Decode 32 packed weights per lane with one 128-bit load.
kernel void quant_wide(device const uchar *w [[buffer(0)]],
 device const float4 *x [[buffer(1)]], device float *y [[buffer(2)]],
 constant uint4 &shape [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
 uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
 uint width [[threads_per_simdgroup]]) {
    uint k=shape.x, row=group*shape.w+simd;
    if(row>=shape.y) return;
    device const uchar *rowData=w+row*(k/2+k/64*4);
    device const uint4 *packed=(device const uint4 *)rowData;
    device const float *scales=(device const float *)(rowData+k/2);
    float4 sums=0;
    for(uint i=lane;i<k/32;i+=width){
        uint4 words=packed[i];
        float scale=scales[i/2];
        #pragma unroll
        for(uint j=0;j<4;j++){
            uint word=words[j];
            int4 low=int4((uint4(word)>>uint4(0,4,8,12)) & 15u)-8;
            int4 high=int4((uint4(word)>>uint4(16,20,24,28)) & 15u)-8;
            sums[j]+=(dot(float4(low),x[i*8+j*2])+dot(float4(high),x[i*8+j*2+1]))*scale;
        }
    }
    float total=simd_sum((sums.x+sums.y)+(sums.z+sums.w));
    if(lane==0) y[row]=total;
}

kernel void quant_half(device const uchar *w [[buffer(0)]],
 device const float4 *x [[buffer(1)]], device float *y [[buffer(2)]],
 constant uint4 &shape [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
 uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
 uint width [[threads_per_simdgroup]]) {
    uint k=shape.x, row=group*shape.w+simd;
    if(row>=shape.y) return;
    device const uchar *rowData=w+row*(k/2+k/64*4);
    device const ushort *packed=(device const ushort *)rowData;
    device const float *scales=(device const float *)(rowData+k/2);
    float4 acc=0;
    for(uint i=lane;i<k/4;i+=width*4){
        #pragma unroll
        for(uint j=0;j<4;j++){
            uint at=i+j*width;
            if(at<k/4){
                uint bits=packed[at];
                int4 q=int4((uint4(bits)>>uint4(0,4,8,12)) & 15u)-8;
                half value=dot(half4(q),half4(x[at]));
                acc[j]+=float(value)*scales[at/16];
            }
        }
    }
    float total=simd_sum((acc.x+acc.y)+(acc.z+acc.w));
    if(lane==0) y[row]=total;
}

// Decode eight nibbles from one word using the FP16 mantissa as a lookup.
kernel void quant_fast(device const uchar *w [[buffer(0)]],
 device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
 constant uint4 &shape [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
 uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
 uint width [[threads_per_simdgroup]]) {
    uint k=shape.x, row=group*shape.w+simd;
    if(row>=shape.y) return;
    device const uchar *data=w+row*(k/2+k/64*4);
    device const uint *packed=(device const uint *)data;
    device const float *scales=(device const float *)(data+k/2);
    float4 acc=0;
    for(uint i=lane;i<k/8;i+=width){
        uint bits=packed[i];
        float scale=scales[i/8];
        float2 a=float2(as_type<half2>((bits & 0x000f000fu)|0x64006400u))-1032.0f;
        float2 b=float2(as_type<half2>(((bits>>4) & 0x000f000fu)|0x64006400u))-1032.0f;
        float2 c=float2(as_type<half2>(((bits>>8) & 0x000f000fu)|0x64006400u))-1032.0f;
        float2 d=float2(as_type<half2>(((bits>>12) & 0x000f000fu)|0x64006400u))-1032.0f;
        device const float *v=x+i*8;
        if(shape.z==1){
            acc.x+=dot(a,float2(v[0],v[4]))*scale;
            acc.y+=dot(b,float2(v[1],v[5]))*scale;
            acc.z+=dot(c,float2(v[2],v[6]))*scale;
            acc.w+=dot(d,float2(v[3],v[7]))*scale;
        } else {
            float sum=dot(a,float2(v[0],v[4]))+dot(b,float2(v[1],v[5]))
                     +dot(c,float2(v[2],v[6]))+dot(d,float2(v[3],v[7]));
            acc.x+=sum*scale;
        }
    }
    float total=simd_sum((acc.x+acc.y)+(acc.z+acc.w));
    if(lane==0) y[row]=total;
}

// Four lanes cooperate on a 64-weight quantization block.
kernel void quant_block(device const uchar *w [[buffer(0)]],
 device const float4 *x [[buffer(1)]], device float *y [[buffer(2)]],
 constant uint4 &shape [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
 uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
 uint width [[threads_per_simdgroup]]) {
    uint k=shape.x, row=group*shape.w+simd;
    if(row>=shape.y) return;
    device const uchar *data=w+row*(k/2+k/64*4);
    device const uint2 *packed=(device const uint2 *)data;
    device const float *scales=(device const float *)(data+k/2);
    float2 acc=0;
    for(uint block=lane/4;block<k/64;block+=width/4){
        uint part=lane%4;
        uint2 words=packed[block*4+part];
        float sum=0;
        for(uint j=0;j<2;j++){
            uint bits=words[j];
            float4 lo=float4((uint4(bits)>>uint4(0,4,8,12)) & 15u)-8.0f;
            float4 hi=float4((uint4(bits)>>uint4(16,20,24,28)) & 15u)-8.0f;
            sum+=dot(lo,x[block*16+part*4+j*2])+dot(hi,x[block*16+part*4+j*2+1]);
        }
        acc[part%2]+=sum*scales[block];
    }
    float total=simd_sum(acc.x+acc.y);
    if(lane==0) y[row]=total;
}

kernel void quant_block_vec(device const uchar *w [[buffer(0)]],
 device const float4 *x [[buffer(1)]], device float *y [[buffer(2)]],
 constant uint4 &shape [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
 uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
 uint width [[threads_per_simdgroup]]) {
    uint k=shape.x, row=group*shape.w+simd;
    if(row>=shape.y) return;
    device const uchar *data=w+row*(k/2+k/64*4);
    device const uint2 *packed=(device const uint2 *)data;
    device const float *scales=(device const float *)(data+k/2);
    float4 a=0, b=0;
    uint part=lane%4;
    for(uint block=lane/4;block<k/64;block+=width/4){
        uint2 words=packed[block*4+part];
        uint i=block*16+part*4;
        float scale=scales[block];
        uint p=words.x, q=words.y;
        float4 l0=float4((uint4(p)>>uint4(0,4,8,12)) & 15u)-8.0f;
        float4 h0=float4((uint4(p)>>uint4(16,20,24,28)) & 15u)-8.0f;
        float4 l1=float4((uint4(q)>>uint4(0,4,8,12)) & 15u)-8.0f;
        float4 h1=float4((uint4(q)>>uint4(16,20,24,28)) & 15u)-8.0f;
        a+=((l0*x[i])+(h0*x[i+1]))*scale;
        b+=((l1*x[i+2])+(h1*x[i+3]))*scale;
    }
    float4 sum=a+b;
    float total=simd_sum((sum.x+sum.y)+(sum.z+sum.w));
    if(lane==0) y[row]=total;
}

)metal";
    NSError *error=nil;
    id<MTLLibrary> lib=[gpu newLibraryWithSource:source options:nil error:&error];
    if(lib) pipeline=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"project"] error:&error];
    if(lib) groupedProjection=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"grouped"] error:&error];
    if(lib) quantProjection=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"quant_project"] error:&error];
    if(lib) quantGrouped=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"quant_grouped"] error:&error];
    if(lib) quantWide=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"quant_wide"] error:&error];
    if(lib) quantHalf=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"quant_half"] error:&error];
    if(lib) quantFast=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"quant_fast"] error:&error];
    if(lib) quantBlock=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"quant_block"] error:&error];
    if(lib) quantBlockVec=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"quant_block_vec"] error:&error];
    if(!pipeline || !groupedProjection || !quantProjection || !quantGrouped || !quantWide || !quantHalf || !quantFast || !quantBlock || !quantBlockVec){ NSLog(@"%@",error); return nullptr; }
    return strdup(gpu.name.UTF8String);
 }
}
extern "C" void *upload(void *src,int size,int sticky){
 @autoreleasepool {
    if(directWeights) {
        auto staging=[gpu newBufferWithBytes:src length:size options:MTLResourceStorageModeShared];
        auto target=[gpu newBufferWithLength:size options:MTLResourceStorageModePrivate];
        if(!staging || !target) return nullptr;
        auto cmd=[queue commandBuffer];
        auto blit=[cmd blitCommandEncoder];
        [blit copyFromBuffer:staging sourceOffset:0 toBuffer:target destinationOffset:0 size:size];
        [blit endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted) return nullptr;
        [directBuffers addObject:target];
        return (__bridge void *)target;
    }
    void *h=vram16_buffer_alloc(manager,size,0,sticky?2:0,"Qwen",false);
    if(!h || vram16_buffer_write_host(manager,h,src,size,0)!=0) return nullptr;
    return h;
 }
}
extern "C" int multiply(void *h,void *x,void *y,unsigned k,unsigned n,unsigned m,void *next,void *following){
 @autoreleasepool {
    void *buffer=nullptr;
    void *lease=acquire_weights(manager,&h,1,nullptr,nullptr,nullptr,0,nullptr,0,&buffer,nullptr);
    if(!lease) return -1;
    auto input=[gpu newBufferWithBytes:x length:m*k*4 options:MTLResourceStorageModeShared];
    auto output=[gpu newBufferWithLength:m*n*4 options:MTLResourceStorageModeShared];
    auto cmd=[queue commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    unsigned shape[]={k,n,m,0};
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:(__bridge id<MTLBuffer>)buffer offset:0 atIndex:0];
    [enc setBuffer:input offset:0 atIndex:1];
    [enc setBuffer:output offset:0 atIndex:2];
    [enc setBytes:shape length:16 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n,(m+3)/4,1) threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth,1,1)];
    [enc endEncoding];
    // Submit compute first so the next weight upload can overlap it.
    int status = 0;
    if (next) {
        void *targets[] = {next, following};
        status = vram16_commit_then_prefetch(manager, (__bridge void *)cmd, targets, following ? 2 : 1);
    } else {
        [cmd commit];
    }
    [cmd waitUntilCompleted];
    release_weights(lease);
    if(status) return -3;
    if(cmd.status!=MTLCommandBufferStatusCompleted){ NSLog(@"%@",cmd.error); return -2; }
    memcpy(y,output.contents,m*n*4);
    return 0;
 }
}
extern "C" void stats(VRAM16StatsC *s){vram16_get_stats(manager,s);}

extern "C" int multiply_group(void **handles, void *x, void **outputs, unsigned k,
                              unsigned *rows, unsigned m, unsigned count) {
 @autoreleasepool {
    if (count < 2 || count > 3) return -1;
    void *buffers[3] = {};
    void *lease = acquire_weights(manager, handles, count,
        nullptr, nullptr, nullptr, 0, nullptr, 0, buffers, nullptr);
    if (!lease) return -1;
    auto input = [gpu newBufferWithBytes:x length:size_t(m)*k*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> results[3] = {};
    auto cmd = [queue commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:input offset:0 atIndex:1];
    for (unsigned i = 0; i < count; ++i) {
        results[i] = [gpu newBufferWithLength:size_t(m)*rows[i]*4 options:MTLResourceStorageModeShared];
        unsigned shape[] = {k, rows[i], m, 0};
        [enc setBuffer:(__bridge id<MTLBuffer>)buffers[i] offset:0 atIndex:0];
        [enc setBuffer:results[i] offset:0 atIndex:2];
        [enc setBytes:shape length:sizeof(shape) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(rows[i], (m+3)/4, 1)
             threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
    }
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    release_weights(lease);
    if (cmd.status != MTLCommandBufferStatusCompleted) return -2;
    for (unsigned i = 0; i < count; ++i)
        memcpy(outputs[i], results[i].contents, size_t(m)*rows[i]*4);
    return 0;
 }
}
#include "split.inc"

extern "C" void set_quant_fast(unsigned mode) { quantFastMode=mode; }

extern "C" void set_quant_half(unsigned rows) {
    quantHalfRows = (rows == 4 || rows == 8 || rows == 16) ? rows : 0;
}

extern "C" void set_quant_rows(unsigned rows) {
    quantRows = (rows == 4 || rows == 8 || rows == 16 || rows == 24 || rows == 32) ? rows : 0;
}

extern "C" int quant_output(void **handles, unsigned *rows, unsigned count, float *x, float *out, bool quantized) {
 @autoreleasepool {
    if (!count || count > 32) return -1;
    void *buffers[32]={};
    void *lease=acquire_weights(manager,handles,count,nullptr,nullptr,nullptr,0,nullptr,0,buffers,nullptr);
    if(!lease) return -2;
    unsigned total=0;
    for(unsigned i=0;i<count;i++) total+=rows[i];
    auto input=[gpu newBufferWithBytes:x length:2560*4 options:MTLResourceStorageModeShared];
    auto output=[gpu newBufferWithLength:total*4 options:MTLResourceStorageModeShared];
    auto cmd=[queue commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    auto projection = quantized ? (quantFastMode == 3 ? quantBlock : quantFastMode ? quantFast : (quantHalfRows ? quantHalf : (quantRows ? quantWide : quantGrouped))) : groupedProjection;
    unsigned rowsPerGroup = quantized && quantHalfRows && !quantFastMode ? quantHalfRows : (quantized && quantRows ? quantRows : 8);
    [enc setComputePipelineState:projection];
    [enc setBuffer:input offset:0 atIndex:1];
    unsigned offset=0;
    for(unsigned i=0;i<count;i++){
        unsigned shape[]={2560,rows[i],quantized ? (quantFastMode ? quantFastMode : 1u) : 0u,rowsPerGroup};
        if (!quantized) [enc setThreadgroupMemoryLength:256 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)buffers[i] offset:0 atIndex:0];
        [enc setBuffer:output offset:offset*4 atIndex:2];
        [enc setBytes:shape length:16 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((rows[i]+rowsPerGroup-1)/rowsPerGroup,1,1)
            threadsPerThreadgroup:MTLSizeMake(projection.threadExecutionWidth*rowsPerGroup,1,1)];
        offset+=rows[i];
    }
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    headGpuSeconds = cmd.GPUEndTime - cmd.GPUStartTime;
    release_weights(lease);
    if(cmd.status!=MTLCommandBufferStatusCompleted) return -3;
    memcpy(out,output.contents,total*4);
    return 0;
 }
}

extern "C" void get_gpu_times(double *split, double *head) {
    *split = splitGpuSeconds;
    *head = headGpuSeconds;
}

extern "C" int quant_batch_output(void **handles, unsigned *rows, unsigned count,
                                  unsigned k, unsigned tokens, float *x, float *out) {
 @autoreleasepool {
    if (!count || count > 32 || !tokens || tokens > 8) return -1;
    void *buffers[32]={};
    void *lease=acquire_weights(manager,handles,count,nullptr,nullptr,nullptr,0,
                                                  nullptr,0,buffers,nullptr);
    if(!lease) return -2;
    unsigned total=0;
    for(unsigned i=0;i<count;i++) total+=rows[i];
    auto input=[gpu newBufferWithBytes:x length:size_t(tokens)*k*4 options:MTLResourceStorageModeShared];
    auto output=[gpu newBufferWithLength:size_t(tokens)*total*4 options:MTLResourceStorageModeShared];
    auto cmd=[queue commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    [enc setComputePipelineState:quantProjection];
    [enc setBuffer:input offset:0 atIndex:1];
    unsigned offset=0;
    for(unsigned i=0;i<count;i++){
        unsigned shape[]={k,rows[i],tokens,0};
        [enc setBuffer:(__bridge id<MTLBuffer>)buffers[i] offset:0 atIndex:0];
        [enc setBuffer:output offset:size_t(offset)*tokens*4 atIndex:2];
        [enc setBytes:shape length:16 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(rows[i],(tokens+3)/4,1)
            threadsPerThreadgroup:MTLSizeMake(quantProjection.threadExecutionWidth,1,1)];
        offset+=rows[i];
    }
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    headGpuSeconds=cmd.GPUEndTime-cmd.GPUStartTime;
    release_weights(lease);
    if(cmd.status!=MTLCommandBufferStatusCompleted) return -3;
    auto src=(const float *)output.contents;
    offset=0;
    for(unsigned i=0;i<count;i++){
        for(unsigned t=0;t<tokens;t++)
            memcpy(out+size_t(t)*total+offset,src+size_t(offset)*tokens+size_t(t)*rows[i],rows[i]*4);
        offset+=rows[i];
    }
    return 0;
 }
}
