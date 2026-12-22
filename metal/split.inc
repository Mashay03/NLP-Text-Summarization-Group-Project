// Specialised for Qwen3-4B and prompts plus generation up to 512 positions.
static id<MTLComputePipelineState> rms, rotateHeads, attention, residual, activation;
static id<MTLComputePipelineState> dequantFloat;
static id<MTLBuffer> denseWeight;
static NSMutableDictionary<NSString *, MPSMatrixMultiplication *> *prefillMatmuls;
static constexpr unsigned maxSplitLayers = 36;
static unsigned splitLayers;
static double splitGpuSeconds;
static bool tuneProjection, quantizedProjection, mixedProjection;
static id<MTLBuffer> norms[maxSplitLayers][4], keys[maxSplitLayers], values[maxSplitLayers];
static id<MTLBuffer> state, normalized, query, context, gate, up, delta, angles;
static id<MTLBuffer> finalNorm, tokenLogits;
static void *headHandles[32];
static unsigned headRows[32], headCount;
static void *decodeLease, *decodeHeadLease, *decodeBuffers[maxSplitLayers*7], *decodeHeadBuffers[32];
static void *subsetLease, *subsetHeadLease;
extern "C" void unpin_subset() {
    if(subsetHeadLease) release_weights(subsetHeadLease);
    if(subsetLease) release_weights(subsetLease);
    subsetHeadLease=subsetLease=nullptr;
}
extern "C" int pin_subset(void **handles, unsigned layers) {
    if(!streamWeights || !layers || layers>=splitLayers || subsetLease || !headCount) return -1;
    void *buffers[maxSplitLayers*7]={}, *headBuffers[32]={};
    subsetHeadLease=acquire_weights(manager,headHandles,headCount,nullptr,nullptr,nullptr,0,nullptr,0,headBuffers,nullptr);
    if(!subsetHeadLease) return -2;
    subsetLease=acquire_weights(manager,handles,layers*7,nullptr,nullptr,nullptr,0,nullptr,0,buffers,nullptr);
    if(!subsetLease) { unpin_subset(); return -3; }
    return 0;
}
extern "C" void unpin_decode() {
    if(decodeHeadLease) release_weights(decodeHeadLease);
    if(decodeLease) release_weights(decodeLease);
    decodeHeadLease=decodeLease=nullptr;
}
extern "C" int pin_decode(void **handles) {
    if(decodeLease || !headCount) return -1;
    decodeLease=acquire_weights(manager,handles,splitLayers*7,nullptr,nullptr,nullptr,0,nullptr,0,decodeBuffers,nullptr);
    if(!decodeLease) return -2;
    auto headLease=acquire_weights(manager,headHandles,headCount,nullptr,nullptr,nullptr,0,nullptr,0,decodeHeadBuffers,nullptr);
    if(!headLease){ release_weights(decodeLease); decodeLease=nullptr; return -3; }
    // The second lease remains pinned for the lifetime of the benchmark.
    decodeHeadLease=headLease;
    return 0;
}
extern "C" int init_token_head(void **handles, unsigned *rows, unsigned count, float *norm) {
    if (!count || count > 32) return -1;
    unsigned total=0;
    for(unsigned i=0;i<count;i++){ headHandles[i]=handles[i]; headRows[i]=rows[i]; total+=rows[i]; }
    headCount=count;
    finalNorm=[gpu newBufferWithBytes:norm length:2560*4 options:MTLResourceStorageModeShared];
    tokenLogits=[gpu newBufferWithLength:total*4 options:MTLResourceStorageModeShared];
    return finalNorm && tokenLogits ? 0 : -1;
}
extern "C" int init_split(float **weights, float *rope, unsigned layers, bool tuned, bool quantized, bool mixed) {
 @autoreleasepool {
    if (layers < 12 || layers > maxSplitLayers) return -3;
    splitLayers = layers;
    tuneProjection = tuned;
    quantizedProjection = quantized;
    mixedProjection = mixed;
    NSString *source = @R"metal(
#include <metal_stdlib>
using namespace metal;
kernel void rms(device const float *x, device const float *w, device float *y,
 uint r [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]],
 uint width [[threads_per_simdgroup]]) {
    uint base=r*2560;
    float sum=0;
    for(uint i=l;i<2560;i+=width) sum+=x[base+i]*x[base+i];
    float scale=rsqrt(simd_sum(sum)/2560.0f+1e-6f);
    for(uint i=l;i<2560;i+=width) y[base+i]=x[base+i]*scale*w[i];
}
kernel void rotateHeads(device float *x, device const float *w, device const float2 *angles,
 constant uint2 &params, uint r [[threadgroup_position_in_grid]],
 uint l [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]]) {
    x+=r*128;
    float sum=0;
    for(uint i=l;i<128;i+=width) sum+=x[i]*x[i];
    float scale=rsqrt(simd_sum(sum)/128.0f+1e-6f);
    for(uint i=l;i<64;i+=width){
        float a=x[i]*scale*w[i], b=x[i+64]*scale*w[i+64];
        float2 cs=angles[(params.x+r/params.y)*64+i];
        x[i]=a*cs.x-b*cs.y;
        x[i+64]=b*cs.x+a*cs.y;
    }
}
kernel void attention(device const float4 *q, device const float4 *k, device const float4 *v,
 device float4 *out, constant uint &offset, uint r [[threadgroup_position_in_grid]],
 uint l [[thread_index_in_threadgroup]]) {
    // One 32-lane SIMD group per query head, online causal softmax.
    float4 a=q[r*32+l], result=0;
    float peak=-INFINITY, total=0;
    for(uint t=0;t<=offset+r/32;t++){
        uint i=(t*8+(r%32)/4)*32+l;
        float score=simd_sum(dot(a,k[i]))*0.08838834764831845f;
        float next=max(peak,score), old=exp(peak-next), p=exp(score-next);
        result=result*old+v[i]*p;
        total=total*old+p;
        peak=next;
    }
    out[r*32+l]=result/total;
}
kernel void residual(device float *x, device const float *d, uint i [[thread_position_in_grid]]) {
    x[i]+=d[i];
}
kernel void activation(device float *g, device const float *u, uint i [[thread_position_in_grid]]) {
    g[i]=g[i]/(1+exp(-g[i]))*u[i];
}
kernel void dequant_float(device const uchar *w, device float4 *out,
 constant uint2 &shape, uint i [[thread_position_in_grid]]) {
    uint k=shape.x, n=shape.y;
    if(i>=k*n/4) return;
    uint row=i/(k/4), col=i%(k/4);
    device const uchar *data=w+row*(k/2+k/64*4);
    uint bits=((device const ushort *)data)[col];
    float4 q=float4((uint4(bits)>>uint4(0,4,8,12)) & 15u)-8.0f;
    float scale=((device const float *)(data+k/2))[col/16];
    out[i]=q*scale;
}
)metal";
    NSError *error=nil;
    auto lib=[gpu newLibraryWithSource:source options:nil error:&error];
    if(!lib){ NSLog(@"%@",error); return -1; }
    auto make=[&](NSString *name){
        return [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:nullptr];
    };
    rms=make(@"rms"); rotateHeads=make(@"rotateHeads"); attention=make(@"attention");
    residual=make(@"residual"); activation=make(@"activation");
    dequantFloat=make(@"dequant_float");
    if(!rms || !rotateHeads || !residual || !activation || !dequantFloat || attention.threadExecutionWidth!=32) return -2;
    if(!MPSSupportsMTLDevice(gpu)) return -8;
    denseWeight=[gpu newBufferWithLength:9728ull*2560*4 options:MTLResourceStorageModePrivate];
    prefillMatmuls=[NSMutableDictionary dictionary];
    if(!denseWeight) return -9;
    auto scratch=[](unsigned n){
        return [gpu newBufferWithLength:1024*n*4 options:MTLResourceStorageModePrivate];
    };
    for(unsigned i=0;i<splitLayers;i++){
        keys[i]=scratch(1024); values[i]=scratch(1024);
        for(int j=0;j<4;j++)
            norms[i][j]=[gpu newBufferWithBytes:weights[4*i+j] length:(j==0||j==3?2560:128)*4 options:MTLResourceStorageModeShared];
    }
    angles=[gpu newBufferWithBytes:rope length:1024*64*8 options:MTLResourceStorageModeShared];
    state=[gpu newBufferWithLength:1024*2560*4 options:MTLResourceStorageModeShared];
    normalized=scratch(2560); query=scratch(4096); context=scratch(4096);
    gate=scratch(9728); up=scratch(9728); delta=scratch(2560);
    return 0;
 }
}
static int split_forward_impl(void **handles, float *x, unsigned m, unsigned offset, int *token) {
 @autoreleasepool {
    if(!m || offset+m>1024) return -1;
    void *localBuffers[maxSplitLayers*7]={};
    bool pinned=token && decodeLease && !streamWeights;
    void **buffers=pinned ? decodeBuffers : localBuffers;
    void *lease=(pinned || streamWeights) ? nullptr : acquire_weights(manager,handles,splitLayers*7,nullptr,nullptr,nullptr,0,nullptr,0,buffers,nullptr);
    if(!pinned && !streamWeights && !lease) return -2;
    void *headBuffers[32]={}, *headLease=nullptr;
    if(token) {
        if(m!=1 || !headCount || quantFastMode<3) { if(lease) release_weights(lease); return -4; }
        if(pinned) memcpy(headBuffers,decodeHeadBuffers,sizeof(headBuffers));
        else {
            headLease=acquire_weights(manager,headHandles,headCount,nullptr,nullptr,nullptr,0,nullptr,0,headBuffers,nullptr);
            if(!headLease) { if(lease) release_weights(lease); return -5; }
        }
    }
    memcpy(state.contents,x,m*2560*4);
    auto cmd=[queue commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    auto bind=[&](id<MTLBuffer> b,unsigned index,unsigned start=0){
        [enc setBuffer:b offset:start atIndex:index];
    };
    auto dispatch=[&](id<MTLComputePipelineState> fn,unsigned groups,unsigned threads){
        [enc setComputePipelineState:fn];
        [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
    };
    double gpuTime=0;
    for(unsigned layer=0;layer<splitLayers;layer++){
        void *layerBuffers[7]={}, *layerLease=nullptr;
        if(streamWeights) {
            layerLease=acquire_weights(manager,handles+layer*7,7,nullptr,nullptr,nullptr,0,nullptr,0,layerBuffers,nullptr);
            if(!layerLease) { if(headLease) release_weights(headLease); return -6; }
        }
        auto project=[&](unsigned j,id<MTLBuffer> input,id<MTLBuffer> output,unsigned k,unsigned n,unsigned start=0){
            unsigned shape[]={k,n,m,0};
            bind((__bridge id<MTLBuffer>)(streamWeights ? layerBuffers[j] : buffers[layer*7+j]),0);
            if(m>1 && quantizedProjection && !mixedProjection) {
                // Expand one projection at a time, then use MPS for the prompt matrix multiply.
                bind(denseWeight,1);
                [enc setBytes:shape length:8 atIndex:2];
                unsigned count=k*n/4;
                [enc setComputePipelineState:dequantFloat];
                [enc dispatchThreadgroups:MTLSizeMake((count+255)/256,1,1)
                    threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [enc endEncoding];
                auto matrix=[&](id<MTLBuffer> b, unsigned offset, unsigned r, unsigned c) {
                    auto desc=[MPSMatrixDescriptor matrixDescriptorWithRows:r columns:c
                        rowBytes:c*4 dataType:MPSDataTypeFloat32];
                    return [[MPSMatrix alloc] initWithBuffer:b offset:offset descriptor:desc];
                };
                NSString *key=[NSString stringWithFormat:@"%u:%u:%u",m,k,n];
                MPSMatrixMultiplication *op=prefillMatmuls[key];
                if(!op) {
                    op=[[MPSMatrixMultiplication alloc] initWithDevice:gpu transposeLeft:NO transposeRight:YES
                        resultRows:m resultColumns:n interiorColumns:k alpha:1.0 beta:0.0];
                    prefillMatmuls[key]=op;
                }
                [op encodeToCommandBuffer:cmd leftMatrix:matrix(input,0,m,k)
                    rightMatrix:matrix(denseWeight,0,n,k) resultMatrix:matrix(output,start,m,n)];
                enc=[cmd computeCommandEncoder];
                return;
            }
            bind(input,1); bind(output,2,start);
            if (quantizedProjection && !(mixedProjection && layer >= 34)) {
                [enc setBytes:shape length:16 atIndex:3];
                if (m == 1) {
                    unsigned rows = quantHalfRows ? quantHalfRows : (quantRows ? quantRows : 8);
                    auto projection = quantFastMode == 4 ? quantBlockVec : quantFastMode == 3 ? quantBlock : quantFastMode ? quantFast : (quantHalfRows ? quantHalf : (quantRows ? quantWide : quantGrouped));
                    unsigned groupedShape[] = {k, n, quantFastMode ? quantFastMode : 1u, rows};
                    [enc setBytes:groupedShape length:16 atIndex:3];
                    [enc setComputePipelineState:projection];
                    [enc dispatchThreadgroups:MTLSizeMake((n+rows-1)/rows,1,1)
                        threadsPerThreadgroup:MTLSizeMake(projection.threadExecutionWidth*rows,1,1)];
                } else {
                    [enc setComputePipelineState:quantProjection];
                    [enc dispatchThreadgroups:MTLSizeMake(n,(m+3)/4,1)
                        threadsPerThreadgroup:MTLSizeMake(quantProjection.threadExecutionWidth,1,1)];
                }
            } else if (m == 1 && tuneProjection) {
                unsigned rows = k >= 4096 ? 16 : 8;
                unsigned groupedShape[] = {k, n, k >= 4096 ? 1u : 0u, rows};
                [enc setBytes:groupedShape length:16 atIndex:3];
                [enc setThreadgroupMemoryLength:k * sizeof(float) atIndex:0];
                [enc setComputePipelineState:groupedProjection];
                [enc dispatchThreadgroups:MTLSizeMake((n+rows-1)/rows,1,1)
                    threadsPerThreadgroup:MTLSizeMake(groupedProjection.threadExecutionWidth*rows,1,1)];
            } else {
                [enc setBytes:shape length:16 atIndex:3];
                [enc setComputePipelineState:pipeline];
                [enc dispatchThreadgroups:MTLSizeMake(n,(m+3)/4,1)
                    threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth,1,1)];
            }
        };
        auto normalize=[&](unsigned j){
            bind(state,0); bind(norms[layer][j],1); bind(normalized,2);
            dispatch(rms,m,rms.threadExecutionWidth);
        };
        auto add=[&](){
            bind(state,0); bind(delta,1); dispatch(residual,m*10,256);
        };
        normalize(0);
        unsigned start=offset*1024*4;
        project(0,normalized,query,2560,4096);
        project(1,normalized,keys[layer],2560,1024,start);
        project(2,normalized,values[layer],2560,1024,start);
        for(unsigned j=1;j<=2;j++){
            unsigned params[]={offset,j==1?32u:8u};
            bind(j==1?query:keys[layer],0,j==1?0:start);
            bind(norms[layer][j],1); bind(angles,2);
            [enc setBytes:params length:8 atIndex:3];
            dispatch(rotateHeads,m*params[1],rotateHeads.threadExecutionWidth);
        }
        bind(query,0); bind(keys[layer],1); bind(values[layer],2); bind(context,3);
        [enc setBytes:&offset length:4 atIndex:4];
        dispatch(attention,m*32,32);
        project(3,context,delta,4096,2560);
        add();
        normalize(3);
        project(4,normalized,gate,2560,9728);
        project(5,normalized,up,2560,9728);
        bind(gate,0); bind(up,1); dispatch(activation,m*38,256);
        project(6,gate,delta,9728,2560);
        add();
        if(streamWeights) {
            [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
            gpuTime+=cmd.GPUEndTime-cmd.GPUStartTime;
            release_weights(layerLease);
            if(cmd.status!=MTLCommandBufferStatusCompleted) {
                if(headLease) release_weights(headLease);
                return -7;
            }
            cmd=[queue commandBuffer]; enc=[cmd computeCommandEncoder];
        }
    }
    if(token) {
        bind(state,0); bind(finalNorm,1); bind(normalized,2);
        dispatch(rms,1,rms.threadExecutionWidth);
        auto headProjection = quantFastMode == 4 ? quantBlockVec : quantBlock;
        [enc setComputePipelineState:headProjection];
        bind(normalized,1);
        unsigned start=0, rows=quantRows ? quantRows : 16;
        for(unsigned i=0;i<headCount;i++){
            unsigned shape[]={2560,headRows[i],3,rows};
            bind((__bridge id<MTLBuffer>)headBuffers[i],0);
            bind(tokenLogits,2,start*4);
            [enc setBytes:shape length:16 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((headRows[i]+rows-1)/rows,1,1)
                threadsPerThreadgroup:MTLSizeMake(headProjection.threadExecutionWidth*rows,1,1)];
            start+=headRows[i];
        }
    }
    [enc endEncoding];
    if(!streamWeights || token) {
        [cmd commit]; [cmd waitUntilCompleted];
        gpuTime+=cmd.GPUEndTime-cmd.GPUStartTime;
    }
    splitGpuSeconds = gpuTime;
    if(lease) release_weights(lease);
    if(headLease) release_weights(headLease);
    if((!streamWeights || token) && cmd.status!=MTLCommandBufferStatusCompleted){ NSLog(@"%@",cmd.error); return -3; }
    if(token) {
        const float *logits=(const float *)tokenLogits.contents;
        unsigned total=0;
        for(unsigned i=0;i<headCount;i++) total+=headRows[i];
        vDSP_Length best=0;
        float maximum=0;
        vDSP_maxvi(logits,1,&maximum,&best,total);
        *token=int(best);
        return 0;
    }
    memcpy(x,state.contents,m*2560*4);
    return 0;
 }
}
extern "C" int split_forward(void **handles, float *x, unsigned m, unsigned offset) {
    return split_forward_impl(handles,x,m,offset,nullptr);
}
extern "C" int split_token(void **handles, float *x, unsigned offset, int *token) {
    return split_forward_impl(handles,x,1,offset,token);
}
