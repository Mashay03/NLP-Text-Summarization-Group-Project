import Foundation
import Darwin
@preconcurrency import Metal
import VRAM16

let sceneShaderSource = """
#include <metal_stdlib>
using namespace metal;

struct SceneUniforms {
    float2 uvOffset;
    float exposure;
    uint frameIndex;
};

struct VSOut {
    float4 position [[position]];
    float2 uv;
};

vertex VSOut fullscreen_vs(
    uint vid [[vertex_id]],
    const device float4* meshData [[buffer(0)]]
) {
    // Fullscreen triangle covering [-1, 1]^2, modulated by resident mesh buffer
    float2 pos[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    float2 uvs[3] = {
        float2(0.0, 0.0),
        float2(2.0, 0.0),
        float2(0.0, 2.0)
    };
    VSOut out;
    out.position = float4(pos[vid], 0.0, 1.0) * meshData[0].x;
    out.uv = uvs[vid];
    return out;
}

fragment float4 scene_compose_fs(
    VSOut in [[stage_in]],
    constant SceneUniforms& uniforms [[buffer(0)]],
    array<texture2d<float>, 16> textures [[texture(0)]]
) {
    constexpr sampler texSampler(
        mag_filter::linear,
        min_filter::linear,
        address::repeat
    );
    float2 uv = in.uv + uniforms.uvOffset;
    float4 sum = float4(0.0);
    for (uint i = 0; i < 16; ++i) {
        sum += textures[i].sample(texSampler, uv);
    }
    return (sum / 16.0) * uniforms.exposure;
}
"""

struct SceneUniforms {
    var uvOffset: SIMD2<Float>
    var exposure: Float
    var frameIndex: UInt32
}

func makeTextureColor(_ index: Int) -> (r: UInt8, g: UInt8, b: UInt8, packed: UInt32) {
    let r = UInt8((index * 7 + 20) & 0xFF)
    let g = UInt8((index * 13 + 50) & 0xFF)
    let b = UInt8((index * 19 + 80) & 0xFF)
    let a: UInt8 = 255
    let packed = UInt32(r) | (UInt32(g) << 8) | (UInt32(b) << 16) | (UInt32(a) << 24)
    return (r, g, b, packed)
}

func runFlythrough(enablePrefetch: Bool) throws -> (elapsed: Double, avgFrameMs: Double, p99FrameMs: Double, stats: VRAM16Stats, sampleRGBA: SIMD4<Float>, expectedRGB: SIMD3<Float>) {
    let texWidth = 4096
    let texHeight = 4096
    let textureCount = 240 // 240 x 64 MB = 15.00 GB
    let visiblePerFrame = 16
    let slideStep = 3
    let frameCount = 60 // touches textures 0 ..< (59*3 + 16) = 193 (12.1 GB active path out of 15.0 GB bank)

    let config = VRAM16Config(
        requestedHotBudgetBytes: 3060 * 1024 * 1024,
        requestedLogicalBudgetBytes: 16 * 1024 * 1024 * 1024,
        heapSliceBytes: 512 * 1024 * 1024
    )
    let vram = try VRAM16Manager(config: config)
    defer { vram.shutdown() }

    let lib = try vram.device.makeLibrary(source: sceneShaderSource, options: nil)
    let vs = lib.makeFunction(name: "fullscreen_vs")!
    let fs = lib.makeFunction(name: "scene_compose_fs")!

    let rpd = MTLRenderPipelineDescriptor()
    rpd.vertexFunction = vs
    rpd.fragmentFunction = fs
    rpd.colorAttachments[0].pixelFormat = .rgba32Float
    let pipeline = try vram.device.makeRenderPipelineState(descriptor: rpd)

    // 1. Allocate 15.0 GB 4K texture bank in cold RAM tier
    let tInit0 = CFAbsoluteTimeGetCurrent()
    var worldTextures: [VRAMTexture] = []
    worldTextures.reserveCapacity(textureCount)

    for i in 0..<textureCount {
        let texDesc = VRAMTextureDescriptor(
            width: texWidth,
            height: texHeight,
            pixelFormat: .rgba8Unorm,
            usage: .shaderRead,
            accessMode: .readOnly,
            priority: .streaming,
            label: "ZoneTex_\(i)"
        )
        let tex = try vram.allocateTexture(texDesc)
        var color = makeTextureColor(i).packed
        try vram.writeHostTexture(tex) { ptr, bytesPerRow in
            memset_pattern4(ptr, &color, bytesPerRow * texHeight)
        }
        worldTextures.append(tex)
    }

    // 2. Allocate sticky 4K HDR render target (256 MB) + sticky uniform/scene buffer (64 MB)
    let hdrTarget = try vram.allocateTexture(
        VRAMTextureDescriptor(
            width: texWidth,
            height: texHeight,
            pixelFormat: .rgba32Float,
            usage: [.renderTarget, .shaderRead],
            accessMode: .readWrite,
            priority: .sticky,
            label: "HDR_RenderTarget_4K"
        )
    )
    let sceneBuffer = try vram.allocate(
        size: 64 * 1024 * 1024,
        access: .readOnly,
        priority: .sticky,
        label: "WorldGeometryBuffer",
        zeroInitialize: false
    )
    try vram.writeHostData(sceneBuffer) { ptr in
        ptr.assumingMemoryBound(to: SIMD4<Float>.self)[0] = SIMD4<Float>(1.0, 1.0, 1.0, 1.0)
    }
    let initTime = CFAbsoluteTimeGetCurrent() - tInit0
    let totalLogicalGB = Double(vram.stats().logicalAllocatedBytes) / 1_073_741_824.0
    print(String(format: "  Initialized %.2f GB (%d x 4K textures + 4K HDR target + 64 MB geometry) in %.2f s",
                 totalLogicalGB, textureCount, initTime))

    // Warm up sticky render target + pipeline + frame 0 textures
    try vram.withResidentResources(
        buffers: [sceneBuffer],
        textures: [hdrTarget] + Array(worldTextures[0..<visiblePerFrame]),
        mutableIDs: [hdrTarget.id]
    ) { privBufs, privTexs in
        let cmd = vram.computeQueue.makeCommandBuffer()!
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = privTexs[0]
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        var u = SceneUniforms(uvOffset: .zero, exposure: 1.0, frameIndex: 0)
        let enc = cmd.makeRenderCommandEncoder(descriptor: pass)!
        enc.setRenderPipelineState(pipeline)
        enc.setVertexBuffer(privBufs[0], offset: 0, index: 0)
        enc.setFragmentBytes(&u, length: MemoryLayout<SceneUniforms>.stride, index: 0)
        enc.setFragmentTextures(Array(privTexs.dropFirst()), range: 0..<visiblePerFrame)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    // 3. Flythrough loop across 60 frames
    var frameTimesMs: [Double] = []
    frameTimesMs.reserveCapacity(frameCount)
    let tRun0 = CFAbsoluteTimeGetCurrent()

    for f in 0..<frameCount {
        let base = f * slideStep
        let visible = Array(worldTextures[base..<(base + visiblePerFrame)])

        if enablePrefetch && (f + 1 < frameCount) {
            let nextBase = (f + 1) * slideStep
            let entering = Array(worldTextures[(nextBase + visiblePerFrame - slideStep)..<(nextBase + visiblePerFrame)])
            try vram.prefetchTextures(entering)
        }

        var u = SceneUniforms(
            uvOffset: SIMD2<Float>(Float(f) * 0.01, Float(f) * 0.005),
            exposure: 1.0,
            frameIndex: UInt32(f)
        )

        let tf0 = CFAbsoluteTimeGetCurrent()
        try vram.withResidentResources(
            buffers: [sceneBuffer],
            textures: [hdrTarget] + visible,
            mutableIDs: [hdrTarget.id]
        ) { privBufs, privTexs in
            let cmd = vram.computeQueue.makeCommandBuffer()!
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = privTexs[0]
            pass.colorAttachments[0].loadAction = .dontCare
            pass.colorAttachments[0].storeAction = .store

            let enc = cmd.makeRenderCommandEncoder(descriptor: pass)!
            enc.setRenderPipelineState(pipeline)
            enc.setVertexBuffer(privBufs[0], offset: 0, index: 0)
            enc.setFragmentBytes(&u, length: MemoryLayout<SceneUniforms>.stride, index: 0)
            enc.setFragmentTextures(Array(privTexs.dropFirst()), range: 0..<visiblePerFrame)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()

            cmd.commit()
            cmd.waitUntilCompleted()
            if cmd.status != .completed {
                throw VRAM16Error.gpuCommandFailed("Frame \(f) render failed: \(String(describing: cmd.error))")
            }
        }
        frameTimesMs.append((CFAbsoluteTimeGetCurrent() - tf0) * 1000.0)
    }

    let totalElapsed = CFAbsoluteTimeGetCurrent() - tRun0

    // Verify rendered pixel in the center of the 4K HDR target for the last frame
    var samplePixel = SIMD4<Float>(0, 0, 0, 0)
    try vram.readHostTexture(hdrTarget) { ptr, bytesPerRow in
        let rowPtr = ptr.advanced(by: (texHeight / 2) * bytesPerRow)
        let floatPtr = rowPtr.assumingMemoryBound(to: SIMD4<Float>.self)
        samplePixel = floatPtr[texWidth / 2]
    }

    let lastBase = (frameCount - 1) * slideStep
    var expR: Float = 0, expG: Float = 0, expB: Float = 0
    for idx in lastBase..<(lastBase + visiblePerFrame) {
        let c = makeTextureColor(idx)
        expR += Float(c.r) / 255.0
        expG += Float(c.g) / 255.0
        expB += Float(c.b) / 255.0
    }
    let expectedRGB = SIMD3<Float>(expR / Float(visiblePerFrame), expG / Float(visiblePerFrame), expB / Float(visiblePerFrame))

    let sorted = frameTimesMs.sorted()
    let avgMs = frameTimesMs.reduce(0, +) / Double(frameTimesMs.count)
    let p99Ms = sorted[min(sorted.count - 1, Int(Double(sorted.count) * 0.99))]
    let finalStats = vram.stats()
    return (totalElapsed, avgMs, p99Ms, finalStats, samplePixel, expectedRGB)
}

print("============================================================")
print("PHASE 3 DEMO: 15.3 GB 4K TEXTURE & SCENE STREAMING (60 FPS TARGET)")
print("============================================================")

print("\n--- Mode 1: Demand-Only Streaming (No Lookahead Prefetch) ---")
autoreleasepool {
    let res = try! runFlythrough(enablePrefetch: false)
    print(String(format: "  60 Frames Elapsed: %.2f s | Avg Frame: %.2f ms (%.1f FPS) | P99: %.2f ms",
                 res.elapsed, res.avgFrameMs, 1000.0 / res.avgFrameMs, res.p99FrameMs))
    print(String(format: "  Rendered Pixel: (%.4f, %.4f, %.4f) | Expected: (%.4f, %.4f, %.4f)",
                 res.sampleRGBA.x, res.sampleRGBA.y, res.sampleRGBA.z,
                 res.expectedRGB.x, res.expectedRGB.y, res.expectedRGB.z))
    print(res.stats)
}

print("\n--- Mode 2: VRAM16 Async Lookahead Prefetch + Sticky Targets ---")
autoreleasepool {
    let res = try! runFlythrough(enablePrefetch: true)
    print(String(format: "  60 Frames Elapsed: %.2f s | Avg Frame: %.2f ms (%.1f FPS) | P99: %.2f ms",
                 res.elapsed, res.avgFrameMs, 1000.0 / res.avgFrameMs, res.p99FrameMs))
    print(String(format: "  Rendered Pixel: (%.4f, %.4f, %.4f) | Expected: (%.4f, %.4f, %.4f)",
                 res.sampleRGBA.x, res.sampleRGBA.y, res.sampleRGBA.z,
                 res.expectedRGB.x, res.expectedRGB.y, res.expectedRGB.z))
    print(res.stats)
}

print("\n============================================================")
print("PHASE 3 SCENE STREAMING DEMO COMPLETE")
print("============================================================")
