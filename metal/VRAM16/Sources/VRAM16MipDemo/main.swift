import Foundation
import Darwin
import QuartzCore
@preconcurrency import Metal
import VRAM16

let mipShaderSource = """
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

fragment float4 mip_sample_single(
    VSOut in [[stage_in]],
    texture2d<float> tex [[texture(0)]]
) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, mip_filter::linear, address::repeat);
    // Explicitly sample finest resident mip (level 0 of the resident MTLTexture)
    return tex.sample(s, in.uv, level(0.0));
}

fragment float4 scene_compose_16(
    VSOut in [[stage_in]],
    constant SceneUniforms& uniforms [[buffer(0)]],
    array<texture2d<float>, 16> textures [[texture(0)]]
) {
    constexpr sampler s(
        mag_filter::linear,
        min_filter::linear,
        mip_filter::linear,
        address::repeat
    );
    float2 uv = in.uv + uniforms.uvOffset;
    float4 sum = float4(0.0);
    for (uint i = 0; i < 16; ++i) {
        sum += textures[i].sample(s, uv);
    }
    return (sum / 16.0) * uniforms.exposure;
}
"""

struct SceneUniforms {
    var uvOffset: SIMD2<Float>
    var exposure: Float
    var frameIndex: UInt32
}

func check(_ cond: @autoclosure () -> Bool, _ msg: String) {
    if !cond() { fatalError("CHECK FAILED: \(msg)") }
}

func makeColor(_ index: Int) -> (r: UInt8, g: UInt8, b: UInt8, packed: UInt32) {
    let r = UInt8((index * 7 + 20) & 0xFF)
    let g = UInt8((index * 13 + 50) & 0xFF)
    let b = UInt8((index * 19 + 80) & 0xFF)
    let packed = UInt32(r) | (UInt32(g) << 8) | (UInt32(b) << 16) | (UInt32(255) << 24)
    return (r, g, b, packed)
}


// ------------------------------------------------------------
// Block-compressed (BC) helpers: solid-color blocks, encoded exactly so decoded values are known.
// ------------------------------------------------------------
/// BC1: color0 == color1 (RGB565) with all indices 0, so every texel decodes to color0.
func bc1SolidBlock(_ r: UInt8, _ g: UInt8, _ b: UInt8) -> UInt64 {
    let r5 = (UInt64(r) * 31 + 127) / 255, g6 = (UInt64(g) * 63 + 127) / 255, b5 = (UInt64(b) * 31 + 127) / 255
    let c = (r5 << 11) | (g6 << 5) | b5
    return c | (c << 16)
}
func bc1Decoded(_ r: UInt8, _ g: UInt8, _ b: UInt8) -> SIMD4<Float> {
    let r5 = (UInt32(r) * 31 + 127) / 255, g6 = (UInt32(g) * 63 + 127) / 255, b5 = (UInt32(b) * 31 + 127) / 255
    return SIMD4<Float>(Float((r5 << 3) | (r5 >> 2)) / 255, Float((g6 << 2) | (g6 >> 4)) / 255,
                        Float((b5 << 3) | (b5 >> 2)) / 255, 1)
}
/// BC7 mode 6: both RGBA7 endpoints equal, p-bits 0, all indices 0, so every texel decodes to (v & 0xFE).
func bc7SolidBlock(_ r: UInt8, _ g: UInt8, _ b: UInt8, _ a: UInt8) -> (UInt64, UInt64) {
    var lo: UInt64 = 1 << 6 // mode 6
    for (i, v) in [r, g, b, a].enumerated() {
        let c7 = UInt64(v >> 1)
        lo |= c7 << (7 + 14 * i)   // endpoint 0: R0@7 G0@21 B0@35 A0@49
        lo |= c7 << (14 + 14 * i)  // endpoint 1: R1@14 G1@28 B1@42 A1@56
    }
    return (lo, 0) // P0 (bit 63), P1 and all indices are 0
}
func bc7Decoded(_ r: UInt8, _ g: UInt8, _ b: UInt8, _ a: UInt8) -> SIMD4<Float> {
    SIMD4<Float>(Float(r & 0xFE) / 255, Float(g & 0xFE) / 255, Float(b & 0xFE) / 255, Float(a & 0xFE) / 255)
}

/// Raw bytes of one solid block (or one RGBA8 pixel) of `color` in `format`.
func solidBlockBytes(_ format: MTLPixelFormat, _ r: UInt8, _ g: UInt8, _ b: UInt8, _ a: UInt8) -> [UInt8] {
    switch format {
    case .bc1_rgba:
        return withUnsafeBytes(of: bc1SolidBlock(r, g, b).littleEndian) { Array($0) }
    case .bc7_rgbaUnorm:
        let (lo, hi) = bc7SolidBlock(r, g, b, a)
        return withUnsafeBytes(of: lo.littleEndian) { Array($0) } + withUnsafeBytes(of: hi.littleEndian) { Array($0) }
    default:
        return [r, g, b, a]
    }
}
func decodedColor(_ format: MTLPixelFormat, _ r: UInt8, _ g: UInt8, _ b: UInt8, _ a: UInt8) -> SIMD4<Float> {
    switch format {
    case .bc1_rgba: return bc1Decoded(r, g, b)
    case .bc7_rgbaUnorm: return bc7Decoded(r, g, b, a)
    default: return SIMD4<Float>(Float(r) / 255, Float(g) / 255, Float(b) / 255, Float(a) / 255)
    }
}
/// Fills one mip level of the cold backing with a solid color in the texture's format.
func fillSolidLevel(_ vram: VRAM16Manager, _ tex: VRAMTexture, _ lvl: Int, _ r: UInt8, _ g: UInt8, _ b: UInt8, _ a: UInt8) {
    let pattern = solidBlockBytes(tex.pixelFormat, r, g, b, a)
    try! vram.writeHostTextureMip(tex, mipLevel: lvl) { ptr, bpr, _, rows in
        pattern.withUnsafeBytes { p in
            switch pattern.count {
            case 16: memset_pattern16(ptr, p.baseAddress!, bpr * rows)
            case 8: memset_pattern8(ptr, p.baseAddress!, bpr * rows)
            default: memset_pattern4(ptr, p.baseAddress!, bpr * rows)
            }
        }
    }
}
func formatName(_ f: MTLPixelFormat) -> String {
    switch f { case .bc1_rgba: return "BC1"; case .bc7_rgbaUnorm: return "BC7"; default: return "RGBA8" }
}

// ------------------------------------------------------------
// Part 1B: Block-compressed (BC7, BC1) promotion, reuse and demotion, checked per level
// ------------------------------------------------------------
func runBlockCompressedPart(_ format: MTLPixelFormat) {
    print("\n--- Part 1B: \(formatName(format)) Block-Compressed Mip Streaming Test ---")
    autoreleasepool {
        let vram = try! VRAM16Manager(config: VRAM16Config(
            requestedHotBudgetBytes: 512 * 1024 * 1024,
            requestedLogicalBudgetBytes: 1024 * 1024 * 1024,
            heapSliceBytes: 256 * 1024 * 1024
        ))
        vram.textureUploadPath = demoUploadPath
        defer { vram.shutdown() }
        check(vram.device.supportsBCTextureCompression, "Device must support BC compression")

        let lib = try! vram.device.makeLibrary(source: mipShaderSource, options: nil)
        let rpd = MTLRenderPipelineDescriptor()
        rpd.vertexFunction = lib.makeFunction(name: "fullscreen_vs")!
        rpd.fragmentFunction = lib.makeFunction(name: "mip_sample_single")!
        rpd.colorAttachments[0].pixelFormat = .rgba32Float
        let pipe = try! vram.device.makeRenderPipelineState(descriptor: rpd)

        let tex = try! vram.allocateTexture(VRAMTextureDescriptor(
            width: 4096, height: 4096, pixelFormat: format, usage: .shaderRead,
            accessMode: .readOnly, priority: .normal, mipmapped: true, label: "BCTest_4K"
        ))
        let bpb = tex.formatLayout.bytesPerBlock
        let chain = tex.mipLayouts.reduce(0) { $0 + $1.byteSize }
        let rgbaChain = VRAMTextureDescriptor.buildMipLayouts(width: 4096, height: 4096, bytesPerPixel: 4, mipmapped: true)
            .reduce(0) { $0 + $1.byteSize }
        print(String(format: "  Layout: %d levels, mip 0 = %.1f MB (1024 x 1024 blocks x %d B), full chain %.2f MB vs RGBA8 %.2f MB (%.1fx smaller)",
                     tex.mipCount, Double(tex.mipLayouts[0].byteSize) / 1_048_576.0, bpb,
                     Double(chain) / 1_048_576.0, Double(rgbaChain) / 1_048_576.0, Double(rgbaChain) / Double(chain)))
        check(tex.mipCount == 13 && tex.mipLayouts[0].rowCount == 1024 && tex.mipLayouts[0].byteSize == 1024 * 1024 * bpb,
              "BC mip 0 layout should be 1024 rows of 1024 blocks")
        check(tex.mipLayouts[12].width == 1 && tex.mipLayouts[12].rowCount == 1, "1x1 mip should be a single block row")

        // Mips 0-1 red, 2+ blue; green and alpha tag the level so a mis-copied level is caught
        func levelColor(_ lvl: Int) -> (UInt8, UInt8, UInt8, UInt8) {
            lvl <= 1 ? (255, UInt8(lvl * 16), 0, UInt8(200 + lvl * 4)) : (0, UInt8(lvl * 16), 255, UInt8(200 + lvl * 4))
        }
        for lvl in 0..<tex.mipCount {
            let c = levelColor(lvl)
            fillSolidLevel(vram, tex, lvl, c.0, c.1, c.2, c.3)
        }

        let rt = try! vram.allocateTexture(VRAMTextureDescriptor(
            width: 256, height: 256, pixelFormat: .rgba32Float, usage: [.renderTarget, .shaderRead],
            accessMode: .readWrite, priority: .sticky, label: "SmallRT"))
        let geo = try! vram.allocate(size: 4096, access: .readOnly, priority: .sticky, label: "Geo")
        try! vram.writeHostData(geo) { $0.assumingMemoryBound(to: SIMD4<Float>.self)[0] = SIMD4<Float>(1, 1, 1, 1) }

        // GPU-decoded sample of the finest resident level
        func renderSample() -> SIMD4<Float> {
            try! vram.withResidentTextureMips([(rt, 0, false), (tex, 0, true)], buffers: [geo], mutableIDs: [rt.id]) { bufs, texs in
                let cmd = vram.computeQueue.makeCommandBuffer()!
                let pass = MTLRenderPassDescriptor()
                pass.colorAttachments[0].texture = texs[0]
                pass.colorAttachments[0].loadAction = .clear
                pass.colorAttachments[0].storeAction = .store
                let enc = cmd.makeRenderCommandEncoder(descriptor: pass)!
                enc.setRenderPipelineState(pipe)
                enc.setVertexBuffer(bufs[0], offset: 0, index: 0)
                enc.setFragmentTexture(texs[1], index: 0)
                enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
            }
            var px = SIMD4<Float>(0, 0, 0, 0)
            try! vram.readHostTexture(rt) { ptr, bpr in
                px = ptr.advanced(by: 128 * bpr).assumingMemoryBound(to: SIMD4<Float>.self)[128]
            }
            return px
        }
        func checkSample(_ step: String, level: Int) {
            let c = levelColor(level)
            let exp = decodedColor(format, c.0, c.1, c.2, c.3)
            let px = renderSample()
            print(String(format: "  %@: GPU-decoded sample (%.4f, %.4f, %.4f, %.4f) | expected (%.4f, %.4f, %.4f, %.4f)",
                         step, px.x, px.y, px.z, px.w, exp.x, exp.y, exp.z, exp.w))
            check(abs(px.x - exp.x) < 0.002 && abs(px.y - exp.y) < 0.002 && abs(px.z - exp.z) < 0.002 && abs(px.w - exp.w) < 0.002,
                  "\(step): decoded sample mismatch")
        }
        // Reads the first block of every resident level back and compares the raw encoded bytes
        func verifyResidentLevels(_ step: String) {
            try! vram.withResidentTextureMips([(tex, 0, true)]) { _, texs in
                let priv = texs[0]
                let baseMip = tex.residentMipLevel!
                let readback = vram.device.makeBuffer(length: 256 * priv.mipmapLevelCount, options: .storageModeShared)!
                let cmd = vram.transferQueue.makeCommandBuffer()!
                let blit = cmd.makeBlitCommandEncoder()!
                for lvl in 0..<priv.mipmapLevelCount {
                    let l = tex.mipLayouts[baseMip + lvl]
                    blit.copy(from: priv, sourceSlice: 0, sourceLevel: lvl, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                              sourceSize: MTLSize(width: min(4, l.width), height: min(4, l.height), depth: 1), to: readback,
                              destinationOffset: 256 * lvl, destinationBytesPerRow: bpb, destinationBytesPerImage: bpb)
                }
                blit.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                check(cmd.status == .completed, "\(step): readback failed")
                for lvl in 0..<priv.mipmapLevelCount {
                    let c = levelColor(baseMip + lvl)
                    let want = solidBlockBytes(format, c.0, c.1, c.2, c.3)
                    let got = Array(UnsafeRawBufferPointer(start: readback.contents().advanced(by: 256 * lvl), count: bpb))
                    check(got == want, "\(step): level \(baseMip + lvl) block \(got) != expected \(want)")
                }
                print("  \(step): all \(priv.mipmapLevelCount) resident levels hold the exact encoded blocks")
            }
        }
        func upgradeBytes(from a: Int, to b: Int) -> UInt64 { UInt64(tex.mipLayouts[b..<a].reduce(0) { $0 + $1.byteSize }) }

        try! vram.withResidentTextureMips([(tex, 2, false)]) { _, _ in }
        verifyResidentLevels("Mip 2 load")
        checkSample("Mip 2", level: 2)

        var up0 = vram.stats().bytesUploaded
        try! vram.prefetchTextureMips([(tex, 0)])
        try! vram.withResidentTextureMips([(tex, 0, false)]) { _, _ in }
        var sent = vram.stats().bytesUploaded - up0
        print(String(format: "  Async upgrade Mip 2 -> 0 sent %.2f MB over PCIe (expected %.2f MB)",
                     Double(sent) / 1_048_576.0, Double(upgradeBytes(from: 2, to: 0)) / 1_048_576.0))
        check(tex.residentMipLevel == 0 && sent == upgradeBytes(from: 2, to: 0), "Async BC upgrade byte count")
        verifyResidentLevels("After async upgrade to Mip 0")
        checkSample("Mip 0", level: 0)

        let pcie0 = vram.stats().bytesUploaded + vram.stats().bytesDownloaded
        try! vram.demoteTextureMips([(tex, 2)], waitUntilCompleted: true)
        check(vram.stats().bytesUploaded + vram.stats().bytesDownloaded == pcie0 && tex.residentMipLevel == 2,
              "BC demotion should cost 0 PCIe bytes")
        verifyResidentLevels("After GPU-to-GPU demotion to Mip 2 (0 PCIe bytes)")
        checkSample("Demoted Mip 2", level: 2)

        up0 = vram.stats().bytesUploaded
        try! vram.withResidentTextureMips([(tex, 0, false)]) { _, _ in }
        sent = vram.stats().bytesUploaded - up0
        check(tex.residentMipLevel == 0 && sent == upgradeBytes(from: 2, to: 0), "Sync BC upgrade byte count")
        verifyResidentLevels(String(format: "After sync upgrade to Mip 0 (%.2f MB)", Double(sent) / 1_048_576.0))
        print("  Part 1B (\(formatName(format))) PASSED!")
    }
}

/// VRAM16_UPLOAD=compute selects compute-kernel texture uploads; the default is blits (the manager's default)
let demoUploadPath: VRAMTextureUploadPath = ProcessInfo.processInfo.environment["VRAM16_UPLOAD"]?.lowercased() == "compute" ? .compute : .blit
print("Texture upload path: \(demoUploadPath == .blit ? "blit" : "compute kernels (BC: compute + VRAM blit)")")

print("============================================================")
print("PHASE 3B: MIPMAP-LEVEL STREAMING (ZERO-STALL LOD & DEMOTION)")
print("============================================================")

// ------------------------------------------------------------
// Part 1: Mip Upgrade + Zero-Stall Fallback + GPU-to-GPU Demotion Verification
// ------------------------------------------------------------
print("\n--- Part 1: Mipmap Promotion, Fallback & Zero-PCIe Demotion Test ---")
autoreleasepool {
    let config = VRAM16Config(
        requestedHotBudgetBytes: 512 * 1024 * 1024,
        requestedLogicalBudgetBytes: 1024 * 1024 * 1024,
        heapSliceBytes: 256 * 1024 * 1024
    )
    let vram = try! VRAM16Manager(config: config)
    vram.textureUploadPath = demoUploadPath
    defer { vram.shutdown() }

    let lib = try! vram.device.makeLibrary(source: mipShaderSource, options: nil)
    let rpd = MTLRenderPipelineDescriptor()
    rpd.vertexFunction = lib.makeFunction(name: "fullscreen_vs")!
    rpd.fragmentFunction = lib.makeFunction(name: "mip_sample_single")!
    rpd.colorAttachments[0].pixelFormat = .rgba32Float
    let pipe = try! vram.device.makeRenderPipelineState(descriptor: rpd)

    let tex = try! vram.allocateTexture(
        VRAMTextureDescriptor(
            width: 4096, height: 4096,
            pixelFormat: .rgba8Unorm, usage: .shaderRead,
            accessMode: .readOnly, priority: .normal,
            mipmapped: true, label: "MipTest_4K"
        )
    )
    // Color-code mip 0-1 (Red) vs mip 2+ (Blue) to prove which mip the GPU samples, and tag every
    // level with its own alpha byte (200 + level) so per-level readback catches mis-copied levels.
    func levelPixel(_ lvl: Int) -> UInt32 {
        let rgb: UInt32 = (lvl <= 1) ? 0x0000FF : 0xFF0000 // little-endian RGBA bytes: Red vs Blue
        return rgb | (UInt32(200 + lvl) << 24)
    }
    for lvl in 0..<tex.mipCount {
        var packed = levelPixel(lvl)
        try! vram.writeHostTextureMip(tex, mipLevel: lvl) { ptr, bpr, _, h in
            memset_pattern4(ptr, &packed, bpr * h)
        }
    }

    let rt = try! vram.allocateTexture(
        VRAMTextureDescriptor(
            width: 256, height: 256,
            pixelFormat: .rgba32Float, usage: [.renderTarget, .shaderRead],
            accessMode: .readWrite, priority: .sticky, label: "SmallRT"
        )
    )
    let geo = try! vram.allocate(size: 4096, access: .readOnly, priority: .sticky, label: "Geo")
    try! vram.writeHostData(geo) { ptr in
        ptr.assumingMemoryBound(to: SIMD4<Float>.self)[0] = SIMD4<Float>(1, 1, 1, 1)
    }

    func renderSample() -> SIMD4<Float> {
        try! vram.withResidentTextureMips(
            [(rt, 0, false), (tex, 0, true)],
            buffers: [geo],
            mutableIDs: [rt.id]
        ) { bufs, texs in
            let cmd = vram.computeQueue.makeCommandBuffer()!
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = texs[0]
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].storeAction = .store
            let enc = cmd.makeRenderCommandEncoder(descriptor: pass)!
            enc.setRenderPipelineState(pipe)
            enc.setVertexBuffer(bufs[0], offset: 0, index: 0)
            enc.setFragmentTexture(texs[1], index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
        }
        var px = SIMD4<Float>(0, 0, 0, 0)
        try! vram.readHostTexture(rt) { ptr, bpr in
            px = ptr.advanced(by: 128 * bpr).assumingMemoryBound(to: SIMD4<Float>.self)[128]
        }
        return px
    }

    // Reads pixel (0,0) of every level of the VRAM-resident texture and checks each level's tag.
    func verifyResidentLevels(_ step: String) {
        try! vram.withResidentTextureMips([(tex, 0, true)]) { _, texs in
            let priv = texs[0]
            let baseMip = tex.residentMipLevel!
            let readback = vram.device.makeBuffer(length: 256 * priv.mipmapLevelCount, options: .storageModeShared)!
            let cmd = vram.transferQueue.makeCommandBuffer()!
            let blit = cmd.makeBlitCommandEncoder()!
            for lvl in 0..<priv.mipmapLevelCount {
                blit.copy(from: priv, sourceSlice: 0, sourceLevel: lvl, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                          sourceSize: MTLSize(width: 1, height: 1, depth: 1), to: readback,
                          destinationOffset: 256 * lvl, destinationBytesPerRow: 256, destinationBytesPerImage: 256)
            }
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            for lvl in 0..<priv.mipmapLevelCount {
                let got = readback.contents().advanced(by: 256 * lvl).assumingMemoryBound(to: UInt32.self)[0]
                check(got == levelPixel(baseMip + lvl),
                      "\(step): level \(baseMip + lvl) holds 0x\(String(got, radix: 16)), expected 0x\(String(levelPixel(baseMip + lvl), radix: 16))")
            }
            print("  \(step): all \(priv.mipmapLevelCount) resident levels (mip \(baseMip)...\(baseMip + priv.mipmapLevelCount - 1)) hold the right data")
        }
    }
    // Bytes that genuinely need PCIe to promote from `fromMip` to `toMip` (the finer levels only)
    func expectedUpgradeBytes(from fromMip: Int, to toMip: Int) -> UInt64 {
        UInt64(tex.mipLayouts[toMip..<fromMip].reduce(0) { $0 + $1.byteSize })
    }

    // Step 1: Load only Mip 2 (1024x1024 = ~5.35 MB)
    try! vram.prefetchTextureMips([(tex, 2)])
    // Wait briefly or force Mip 2 load via disallowing fallback on targetMip=2
    try! vram.withResidentTextureMips([(tex, 2, false)]) { _, _ in }
    let hotAtMip2 = vram.stats().hotUsedBytes
    let pxMip2 = renderSample()
    print(String(format: "  At Mip 2 (1024x1024): HotUsed=%.1f MB | Sampled=(%.1f, %.1f, %.1f) [Blue expected]",
                 Double(hotAtMip2) / 1_048_576.0, pxMip2.x, pxMip2.y, pxMip2.z))
    check(tex.residentMipLevel == 2 && pxMip2.z > 0.9 && pxMip2.x < 0.1, "Expected Blue Mip 2")

    verifyResidentLevels("Mip 2 initial load")

    // Step 2: Kick off async upgrade to Mip 0 (4096x4096) and immediately render with fallback!
    let upBeforeAsync = vram.stats().bytesUploaded
    try! vram.prefetchTextureMips([(tex, 0)])
    let pxDuringUpgrade = renderSample()
    print(String(format: "  During Async Mip 0 Upload (Zero-Stall Fallback): Sampled=(%.1f, %.1f, %.1f)",
                 pxDuringUpgrade.x, pxDuringUpgrade.y, pxDuringUpgrade.z))

    // Wait for async upgrade to complete (disallow fallback to join)
    try! vram.withResidentTextureMips([(tex, 0, false)]) { _, _ in }
    let hotAtMip0 = vram.stats().hotUsedBytes
    let pxMip0 = renderSample()
    print(String(format: "  At Mip 0 (4096x4096): HotUsed=%.1f MB | Sampled=(%.1f, %.1f, %.1f) [Red expected]",
                 Double(hotAtMip0) / 1_048_576.0, pxMip0.x, pxMip0.y, pxMip0.z))
    check(tex.residentMipLevel == 0 && pxMip0.x > 0.9 && pxMip0.z < 0.1, "Expected Red Mip 0")
    let asyncSent = vram.stats().bytesUploaded - upBeforeAsync
    print(String(format: "  Async upgrade Mip 2 -> 0 sent %.1f MB over PCIe (finer levels only: %.1f MB; full chain would be %.1f MB)",
                 Double(asyncSent) / 1_048_576.0, Double(expectedUpgradeBytes(from: 2, to: 0)) / 1_048_576.0,
                 Double(tex.mipLayouts.reduce(0) { $0 + $1.byteSize }) / 1_048_576.0))
    check(asyncSent == expectedUpgradeBytes(from: 2, to: 0), "Async upgrade should send only the new finer levels")
    verifyResidentLevels("After async upgrade to Mip 0")

    // Step 3: GPU-to-GPU demotion back to Mip 2 (0 PCIe traffic!)
    let pcieBefore = vram.stats().bytesUploaded + vram.stats().bytesDownloaded
    // Block here so the HotUsed check below sees the memory already freed
    try! vram.demoteTextureMips([(tex, 2)], waitUntilCompleted: true)
    let pcieAfter = vram.stats().bytesUploaded + vram.stats().bytesDownloaded
    let hotAfterDemote = vram.stats().hotUsedBytes
    let pxDemoted = renderSample()
    print(String(format: "  After GPU-to-GPU Demote to Mip 2: HotUsed=%.1f MB (freed %.1f MB) | PCIe delta=%llu bytes | Sampled=(%.1f, %.1f, %.1f)",
                 Double(hotAfterDemote) / 1_048_576.0,
                 Double(hotAtMip0 - hotAfterDemote) / 1_048_576.0,
                 pcieAfter - pcieBefore,
                 pxDemoted.x, pxDemoted.y, pxDemoted.z))
    check(pcieAfter == pcieBefore, "Demotion should cost 0 PCIe bytes!")
    check(tex.residentMipLevel == 2 && pxDemoted.z > 0.9, "Expected Blue Mip 2 after demotion")
    verifyResidentLevels("After demotion to Mip 2")

    // Step 4: Synchronous upgrade (fallback disallowed) also reuses the resident coarse levels
    let upBeforeSync = vram.stats().bytesUploaded
    try! vram.withResidentTextureMips([(tex, 0, false)]) { _, _ in }
    let syncSent = vram.stats().bytesUploaded - upBeforeSync
    print(String(format: "  Sync upgrade Mip 2 -> 0 sent %.1f MB over PCIe", Double(syncSent) / 1_048_576.0))
    check(tex.residentMipLevel == 0 && syncSent == expectedUpgradeBytes(from: 2, to: 0), "Sync upgrade should send only the new finer levels")
    verifyResidentLevels("After sync upgrade to Mip 0")
    print("  Part 1 PASSED!")
}
runBlockCompressedPart(.bc7_rgbaUnorm)
runBlockCompressedPart(.bc1_rgba)

// ------------------------------------------------------------
// Part 2: 16.0 GB Mipmapped World Flythrough (188 x 4K Mipmapped Textures)
// ------------------------------------------------------------
print("\n--- Part 2: 16.0 GB Mipmapped Open-World Flythrough (60 Frames @ 1440p) ---")
autoreleasepool {
    // VRAM16_TEX_SIZE=8192 with BC7 gives the same bytes per texture as 4K RGBA8 (4x the texels)
    let texSize = ProcessInfo.processInfo.environment["VRAM16_TEX_SIZE"].flatMap { Int($0) } ?? 4096
    let texW = texSize, texH = texSize
    let renderW = 2560, renderH = 1440
    let textureCount = 188 // 188 x ~85.35 MB = 15.67 GB
    let visiblePerFrame = 16
    let slideStep = 2
    let frameCount = 60
    // Streaming policy knobs (env): per-frame PCIe upload budget and render-before-uploads ordering
    let env = ProcessInfo.processInfo.environment
    let flyFormat: MTLPixelFormat = {
        switch env["VRAM16_FORMAT"]?.lowercased() {
        case "bc7": return .bc7_rgbaUnorm
        case "bc1": return .bc1_rgba
        default: return .rgba8Unorm
        }
    }()
    let budgetMB = env["VRAM16_BUDGET_MB"].flatMap { Int($0) } ?? 128
    let uploadBudget: Int? = budgetMB > 0 ? budgetMB * 1024 * 1024 : nil
    let renderFirst = (env["VRAM16_RENDER_FIRST"] ?? "1") != "0"
    let priorityOrder = (env["VRAM16_PRIORITY"] ?? "1") != "0"
    let lookahead = max(1, env["VRAM16_LOOKAHEAD"].flatMap { Int($0) } ?? 2)
    print("  Texture format: \(formatName(flyFormat)), \(texSize)x\(texSize) (mip 0/1/2 = \(texSize)/\(texSize / 2)/\(texSize / 4) px)")
    print("  Streaming policy: upload budget \(budgetMB > 0 ? "\(budgetMB) MB/frame" : "unlimited (512 MB window only)"), render \(renderFirst ? "before" : "after") uploads, \(priorityOrder ? "incoming-first, \(lookahead)-frame lookahead" : "current-first") priority")

    let config = VRAM16Config(
        requestedHotBudgetBytes: 3060 * 1024 * 1024,
        requestedLogicalBudgetBytes: 16 * 1024 * 1024 * 1024,
        heapSliceBytes: 512 * 1024 * 1024
    )
    let vram = try! VRAM16Manager(config: config)
    vram.textureUploadPath = demoUploadPath
    defer { vram.shutdown() }

    // VRAM16_RENDER_REPEAT=N makes each pixel sample the 16 textures N times (a GPU-heavier frame)
    let renderRepeat = max(1, ProcessInfo.processInfo.environment["VRAM16_RENDER_REPEAT"].flatMap { Int($0) } ?? 1)
    let flySource = renderRepeat == 1 ? mipShaderSource : mipShaderSource.replacingOccurrences(
        of: "    for (uint i = 0; i < 16; ++i) {\n        sum += textures[i].sample(s, uv);\n    }\n    return (sum / 16.0)",
        with: "    for (uint r = 0; r < \(renderRepeat)u; ++r) {\n        for (uint i = 0; i < 16; ++i) {\n            sum += textures[i].sample(s, uv + float2(0.0037 * r, 0.0091 * r));\n        }\n    }\n    return (sum / (16.0 * \(renderRepeat).0))")
    precondition(renderRepeat == 1 || flySource != mipShaderSource, "render-repeat patch did not apply")
    let lib = try! vram.device.makeLibrary(source: flySource, options: nil)
    let rpd = MTLRenderPipelineDescriptor()
    rpd.vertexFunction = lib.makeFunction(name: "fullscreen_vs")!
    rpd.fragmentFunction = lib.makeFunction(name: "scene_compose_16")!
    rpd.colorAttachments[0].pixelFormat = .rgba32Float
    let pipeline = try! vram.device.makeRenderPipelineState(descriptor: rpd)

    let tInit0 = CFAbsoluteTimeGetCurrent()
    var worldTextures: [VRAMTexture] = []
    worldTextures.reserveCapacity(textureCount)

    for i in 0..<textureCount {
        let tex = try! vram.allocateTexture(
            VRAMTextureDescriptor(
                width: texW, height: texH,
                pixelFormat: flyFormat, usage: .shaderRead,
                accessMode: .readOnly, priority: .normal,
                mipmapped: true, label: "WorldMip_\(i)"
            )
        )
        let c = makeColor(i)
        for lvl in 0..<tex.mipCount {
            fillSolidLevel(vram, tex, lvl, c.r, c.g, c.b, 255)
        }
        worldTextures.append(tex)
    }

    let hdrTarget = try! vram.allocateTexture(
        VRAMTextureDescriptor(
            width: renderW, height: renderH,
            pixelFormat: .rgba32Float, usage: [.renderTarget, .shaderRead],
            accessMode: .readWrite, priority: .sticky, label: "HDR_1440p"
        )
    )
    let geoBuffer = try! vram.allocate(
        size: 64 * 1024 * 1024, access: .readOnly, priority: .sticky, label: "WorldGeo"
    )
    try! vram.writeHostData(geoBuffer) { ptr in
        ptr.assumingMemoryBound(to: SIMD4<Float>.self)[0] = SIMD4<Float>(1, 1, 1, 1)
    }

    let initTime = CFAbsoluteTimeGetCurrent() - tInit0
    let logicalGB = Double(vram.stats().logicalAllocatedBytes) / 1_073_741_824.0

    // Pre-warm Mip 2 (1024x1024, ~5.35 MB) for ALL 188 textures! (~1.0 GB total in GDDR6)
    let tWarm0 = CFAbsoluteTimeGetCurrent()
    try! vram.prefetchTextureMips(worldTextures.map { ($0, 2) })
    try! vram.withResidentTextureMips(worldTextures.map { ($0, 2, false) }) { _, _ in }
    let warmTime = CFAbsoluteTimeGetCurrent() - tWarm0

    print(String(format: "  Initialized %.2f GB (%d full-mipmapped 4K textures) in %.2f s",
                 logicalGB, textureCount, initTime))
    print(String(format: "  Pre-warmed ALL %d textures at Mip 2 (1024x1024) into %.1f MB GDDR6 in %.2f s",
                 textureCount, Double(vram.stats().hotUsedBytes) / 1_048_576.0, warmTime))

    // Warm up render target + pipeline
    try! vram.withResidentTextureMips(
        [(hdrTarget, 0, false)] + worldTextures[0..<visiblePerFrame].map { ($0, 2, true) },
        buffers: [geoBuffer],
        mutableIDs: [hdrTarget.id]
    ) { bufs, texs in
        let cmd = vram.computeQueue.makeCommandBuffer()!
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = texs[0]
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        var u = SceneUniforms(uvOffset: .zero, exposure: 1.0, frameIndex: 0)
        let enc = cmd.makeRenderCommandEncoder(descriptor: pass)!
        enc.setRenderPipelineState(pipeline)
        enc.setVertexBuffer(bufs[0], offset: 0, index: 0)
        enc.setFragmentBytes(&u, length: MemoryLayout<SceneUniforms>.stride, index: 0)
        enc.setFragmentTextures(Array(texs.dropFirst()), range: 0..<visiblePerFrame)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    // Whole-frame wall time (streaming + demotion + render), plus a per-phase breakdown
    var frameTimesMs: [Double] = []
    frameTimesMs.reserveCapacity(frameCount)
    var prefetchMs = 0.0, demoteMs = 0.0, renderMs = 0.0
    // Inside the render scope: residency prep (CPU), GPU queue wait before the render starts, GPU execution
    var prepMs = 0.0, gpuQueueWaitMs = 0.0, gpuExecMs = 0.0
    var countMip0 = 0, countMip1 = 0, countMip2 = 0
    // What each render actually sampled (the fallback texture it was handed), not residency after the frame
    var boundMip = [0, 0, 0]

    // Camera: frame mode advances one step (2 textures) per frame. VRAM16_CAMERA=time moves it at a fixed
    // real-time speed instead (VRAM16_SPEED steps/s, default 60 = 2 textures per frame at 60 fps) and renders
    // as fast as the GPU allows, so faster frames do not mean a faster camera.
    let timeMode = env["VRAM16_CAMERA"]?.lowercased() == "time"
    let stepsPerSecond = env["VRAM16_SPEED"].flatMap { Double($0) } ?? 60
    // VRAM16_FPS caps the frame rate like vsync: each frame's work is timed, then the loop idles until the
    // next frame slot, leaving that GPU time to streaming (0 = uncapped)
    let fpsCap = env["VRAM16_FPS"].flatMap { Double($0) } ?? 0
    var missedSlots = 0
    print("  Frame cap: \(fpsCap > 0 ? String(format: "%.0f fps (frame times below are work only, excluding the idle wait)", fpsCap) : "none")")
    print("  Camera: \(timeMode ? String(format: "fixed speed, %.0f steps/s (%.0f textures/s)", stepsPerSecond, stepsPerSecond * Double(slideStep)) : "one step per frame")")
    var prevStepBase = 0
    var f = 0
    let tRun0 = CFAbsoluteTimeGetCurrent()
    while true {
        let step: Int
        if timeMode {
            step = min(frameCount - 1, Int((CFAbsoluteTimeGetCurrent() - tRun0) * stepsPerSecond))
        } else {
            if f >= frameCount { break }
            step = f
        }
        let tFrame0 = CFAbsoluteTimeGetCurrent()
        let base = step * slideStep
        let visible = Array(worldTextures[base..<(base + visiblePerFrame)])

        // Distance-based LOD policy:
        //   0..<4  (Hero near): target Mip 0 (4K)
        //   4..<10 (Mid):       target Mip 1 (2K)
        //  10..<16 (Far):       target Mip 2 (1K)
        var reqs: [(texture: VRAMTexture, targetMip: Int, allowLowerMipFallback: Bool)] = [(hdrTarget, 0, false)]
        var prefetchReqs: [(texture: VRAMTexture, targetMip: Int)] = []

        // Priority order matters under a budget. An upload queued now lands about one frame later,
        // so look `lookahead` frames ahead, farthest first. Nearer frames' needs were queued on earlier
        // frames (already-pending textures are skipped for free); serving them first would spend the
        // budget catching up on uploads that land too late. This frame's set goes last.
        if priorityOrder {
            for d in stride(from: lookahead, through: 1, by: -1) where step + d < frameCount {
                let aheadBase = min((step + d) * slideStep, worldTextures.count - visiblePerFrame)
                // Mids before heroes: a texture at mip 1 later upgrades to mip 0 for 64 MB instead of 80 MB,
                // so filling mids first is what keeps a tight budget from starving into all-mip-2.
                for slot in Array(4..<10) + Array(0..<4) {
                    prefetchReqs.append((worldTextures[aheadBase + slot], slot < 4 ? 0 : 1))
                }
            }
        }
        for (slot, tex) in visible.enumerated() {
            let desiredMip = (slot < 4) ? 0 : (slot < 10 ? 1 : 2)
            reqs.append((tex, desiredMip, true))
            if desiredMip < 2 {
                prefetchReqs.append((tex, desiredMip))
            }
        }
        // Original order: lookahead for next frame's incoming hero/mid textures last
        if step + 1 < frameCount && !priorityOrder {
            let nextBase = (step + 1) * slideStep
            for slot in 0..<6 {
                let targetMip = slot < 4 ? 0 : 1
                prefetchReqs.append((worldTextures[nextBase + slot], targetMip))
            }
        }
        // Upgrades are bound to the textures being rendered, so this frame's work goes first
        func queuePrefetch() {
            let tPre0 = CFAbsoluteTimeGetCurrent()
            if !prefetchReqs.isEmpty {
                try! vram.prefetchTextureMips(prefetchReqs, maxBatchBytes: uploadBudget)
            }
            prefetchMs += (CFAbsoluteTimeGetCurrent() - tPre0) * 1000.0
        }

        // Demote textures that moved into mid/far/exited zones (GPU-to-GPU, 0 PCIe!)
        var demoteReqs: [(VRAMTexture, Int)] = []
        for (slot, tex) in visible.enumerated() where slot >= 4 {
            let maxMip = (slot < 10) ? 1 : 2
            if let cur = tex.residentMipLevel, cur < maxMip {
                demoteReqs.append((tex, maxMip))
            }
        }
        if base > prevStepBase {
            for idx in prevStepBase..<base {
                demoteReqs.append((worldTextures[idx], 2))
            }
        }
        prevStepBase = base
        func queueDemote() {
            let tDem0 = CFAbsoluteTimeGetCurrent()
            if !demoteReqs.isEmpty {
                // Async: never blocks the frame; fine copies stay renderable until the swap lands
                try! vram.demoteTextureMips(demoteReqs)
            }
            demoteMs += (CFAbsoluteTimeGetCurrent() - tDem0) * 1000.0
        }
        if !renderFirst { queuePrefetch(); queueDemote() }

        var u = SceneUniforms(
            uvOffset: SIMD2<Float>(Float(f) * 0.01, Float(f) * 0.005),
            exposure: 1.0,
            frameIndex: UInt32(f)
        )

        let tRender0 = CFAbsoluteTimeGetCurrent()
        try! vram.withResidentTextureMips(
            reqs,
            buffers: [geoBuffer],
            mutableIDs: [hdrTarget.id]
        ) { bufs, texs in
            prepMs += (CFAbsoluteTimeGetCurrent() - tRender0) * 1000.0
            let cmd = vram.computeQueue.makeCommandBuffer()!
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = texs[0]
            pass.colorAttachments[0].loadAction = .dontCare
            pass.colorAttachments[0].storeAction = .store
            let enc = cmd.makeRenderCommandEncoder(descriptor: pass)!
            enc.setRenderPipelineState(pipeline)
            enc.setVertexBuffer(bufs[0], offset: 0, index: 0)
            enc.setFragmentBytes(&u, length: MemoryLayout<SceneUniforms>.stride, index: 0)
            enc.setFragmentTextures(Array(texs.dropFirst()), range: 0..<visiblePerFrame)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
            for (i, tex) in visible.enumerated() {
                boundMip[min(2, tex.mipCount - texs[i + 1].mipmapLevelCount)] += 1
            }
            let tCommit = CACurrentMediaTime()
            cmd.commit()
            // Render-first: queue streaming after the render so it does not wait behind this
            // frame's uploads. The textures stay pinned until the render completes below.
            if renderFirst { queuePrefetch(); queueDemote() }
            cmd.waitUntilCompleted()
            gpuQueueWaitMs += max(0, cmd.gpuStartTime - tCommit) * 1000.0
            gpuExecMs += (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
            if cmd.status != .completed {
                fatalError("Frame \(f) failed: \(String(describing: cmd.error))")
            }
        }
        let tEnd = CFAbsoluteTimeGetCurrent()
        renderMs += (tEnd - tRender0) * 1000.0
        frameTimesMs.append((tEnd - tFrame0) * 1000.0)

        if env["VRAM16_DEBUG"] != nil && f < 12 {
            let st = visible.map { t -> String in "\(t.residentMipLevel.map(String.init) ?? "-")" }
            print("    f\(f) base \(base): " + st.joined(separator: " ") + String(format: " | up %.0f MB", Double(vram.stats().bytesUploaded) / 1_048_576.0))
        }
        for tex in visible {
            switch tex.residentMipLevel ?? 2 {
            case 0: countMip0 += 1
            case 1: countMip1 += 1
            default: countMip2 += 1
            }
        }
        f += 1
        if timeMode && step == frameCount - 1 { break }
        if fpsCap > 0 {
            let slot = 1.0 / fpsCap
            let next = tRun0 + Double(f) * slot
            let now = CFAbsoluteTimeGetCurrent()
            if now < next { usleep(UInt32((next - now) * 1e6)) } else { missedSlots += 1 }
        }
    }
    let elapsed = CFAbsoluteTimeGetCurrent() - tRun0

    var px = SIMD4<Float>(0, 0, 0, 0)
    try! vram.readHostTexture(hdrTarget) { ptr, bpr in
        px = ptr.advanced(by: (renderH / 2) * bpr).assumingMemoryBound(to: SIMD4<Float>.self)[renderW / 2]
    }
    let lastBase = (frameCount - 1) * slideStep
    var er: Float = 0, eg: Float = 0, eb: Float = 0
    for idx in lastBase..<(lastBase + visiblePerFrame) {
        let c = makeColor(idx)
        let d = decodedColor(flyFormat, c.r, c.g, c.b, 255)
        er += d.x
        eg += d.y
        eb += d.z
    }
    let exp = SIMD3<Float>(er / Float(visiblePerFrame), eg / Float(visiblePerFrame), eb / Float(visiblePerFrame))

    let sorted = frameTimesMs.sorted()
    let avgMs = frameTimesMs.reduce(0, +) / Double(frameTimesMs.count)
    // 60 samples are too few for a meaningful P99, so report median and max instead.
    let medianMs = sorted[sorted.count / 2]
    let maxMs = sorted[sorted.count - 1]
    let n = Double(frameTimesMs.count)
    print(String(format: "  %d Frames Elapsed: %.2f s | Avg Frame (whole frame): %.2f ms (%.1f FPS) | Median: %.2f ms | Max: %.2f ms",
                 frameTimesMs.count, elapsed, avgMs, 1000.0 / avgMs, medianMs, maxMs))
    print(String(format: "  Per-frame breakdown: prefetch %.2f ms | demote %.2f ms | render scope %.2f ms",
                 prefetchMs / n, demoteMs / n, renderMs / n))
    print(String(format: "  Render scope detail: residency prep %.2f ms | GPU queue wait %.2f ms | GPU execution %.2f ms",
                 prepMs / n, gpuQueueWaitMs / n, gpuExecMs / n))
    if fpsCap > 0 { print("  Frames whose work overran their \(Int(fpsCap)) fps slot: \(missedSlots) of \(frameTimesMs.count)") }
    let binds = boundMip.reduce(0, +)
    print("  Bound by render (\(binds) binds): Mip0(4K)=\(boundMip[0]), Mip1(2K)=\(boundMip[1]), Mip2(1K)=\(boundMip[2])"
          + String(format: " (%.1f%% / %.1f%% / %.1f%%)", 100.0 * Double(boundMip[0]) / Double(binds),
                   100.0 * Double(boundMip[1]) / Double(binds), 100.0 * Double(boundMip[2]) / Double(binds)))
    print("  Resident after each frame:   Mip0(4K)=\(countMip0), Mip1(2K)=\(countMip1), Mip2(1K)=\(countMip2)")
    print(String(format: "  Rendered Pixel: (%.4f, %.4f, %.4f) | Expected: (%.4f, %.4f, %.4f)",
                 px.x, px.y, px.z, exp.x, exp.y, exp.z))
    print(vram.stats())
    check(abs(px.x - exp.x) < 0.01 && abs(px.y - exp.y) < 0.01 && abs(px.z - exp.z) < 0.01, "Pixel mismatch!")
}

print("\n============================================================")
print("PHASE 3B MIPMAP STREAMING COMPLETE")
print("============================================================")
