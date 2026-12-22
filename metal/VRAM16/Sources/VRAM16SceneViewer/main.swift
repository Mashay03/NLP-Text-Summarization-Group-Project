import Foundation
import Metal
import simd
import QuartzCore
import ImageIO
import CoreGraphics
import UniformTypeIdentifiers
import VRAM16

// VRAM16 scene viewer: streams a real glTF scene's textures through VRAM16 while a scripted camera moves
// through it at 60 fps. Mip needs come from sampler feedback: on 1 in 16 pixels the fragment shader works
// out the mip level each material's textures need (from screen-space UV derivatives) and records the
// minimum and a pixel count. The same feedback gives the quality metric: the share of sampled pixels
// whose resident mip is at least as sharp as needed.
//
// Usage: vram16-scene-viewer <scene.gltf|.glb>
// Env:   VRAM16_HOT_MB (hot tier, default 3060)   VRAM16_BUDGET_MB (per-frame upload budget, default 128)
//        VRAM16_FPS (default 60)   VRAM16_POLICY = feedback (default) | base (no streaming) | full (all mip 0)
//        VRAM16_POOL_PCT (streaming pool as % of the hot tier, default 75)   VRAM16_SMOOTH=1 (1 s need smoothing)
//        VRAM16_SHOTS=<dir> (save PNGs during the run)   VRAM16_TINT=1 (tint pixels sharper-needed-than-resident red)

setvbuf(stdout, nil, _IOLBF, 0)
let env = ProcessInfo.processInfo.environment
let args = CommandLine.arguments
guard args.count > 1 else {
    print("usage: vram16-scene-viewer <scene.gltf|scene.glb>")
    exit(2)
}
let sceneURL = URL(fileURLWithPath: args[1])
let hotMB = env["VRAM16_HOT_MB"].flatMap { Int($0) } ?? 3060
let budgetMB = env["VRAM16_BUDGET_MB"].flatMap { Int($0) } ?? 128
let fps = env["VRAM16_FPS"].flatMap { Double($0) } ?? 60
let policy = env["VRAM16_POLICY"]?.lowercased() ?? "feedback"
let shotsDir = env["VRAM16_SHOTS"].map { URL(fileURLWithPath: $0) }
let tint = env["VRAM16_TINT"] == "1"
let renderW = 2560, renderH = 1440

func check(_ cond: @autoclosure () -> Bool, _ msg: String) { if !cond() { fatalError("CHECK FAILED: \(msg)") } }

// ---------------------------------------------------------------- Load the scene
let tLoad0 = CFAbsoluteTimeGetCurrent()
let scene = try! loadGLTF(sceneURL)
let ext = scene.boundsMax - scene.boundsMin
print(String(format: "Scene: %@ | %d draws, %d triangles, %d materials, %d textures | bounds %.1f x %.1f x %.1f",
             sceneURL.lastPathComponent, scene.draws.count, scene.indices.count / 3, scene.materials.count,
             scene.textureImage.count, ext.x, ext.y, ext.z))

let vram = try! VRAM16Manager(config: VRAM16Config(
    requestedHotBudgetBytes: hotMB * 1024 * 1024,
    requestedLogicalBudgetBytes: 16 * 1024 * 1024 * 1024,
    heapSliceBytes: min(512, max(64, hotMB / 4)) * 1024 * 1024))
let dev = vram.device

// Which textures are colour (sRGB) and which are data
var textureIsColor = [Bool](repeating: false, count: scene.textureImage.count)
for m in scene.materials { if let t = m.baseColorTexture { textureIsColor[t] = true } }

// Decode every texture, build its mip chain on the CPU and write it to VRAM16's cold tier
var vtex: [VRAMTexture] = []
var baseMip: [Int] = []
var decodedCache: [Int: (VRAMTexture, Int)] = [:] // image index -> texture (images shared by several textures)
for (ti, img) in scene.textureImage.enumerated() {
    let key = img * 2 + (textureIsColor[ti] ? 1 : 0)
    if let cached = decodedCache[key] { vtex.append(cached.0); baseMip.append(cached.1); continue }
    guard let dec = decodeImageRGBA8(scene.images[img]) else { fatalError("could not decode image \(img)") }
    let chain = buildMipChain(dec.pixels, width: dec.width, height: dec.height)
    let t = try! vram.allocateTexture(VRAMTextureDescriptor(
        width: dec.width, height: dec.height,
        pixelFormat: textureIsColor[ti] ? .rgba8Unorm_srgb : .rgba8Unorm,
        usage: .shaderRead, accessMode: .readOnly, priority: .normal, mipmapped: true, label: "tex\(ti)"))
    check(t.mipCount == chain.count, "mip count mismatch for texture \(ti)")
    for (lvl, level) in chain.enumerated() {
        try! vram.writeHostTextureMip(t, mipLevel: lvl) { dst, bpr, _, rows in
            level.pixels.withUnsafeBytes { src in
                for y in 0..<rows { memcpy(dst + y * bpr, src.baseAddress! + y * level.width * 4, level.width * 4) }
            }
        }
    }
    // Always-resident base: the first level no larger than 256 px
    let base = chain.firstIndex { max($0.width, $0.height) <= 256 } ?? (chain.count - 1)
    decodedCache[key] = (t, base)
    vtex.append(t)
    baseMip.append(base)
}
let uniqueTextures = Array(Set(vtex.map(\.id))).count
let logicalMB = Double(vram.stats().logicalAllocatedBytes) / 1_048_576
print(String(format: "Textures: %d unique, %.1f MB of mip chains in VRAM16 (hot tier %d MB); loaded in %.1f s",
             uniqueTextures, logicalMB, hotMB, CFAbsoluteTimeGetCurrent() - tLoad0))

// Geometry: plain private buffers outside VRAM16 (small next to the textures)
func privateBuffer<T>(_ array: [T]) -> MTLBuffer {
    let bytes = array.count * MemoryLayout<T>.stride
    let staging = array.withUnsafeBytes { dev.makeBuffer(bytes: $0.baseAddress!, length: bytes, options: .storageModeShared)! }
    let buf = dev.makeBuffer(length: bytes, options: .storageModePrivate)!
    let cmd = vram.transferQueue.makeCommandBuffer()!; let b = cmd.makeBlitCommandEncoder()!
    b.copy(from: staging, sourceOffset: 0, to: buf, destinationOffset: 0, size: bytes); b.endEncoding()
    cmd.commit(); cmd.waitUntilCompleted()
    return buf
}
let vertexBuffer = privateBuffer(scene.vertices)
let indexBuffer = privateBuffer(scene.indices)

// Fallback textures for materials without a map
func solidTexture(_ rgba: [UInt8], srgb: Bool) -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: srgb ? .rgba8Unorm_srgb : .rgba8Unorm, width: 1, height: 1, mipmapped: false)
    d.usage = .shaderRead; d.storageMode = .managed
    let t = dev.makeTexture(descriptor: d)!
    t.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: rgba, bytesPerRow: 4)
    return t
}
let whiteTex = solidTexture([255, 255, 255, 255], srgb: true)
let flatNormalTex = solidTexture([128, 128, 255, 255], srgb: false)
let defaultMRTex = solidTexture([0, 255, 0, 255], srgb: false) // roughness 1, metallic 0

// ---------------------------------------------------------------- Pipelines
let shaderSource = """
#include <metal_stdlib>
using namespace metal;
struct V { packed_float3 p; packed_float3 n; packed_float4 t; packed_float2 uv; };
struct VO { float4 pos [[position]]; float3 n; float4 t; float2 uv; };
vertex VO vs(uint vid [[vertex_id]], const device V* v [[buffer(0)]], constant float4x4& vp [[buffer(1)]]) {
    VO o;
    o.pos = vp * float4(float3(v[vid].p), 1.0);
    o.n = float3(v[vid].n); o.t = float4(v[vid].t); o.uv = float2(v[vid].uv);
    return o;
}
struct Mat {
    float4 baseColorFactor;
    float2 size0; float2 size1; float2 size2;  // full-resolution sizes of base, normal, metallic-roughness
    float alphaCutoff; uint flags;              // flags: 1 = alpha mask, 2 = tint, 4/8/16 = has base/normal/mr map
    uint index; uint boundMip0;                 // material index; mip the bound base-colour texture starts at
};
struct FB { atomic_uint lod0; atomic_uint lod1; atomic_uint lod2; atomic_uint pixels; };
// Mip level anisotropic (8x) trilinear sampling needs, from the UV derivatives
static float neededLod(float2 dx, float2 dy, float2 size) {
    float a = length(dx * size), b = length(dy * size);
    float major = max(a, b), minor = min(a, b);
    return max(0.0f, log2(max(max(major / 8.0f, minor), 1e-8f)));
}
static uint enc(float lod) { return uint(clamp(lod, 0.0f, 15.9f) * 16.0f); }
fragment float4 fs(VO in [[stage_in]], bool front [[front_facing]], constant Mat& m [[buffer(0)]], device FB* fb [[buffer(1)]],
                   texture2d<float> base [[texture(0)]], texture2d<float> nrmMap [[texture(1)]], texture2d<float> mrMap [[texture(2)]]) {
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));
    float2 dx = dfdx(in.uv), dy = dfdy(in.uv);
    float4 bc = base.sample(s, in.uv) * m.baseColorFactor;
    uint2 px = uint2(in.pos.xy);
    float lod0 = neededLod(dx, dy, m.size0);
    if ((px.x & 3u) == 0 && (px.y & 3u) == 0) {
        device FB& f = fb[m.index];
        if (m.flags & 4u)  atomic_fetch_min_explicit(&f.lod0, enc(lod0), memory_order_relaxed);
        if (m.flags & 8u)  atomic_fetch_min_explicit(&f.lod1, enc(neededLod(dx, dy, m.size1)), memory_order_relaxed);
        if (m.flags & 16u) atomic_fetch_min_explicit(&f.lod2, enc(neededLod(dx, dy, m.size2)), memory_order_relaxed);
        atomic_fetch_add_explicit(&f.pixels, 1u, memory_order_relaxed);
    }
    if ((m.flags & 1u) && bc.a < m.alphaCutoff) discard_fragment();
    float3 N = normalize(in.n) * (front ? 1.0f : -1.0f);
    float3 T = normalize(in.t.xyz - N * dot(N, in.t.xyz));
    float3 B = cross(N, T) * in.t.w;
    float3 tn = nrmMap.sample(s, in.uv).xyz * 2.0f - 1.0f;
    N = normalize(T * tn.x + B * tn.y + N * tn.z);
    float rough = clamp(mrMap.sample(s, in.uv).g, 0.05f, 1.0f);
    float3 L = normalize(float3(0.3f, 1.0f, 0.4f));
    float diff = max(dot(N, L), 0.0f);
    float spec = pow(max(dot(N, normalize(L + float3(0, 0.3, 1))), 0.0f), mix(64.0f, 4.0f, rough)) * (1.0f - rough) * 0.3f;
    float3 c = bc.rgb * (0.30f + 0.70f * diff) + spec;
    if ((m.flags & 2u) && (m.flags & 4u) && float(m.boundMip0) > floor(lod0)) c = mix(c, float3(1, 0, 0), 0.65f);
    return float4(c, 1.0f);
}
"""
let lib = try! dev.makeLibrary(source: shaderSource, options: nil)
let rpd = MTLRenderPipelineDescriptor()
rpd.vertexFunction = lib.makeFunction(name: "vs")
rpd.fragmentFunction = lib.makeFunction(name: "fs")
rpd.colorAttachments[0].pixelFormat = .rgba8Unorm_srgb
rpd.depthAttachmentPixelFormat = .depth32Float
let pipeline = try! dev.makeRenderPipelineState(descriptor: rpd)
let depthState: MTLDepthStencilState = {
    let d = MTLDepthStencilDescriptor(); d.depthCompareFunction = .less; d.isDepthWriteEnabled = true
    return dev.makeDepthStencilState(descriptor: d)!
}()
func target(_ fmt: MTLPixelFormat, _ usage: MTLTextureUsage) -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: renderW, height: renderH, mipmapped: false)
    d.storageMode = .private; d.usage = usage
    return dev.makeTexture(descriptor: d)!
}
let colorRT = target(.rgba8Unorm_srgb, [.renderTarget, .shaderRead])
let depthRT = target(.depth32Float, .renderTarget)
let feedback = dev.makeBuffer(length: scene.materials.count * 16, options: .storageModeShared)!
func resetFeedback() {
    let p = feedback.contents().assumingMemoryBound(to: UInt32.self)
    for m in 0..<scene.materials.count { p[m * 4] = .max; p[m * 4 + 1] = .max; p[m * 4 + 2] = .max; p[m * 4 + 3] = 0 }
}
resetFeedback()

struct MatGPU {
    var baseColorFactor: SIMD4<Float>
    var size0: SIMD2<Float>, size1: SIMD2<Float>, size2: SIMD2<Float>
    var alphaCutoff: Float, flags: UInt32, index: UInt32, boundMip0: UInt32
}

// ---------------------------------------------------------------- Camera script (from the scene bounds)
let longIsX = ext.x >= ext.z
let eyeY = scene.boundsMin.y + min(1.7, ext.y * 0.25)
func along(_ f: Float) -> SIMD3<Float> {
    let c = (scene.boundsMin + scene.boundsMax) * 0.5
    return longIsX ? SIMD3(scene.boundsMin.x + ext.x * f, eyeY, c.z) : SIMD3(c.x, eyeY, scene.boundsMin.z + ext.z * f)
}
let forwardYaw: Float = longIsX ? 0 : .pi / 2 // yaw 0 looks along +long
struct Segment { let name: String; let start: Double; let end: Double }
let segments = [Segment(name: "walk", start: 0, end: 3), Segment(name: "180° turn", start: 3, end: 3.6),
                Segment(name: "walk + look around", start: 3.6, end: 6), Segment(name: "teleport + hold", start: 6, end: 8),
                Segment(name: "fast fly-through", start: 8, end: 11), Segment(name: "look up", start: 11, end: 12)]
let duration = 12.0
func smooth(_ x: Float) -> Float { let t = min(max(x, 0), 1); return t * t * (3 - 2 * t) }
func camera(_ t: Double) -> (eye: SIMD3<Float>, yaw: Float, pitch: Float) {
    let tf = Float(t)
    switch t {
    case ..<3: return (along(0.15 + 0.30 * tf / 3), forwardYaw, -0.05)
    case ..<3.6: return (along(0.45), forwardYaw + .pi * smooth((tf - 3) / 0.6), -0.05)
    case ..<6: let u = (tf - 3.6) / 2.4
        return (along(0.45 - 0.15 * u), forwardYaw + .pi + 0.9 * sin(u * 2 * .pi), 0.0)
    case ..<8: var e = along(0.9); e.y = scene.boundsMin.y + ext.y * 0.55
        return (e, forwardYaw + .pi + 0.3 * sin((tf - 6) * 1.2), -0.25)
    case ..<11: return (along(0.9 - 0.8 * smooth((tf - 8) / 3)), forwardYaw + .pi, -0.05)
    default: return (along(0.1), forwardYaw + .pi, 0.9 * smooth((tf - 11) / 0.6))
    }
}
func lookMatrix(_ eye: SIMD3<Float>, _ yaw: Float, _ pitch: Float) -> simd_float4x4 {
    let dir: SIMD3<Float> = longIsX
        ? SIMD3(cos(yaw) * cos(pitch), sin(pitch), sin(yaw) * cos(pitch))
        : SIMD3(cos(yaw) * cos(pitch), sin(pitch), sin(yaw) * cos(pitch))
    let f = simd_normalize(dir), r = simd_normalize(simd_cross(f, SIMD3(0, 1, 0))), u = simd_cross(r, f)
    return simd_float4x4(rows: [SIMD4(r, -simd_dot(r, eye)), SIMD4(u, -simd_dot(u, eye)),
                                SIMD4(-f, simd_dot(f, eye)), SIMD4(0, 0, 0, 1)])
}
let fovY: Float = 60 * .pi / 180
let near: Float = 0.05, far = simd_length(ext) * 2
let proj: simd_float4x4 = {
    let ys = 1 / tan(fovY / 2), xs = ys / (Float(renderW) / Float(renderH))
    return simd_float4x4(rows: [SIMD4(xs, 0, 0, 0), SIMD4(0, ys, 0, 0),
                                SIMD4(0, 0, far / (near - far), far * near / (near - far)), SIMD4(0, 0, -1, 0)])
}()
func visible(_ d: GLTFScene.Draw, _ vp: simd_float4x4) -> Bool {
    // Conservative AABB-vs-frustum test on the 8 corners in clip space
    var outside = [Int](repeating: 0, count: 6)
    for i in 0..<8 {
        let c = SIMD3<Float>(i & 1 == 0 ? d.boundsMin.x : d.boundsMax.x, i & 2 == 0 ? d.boundsMin.y : d.boundsMax.y,
                             i & 4 == 0 ? d.boundsMin.z : d.boundsMax.z)
        let p = vp * SIMD4(c, 1)
        if p.x < -p.w { outside[0] += 1 }; if p.x > p.w { outside[1] += 1 }
        if p.y < -p.w { outside[2] += 1 }; if p.y > p.w { outside[3] += 1 }
        if p.z < 0 { outside[4] += 1 }; if p.z > p.w { outside[5] += 1 }
    }
    return !outside.contains(8)
}

// ---------------------------------------------------------------- Streaming state
let texCount = vtex.count
var wanted = baseMip                                  // finest mip we currently want per texture
var lastSeen = [Double](repeating: -100, count: texCount)
var lastPixels = [Int](repeating: 0, count: texCount)
// Temporal smoothing: the sharpest level needed in the last second (single-frame flicker in the measured
// minimum, from slivers at grazing angles, would otherwise demote and re-upload textures over and over)
var bestNeed = baseMip
var smoothPixels = [Double](repeating: 0, count: texCount)
var bestNeedTime = [Double](repeating: -100, count: texCount)

let tWarm0 = CFAbsoluteTimeGetCurrent()
let warmTargets: [(texture: VRAMTexture, targetMip: Int)]
switch policy {
case "full": warmTargets = vtex.map { ($0, 0) }
default: warmTargets = zip(vtex, baseMip).map { ($0, $1) }
}
try! vram.withResidentTextureMips(warmTargets.map { ($0.texture, $0.targetMip, false) }) { _, _ in }
print(String(format: "Pre-warm (%@): %.1f MB resident in %.2f s",
             policy == "full" ? "every texture at mip 0" : "every texture at its <=256 px base mip",
             Double(vram.stats().hotUsedBytes) / 1_048_576, CFAbsoluteTimeGetCurrent() - tWarm0))

// ---------------------------------------------------------------- Per-frame stats
struct FrameStat {
    var t: Double; var workMs: Double; var gpuMs: Double; var queueWaitMs: Double
    var sampledPixels: Int; var sharpBase: Int; var sharpAll: Int; var allSamples: Int; var deficitSum: Int
    var uploadedBytes: UInt64; var shot: Bool
}
var stats: [FrameStat] = []
var shotsTaken = Set<Int>()
let shotTimes = [1.5, 3.4, 6.02, 6.3, 7.5, 9.5, 11.8]
if let dir = shotsDir { try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true) }

func saveShot(_ name: String) {
    guard let dir = shotsDir else { return }
    let bpr = renderW * 4
    let buf = dev.makeBuffer(length: bpr * renderH, options: .storageModeShared)!
    let cmd = vram.transferQueue.makeCommandBuffer()!; let b = cmd.makeBlitCommandEncoder()!
    b.copy(from: colorRT, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
           sourceSize: MTLSize(width: renderW, height: renderH, depth: 1), to: buf, destinationOffset: 0,
           destinationBytesPerRow: bpr, destinationBytesPerImage: bpr * renderH)
    b.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
    // PNG encoding takes ~1 s at 1440p: do it off the frame loop so streaming keeps running
    let url = dir.appendingPathComponent(name)
    shotGroup.enter()
    shotQueue.async {
        let ctx = CGContext(data: buf.contents(), width: renderW, height: renderH, bitsPerComponent: 8, bytesPerRow: bpr,
                            space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        let dst = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(dst, ctx.makeImage()!, nil)
        CGImageDestinationFinalize(dst)
        shotGroup.leave()
    }
}
let shotQueue = DispatchQueue(label: "shots", qos: .utility)
let shotGroup = DispatchGroup()

// ---------------------------------------------------------------- Frame loop
let budgetBytes: Int? = budgetMB > 0 ? budgetMB * 1024 * 1024 : nil
// Streaming pool (VRAM16_POOL_PCT of the hot tier, default 75%); the rest is headroom for binding and for
// upgrades in flight, which hold the old and new copy at once
let poolPct = env["VRAM16_POOL_PCT"].flatMap { Int($0) } ?? 75
let poolBytes = hotMB * 1024 * 1024 * poolPct / 100
// VRAM16_SMOOTH=1: want the sharpest level needed in the last second. Halves uploads on Intel Sponza, but
// the larger wanted set makes the pool budget coarsen more, so quality is lower and less consistent.
let smoothing = env["VRAM16_SMOOTH"] == "1"
print("Policy: \(policy)\(smoothing ? " + 1 s need smoothing" : "") | pool \(poolPct)% of hot tier | upload budget \(budgetMB) MB/frame | \(Int(fps)) fps cap | \(renderW)x\(renderH)")
var frame = 0
var missed = 0
let tRun0 = CFAbsoluteTimeGetCurrent()
while true {
    let tFrame0 = CFAbsoluteTimeGetCurrent()
    let t = tFrame0 - tRun0
    if t >= duration { break }
    let cam = camera(t)
    let vp = proj * lookMatrix(cam.eye, cam.yaw, cam.pitch)
    let draws = scene.draws.filter { visible($0, vp) }

    // Bind every texture a visible draw uses (resident at whatever mip it has; base at least)
    var bindOrder: [Int] = []
    var bindSlot = [Int: Int]()
    for d in draws {
        let m = scene.materials[d.material]
        for t in [m.baseColorTexture, m.normalTexture, m.metallicRoughnessTexture].compactMap({ $0 }) where bindSlot[t] == nil {
            bindSlot[t] = bindOrder.count; bindOrder.append(t)
        }
    }
    let up0 = vram.stats().bytesUploaded
    var boundMip = [Int](repeating: 0, count: texCount)
    var gpuMs = 0.0, waitMs = 0.0
    try! vram.withResidentTextureMips(bindOrder.map { (vtex[$0], baseMip[$0], true) }) { _, texs in
        for (i, t) in bindOrder.enumerated() { boundMip[t] = vtex[t].mipCount - texs[i].mipmapLevelCount }
        let cmd = vram.computeQueue.makeCommandBuffer()!
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = colorRT
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0.55, green: 0.65, blue: 0.8, alpha: 1)
        pass.colorAttachments[0].storeAction = .store
        pass.depthAttachment.texture = depthRT
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth = 1
        pass.depthAttachment.storeAction = .dontCare
        let enc = cmd.makeRenderCommandEncoder(descriptor: pass)!
        enc.setRenderPipelineState(pipeline)
        enc.setDepthStencilState(depthState)
        enc.setFrontFacing(.counterClockwise)
        enc.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
        var vpm = vp
        enc.setVertexBytes(&vpm, length: MemoryLayout<simd_float4x4>.stride, index: 1)
        enc.setFragmentBuffer(feedback, offset: 0, index: 1)
        for d in draws.sorted(by: { scene.materials[$0.material].alphaMask == scene.materials[$1.material].alphaMask ? false : !scene.materials[$0.material].alphaMask }) {
            let m = scene.materials[d.material]
            func tex(_ t: Int?, _ fallback: MTLTexture) -> MTLTexture { t.map { texs[bindSlot[$0]!] } ?? fallback }
            func size(_ t: Int?) -> SIMD2<Float> { t.map { SIMD2(Float(vtex[$0].width), Float(vtex[$0].height)) } ?? SIMD2(1, 1) }
            var flags: UInt32 = (m.alphaMask ? 1 : 0) | (tint ? 2 : 0)
            if m.baseColorTexture != nil { flags |= 4 }; if m.normalTexture != nil { flags |= 8 }; if m.metallicRoughnessTexture != nil { flags |= 16 }
            var g = MatGPU(baseColorFactor: m.baseColorFactor, size0: size(m.baseColorTexture), size1: size(m.normalTexture),
                           size2: size(m.metallicRoughnessTexture), alphaCutoff: m.alphaCutoff, flags: flags,
                           index: UInt32(d.material), boundMip0: UInt32(m.baseColorTexture.map { boundMip[$0] } ?? 0))
            enc.setCullMode(m.doubleSided ? .none : .back)
            enc.setFragmentBytes(&g, length: MemoryLayout<MatGPU>.stride, index: 0)
            enc.setFragmentTexture(tex(m.baseColorTexture, whiteTex), index: 0)
            enc.setFragmentTexture(tex(m.normalTexture, flatNormalTex), index: 1)
            enc.setFragmentTexture(tex(m.metallicRoughnessTexture, defaultMRTex), index: 2)
            enc.drawIndexedPrimitives(type: .triangle, indexCount: d.indexCount, indexType: .uint32,
                                      indexBuffer: indexBuffer, indexBufferOffset: d.firstIndex * 4)
        }
        enc.endEncoding()
        let tCommit = CACurrentMediaTime()
        cmd.commit()

        // Streaming, queued after the render: sharpen textures one level at a time, biggest coverage first
        if policy == "feedback" {
            var reqs: [(texture: VRAMTexture, targetMip: Int, score: Int)] = []
            for ti in 0..<texCount where t - lastSeen[ti] <= 1.0 {
                // An evicted (cold) texture comes back at its base mip first, then sharpens like the rest
                let r = vtex[ti].residentMipLevel ?? (baseMip[ti] + 1)
                guard r > wanted[ti] else { continue }
                reqs.append((vtex[ti], max(wanted[ti], r - 1), lastPixels[ti] * (r - wanted[ti])))
            }
            reqs.sort { $0.score > $1.score }
            // Leave the last quarter of the hot tier free for binding (upgrades in flight hold old + new copies)
            let headroom = poolBytes - vram.stats().hotUsedBytes
            let batch = min(budgetBytes ?? Int.max, headroom)
            if !reqs.isEmpty && batch > 0 { try! vram.prefetchTextureMips(reqs.map { ($0.texture, $0.targetMip) }, maxBatchBytes: batch) }
        }
        cmd.waitUntilCompleted()
        check(cmd.status == .completed, "frame \(frame) failed: \(String(describing: cmd.error))")
        waitMs = max(0, cmd.gpuStartTime - tCommit) * 1000
        gpuMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000
    }

    // Read this frame's feedback: what each texture needs, and how sharp the frame really was
    let fbp = feedback.contents().assumingMemoryBound(to: UInt32.self)
    var needNow = [Int?](repeating: nil, count: texCount)
    var pixNow = [Int](repeating: 0, count: texCount)
    var sampled = 0, sharpBase = 0, sharpAll = 0, allSamples = 0, deficit = 0
    for (mi, m) in scene.materials.enumerated() {
        let pixels = Int(fbp[mi * 4 + 3])
        guard pixels > 0 else { continue }
        sampled += pixels
        for (slot, ti) in [m.baseColorTexture, m.normalTexture, m.metallicRoughnessTexture].enumerated() {
            guard let ti, fbp[mi * 4 + slot] != .max else { continue }
            let need = min(vtex[ti].mipCount - 1, Int(fbp[mi * 4 + slot]) / 16) // floor(lod): the level trilinear needs
            needNow[ti] = min(needNow[ti] ?? Int.max, need)
            pixNow[ti] += pixels
            allSamples += pixels
            if boundMip[ti] <= need { sharpAll += pixels }
            if slot == 0 {
                if boundMip[ti] <= need { sharpBase += pixels } else { deficit += pixels * (boundMip[ti] - need) }
            }
        }
        if m.baseColorTexture == nil { sharpBase += pixels }
    }
    resetFeedback()
    for ti in 0..<texCount {
        // Coverage smoothed over ~10 frames, so the pool budget's ranking does not flip frame to frame
        smoothPixels[ti] = smoothPixels[ti] * 0.9 + Double(pixNow[ti]) * 0.1
        if let n = needNow[ti] {
            let need = min(n, baseMip[ti])
            if !smoothing || need <= bestNeed[ti] || t - bestNeedTime[ti] > 1.0 { bestNeed[ti] = need; bestNeedTime[ti] = t }
            wanted[ti] = bestNeed[ti]; lastSeen[ti] = t; lastPixels[ti] = pixNow[ti]
        }
        else if t - lastSeen[ti] > 1.0 { lastPixels[ti] = 0 } // keep its last wanted level; demoted only under pressure
    }
    // Streaming pool budget: if the wanted set does not fit in 75% of the hot tier, coarsen the
    // least-visible textures first (one level at a time) until it does
    do {
        func chainBytes(_ ti: Int, _ mip: Int) -> Int { vtex[ti].mipLayouts[mip...].reduce(0) { $0 + $1.byteSize } }
        var unique: [UInt64: Int] = [:] // VRAMTexture id -> a representative texture index
        for ti in 0..<texCount where unique[vtex[ti].id] == nil { unique[vtex[ti].id] = ti }
        var total = unique.values.reduce(0) { $0 + chainBytes($1, wanted[$1]) }
        let pool = poolBytes
        let order = unique.values.sorted { smoothPixels[$0] < smoothPixels[$1] }
        var changed = true
        while total > pool && changed {
            changed = false
            for ti in order where wanted[ti] < baseMip[ti] && total > pool {
                total -= chainBytes(ti, wanted[ti]) - chainBytes(ti, wanted[ti] + 1)
                wanted[ti] += 1
                changed = true
            }
        }
        for ti in 0..<texCount { wanted[ti] = wanted[unique[vtex[ti].id]!] }
    }

    // Demote (VRAM-local, 0 PCIe bytes) textures unseen for a second to their base mip, and textures held
    // 2+ levels sharper than wanted to one level sharper than wanted (hysteresis avoids re-upload churn)
    // (Dropping the hysteresis for textures the pool budget coarsened was tried: same quality with tight
    // pools, but ~20x the uploads from churn at the pool boundary. The hysteresis-only rule is kept.)
    // Unseen textures stay sharp while there is room (a turn back costs nothing); only when the hot tier
    // passes 80% of the pool are they dropped to their base mip, least recently seen first.
    if policy == "feedback" {
        var demotes: [(VRAMTexture, Int)] = []
        let pool = poolBytes
        var excess = vram.stats().hotUsedBytes - pool * 4 / 5
        let unseen = (0..<texCount).filter { t - lastSeen[$0] > 1.0 }.sorted { lastSeen[$0] < lastSeen[$1] }
        var demoted = Set<UInt64>()
        for ti in unseen where excess > 0 {
            guard let r = vtex[ti].residentMipLevel, r < baseMip[ti], !demoted.contains(vtex[ti].id) else { continue }
            demoted.insert(vtex[ti].id)
            demotes.append((vtex[ti], baseMip[ti]))
            excess -= vtex[ti].mipLayouts[r..<baseMip[ti]].reduce(0) { $0 + $1.byteSize }
        }
        for ti in 0..<texCount where t - lastSeen[ti] <= 1.0 {
            guard let r = vtex[ti].residentMipLevel else { continue }
            if r <= wanted[ti] - 2 { demotes.append((vtex[ti], wanted[ti] - 1)) }
        }
        if !demotes.isEmpty { try! vram.demoteTextureMips(demotes) }
    }

    var shot = false
    if shotsDir != nil, let si = shotTimes.firstIndex(where: { t >= $0 && !shotsTaken.contains(Int($0 * 100)) }) {
        shotsTaken.insert(Int(shotTimes[si] * 100))
        saveShot(String(format: "%@_t%05.2f.png", policy, t))
        shot = true
    }
    let work = (CFAbsoluteTimeGetCurrent() - tFrame0) * 1000
    stats.append(FrameStat(t: t, workMs: work, gpuMs: gpuMs, queueWaitMs: waitMs, sampledPixels: sampled,
                           sharpBase: sharpBase, sharpAll: sharpAll, allSamples: allSamples, deficitSum: deficit,
                           uploadedBytes: vram.stats().bytesUploaded - up0, shot: shot))
    frame += 1
    let next = tRun0 + Double(frame) / fps
    let now = CFAbsoluteTimeGetCurrent()
    if now < next { usleep(UInt32((next - now) * 1e6)) }
    if work > 1000 / fps && !shot { missed += 1 } // this frame's own work overran its slot
}

// ---------------------------------------------------------------- Report
func pct(_ a: Int, _ b: Int) -> Double { b > 0 ? 100 * Double(a) / Double(b) : 100 }
print(String(format: "\n%d frames in %.1f s; %d frames' work exceeded the %.1f ms slot (screenshot frames excluded)", stats.count, duration, missed, 1000 / fps))
print("Segment                 | frames | work avg / max ms | GPU ms | sharp base colour | sharp all maps | deficit (levels) | uploaded")
for seg in segments {
    let s = stats.filter { $0.t >= seg.start && $0.t < seg.end && !$0.shot }
    guard !s.isEmpty else { continue }
    let px = s.reduce(0) { $0 + $1.sampledPixels }
    print(String(format: "%-23@ | %6d | %7.2f / %6.2f  | %6.2f | %16.1f%% | %13.1f%% | %16.3f | %6.0f MB",
                 seg.name as NSString, s.count, s.map(\.workMs).reduce(0, +) / Double(s.count), s.map(\.workMs).max()!,
                 s.map(\.gpuMs).reduce(0, +) / Double(s.count),
                 pct(s.reduce(0) { $0 + $1.sharpBase }, px), pct(s.reduce(0) { $0 + $1.sharpAll }, s.reduce(0) { $0 + $1.allSamples }),
                 px > 0 ? Double(s.reduce(0) { $0 + $1.deficitSum }) / Double(px) : 0,
                 Double(s.reduce(UInt64(0)) { $0 + $1.uploadedBytes }) / 1_048_576))
}
let all = stats.filter { !$0.shot }
let px = all.reduce(0) { $0 + $1.sampledPixels }
print(String(format: "%-23@ | %6d | %7.2f / %6.2f  | %6.2f | %16.1f%% | %13.1f%% | %16.3f | %6.0f MB", "WHOLE RUN" as NSString, all.count,
             all.map(\.workMs).reduce(0, +) / Double(all.count), all.map(\.workMs).max()!, all.map(\.gpuMs).reduce(0, +) / Double(all.count),
             pct(all.reduce(0) { $0 + $1.sharpBase }, px), pct(all.reduce(0) { $0 + $1.sharpAll }, all.reduce(0) { $0 + $1.allSamples }),
             px > 0 ? Double(all.reduce(0) { $0 + $1.deficitSum }) / Double(px) : 0,
             Double(all.reduce(UInt64(0)) { $0 + $1.uploadedBytes }) / 1_048_576))
// Recovery after the teleport: first time the base colour is >= 95% sharp again
if let tp = stats.first(where: { $0.t >= 6 }), let back = stats.first(where: { $0.t >= 6 && pct($0.sharpBase, $0.sampledPixels) >= 95 }) {
    print(String(format: "Teleport at %.2f s: base colour back to >= 95%% sharp after %.0f ms (%d frames)",
                 tp.t, (back.t - tp.t) * 1000, stats.filter { $0.t >= tp.t && $0.t < back.t }.count))
} else {
    print("Teleport: base colour never got back to >= 95% sharp before the run ended")
}
print(vram.stats())
shotGroup.wait()
if let dir = shotsDir { print("Screenshots: \(dir.path)") }
vram.shutdown()
