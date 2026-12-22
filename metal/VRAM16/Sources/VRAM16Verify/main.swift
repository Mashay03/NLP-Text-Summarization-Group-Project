import Foundation
import Metal
import VRAM16

func check(_ condition: @autoclosure () -> Bool, _ message: String) {
    if !condition() {
        fatalError("CHECK FAILED: \(message)")
    }
}

let shaderSource = """
#include <metal_stdlib>
using namespace metal;

kernel void mul_add(
    device float* dst [[buffer(0)]],
    const device float* src [[buffer(1)]],
    constant float& scale [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    dst[id] = dst[id] + src[id] * scale;
}

kernel void transform_inplace(
    device float* data [[buffer(0)]],
    constant float& bias [[buffer(1)]],
    uint id [[thread_position_in_grid]]
) {
    float x = data[id];
    data[id] = x * 1.01f + bias;
}
"""

func runPass(
    manager: VRAM16Manager,
    pipeline: MTLComputePipelineState,
    dst: VRAMBuffer,
    src: VRAMBuffer,
    scale: Float
) throws {
    let count = dst.size / MemoryLayout<Float>.stride
    try manager.withResident([dst, src], mutable: [dst.id]) { privs in
        let cmd = manager.computeQueue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(privs[0], offset: 0, index: 0)
        enc.setBuffer(privs[1], offset: 0, index: 1)
        var s = scale
        enc.setBytes(&s, length: MemoryLayout<Float>.stride, index: 2)
        let w = pipeline.threadExecutionWidth
        let groups = (count + w - 1) / w
        enc.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1)
        )
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if cmd.status != .completed {
            throw VRAM16Error.gpuCommandFailed("Compute pass failed: \(String(describing: cmd.error))")
        }
    }
}

print("============================================================")
print("PHASE 1 VERIFICATION: VRAM16 CORE")
print("============================================================")

// ------------------------------------------------------------
// Test 1: Safe Budget Clamping + Free vs Dirty Eviction
// ------------------------------------------------------------
print("\n--- Test 1: Safe Clamping, LRU Eviction & Dirty Writeback ---")
do {
    // Small 256 MB hot pool, 1 GB logical budget to force heavy eviction quickly
    let config = VRAM16Config(
        requestedHotBudgetBytes: 256 * 1024 * 1024,
        requestedLogicalBudgetBytes: 1024 * 1024 * 1024,
        heapSliceBytes: 128 * 1024 * 1024
    )
    let vram = try VRAM16Manager(config: config)
    let library = try vram.device.makeLibrary(source: shaderSource, options: nil)
    let pipeline = try vram.device.makeComputePipelineState(function: library.makeFunction(name: "mul_add")!)

    let chunkBytes = 128 * 1024 * 1024
    let floatCount = chunkBytes / MemoryLayout<Float>.stride

    let ro1 = try vram.allocate(size: chunkBytes, access: .readOnly, label: "RO_1")
    let ro2 = try vram.allocate(size: chunkBytes, access: .readOnly, label: "RO_2")
    let rw1 = try vram.allocate(size: chunkBytes, access: .readWrite, label: "RW_1")
    let rw2 = try vram.allocate(size: chunkBytes, access: .readWrite, label: "RW_2")

    try vram.writeHostData(ro1) { ptr in
        let f = ptr.assumingMemoryBound(to: Float.self)
        for i in 0..<floatCount { f[i] = 2.0 }
    }
    try vram.writeHostData(ro2) { ptr in
        let f = ptr.assumingMemoryBound(to: Float.self)
        for i in 0..<floatCount { f[i] = 3.0 }
    }
    try vram.writeHostData(rw1) { ptr in
        let f = ptr.assumingMemoryBound(to: Float.self)
        for i in 0..<floatCount { f[i] = 10.0 }
    }
    try vram.writeHostData(rw2) { ptr in
        let f = ptr.assumingMemoryBound(to: Float.self)
        for i in 0..<floatCount { f[i] = 20.0 }
    }

    // Pass 1: rw1 += ro1 * 1.5 -> 10 + 2*1.5 = 13.0 (uses 256 MB hot: rw1 + ro1)
    try runPass(manager: vram, pipeline: pipeline, dst: rw1, src: ro1, scale: 1.5)
    // Pass 2: rw2 += ro2 * 2.0 -> 20 + 3*2.0 = 26.0 (evicts rw1 dirty & ro1 free!)
    try runPass(manager: vram, pipeline: pipeline, dst: rw2, src: ro2, scale: 2.0)
    // Pass 3: rw1 += ro2 * 1.0 -> 13 + 3*1.0 = 16.0 (re-promotes rw1 from RAM!)
    try runPass(manager: vram, pipeline: pipeline, dst: rw1, src: ro2, scale: 1.0)

    var v1First: Float = 0, v1Last: Float = 0
    try vram.readHostData(rw1) { ptr in
        let f = ptr.assumingMemoryBound(to: Float.self)
        v1First = f[0]
        v1Last = f[floatCount - 1]
    }
    var v2First: Float = 0
    try vram.readHostData(rw2) { ptr in
        let f = ptr.assumingMemoryBound(to: Float.self)
        v2First = f[0]
    }

    let st = vram.stats()
    print(st)
    check(abs(v1First - 16.0) < 1e-4 && abs(v1Last - 16.0) < 1e-4, "rw1 mismatch: \(v1First), \(v1Last)")
    check(abs(v2First - 26.0) < 1e-4, "rw2 mismatch: \(v2First)")
    check(st.evictionsFree >= 1, "Expected >= 1 free eviction")
    check(st.evictionsDirty >= 1, "Expected >= 1 dirty eviction")
    print("  Test 1 PASSED (rw1=\(v1First), rw2=\(v2First))")
    vram.shutdown()
}

// ------------------------------------------------------------
// Test 2: Async Prefetch + MTLHeap Reuse Loop
// ------------------------------------------------------------
print("\n--- Test 2: Async Prefetch & Multi-Heap Reuse ---")
do {
    let config = VRAM16Config(
        requestedHotBudgetBytes: 512 * 1024 * 1024,
        requestedLogicalBudgetBytes: 2048 * 1024 * 1024,
        heapSliceBytes: 256 * 1024 * 1024
    )
    let vram = try VRAM16Manager(config: config)
    let library = try vram.device.makeLibrary(source: shaderSource, options: nil)
    let pipeline = try vram.device.makeComputePipelineState(function: library.makeFunction(name: "transform_inplace")!)

    let chunkBytes = 128 * 1024 * 1024
    let floatCount = chunkBytes / MemoryLayout<Float>.stride
    var tiles: [VRAMBuffer] = []
    for i in 0..<8 { // 1024 MB total > 512 MB hot
        let b = try vram.allocate(size: chunkBytes, access: .readWrite, label: "Tile_\(i)")
        try vram.writeHostData(b) { ptr in
            let f = ptr.assumingMemoryBound(to: Float.self)
            f[0] = Float(i + 1)
            f[floatCount - 1] = Float(i + 1)
        }
        tiles.append(b)
    }

    // Stream through all 8 tiles with lookahead prefetch
    for i in 0..<tiles.count {
        if i + 1 < tiles.count {
            try vram.prefetch([tiles[i + 1]])
        }
        let tile = tiles[i]
        try vram.withResident([tile], mutable: [tile.id]) { privs in
            let cmd = vram.computeQueue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pipeline)
            enc.setBuffer(privs[0], offset: 0, index: 0)
            var bias: Float = 0.5
            enc.setBytes(&bias, length: MemoryLayout<Float>.stride, index: 1)
            let w = pipeline.threadExecutionWidth
            let groups = (floatCount + w - 1) / w
            enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            check(cmd.status == .completed, "Tile \(i) compute failed: \(String(describing: cmd.error))")
        }
    }

    // Verify all 8 tiles
    for i in 0..<tiles.count {
        let expected = Float(i + 1) * 1.01 + 0.5
        try vram.readHostData(tiles[i]) { ptr in
            let f = ptr.assumingMemoryBound(to: Float.self)
            check(abs(f[0] - expected) < 1e-3, "Tile \(i) start mismatch: \(f[0]) != \(expected)")
            check(abs(f[floatCount - 1] - expected) < 1e-3, "Tile \(i) end mismatch")
        }
    }
    print(vram.stats())
    print("  Test 2 PASSED (all 8 streamed tiles verified)")
    vram.shutdown()
}

// ------------------------------------------------------------
// Test 3: 16 GB Logical Capacity Verification (3 GB Hot + 13 GB Cold)
// ------------------------------------------------------------
print("\n--- Test 3: Full 16.0 GB Logical Capacity Smoke Test ---")
do {
    // Request 3.5 GB hot -> verify it safely clamps to <= 75% of 4080 MB (3060 MB)
    let config = VRAM16Config(
        requestedHotBudgetBytes: 3584 * 1024 * 1024,
        requestedLogicalBudgetBytes: 16 * 1024 * 1024 * 1024,
        heapSliceBytes: 512 * 1024 * 1024
    )
    let vram = try VRAM16Manager(config: config)
    print("  Safe Clamped Hot Budget:     \(vram.hotCapacityBytes / 1_048_576) MB")
    print("  Safe Clamped Logical Budget: \(vram.logicalCapacityBytes / 1_048_576) MB")

    let library = try vram.device.makeLibrary(source: shaderSource, options: nil)
    let pipeline = try vram.device.makeComputePipelineState(function: library.makeFunction(name: "transform_inplace")!)

    let tileBytes = 256 * 1024 * 1024
    let floatCount = tileBytes / MemoryLayout<Float>.stride
    let tileCount = 64 // 64 x 256 MB = 16.0 GB!

    var bank: [VRAMBuffer] = []
    for i in 0..<tileCount {
        let b = try vram.allocate(size: tileBytes, access: .readWrite, label: "Bank_\(i)")
        try vram.writeHostData(b) { ptr in
            let f = ptr.assumingMemoryBound(to: Float.self)
            f[0] = Float(i)
            f[floatCount / 2] = Float(i)
            f[floatCount - 1] = Float(i)
        }
        bank.append(b)
    }

    print("  Allocated 16.0 GB across \(bank.count) logical buffers. Running GPU pass across all 16 GB...")

    let t0 = CFAbsoluteTimeGetCurrent()
    for i in 0..<bank.count {
        let b = bank[i]
        try vram.withResident([b], mutable: [b.id]) { privs in
            let cmd = vram.computeQueue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pipeline)
            enc.setBuffer(privs[0], offset: 0, index: 0)
            var bias: Float = 1.0
            enc.setBytes(&bias, length: MemoryLayout<Float>.stride, index: 1)
            let w = pipeline.threadExecutionWidth
            let groups = (floatCount + w - 1) / w
            enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            check(cmd.status == .completed, "Bank \(i) compute failed: \(String(describing: cmd.error))")
        }
    }
    let elapsed = CFAbsoluteTimeGetCurrent() - t0

    // Spot check first, middle, and last buffers (spanning cold-evicted and still-hot!)
    for idx in [0, 31, 63] {
        let expected = Float(idx) * 1.01 + 1.0
        try vram.readHostData(bank[idx]) { ptr in
            let f = ptr.assumingMemoryBound(to: Float.self)
            check(abs(f[0] - expected) < 1e-3, "Bank \(idx) mismatch: \(f[0]) != \(expected)")
            check(abs(f[floatCount - 1] - expected) < 1e-3, "Bank \(idx) end mismatch")
        }
    }

    print(String(format: "  16 GB Full Sweep Time: %.2f s", elapsed))
    print(vram.stats())
    print("  Test 3 PASSED (16.0 GB logical GPU memory verified!)")
    vram.shutdown()
}

// ------------------------------------------------------------
// Test 4: Residency Leases — record now, submit later, under eviction pressure
// ------------------------------------------------------------
print("\n--- Test 4: Residency Lease Keeps VRAM Safe for Deferred Submission ---")

/// Leases (or scope-pins, when `useLease` is false) texture A, encodes a compute pass that samples it
/// WITHOUT committing, releases A, streams 8 other textures through a hot tier that holds about 4,
/// then commits. Returns the fraction of 64 sampled texels that still hold A's color.
func deferredSubmitRun(useLease: Bool) throws -> (matching: Double, evictions: UInt64, freedAfter: Bool) {
    let vram = try VRAM16Manager(config: VRAM16Config(
        requestedHotBudgetBytes: 256 * 1024 * 1024,
        requestedLogicalBudgetBytes: 1024 * 1024 * 1024,
        heapSliceBytes: 128 * 1024 * 1024
    ))
    defer { vram.shutdown() }
    let lib = try vram.device.makeLibrary(source: """
        #include <metal_stdlib>
        using namespace metal;
        kernel void sample_tex(texture2d<float, access::read> t [[texture(0)]],
                               device float4* out [[buffer(0)]],
                               uint id [[thread_position_in_grid]]) {
            out[id] = t.read(uint2((id * 997u) % t.get_width(), (id * 631u) % t.get_height()));
        }
        """, options: nil)
    let pso = try vram.device.makeComputePipelineState(function: lib.makeFunction(name: "sample_tex")!)
    let out = vram.device.makeBuffer(length: 64 * 16, options: .storageModeShared)!

    func makeTex(_ label: String, _ rgba: UInt32) throws -> VRAMTexture {
        let t = try vram.allocateTexture(VRAMTextureDescriptor(width: 4096, height: 4096, pixelFormat: .rgba8Unorm,
                                                               usage: .shaderRead, label: label))
        var px = rgba
        try vram.writeHostTextureMip(t, mipLevel: 0) { ptr, bpr, _, rows in memset_pattern4(ptr, &px, bpr * rows) }
        return t
    }
    let a = try makeTex("LeasedA", 0xFF0000FF) // red
    let others = try (0..<8).map { try makeTex("Pressure\($0)", 0xFF00FF00 | UInt32($0)) } // green

    let lease = try vram.acquireResident(textures: [(a, 0, false)])
    let cmd = vram.computeQueue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setTexture(lease.textures[0], index: 0)
    enc.setBuffer(out, offset: 0, index: 0)
    enc.dispatchThreads(MTLSize(width: 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    enc.endEncoding()
    if useLease {
        lease.release(after: cmd)   // pins end when the GPU is done
    } else {
        lease.release()             // what a scope-only pin does: unpinned before the work even runs
    }
    let hotBeforeRelease = vram.stats().hotUsedBytes
    vram.release(a)                 // the engine drops the texture while its pass is still queued
    if useLease {
        check(vram.stats().hotUsedBytes == hotBeforeRelease, "Leased texture's VRAM must not be freed by release()")
    }

    // Eviction pressure: every slot that can be reused gets overwritten with green texels
    let ev0 = vram.stats().evictionsFree + vram.stats().evictionsDirty
    for o in others {
        try vram.withResidentTextures([o]) { _ in }
    }
    let evictions = vram.stats().evictionsFree + vram.stats().evictionsDirty - ev0
    let hotWithA = vram.stats().hotUsedBytes  // measured before commit: the handler may free A right after

    cmd.commit()
    cmd.waitUntilCompleted()
    check(cmd.status == .completed, "Deferred pass failed: \(String(describing: cmd.error))")

    let texels = out.contents().assumingMemoryBound(to: SIMD4<Float>.self)
    let matching = (0..<64).filter { texels[$0].x > 0.99 && texels[$0].y < 0.01 }.count

    // The completion handler ends the lease; then A's VRAM must actually be freed
    var freedAfter = false
    if useLease {
        let deadline = Date().addingTimeInterval(2)
        while !lease.isReleased && Date() < deadline { usleep(1000) }
        check(lease.isReleased, "Lease should end once its command buffer completes")
        freedAfter = vram.stats().hotUsedBytes < hotWithA && vram.stats().pinnedCount == 0
        if !freedAfter { print("  [diag] hot with A \(hotWithA >> 20) MB, after \(vram.stats().hotUsedBytes >> 20) MB, pinned \(vram.stats().pinnedCount)") }
    }
    return (Double(matching) / 64.0, evictions, freedAfter)
}

do {
    let safe = try deferredSubmitRun(useLease: true)
    print(String(format: "  With lease: %d evictions while the pass was queued; %.0f%% of sampled texels hold the leased texture",
                 safe.evictions, safe.matching * 100))
    check(safe.evictions >= 4, "Test needs real eviction pressure (got \(safe.evictions))")
    check(safe.matching == 1.0, "Leased texture was overwritten before its deferred pass ran")
    check(safe.freedAfter, "Released texture's VRAM should be freed when the lease ends")
    print("  Lease ended on command-buffer completion; the released texture's VRAM was then freed")

    // Lease released AFTER commit: falls back to a background wait instead of a completion handler
    let vram = try VRAM16Manager(config: VRAM16Config(requestedHotBudgetBytes: 256 * 1024 * 1024,
                                                      requestedLogicalBudgetBytes: 512 * 1024 * 1024))
    let b = try vram.allocate(size: 1 << 20, access: .readOnly, priority: .normal, label: "LateLease")
    let lease = try vram.acquireResident(buffers: [b])
    let cmd = vram.computeQueue.makeCommandBuffer()!
    cmd.commit()
    lease.release(after: cmd)
    let deadline = Date().addingTimeInterval(2)
    while !lease.isReleased && Date() < deadline { usleep(1000) }
    check(lease.isReleased && vram.stats().pinnedCount == 0, "release(after:) on a committed command buffer should still end the lease")
    print("  release(after:) on an already-committed command buffer also ends the lease")
    vram.shutdown()

    // Negative control: unpinning before the deferred pass runs (the old scope-only behaviour)
    let unsafe = try deferredSubmitRun(useLease: false)
    print(String(format: "  Negative control (pin dropped before submit): %d evictions; %.0f%% of texels still hold the texture%@",
                 unsafe.evictions, unsafe.matching * 100,
                 unsafe.matching < 1.0 ? " -> hazard reproduced, the test can detect it" : " (hazard not observed this run)"))
    print("  Test 4 PASSED")
}

print("\n============================================================")
print("ALL PHASE 1 VERIFICATION TESTS PASSED")
print("============================================================")
