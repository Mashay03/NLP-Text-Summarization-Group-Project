import Foundation
import Metal
import QuartzCore
import VRAM16

let benchShader = """
#include <metal_stdlib>
using namespace metal;

kernel void iterative_fma(
    device float4* data [[buffer(0)]],
    uint id [[thread_position_in_grid]]
) {
    float4 v = data[id];
    v = v * 1.0001f + 0.001f;
    data[id] = v;
}

kernel void blend_hot_cold(
    device float4* hotBuf [[buffer(0)]],
    const device float4* coldAsset [[buffer(1)]],
    uint id [[thread_position_in_grid]]
) {
    float4 h = hotBuf[id];
    float4 c = coldAsset[id];
    hotBuf[id] = h * 0.999f + c * 0.001f;
}
"""

func encodeDispatches(
    cmd: MTLCommandBuffer,
    pipeline: MTLComputePipelineState,
    buffers: [MTLBuffer],
    elementCount: Int,
    passes: Int
) {
    let w = pipeline.threadExecutionWidth
    let groups = (elementCount + w - 1) / w
    for _ in 0..<passes {
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipeline)
        for (idx, b) in buffers.enumerated() {
            enc.setBuffer(b, offset: 0, index: idx)
        }
        enc.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1)
        )
        enc.endEncoding()
    }
}

// TOUCH=1 writes every page of the cold data up front, as an app that fills its buffers would.
// Without it, uploads also pay for faulting in never-touched pages (same values either way: fresh pages are zero).
let touchPages = ProcessInfo.processInfo.environment["TOUCH"] != nil
// OLD_ORDER=1 restores the earlier loop: prefetch the next tile *before* committing this tile's compute.
// That makes the compute wait behind the upload's blit (see probes/compute_overlap.swift).
let oldOrder = ProcessInfo.processInfo.environment["OLD_ORDER"] != nil
func submit(_ vram: VRAM16Manager, _ cmd: MTLCommandBuffer, next: [VRAMBuffer]) {
    if oldOrder { cmd.commit() } else { try! vram.commit(cmd, thenPrefetch: next) }
}
func prefetchEarly(_ vram: VRAM16Manager, _ next: [VRAMBuffer]) {
    if oldOrder && !next.isEmpty { try! vram.prefetch(next) }
}

print("============================================================")
print("PHASE 2 BENCHMARK: VRAM16 (3 GB Hot + 13 GB Cold) vs SHARED")
print("============================================================")

// ============================================================
// BENCHMARK A: 16.0 GB Multi-Pass Compute (4 passes per tile)
// ============================================================
autoreleasepool {
    let tileBytes = 256 * 1024 * 1024
    let tileCount = 64 // 16.0 GB total
    let passesPerTile = 4
    let float4Count = tileBytes / MemoryLayout<SIMD4<Float>>.stride
    let totalTrafficGB = Double(tileBytes) * 2.0 * Double(passesPerTile) * Double(tileCount) / 1e9

    print("\n--- Benchmark A: 16.0 GB Multi-Pass Pipeline (\(tileCount) × 256 MB, \(passesPerTile) passes/tile) ---")
    print(String(format: "  Total GPU memory traffic: %.1f GB", totalTrafficGB))

    var vramElapsed: Double = 0
    var vramSample: Float = 0
    var deviceRef: MTLDevice?

    autoreleasepool {
        let config = VRAM16Config(
            requestedHotBudgetBytes: 3060 * 1024 * 1024,
            requestedLogicalBudgetBytes: 16 * 1024 * 1024 * 1024,
            heapSliceBytes: 512 * 1024 * 1024
        )
        let vram = try! VRAM16Manager(config: config)
        deviceRef = vram.device
        let lib = try! vram.device.makeLibrary(source: benchShader, options: nil)
        let fmaPipe = try! vram.device.makeComputePipelineState(function: lib.makeFunction(name: "iterative_fma")!)

        var vramTiles: [VRAMBuffer] = []
        vramTiles.reserveCapacity(tileCount)
        for i in 0..<tileCount {
            let b = try! vram.allocate(size: tileBytes, access: .readWrite, priority: .streaming, label: "A_\(i)", zeroInitialize: touchPages)
            try! vram.writeHostData(b) { ptr in
                let f = ptr.assumingMemoryBound(to: Float.self)
                f[0] = 1.0
                f[4096] = 2.0
            }
            vramTiles.append(b)
        }

        // Warm up GPU shader pipeline on tile 0 first
        try! vram.withResident([vramTiles[0]], mutable: [vramTiles[0].id]) { privs in
            let cmd = vram.computeQueue.makeCommandBuffer()!
            encodeDispatches(cmd: cmd, pipeline: fmaPipe, buffers: [privs[0]], elementCount: float4Count, passes: 1)
            cmd.commit()
            cmd.waitUntilCompleted()
        }
        try! vram.writeHostData(vramTiles[0]) { ptr in
            let f = ptr.assumingMemoryBound(to: Float.self)
            f[0] = 1.0
            f[4096] = 2.0
        }

        let tVram0 = CFAbsoluteTimeGetCurrent()
        for i in 0..<tileCount {
            prefetchEarly(vram, i + 1 < tileCount ? [vramTiles[i + 1]] : [])
            let tile = vramTiles[i]
            try! vram.withResident([tile], mutable: [tile.id]) { privs in
                let cmd = vram.computeQueue.makeCommandBuffer()!
                encodeDispatches(cmd: cmd, pipeline: fmaPipe, buffers: [privs[0]], elementCount: float4Count, passes: passesPerTile)
                // Commit this tile's compute first, then prefetch the next tile, so the upload overlaps it
                submit(vram, cmd, next: i + 1 < tileCount ? [vramTiles[i + 1]] : [])
                cmd.waitUntilCompleted()
                if cmd.status != .completed {
                    fatalError("\(String(describing: cmd.error))")
                }
            }
        }
        vramElapsed = CFAbsoluteTimeGetCurrent() - tVram0

        try! vram.readHostData(vramTiles[0]) { ptr in
            vramSample = ptr.assumingMemoryBound(to: Float.self)[0]
        }
        print(String(format: "  [VRAM16]  Time: %6.2f s | Effective BW: %6.2f GB/s | Sample[0]=%.5f",
                     vramElapsed, totalTrafficGB / vramElapsed, vramSample))
        print(vram.stats())
        vramTiles.removeAll()
        vram.shutdown()
    }

    // 2) Raw .storageModeShared Baseline (16.0 GB direct over PCIe)
    var sharedElapsed: Double = 0
    var sharedSample: Float = 0
    autoreleasepool {
        let device = deviceRef!
        let queue = device.makeCommandQueue()!
        let lib = try! device.makeLibrary(source: benchShader, options: nil)
        let fmaPipe = try! device.makeComputePipelineState(function: lib.makeFunction(name: "iterative_fma")!)

        var sharedTiles: [MTLBuffer] = []
        sharedTiles.reserveCapacity(tileCount)
        for i in 0..<tileCount {
            guard let b = device.makeBuffer(length: tileBytes, options: .storageModeShared) else {
                fatalError("Shared baseline allocation failed at \(i)")
            }
            let f = b.contents().assumingMemoryBound(to: Float.self)
            f[0] = 1.0
            f[4096] = 2.0
            sharedTiles.append(b)
        }

        let tShared0 = CFAbsoluteTimeGetCurrent()
        for i in 0..<tileCount {
            let cmd = queue.makeCommandBuffer()!
            encodeDispatches(cmd: cmd, pipeline: fmaPipe, buffers: [sharedTiles[i]], elementCount: float4Count, passes: passesPerTile)
            cmd.commit()
            cmd.waitUntilCompleted()
            if cmd.status != .completed {
                fatalError("Shared baseline failed: \(String(describing: cmd.error))")
            }
        }
        sharedElapsed = CFAbsoluteTimeGetCurrent() - tShared0
        sharedSample = sharedTiles[0].contents().assumingMemoryBound(to: Float.self)[0]
        sharedTiles.removeAll()
    }

    print(String(format: "  [Shared]  Time: %6.2f s | Effective BW: %6.2f GB/s | Sample[0]=%.5f",
                 sharedElapsed, totalTrafficGB / sharedElapsed, sharedSample))
    print(String(format: "  >>> Benchmark A Speedup: %.2fx faster with VRAM16 <<<", sharedElapsed / vramElapsed))
}

// ============================================================
// BENCHMARK B: 16.0 GB Hot Working Set (2 GB) + Cold Stream (14 GB)
// Simulates 3D scene / ML inference: active hot buffers pinned in GDDR6,
// cold read-only assets streamed through remaining hot cache.
// ============================================================
autoreleasepool {
    let chunkBytes = 256 * 1024 * 1024
    let hotCount = 8     // 2.0 GB active read-write working set (.sticky)
    let coldCount = 56   // 14.0 GB read-only cold asset bank (.streaming) -> 16.0 GB total!
    let iterationsPerStep = 4 // Each step blends a cold asset with a hot buffer 4x
    let float4Count = chunkBytes / MemoryLayout<SIMD4<Float>>.stride
    let totalTrafficGB = Double(chunkBytes) * 3.0 * Double(iterationsPerStep) * Double(coldCount) / 1e9

    print("\n--- Benchmark B: 2 GB Sticky Hot Set + 14 GB Read-Only Stream (16.0 GB total) ---")
    print(String(format: "  Total GPU memory traffic: %.1f GB", totalTrafficGB))

    var vramElapsed: Double = 0
    var vramOut: Float = 0
    var deviceRef: MTLDevice?

    autoreleasepool {
        let config = VRAM16Config(
            requestedHotBudgetBytes: 3060 * 1024 * 1024,
            requestedLogicalBudgetBytes: 16 * 1024 * 1024 * 1024,
            heapSliceBytes: 512 * 1024 * 1024
        )
        let vram = try! VRAM16Manager(config: config)
        deviceRef = vram.device
        let lib = try! vram.device.makeLibrary(source: benchShader, options: nil)
        let blendPipe = try! vram.device.makeComputePipelineState(function: lib.makeFunction(name: "blend_hot_cold")!)

        var hotBufs: [VRAMBuffer] = []
        for i in 0..<hotCount {
            let b = try! vram.allocate(size: chunkBytes, access: .readWrite, priority: .sticky, label: "Hot_\(i)")
            try! vram.writeHostData(b) { ptr in
                ptr.assumingMemoryBound(to: Float.self)[0] = 1.0
            }
            hotBufs.append(b)
        }
        var coldBufs: [VRAMBuffer] = []
        for i in 0..<coldCount {
            let b = try! vram.allocate(size: chunkBytes, access: .readOnly, priority: .streaming, label: "Cold_\(i)", zeroInitialize: touchPages)
            try! vram.writeHostData(b) { ptr in
                ptr.assumingMemoryBound(to: Float.self)[0] = 2.0
            }
            coldBufs.append(b)
        }

        // Warm up the 2.0 GB hot set into GDDR6
        for h in hotBufs {
            try! vram.withResident([h]) { _ in }
        }

        let tVram0 = CFAbsoluteTimeGetCurrent()
        var tWait = 0.0, tPrefetch = 0.0, tGPU = 0.0, tTail = 0.0
        let trace = ProcessInfo.processInfo.environment["TRACE"] != nil
        for i in 0..<coldCount {
            let h = hotBufs[i % hotCount]
            let c = coldBufs[i]
            prefetchEarly(vram, i + 1 < coldCount ? [coldBufs[i + 1]] : [])
            let tCall = CACurrentMediaTime()
            try! vram.withResident([h, c], mutable: [h.id]) { privs in
                tWait += CACurrentMediaTime() - tCall
                let cmd = vram.computeQueue.makeCommandBuffer()!
                encodeDispatches(cmd: cmd, pipeline: blendPipe, buffers: [privs[0], privs[1]], elementCount: float4Count, passes: iterationsPerStep)
                let tc = CACurrentMediaTime()
                submit(vram, cmd, next: i + 1 < coldCount ? [coldBufs[i + 1]] : [])
                tPrefetch += CACurrentMediaTime() - tc
                cmd.waitUntilCompleted()
                tGPU += cmd.gpuEndTime - cmd.gpuStartTime
                tTail += CACurrentMediaTime() - tc
                if cmd.status != .completed {
                    fatalError("\(String(describing: cmd.error))")
                }
            }
        }
        vramElapsed = CFAbsoluteTimeGetCurrent() - tVram0
        if trace {
            print(String(format: "  [trace] per step: wait-for-prefetch %.1f ms | commit+prefetch call %.1f ms | compute GPU %.1f ms | commit->done %.1f ms",
                         tWait / Double(coldCount) * 1e3, tPrefetch / Double(coldCount) * 1e3, tGPU / Double(coldCount) * 1e3, tTail / Double(coldCount) * 1e3))
        }

        try! vram.readHostData(hotBufs[0]) { ptr in
            vramOut = ptr.assumingMemoryBound(to: Float.self)[0]
        }
        print(String(format: "  [VRAM16]  Time: %6.2f s | Effective BW: %6.2f GB/s | Hot[0]=%.5f",
                     vramElapsed, totalTrafficGB / vramElapsed, vramOut))
        print(vram.stats())
        hotBufs.removeAll()
        coldBufs.removeAll()
        vram.shutdown()
    }

    // Raw Shared Baseline
    var sharedElapsed: Double = 0
    var sharedOut: Float = 0
    autoreleasepool {
        let device = deviceRef!
        let queue = device.makeCommandQueue()!
        let lib = try! device.makeLibrary(source: benchShader, options: nil)
        let blendPipe = try! device.makeComputePipelineState(function: lib.makeFunction(name: "blend_hot_cold")!)

        var sharedHot: [MTLBuffer] = []
        for _ in 0..<hotCount {
            let b = device.makeBuffer(length: chunkBytes, options: .storageModeShared)!
            b.contents().assumingMemoryBound(to: Float.self)[0] = 1.0
            sharedHot.append(b)
        }
        var sharedCold: [MTLBuffer] = []
        for _ in 0..<coldCount {
            let b = device.makeBuffer(length: chunkBytes, options: .storageModeShared)!
            b.contents().assumingMemoryBound(to: Float.self)[0] = 2.0
            sharedCold.append(b)
        }

        let tShared0 = CFAbsoluteTimeGetCurrent()
        for i in 0..<coldCount {
            let h = sharedHot[i % hotCount]
            let c = sharedCold[i]
            let cmd = queue.makeCommandBuffer()!
            encodeDispatches(cmd: cmd, pipeline: blendPipe, buffers: [h, c], elementCount: float4Count, passes: iterationsPerStep)
            cmd.commit()
            cmd.waitUntilCompleted()
        }
        sharedElapsed = CFAbsoluteTimeGetCurrent() - tShared0
        sharedOut = sharedHot[0].contents().assumingMemoryBound(to: Float.self)[0]
        sharedHot.removeAll()
        sharedCold.removeAll()
    }

    print(String(format: "  [Shared]  Time: %6.2f s | Effective BW: %6.2f GB/s | Hot[0]=%.5f",
                 sharedElapsed, totalTrafficGB / sharedElapsed, sharedOut))
    print(String(format: "  >>> Benchmark B Speedup: %.2fx faster with VRAM16 <<<", sharedElapsed / vramElapsed))
}

print("\n============================================================")
print("PHASE 2 BENCHMARK COMPLETE")
print("============================================================")
