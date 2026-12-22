import Foundation
import Metal

/// Manages the hot tier (.storageModePrivate) using pre-allocated MTLHeap slices
/// plus tracked dedicated fallback for oversized buffers.
internal final class HotPool: @unchecked Sendable {
    let device: MTLDevice
    let capacityBytes: Int
    let sliceBytes: Int

    private var heaps: [MTLHeap] = []
    /// Tracked bytes allocated inside each heap (since Metal's heap.usedSize can include alignment/delay).
    private var heapTrackedBytes: [Int] = []
    private var dedicatedUsedBytes: Int = 0

    var usedBytes: Int {
        heapTrackedBytes.reduce(0, +) + dedicatedUsedBytes
    }

    init(device: MTLDevice, capacityBytes: Int, sliceBytes: Int) throws {
        self.device = device
        self.capacityBytes = capacityBytes
        self.sliceBytes = sliceBytes

        var remaining = capacityBytes
        while remaining >= min(sliceBytes, 64 * 1024 * 1024) {
            let thisSize = min(sliceBytes, remaining)
            let desc = MTLHeapDescriptor()
            desc.type = .automatic
            desc.storageMode = .private
            desc.size = thisSize
            guard let heap = device.makeHeap(descriptor: desc) else {
                throw VRAM16Error.allocationFailed(
                    reason: "Failed to allocate private MTLHeap of \(thisSize / 1_048_576) MB"
                )
            }
            heap.label = "VRAM16.HotHeap.\(heaps.count)"
            heaps.append(heap)
            heapTrackedBytes.append(0)
            remaining -= thisSize
        }
    }

    /// Attempts to allocate a private buffer of `size` bytes from the hot pool.
    /// Returns nil if capacity/heap fragmentation prevents it (caller should evict LRU and retry).
    func allocate(size: Int, label: String) -> (buffer: MTLBuffer, heapIndex: Int?)? {
        guard usedBytes + size <= capacityBytes else {
            return nil
        }

        // Fast path: sub-allocate from an existing MTLHeap slice
        if size <= sliceBytes {
            for idx in heaps.indices {
                let heap = heaps[idx]
                let alignCheck = heap.maxAvailableSize(alignment: 4096)
                if alignCheck >= size {
                    let allocated: MTLBuffer? = autoreleasepool {
                        heap.makeBuffer(length: size, options: .storageModePrivate)
                    }
                    if let buf = allocated {
                        buf.label = "VRAM16.Hot.\(label)"
                        heapTrackedBytes[idx] += buf.allocatedSize
                        return (buf, idx)
                    }
                }
            }
        }

        // Dedicated private fallback (e.g. buffer > sliceBytes, or heap fragmentation while budget remains)
        let dedicated: MTLBuffer? = autoreleasepool {
            device.makeBuffer(length: size, options: .storageModePrivate)
        }
        if let buf = dedicated {
            buf.label = "VRAM16.HotDedicated.\(label)"
            dedicatedUsedBytes += buf.allocatedSize
            return (buf, nil)
        }

        return nil
    }

    func release(buffer: MTLBuffer, heapIndex: Int?) {
        let allocSize = buffer.allocatedSize
        if let idx = heapIndex, idx < heaps.count {
            autoreleasepool {
                buffer.makeAliasable()
            }
            heapTrackedBytes[idx] = max(0, heapTrackedBytes[idx] - allocSize)
        } else {
            dedicatedUsedBytes = max(0, dedicatedUsedBytes - allocSize)
        }
    }

    /// Attempts to allocate a private MTLTexture from the hot pool.
    func allocateTexture(descriptor: MTLTextureDescriptor, label: String) -> (texture: MTLTexture, heapIndex: Int?, allocatedBytes: Int)? {
        let sizeAndAlign = device.heapTextureSizeAndAlign(descriptor: descriptor)
        let needed = sizeAndAlign.size
        let align = max(sizeAndAlign.align, 4096)

        guard usedBytes + needed <= capacityBytes else {
            return nil
        }

        if needed <= sliceBytes {
            for idx in heaps.indices {
                let heap = heaps[idx]
                if heap.maxAvailableSize(alignment: align) >= needed {
                    let allocated: MTLTexture? = autoreleasepool {
                        heap.makeTexture(descriptor: descriptor)
                    }
                    if let tex = allocated {
                        tex.label = "VRAM16.HotTex.\(label)"
                        let actual = tex.allocatedSize > 0 ? tex.allocatedSize : needed
                        heapTrackedBytes[idx] += actual
                        return (tex, idx, actual)
                    }
                }
            }
        }

        let dedicated: MTLTexture? = autoreleasepool {
            device.makeTexture(descriptor: descriptor)
        }
        if let tex = dedicated {
            tex.label = "VRAM16.HotTexDedicated.\(label)"
            let actual = tex.allocatedSize > 0 ? tex.allocatedSize : needed
            dedicatedUsedBytes += actual
            return (tex, nil, actual)
        }

        return nil
    }

    func releaseTexture(texture: MTLTexture, heapIndex: Int?, allocatedBytes: Int) {
        if let idx = heapIndex, idx < heaps.count {
            autoreleasepool {
                texture.makeAliasable()
            }
            heapTrackedBytes[idx] = max(0, heapTrackedBytes[idx] - allocatedBytes)
        } else {
            dedicatedUsedBytes = max(0, dedicatedUsedBytes - allocatedBytes)
        }
    }

    func shutdown() {
        heaps.removeAll()
        heapTrackedBytes.removeAll()
        dedicatedUsedBytes = 0
    }
}
