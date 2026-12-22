import Foundation
@preconcurrency import Metal

public final class VRAM16Manager: @unchecked Sendable {
    public let device: MTLDevice
    public let computeQueue: MTLCommandQueue
    public let transferQueue: MTLCommandQueue
    /// GPU-to-GPU mip demotion copies run here so they never wait behind queued PCIe uploads.
    public let demoteQueue: MTLCommandQueue
    /// Queue for compute-kernel texture uploads (see `textureUploadPath`)
    public let streamQueue: MTLCommandQueue

    /// How async texture prefetches move data over PCIe. Set it before streaming starts.
    ///
    /// On the Radeon Pro 5500M a render waits for every *blit* already queued, but overlaps a running
    /// compute upload, so `.compute` removes the render stall when frames are uncapped. With a frame cap
    /// and a per-frame budget, though, blits finish in each frame's idle time and move more data without
    /// using shader time: `.blit` gave better frame times and mip quality in every paced test (RESULTS.md
    /// Phase 7), so it is the default.
    public var textureUploadPath: VRAMTextureUploadPath = .blit
    private let uploadPipelines: TextureUploadPipelines?

    public let hotCapacityBytes: Int
    public let logicalCapacityBytes: Int

    private let hotPool: HotPool
    private let lock = NSLock()

    private var buffers: [UInt64: VRAMBuffer] = [:]
    private var textures: [UInt64: VRAMTexture] = [:]
    private var nextID: UInt64 = 1
    private var tick: UInt64 = 0
    private var logicalAllocatedBytes: Int = 0
    private var inFlightPrefetchBytes: Int = 0
    /// Compute-path texture uploads in flight (at most one; see `prefetchTextureMips`)
    private var computeUploadsInFlight: Int = 0

    // Telemetry
    private var cacheHits: UInt64 = 0
    private var cacheMisses: UInt64 = 0
    private var evictionsFree: UInt64 = 0
    private var evictionsDirty: UInt64 = 0
    private var bytesUploaded: UInt64 = 0
    private var bytesDownloaded: UInt64 = 0

    public init(config: VRAM16Config = VRAM16Config()) throws {
        let selectedDevice: MTLDevice?
        if config.preferDiscreteGPU {
            selectedDevice = MTLCopyAllDevices().first(where: { !$0.isLowPower && !$0.hasUnifiedMemory })
                ?? MTLCreateSystemDefaultDevice()
        } else {
            selectedDevice = MTLCreateSystemDefaultDevice()
        }

        guard let gpu = selectedDevice else {
            throw VRAM16Error.noCompatibleDevice
        }
        guard let cq = gpu.makeCommandQueue(), let tq = gpu.makeCommandQueue(), let dq = gpu.makeCommandQueue(),
              let sq = gpu.makeCommandQueue() else {
            throw VRAM16Error.allocationFailed(reason: "Could not create Metal command queues.")
        }

        self.device = gpu
        self.computeQueue = cq
        self.transferQueue = tq
        self.demoteQueue = dq
        dq.label = "VRAM16.DemoteQueue"
        self.streamQueue = sq
        sq.label = "VRAM16.StreamQueue"
        // If the upload kernels fail to build, every upload falls back to blits
        self.uploadPipelines = try? TextureUploadPipelines(device: gpu)

        let resolved = config.resolvedBudgets(for: gpu)
        self.hotCapacityBytes = resolved.hotBytes
        self.logicalCapacityBytes = resolved.logicalBytes
        self.hotPool = try HotPool(
            device: gpu,
            capacityBytes: resolved.hotBytes,
            sliceBytes: resolved.sliceBytes
        )
    }

    deinit {
        shutdown()
    }

    // MARK: - Logical Allocation & Release

    public func allocate(
        size: Int,
        access: VRAMAccessMode = .readWrite,
        priority: VRAMResidencyPriority = .normal,
        label: String = "buffer",
        zeroInitialize: Bool = false
    ) throws -> VRAMBuffer {
        guard size > 0 else {
            throw VRAM16Error.allocationFailed(reason: "Buffer size must be > 0.")
        }
        let maxLen = Int(device.maxBufferLength)
        guard size <= maxLen else {
            throw VRAM16Error.bufferTooLargeForDevice(requested: size, maxBufferLength: maxLen)
        }

        lock.lock()
        let available = logicalCapacityBytes - logicalAllocatedBytes
        guard size <= available else {
            let cap = logicalCapacityBytes
            lock.unlock()
            throw VRAM16Error.logicalBudgetExceeded(requested: size, available: available, limit: cap)
        }
        let id = nextID
        nextID += 1
        logicalAllocatedBytes += size
        lock.unlock()

        guard let shared = device.makeBuffer(length: size, options: .storageModeShared) else {
            lock.lock()
            logicalAllocatedBytes -= size
            lock.unlock()
            throw VRAM16Error.allocationFailed(reason: "Failed to allocate \(size / 1_048_576) MB shared backing.")
        }
        shared.label = "VRAM16.Cold.\(label)"

        if zeroInitialize {
            memset(shared.contents(), 0, size)
        }

        let vbuf = VRAMBuffer(
            id: id,
            label: label,
            size: size,
            accessMode: access,
            priority: priority,
            sharedBacking: shared
        )

        lock.lock()
        buffers[id] = vbuf
        lock.unlock()

        return vbuf
    }

    public func release(_ buffer: VRAMBuffer) {
        var pendingCmd: MTLCommandBuffer?
        lock.lock()
        pendingCmd = buffer.pendingPrefetchCmd
        lock.unlock()

        pendingCmd?.waitUntilCompleted()

        lock.lock()
        defer { lock.unlock() }
        guard !buffer.isReleased else { return }
        buffer.isReleased = true

        // While pinned (an active scope or lease), GPU work may still use its VRAM: free it at the last unpin
        if buffer.pinCount == 0 {
            freeHotLocked(buffer)
        }
        buffers.removeValue(forKey: buffer.id)
        logicalAllocatedBytes = max(0, logicalAllocatedBytes - buffer.size)
    }

    public func allocateTexture(
        _ descriptor: VRAMTextureDescriptor,
        zeroInitialize: Bool = false
    ) throws -> VRAMTexture {
        guard descriptor.width > 0, descriptor.height > 0 else {
            throw VRAM16Error.allocationFailed(reason: "Texture dimensions must be > 0.")
        }
        guard let formatLayout = VRAMTextureDescriptor.formatLayout(for: descriptor.pixelFormat) else {
            throw VRAM16Error.allocationFailed(reason: "Unsupported MTLPixelFormat \(descriptor.pixelFormat.rawValue).")
        }
        if formatLayout.isBlockCompressed && !device.supportsBCTextureCompression {
            throw VRAM16Error.allocationFailed(reason: "\(device.name) does not support BC texture compression.")
        }
        let layouts = VRAMTextureDescriptor.buildMipLayouts(
            width: descriptor.width,
            height: descriptor.height,
            format: formatLayout,
            mipmapped: descriptor.mipmapped
        )
        let byteSize = layouts.reduce(0) { $0 + $1.byteSize }
        let maxLen = Int(device.maxBufferLength)
        guard byteSize <= maxLen else {
            throw VRAM16Error.bufferTooLargeForDevice(requested: byteSize, maxBufferLength: maxLen)
        }

        lock.lock()
        let available = logicalCapacityBytes - logicalAllocatedBytes
        guard byteSize <= available else {
            let cap = logicalCapacityBytes
            lock.unlock()
            throw VRAM16Error.logicalBudgetExceeded(requested: byteSize, available: available, limit: cap)
        }
        let id = nextID
        nextID += 1
        logicalAllocatedBytes += byteSize
        lock.unlock()

        guard let shared = device.makeBuffer(length: byteSize, options: .storageModeShared) else {
            lock.lock()
            logicalAllocatedBytes -= byteSize
            lock.unlock()
            throw VRAM16Error.allocationFailed(reason: "Failed to allocate \(byteSize / 1_048_576) MB shared backing for texture.")
        }
        shared.label = "VRAM16.ColdTex.\(descriptor.label)"

        if zeroInitialize {
            memset(shared.contents(), 0, byteSize)
        }

        let vtex = VRAMTexture(
            id: id,
            descriptor: descriptor,
            formatLayout: formatLayout,
            mipLayouts: layouts,
            totalByteSize: byteSize,
            sharedBacking: shared
        )

        lock.lock()
        textures[id] = vtex
        lock.unlock()

        return vtex
    }

    public func release(_ texture: VRAMTexture) {
        var pendingCmd: MTLCommandBuffer?
        lock.lock()
        pendingCmd = texture.pendingPrefetchCmd
        lock.unlock()

        if let p = pendingCmd { waitForPending(p) }

        lock.lock()
        defer { lock.unlock() }
        guard !texture.isReleased else { return }
        texture.isReleased = true

        // While pinned (an active scope or lease), GPU work may still use its VRAM: free it at the last unpin
        if texture.pinCount == 0 {
            freeHotLocked(texture)
        }
        textures.removeValue(forKey: texture.id)
        logicalAllocatedBytes = max(0, logicalAllocatedBytes - texture.byteSize)
    }

    public func shutdown() {
        let allBuffers: [VRAMBuffer]
        let allTextures: [VRAMTexture]
        lock.lock()
        allBuffers = Array(buffers.values)
        allTextures = Array(textures.values)
        lock.unlock()

        for buf in allBuffers {
            buf.pendingPrefetchCmd?.waitUntilCompleted()
        }
        for tex in allTextures {
            if let p = tex.pendingPrefetchCmd { waitForPending(p) }
        }

        lock.lock()
        for buf in allBuffers where !buf.isReleased {
            buf.isReleased = true
            if let priv = buf.privateResident {
                hotPool.release(buffer: priv, heapIndex: buf.fromHeapIndex)
                buf.privateResident = nil
                buf.fromHeapIndex = nil
            }
        }
        for tex in allTextures where !tex.isReleased {
            tex.isReleased = true
            if let priv = tex.privateResident {
                hotPool.releaseTexture(texture: priv, heapIndex: tex.fromHeapIndex, allocatedBytes: tex.privateAllocatedBytes)
                tex.privateResident = nil
                tex.fromHeapIndex = nil
                tex.privateAllocatedBytes = 0
                tex.residentMipLevel = nil
            }
            if let pendingTex = tex.pendingUpgradeTexture {
                hotPool.releaseTexture(texture: pendingTex, heapIndex: tex.pendingUpgradeHeapIndex, allocatedBytes: tex.pendingUpgradeAllocatedBytes)
                tex.pendingUpgradeTexture = nil
            }
            for ret in tex.retiredTextures {
                hotPool.releaseTexture(texture: ret.texture, heapIndex: ret.heapIndex, allocatedBytes: ret.allocatedBytes)
            }
            tex.retiredTextures.removeAll()
        }
        buffers.removeAll()
        textures.removeAll()
        logicalAllocatedBytes = 0
        hotPool.shutdown()
        lock.unlock()
    }

    // MARK: - Host Memory Access

    public func writeHostData(_ buffer: VRAMBuffer, _ body: (UnsafeMutableRawPointer) throws -> Void) throws {
        var pending: MTLCommandBuffer?
        lock.lock()
        guard !buffer.isReleased else {
            lock.unlock()
            throw VRAM16Error.invalidAccess("Buffer \(buffer.label) has been released.")
        }
        pending = buffer.pendingPrefetchCmd
        lock.unlock()

        pending?.waitUntilCompleted()

        try body(buffer.sharedBacking.contents())

        lock.lock()
        buffer.isPrivateValid = false
        buffer.isPrivateDirty = false
        lock.unlock()
    }

    public func readHostData(_ buffer: VRAMBuffer, _ body: (UnsafeRawPointer) throws -> Void) throws {
        var pending: MTLCommandBuffer?
        var dirtyPrivate: MTLBuffer?

        lock.lock()
        guard !buffer.isReleased else {
            lock.unlock()
            throw VRAM16Error.invalidAccess("Buffer \(buffer.label) has been released.")
        }
        pending = buffer.pendingPrefetchCmd
        if buffer.isPrivateDirty, let priv = buffer.privateResident {
            buffer.pinCount += 1
            dirtyPrivate = priv
        }
        lock.unlock()

        pending?.waitUntilCompleted()

        if let priv = dirtyPrivate {
            defer {
                lock.lock()
                unpinLocked(buffer)
                lock.unlock()
            }
            try performBlitSync(from: priv, to: buffer.sharedBacking, size: buffer.size)
            lock.lock()
            buffer.isPrivateDirty = false
            bytesDownloaded += UInt64(buffer.size)
            lock.unlock()
        }

        try body(UnsafeRawPointer(buffer.sharedBacking.contents()))
    }

    public func writeHostTexture(_ texture: VRAMTexture, _ body: (UnsafeMutableRawPointer, Int) throws -> Void) throws {
        try writeHostTextureMip(texture, mipLevel: 0) { ptr, bpr, _, _ in
            try body(ptr, bpr)
        }
    }

    /// Writes host pixel bytes into a specific mip level (`0` = full resolution) of `texture`.
    /// `body` gets (pointer, bytesPerRow, width in pixels, rowCount). For BC formats the backing holds
    /// encoded 4×4 blocks: each row is one row of blocks and `rowCount` is the number of block rows.
    public func writeHostTextureMip(
        _ texture: VRAMTexture,
        mipLevel: Int,
        _ body: (UnsafeMutableRawPointer, Int, Int, Int) throws -> Void
    ) throws {
        guard mipLevel >= 0 && mipLevel < texture.mipCount else {
            throw VRAM16Error.invalidAccess("Invalid mipLevel \(mipLevel) for texture \(texture.label) (mipCount \(texture.mipCount)).")
        }
        var pending: MTLCommandBuffer?
        lock.lock()
        guard !texture.isReleased else {
            lock.unlock()
            throw VRAM16Error.invalidAccess("Texture \(texture.label) has been released.")
        }
        pending = texture.pendingPrefetchCmd
        lock.unlock()

        if let p = pending { waitForPending(p) }

        let layout = texture.mipLayouts[mipLevel]
        let ptr = texture.sharedBacking.contents().advanced(by: layout.offset)
        try body(ptr, layout.bytesPerRow, layout.width, layout.rowCount)

        lock.lock()
        texture.isPrivateValid = false
        texture.isPrivateDirty = false
        lock.unlock()
    }

    public func readHostTexture(_ texture: VRAMTexture, _ body: (UnsafeRawPointer, Int) throws -> Void) throws {
        var pending: MTLCommandBuffer?
        var dirtyPrivate: MTLTexture?

        lock.lock()
        guard !texture.isReleased else {
            lock.unlock()
            throw VRAM16Error.invalidAccess("Texture \(texture.label) has been released.")
        }
        pending = texture.pendingPrefetchCmd
        if texture.isPrivateDirty, let priv = texture.privateResident {
            texture.pinCount += 1
            dirtyPrivate = priv
        }
        lock.unlock()

        if let p = pending { waitForPending(p) }

        if let priv = dirtyPrivate {
            defer {
                lock.lock()
                unpinLocked(texture)
                lock.unlock()
            }
            try performTextureDownloadSync(from: priv, to: texture)
            lock.lock()
            texture.isPrivateDirty = false
            bytesDownloaded += UInt64(texture.byteSize)
            lock.unlock()
        }

        try body(UnsafeRawPointer(texture.sharedBacking.contents()), texture.bytesPerRow)
    }

    // MARK: - Async Prefetch

    /// Asynchronously promotes cold buffers into the Private GDDR6 hot tier on `transferQueue`.
    /// Non-blocking unless a dirty LRU victim needs writeback before space is freed.
    /// Call it *after* committing the GPU work it should overlap (or use `commit(_:thenPrefetch:)`):
    /// work committed after this blit waits for it to finish.
    public func prefetch(_ rawTargets: [VRAMBuffer]) throws {
        guard !rawTargets.isEmpty else { return }
        var seenIDs: Set<UInt64> = []
        let targets = rawTargets.filter { seenIDs.insert($0.id).inserted }

        var toUpload: [(VRAMBuffer, MTLBuffer)] = []

        // Pin all targets while preparing space so they cannot evict one another
        lock.lock()
        tick += 1
        let now = tick
        for buf in targets {
            guard !buf.isReleased else {
                lock.unlock()
                throw VRAM16Error.invalidAccess("Cannot prefetch released buffer \(buf.label).")
            }
            buf.lastUsedTick = now
            buf.pinCount += 1
        }
        lock.unlock()

        var keepPinnedForAsync: Set<UInt64> = []
        defer {
            lock.lock()
            for buf in targets where !keepPinnedForAsync.contains(buf.id) {
                unpinLocked(buf)
            }
            lock.unlock()
        }

        for buf in targets {
            // Wait if an earlier prefetch was already running on this buffer
            var existingPending: MTLCommandBuffer?
            lock.lock()
            existingPending = buf.pendingPrefetchCmd
            lock.unlock()
            existingPending?.waitUntilCompleted()

            lock.lock()
            let needsAlloc = (buf.privateResident == nil)
            let needsUpload = needsAlloc || !buf.isPrivateValid
            lock.unlock()

            if !needsUpload {
                continue
            }

            if needsAlloc {
                let priv = try allocateHotWithEviction(for: buf)
                toUpload.append((buf, priv))
            } else if let priv = buf.privateResident {
                toUpload.append((buf, priv))
            }
        }

        guard !toUpload.isEmpty else { return }

        guard let cmd = transferQueue.makeCommandBuffer(),
              let blit = cmd.makeBlitCommandEncoder() else {
            throw VRAM16Error.gpuCommandFailed("Failed to create prefetch blit encoder.")
        }
        cmd.label = "VRAM16.AsyncPrefetch"

        var totalBytes: UInt64 = 0
        for (buf, priv) in toUpload {
            blit.copy(
                from: buf.sharedBacking,
                sourceOffset: 0,
                to: priv,
                destinationOffset: 0,
                size: buf.size
            )
            totalBytes += UInt64(buf.size)
        }
        blit.endEncoding()

        lock.lock()
        for (buf, _) in toUpload {
            buf.pendingPrefetchCmd = cmd
            keepPinnedForAsync.insert(buf.id)
        }
        lock.unlock()

        let uploadedBuffers = toUpload.map(\.0)
        let uploadedTotal = totalBytes

        cmd.addCompletedHandler { [weak self] completed in
            guard let self else { return }
            self.lock.lock()
            if completed.status == .completed {
                self.bytesUploaded += uploadedTotal
                for buf in uploadedBuffers {
                    buf.isPrivateValid = true
                    buf.isPrivateDirty = false
                    if buf.pendingPrefetchCmd === completed {
                        buf.pendingPrefetchCmd = nil
                    }
                    unpinLocked(buf)
                }
            } else {
                for buf in uploadedBuffers {
                    if buf.pendingPrefetchCmd === completed {
                        buf.pendingPrefetchCmd = nil
                    }
                    unpinLocked(buf)
                }
            }
            self.lock.unlock()
        }

        cmd.commit()
    }

    /// Commits `commandBuffer`, then prefetches `next` (including any dirty writeback that makes room).
    ///
    /// Use this instead of calling `prefetch` before committing the current work. On this driver
    /// (Radeon Pro 5500M), GPU work committed *after* a blit waits for that blit to finish, even on
    /// another queue. A blit committed after the work runs alongside it on the copy engine
    /// (measured 1.85× overlap vs 0.98× in `probes/compute_overlap.swift`).
    /// Buffers that `commandBuffer` uses must still be pinned (for example, call this inside
    /// `withResident`), so the eviction that makes room for `next` cannot pick them.
    public func commit(_ commandBuffer: MTLCommandBuffer, thenPrefetch next: [VRAMBuffer]) throws {
        commandBuffer.commit()
        try prefetch(next)
    }

    // MARK: - Residency Scope (Sync & Async)

    /// Ensures all `targets` are resident in Private GDDR6, pins them for the duration of `body`,
    /// passes their `.storageModePrivate` MTLBuffers in order, and unpins on exit.
    /// Use this when `body` waits for GPU completion (or reads/writes synchronously).
    public func withResident(
        _ targets: [VRAMBuffer],
        mutable: Set<UInt64> = [],
        _ body: ([MTLBuffer]) throws -> Void
    ) throws {
        let privBuffers = try prepareResidentAndPin(targets, mutable: mutable)
        defer { unpin(targets) }
        try body(privBuffers)
    }

    /// Ensures all `targets` are resident in Private GDDR6, pins them until `commandBuffer` completes,
    /// invokes `encode` with the private `[MTLBuffer]`s, and commits or lets you commit `commandBuffer`.
    /// Note: Caller must commit `commandBuffer` (it unpins automatically in `addCompletedHandler`).
    public func withResidentAsync(
        _ targets: [VRAMBuffer],
        mutable: Set<UInt64> = [],
        commandBuffer: MTLCommandBuffer,
        _ encode: ([MTLBuffer]) throws -> Void
    ) throws {
        let privBuffers = try prepareResidentAndPin(targets, mutable: mutable)
        commandBuffer.addCompletedHandler { [weak self] _ in
            self?.unpin(targets)
        }
        do {
            try encode(privBuffers)
        } catch {
            // If encoding failed before commit, unpin immediately
            unpin(targets)
            throw error
        }
    }

    // MARK: - Texture Async Prefetch, Mip-Level Streaming & Residency Scope

    public func prefetchTextures(_ targets: [VRAMTexture]) throws {
        _ = try prefetchTextureMips(targets.map { ($0, 0) })
    }

    /// Asynchronously promotes or upgrades textures to `targetMip` (0 = full resolution).
    /// When upgrading an already-resident coarser mip, the coarser `MTLTexture` stays valid
    /// and renderable with zero stall until the async upload finishes and swaps atomically.
    ///
    /// Requests are served in order, so list the most important first. `maxBatchBytes` caps the
    /// PCIe bytes this call queues: requests that do not fit are skipped (the first one queued is always
    /// allowed, even if larger) and smaller ones later in the list still fill the remainder. The in-flight
    /// window (a quarter of the hot tier, clamped to 128–512 MB of unfinished uploads) also applies. On drivers
    /// where later GPU work waits for queued uploads, a small per-frame budget bounds that wait.
    ///
    /// With `textureUploadPath == .compute`, at most one upload is in flight: while it runs, this
    /// returns 0 without queuing anything, so call it every frame with the current priorities. On the
    /// Radeon Pro 5500M a render overlaps the compute upload that is running, but waits for any queued
    /// behind it (probes/compute_upload_shape.swift: 26 ms render wait with uploads queued back to back,
    /// 0.15 ms with one in flight).
    ///
    /// Returns the PCIe bytes queued by this call (0 if nothing needed or fit).
    @discardableResult
    public func prefetchTextureMips(
        _ rawRequests: [(texture: VRAMTexture, targetMip: Int)],
        maxBatchBytes: Int? = nil
    ) throws -> Int {
        guard !rawRequests.isEmpty else { return 0 }

        // Deduplicate by texture ID, keeping the finest (smallest) requested mip level
        var dedupMap: [UInt64: (texture: VRAMTexture, targetMip: Int)] = [:]
        var dedupOrder: [UInt64] = []
        for (tex, mip) in rawRequests {
            if let existing = dedupMap[tex.id] {
                dedupMap[tex.id] = (tex, min(existing.targetMip, mip))
            } else {
                dedupMap[tex.id] = (tex, mip)
                dedupOrder.append(tex.id)
            }
        }
        let requests = dedupOrder.compactMap { dedupMap[$0] }

        if textureUploadPath == .compute && uploadPipelines != nil {
            lock.lock()
            let busy = computeUploadsInFlight > 0
            lock.unlock()
            if busy { return 0 } // one upload in flight at a time keeps renders overlapping it
        }

        var toUpload: [TextureUploadJob] = []
        let targets = requests.map(\.texture)

        lock.lock()
        tick += 1
        let now = tick
        for tex in targets {
            guard !tex.isReleased else {
                lock.unlock()
                throw VRAM16Error.invalidAccess("Cannot prefetch released texture \(tex.label).")
            }
            tex.lastUsedTick = now
            tex.pinCount += 1
        }
        lock.unlock()

        var keepPinnedForAsync: Set<UInt64> = []
        defer {
            lock.lock()
            for tex in targets where !keepPinnedForAsync.contains(tex.id) {
                unpinLocked(tex)
                releaseRetiredIfUnpinnedLocked(tex)
            }
            lock.unlock()
        }

        let maxPrefetchWindow = min(512 * 1024 * 1024, max(128 * 1024 * 1024, hotCapacityBytes / 4))
        var plannedBatchBytes = 0

        for (tex, rawMip) in requests {
            let targetMip = tex.clampedMipLevel(rawMip)

            lock.lock()
            let curInFlight = inFlightPrefetchBytes
            let existingPending = tex.pendingPrefetchCmd
            let curResident = tex.privateResident
            let curMip = tex.residentMipLevel
            let valid = tex.isPrivateValid
            lock.unlock()

            if existingPending != nil {
                // Skip if an async prefetch is already in flight for this texture
                continue
            }
            if curResident != nil, valid, let cm = curMip, cm <= targetMip {
                // Already resident at requested or finer mip level
                continue
            }

            // An upgrade only sends the new finer levels over PCIe; the rest are copied in VRAM.
            let reuseMip: Int? = (curResident != nil && valid) ? curMip : nil
            let uploadBytes = pcieUploadBytes(tex, startMip: targetMip, reuseMip: reuseMip)
            if curInFlight + plannedBatchBytes > 0 && curInFlight + plannedBatchBytes + uploadBytes > maxPrefetchWindow {
                // Self-throttle async DMA window so fast render loops never pile up gigabytes of queued PCIe blits
                break
            }
            if let budget = maxBatchBytes, plannedBatchBytes > 0, plannedBatchBytes + uploadBytes > budget {
                // Does not fit the remaining budget: skip it, but keep filling with smaller requests.
                // (Stopping here would starve cheap upgrades behind one big one; the skipped
                // request is still near the front of the caller's priority list next frame.)
                continue
            }

            if curResident != nil && valid {
                // Upgrade in background while keeping current coarser mip valid!
                let alloc: (texture: MTLTexture, heapIndex: Int?, allocatedBytes: Int)
                do {
                    alloc = try allocateHotTextureSlotWithEviction(for: tex, startMip: targetMip, maxVictimPriority: .normal)
                } catch VRAM16Error.hotPoolExhausted {
                    break
                }
                lock.lock()
                tex.pendingUpgradeTexture = alloc.texture
                tex.pendingUpgradeHeapIndex = alloc.heapIndex
                tex.pendingUpgradeAllocatedBytes = alloc.allocatedBytes
                tex.pendingUpgradeMipLevel = targetMip
                lock.unlock()
                plannedBatchBytes += uploadBytes
                let reuse: (texture: MTLTexture, mip: Int)? = {
                    guard let old = curResident, let cm = curMip else { return nil }
                    return (old, cm)
                }()
                toUpload.append(TextureUploadJob(tex: tex, dest: alloc.texture, targetMip: targetMip, isUpgrade: true, bytes: uploadBytes, reuse: reuse))
            } else {
                // Cold or invalidated: allocate primary slot at targetMip
                let priv: MTLTexture
                if let existing = curResident, curMip == targetMip {
                    priv = existing
                } else {
                    if let old = curResident {
                        lock.lock()
                        hotPool.releaseTexture(texture: old, heapIndex: tex.fromHeapIndex, allocatedBytes: tex.privateAllocatedBytes)
                        tex.privateResident = nil
                        tex.fromHeapIndex = nil
                        tex.privateAllocatedBytes = 0
                        tex.residentMipLevel = nil
                        lock.unlock()
                    }
                    let alloc: (texture: MTLTexture, heapIndex: Int?, allocatedBytes: Int)
                    do {
                        alloc = try allocateHotTextureSlotWithEviction(for: tex, startMip: targetMip, maxVictimPriority: .normal)
                    } catch VRAM16Error.hotPoolExhausted {
                        break
                    }
                    lock.lock()
                    tex.privateResident = alloc.texture
                    tex.fromHeapIndex = alloc.heapIndex
                    tex.privateAllocatedBytes = alloc.allocatedBytes
                    tex.residentMipLevel = targetMip
                    lock.unlock()
                    priv = alloc.texture
                }
                plannedBatchBytes += uploadBytes
                toUpload.append(TextureUploadJob(tex: tex, dest: priv, targetMip: targetMip, isUpgrade: false, bytes: uploadBytes, reuse: nil))
            }
        }

        guard !toUpload.isEmpty else { return 0 }

        // Split the batch by how each format can be uploaded; each group is its own GPU submission
        var groups: [TextureUploadClass: [TextureUploadJob]] = [:]
        for job in toUpload {
            groups[uploadClass(for: job), default: []].append(job)
        }
        var queued = 0
        for cls in [TextureUploadClass.compute, .bcHybrid, .blit] {
            guard let jobs = groups[cls] else { continue }
            // The pins pass to the in-flight upload (its completion, or a failed submit, releases them)
            for job in jobs { keepPinnedForAsync.insert(job.tex.id) }
            queued += try submitAsyncTextureUploads(jobs, as: cls)
        }
        return queued
    }

    // MARK: - Async Texture Upload Submission

    private func uploadClass(for job: TextureUploadJob) -> TextureUploadClass {
        guard textureUploadPath == .compute, let pipes = uploadPipelines else { return .blit }
        if job.tex.formatLayout.isBlockCompressed { return .bcHybrid }
        if pipes.uploadPipeline(for: job.tex.pixelFormat) != nil, job.dest.usage.contains(.shaderWrite) { return .compute }
        return .blit
    }

    /// Encodes and commits one upload group. Returns the PCIe bytes queued.
    private func submitAsyncTextureUploads(_ jobs: [TextureUploadJob], as requested: TextureUploadClass) throws -> Int {
        var cls = requested
        var staging: (buffer: MTLBuffer, heapIndex: Int?)?
        if cls == .bcHybrid {
            let stagingBytes = jobs.reduce(0) { $0 + pcieUploadBytes($1.tex, startMip: $1.targetMip, reuseMip: $1.reuse?.mip) }
            lock.lock()
            staging = stagingBytes > 0 ? hotPool.allocate(size: stagingBytes, label: "VRAM16.BCStaging") : nil
            lock.unlock()
            if staging == nil && stagingBytes > 0 { cls = .blit } // no VRAM for staging: plain blit
        }

        func failSubmit(_ message: String) -> Error {
            lock.lock()
            finishTextureUploadsLocked(jobs, succeeded: false, completed: nil)
            if let st = staging { hotPool.release(buffer: st.buffer, heapIndex: st.heapIndex) }
            lock.unlock()
            return VRAM16Error.gpuCommandFailed(message)
        }

        var bytes = 0
        let finalCmd: MTLCommandBuffer
        var computeLeg: MTLCommandBuffer?
        switch cls {
        case .blit:
            guard let cmd = transferQueue.makeCommandBuffer(), let blit = cmd.makeBlitCommandEncoder() else {
                throw failSubmit("Failed to create texture prefetch blit encoder.")
            }
            cmd.label = "VRAM16.AsyncTextureMipPrefetch"
            for job in jobs {
                bytes += encodeTextureUpload(blit: blit, texture: job.tex, destination: job.dest,
                                             startMip: job.targetMip, reuse: job.reuse)
            }
            blit.endEncoding()
            finalCmd = cmd

        case .compute:
            guard let pipes = uploadPipelines, let cmd = streamQueue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else {
                throw failSubmit("Failed to create compute texture upload encoder.")
            }
            cmd.label = "VRAM16.ComputeTextureUpload"
            for job in jobs {
                guard let sent = encodeComputeTextureUpload(enc, pipes, job) else {
                    enc.endEncoding()
                    throw failSubmit("Failed to create a mip-level view for \(job.tex.label).")
                }
                bytes += sent
            }
            enc.endEncoding()
            finalCmd = cmd

        case .bcHybrid:
            // Leg 1 (PCIe, compute): system RAM -> VRAM staging. Leg 2 (VRAM-local blit): staging and
            // reused coarse levels -> texture, committed only once leg 1 completes, so no blit ever
            // sits queued behind PCIe work (a render waits for every blit already queued).
            guard let pipes = uploadPipelines, let st = staging,
                  let ccmd = streamQueue.makeCommandBuffer(), let enc = ccmd.makeComputeCommandEncoder(),
                  let bcmd = transferQueue.makeCommandBuffer(), let blit = bcmd.makeBlitCommandEncoder() else {
                throw failSubmit("Failed to create BC staging upload encoders.")
            }
            ccmd.label = "VRAM16.BCStagingUpload"
            bcmd.label = "VRAM16.BCStagingToTexture"
            var stagingOffset = 0
            enc.setComputePipelineState(pipes.copyBytes)
            for job in jobs {
                let levels = min(job.dest.mipmapLevelCount, job.tex.mipCount - job.targetMip)
                for lvl in 0..<levels {
                    let absLevel = job.targetMip + lvl
                    let layout = job.tex.mipLayouts[absLevel]
                    let size = MTLSize(width: layout.width, height: layout.height, depth: 1)
                    if let reuse = job.reuse, absLevel >= reuse.mip, absLevel - reuse.mip < reuse.texture.mipmapLevelCount {
                        blit.copy(from: reuse.texture, sourceSlice: 0, sourceLevel: absLevel - reuse.mip,
                                  sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0), sourceSize: size, to: job.dest,
                                  destinationSlice: 0, destinationLevel: lvl, destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
                        continue
                    }
                    // Layout sizes and offsets are multiples of 256 bytes, so 16-byte words cover them exactly
                    enc.setBuffer(job.tex.sharedBacking, offset: layout.offset, index: 0)
                    enc.setBuffer(st.buffer, offset: stagingOffset, index: 1)
                    enc.dispatchThreads(MTLSize(width: layout.byteSize / 16, height: 1, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    blit.copy(from: st.buffer, sourceOffset: stagingOffset, sourceBytesPerRow: layout.bytesPerRow,
                              sourceBytesPerImage: layout.byteSize, sourceSize: size, to: job.dest,
                              destinationSlice: 0, destinationLevel: lvl, destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
                    stagingOffset += layout.byteSize
                    bytes += layout.byteSize
                }
            }
            enc.endEncoding()
            blit.endEncoding()
            finalCmd = bcmd
            computeLeg = ccmd
        }

        let isComputeUpload = cls != .blit
        lock.lock()
        inFlightPrefetchBytes += bytes
        if isComputeUpload { computeUploadsInFlight += 1 }
        for job in jobs { job.tex.pendingPrefetchCmd = finalCmd }
        lock.unlock()

        let batchBytes = bytes
        let leg1 = computeLeg
        let stagingToFree = staging
        finalCmd.addCompletedHandler { [weak self] completed in
            guard let self else { return }
            let ok = completed.status == .completed && (leg1.map { $0.status == .completed } ?? true)
            self.lock.lock()
            self.inFlightPrefetchBytes = max(0, self.inFlightPrefetchBytes - batchBytes)
            if isComputeUpload { self.computeUploadsInFlight = max(0, self.computeUploadsInFlight - 1) }
            if ok { self.bytesUploaded += UInt64(batchBytes) }
            self.finishTextureUploadsLocked(jobs, succeeded: ok, completed: completed)
            if let st = stagingToFree { self.hotPool.release(buffer: st.buffer, heapIndex: st.heapIndex) }
            self.lock.unlock()
        }
        if let ccmd = computeLeg {
            ccmd.addCompletedHandler { _ in finalCmd.commit() }
            ccmd.commit()
        } else {
            finalCmd.commit()
        }
        return batchBytes
    }

    /// Swaps finished uploads in (or rolls them back) and drops their pins. Caller holds `lock`.
    private func finishTextureUploadsLocked(_ jobs: [TextureUploadJob], succeeded: Bool, completed: MTLCommandBuffer?) {
        for job in jobs {
            let tex = job.tex
            if succeeded {
                if job.isUpgrade, let upgraded = tex.pendingUpgradeTexture {
                    if let old = tex.privateResident {
                        tex.retiredTextures.append((old, tex.fromHeapIndex, tex.privateAllocatedBytes))
                    }
                    tex.privateResident = upgraded
                    tex.fromHeapIndex = tex.pendingUpgradeHeapIndex
                    tex.privateAllocatedBytes = tex.pendingUpgradeAllocatedBytes
                    tex.residentMipLevel = job.targetMip
                    tex.pendingUpgradeTexture = nil
                    tex.pendingUpgradeHeapIndex = nil
                    tex.pendingUpgradeAllocatedBytes = 0
                    tex.pendingUpgradeMipLevel = nil
                }
                tex.isPrivateValid = true
                tex.isPrivateDirty = false
            } else if job.isUpgrade, let upgraded = tex.pendingUpgradeTexture {
                hotPool.releaseTexture(texture: upgraded, heapIndex: tex.pendingUpgradeHeapIndex,
                                       allocatedBytes: tex.pendingUpgradeAllocatedBytes)
                tex.pendingUpgradeTexture = nil
                tex.pendingUpgradeHeapIndex = nil
                tex.pendingUpgradeAllocatedBytes = 0
                tex.pendingUpgradeMipLevel = nil
            }
            if let completed, tex.pendingPrefetchCmd === completed {
                tex.pendingPrefetchCmd = nil
            }
            unpinLocked(tex)
        }
    }

    /// Compute-kernel fill of `job.dest`: PCIe levels are read straight from the shared backing,
    /// reused coarse levels are copied VRAM-to-VRAM by a kernel (no blit). Returns PCIe bytes, or nil
    /// if a level view could not be made.
    private func encodeComputeTextureUpload(_ enc: MTLComputeCommandEncoder, _ pipes: TextureUploadPipelines,
                                            _ job: TextureUploadJob) -> Int? {
        guard let upload = pipes.uploadPipeline(for: job.tex.pixelFormat) else { return nil }
        let bpp = job.tex.formatLayout.bytesPerBlock
        let levels = min(job.dest.mipmapLevelCount, job.tex.mipCount - job.targetMip)
        var pcieBytes = 0
        for lvl in 0..<levels {
            let absLevel = job.targetMip + lvl
            let layout = job.tex.mipLayouts[absLevel]
            guard let dstView = job.dest.makeTextureView(pixelFormat: job.dest.pixelFormat, textureType: .type2D,
                                                         levels: lvl..<(lvl + 1), slices: 0..<1) else { return nil }
            if let reuse = job.reuse, absLevel >= reuse.mip, absLevel - reuse.mip < reuse.texture.mipmapLevelCount {
                let srcLevel = absLevel - reuse.mip
                guard let srcView = reuse.texture.makeTextureView(pixelFormat: reuse.texture.pixelFormat, textureType: .type2D,
                                                                  levels: srcLevel..<(srcLevel + 1), slices: 0..<1) else { return nil }
                enc.setComputePipelineState(pipes.copyTexture)
                enc.setTexture(srcView, index: 0)
                enc.setTexture(dstView, index: 1)
            } else {
                var params = SIMD3<UInt32>(UInt32(layout.bytesPerRow / bpp), UInt32(layout.width), UInt32(layout.height))
                enc.setComputePipelineState(upload)
                enc.setBuffer(job.tex.sharedBacking, offset: layout.offset, index: 0)
                enc.setBytes(&params, length: MemoryLayout<SIMD3<UInt32>>.stride, index: 1)
                enc.setTexture(dstView, index: 0)
                pcieBytes += layout.byteSize
            }
            enc.dispatchThreads(MTLSize(width: layout.width, height: layout.height, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        }
        return pcieBytes
    }

    /// Waits for an upload or demotion. A BC upload's final blit is committed only after its compute
    /// leg completes, so wait for it to be committed before waiting on it.
    private func waitForPending(_ cmd: MTLCommandBuffer) {
        while cmd.status == .notEnqueued || cmd.status == .enqueued {
            usleep(100)
        }
        cmd.waitUntilCompleted()
    }

    /// Demotes resident read-only textures to a coarser mip level via GPU-to-GPU GDDR6 blit
    /// (zero PCIe traffic) on a dedicated `demoteQueue`, so it never queues behind PCIe uploads.
    ///
    /// By default this is asynchronous: the finer texture stays resident and renderable until the
    /// copy completes, then the coarser copy is swapped in and the fine one is released to `HotPool`.
    /// Textures with an upload or demotion already in flight are skipped (retry next frame).
    /// Pass `waitUntilCompleted: true` to block until the swap is done and memory is freed.
    /// Returns how many textures were demoted (or queued for demotion); skipped ones are not counted.
    @discardableResult
    public func demoteTextureMips(
        _ rawRequests: [(texture: VRAMTexture, targetMip: Int)],
        waitUntilCompleted: Bool = false
    ) throws -> Int {
        guard !rawRequests.isEmpty else { return 0 }
        var dedupMap: [UInt64: (texture: VRAMTexture, targetMip: Int)] = [:]
        var dedupOrder: [UInt64] = []
        for (tex, mip) in rawRequests {
            if let existing = dedupMap[tex.id] {
                dedupMap[tex.id] = (tex, max(existing.targetMip, mip))
            } else {
                dedupMap[tex.id] = (tex, mip)
                dedupOrder.append(tex.id)
            }
        }
        let requests = dedupOrder.compactMap { dedupMap[$0] }

        struct DemoteWork {
            let tex: VRAMTexture
            let srcTex: MTLTexture
            let srcMip: Int
            let dstTex: MTLTexture
            let dstHeap: Int?
            let dstBytes: Int
            let targetMip: Int
        }

        var work: [DemoteWork] = []
        var pinnedForDemote: [VRAMTexture] = []
        // Textures whose pin is handed over to the in-flight demotion (released on completion)
        var keepPinnedForAsync: Set<UInt64> = []

        defer {
            lock.lock()
            for tex in pinnedForDemote where !keepPinnedForAsync.contains(tex.id) {
                unpinLocked(tex)
                releaseRetiredIfUnpinnedLocked(tex)
            }
            lock.unlock()
        }

        for (tex, rawMip) in requests {
            let targetMip = tex.clampedMipLevel(rawMip)
            var pending: MTLCommandBuffer?
            lock.lock()
            pending = tex.pendingPrefetchCmd
            lock.unlock()
            if let pending {
                // Async mode never blocks the caller on PCIe uploads: skip and let the next call retry.
                guard waitUntilCompleted else { continue }
                waitForPending(pending)
            }

            lock.lock()
            guard !tex.isReleased,
                  !tex.isPrivateDirty,
                  tex.pinCount == 0,
                  tex.pendingPrefetchCmd == nil,
                  let curTex = tex.privateResident,
                  let curMip = tex.residentMipLevel,
                  tex.isPrivateValid,
                  curMip < targetMip else {
                lock.unlock()
                continue
            }
            tex.pinCount += 1
            pinnedForDemote.append(tex)
            lock.unlock()

            let alloc: (texture: MTLTexture, heapIndex: Int?, allocatedBytes: Int)
            do {
                alloc = try allocateHotTextureSlotWithEviction(for: tex, startMip: targetMip, maxVictimPriority: .normal)
            } catch VRAM16Error.hotPoolExhausted {
                continue
            }
            work.append(DemoteWork(
                tex: tex,
                srcTex: curTex,
                srcMip: curMip,
                dstTex: alloc.texture,
                dstHeap: alloc.heapIndex,
                dstBytes: alloc.allocatedBytes,
                targetMip: targetMip
            ))
        }

        guard !work.isEmpty else { return 0 }

        func releaseDestinationsLocked() {
            for item in work {
                hotPool.releaseTexture(texture: item.dstTex, heapIndex: item.dstHeap, allocatedBytes: item.dstBytes)
            }
        }

        guard let cmd = demoteQueue.makeCommandBuffer(),
              let blit = cmd.makeBlitCommandEncoder() else {
            lock.lock()
            releaseDestinationsLocked()
            lock.unlock()
            throw VRAM16Error.gpuCommandFailed("Failed to create GPU-to-GPU mip demotion blit.")
        }
        cmd.label = "VRAM16.MipDemote"

        for item in work {
            let copyLevels = min(item.dstTex.mipmapLevelCount, item.tex.mipCount - item.targetMip)
            for lvl in 0..<copyLevels {
                let layout = item.tex.mipLayouts[item.targetMip + lvl]
                blit.copy(
                    from: item.srcTex,
                    sourceSlice: 0,
                    sourceLevel: (item.targetMip + lvl) - item.srcMip,
                    sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                    sourceSize: MTLSize(width: layout.width, height: layout.height, depth: 1),
                    to: item.dstTex,
                    destinationSlice: 0,
                    destinationLevel: lvl,
                    destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
                )
            }
        }
        blit.endEncoding()

        let finishedWork = work
        // Swap in the coarse copies (or roll back on failure). Caller must hold `lock`.
        let finishLocked: @Sendable (MTLCommandBuffer) -> Void = { [unowned self] completed in
            let ok = completed.status == .completed
            for item in finishedWork {
                let tex = item.tex
                if ok {
                    tex.retiredTextures.append((item.srcTex, tex.fromHeapIndex, tex.privateAllocatedBytes))
                    tex.privateResident = item.dstTex
                    tex.fromHeapIndex = item.dstHeap
                    tex.privateAllocatedBytes = item.dstBytes
                    tex.residentMipLevel = item.targetMip
                    tex.isPrivateValid = true
                } else {
                    self.hotPool.releaseTexture(texture: item.dstTex, heapIndex: item.dstHeap, allocatedBytes: item.dstBytes)
                }
                if tex.pendingPrefetchCmd === completed {
                    tex.pendingPrefetchCmd = nil
                }
                unpinLocked(tex)
                self.releaseRetiredIfUnpinnedLocked(tex)
            }
        }

        // Hand each texture's pin to the in-flight command; mark it busy so prefetch/demote skip it
        // while renders keep using the still-resident finer texture.
        lock.lock()
        for item in work {
            item.tex.pendingPrefetchCmd = cmd
            keepPinnedForAsync.insert(item.tex.id)
        }
        lock.unlock()

        if waitUntilCompleted {
            cmd.commit()
            cmd.waitUntilCompleted()
            lock.lock()
            finishLocked(cmd)
            lock.unlock()
            if cmd.status != .completed {
                throw VRAM16Error.gpuCommandFailed("Mip demotion failed: \(String(describing: cmd.error))")
            }
        } else {
            cmd.addCompletedHandler { [weak self] completed in
                guard let self else { return }
                self.lock.lock()
                finishLocked(completed)
                self.lock.unlock()
            }
            cmd.commit()
        }
        return work.count
    }

    public func withResidentTextures(
        _ targets: [VRAMTexture],
        mutable: Set<UInt64> = [],
        _ body: ([MTLTexture]) throws -> Void
    ) throws {
        let reqs = targets.map { ($0, 0, false) }
        let privTextures = try prepareResidentTextureMipsAndPin(reqs, mutable: mutable)
        defer { unpinTextures(targets) }
        try body(privTextures)
    }

    /// Simultaneously pins both buffers and mip-requested textures in GDDR6 for render/compute passes.
    /// When `allowLowerMipFallback` is true, any already-resident coarser mip is returned immediately
    /// without stalling on an in-flight async upgrade.
    ///
    /// The pins end when `body` returns, so GPU work using these resources must have completed by then.
    /// To record or submit work later, use `acquireResident(textures:buffers:mutableIDs:)` instead.
    public func withResidentTextureMips(
        _ textureRequests: [(texture: VRAMTexture, targetMip: Int, allowLowerMipFallback: Bool)],
        buffers bufferTargets: [VRAMBuffer] = [],
        mutableIDs: Set<UInt64> = [],
        _ body: ([MTLBuffer], [MTLTexture]) throws -> Void
    ) throws {
        let privBuffers = bufferTargets.isEmpty ? [] : try prepareResidentAndPin(bufferTargets, mutable: mutableIDs)
        defer {
            if !bufferTargets.isEmpty { unpin(bufferTargets) }
        }
        let texTargets = textureRequests.map(\.texture)
        let privTextures = textureRequests.isEmpty ? [] : try prepareResidentTextureMipsAndPin(textureRequests, mutable: mutableIDs)
        defer {
            if !texTargets.isEmpty { unpinTextures(texTargets) }
        }
        try body(privBuffers, privTextures)
    }

    /// Simultaneously pins both buffers and textures in GDDR6 for render/compute passes.
    public func withResidentResources(
        buffers bufferTargets: [VRAMBuffer] = [],
        textures textureTargets: [VRAMTexture] = [],
        mutableIDs: Set<UInt64> = [],
        _ body: ([MTLBuffer], [MTLTexture]) throws -> Void
    ) throws {
        let reqs = textureTargets.map { ($0, 0, false) }
        try withResidentTextureMips(reqs, buffers: bufferTargets, mutableIDs: mutableIDs, body)
    }

    // MARK: - Residency Leases

    /// Makes the resources resident and pins them until the returned lease is released, for engines
    /// that record GPU work now and submit it later. While the lease is held:
    /// - the resources are never evicted, and their VRAM is never reused, even if they are released;
    /// - the returned `MTLBuffer` / `MTLTexture` objects stay valid. An async upgrade or demotion may
    ///   swap in a new texture for later calls, but the leased one is kept until the lease ends.
    /// Release with `lease.release(after: commandBuffer)` for the last command buffer that uses them.
    public func acquireResident(
        textures textureRequests: [(texture: VRAMTexture, targetMip: Int, allowLowerMipFallback: Bool)] = [],
        buffers bufferTargets: [VRAMBuffer] = [],
        mutableIDs: Set<UInt64> = []
    ) throws -> VRAM16ResidencyLease {
        let privBuffers = bufferTargets.isEmpty ? [] : try prepareResidentAndPin(bufferTargets, mutable: mutableIDs)
        let privTextures: [MTLTexture]
        do {
            privTextures = textureRequests.isEmpty ? [] : try prepareResidentTextureMipsAndPin(textureRequests, mutable: mutableIDs)
        } catch {
            if !bufferTargets.isEmpty { unpin(bufferTargets) }
            throw error
        }
        return VRAM16ResidencyLease(
            manager: self,
            buffers: privBuffers, textures: privTextures,
            bufferTargets: bufferTargets, textureTargets: textureRequests.map(\.texture)
        )
    }

    fileprivate func endLease(buffers: [VRAMBuffer], textures: [VRAMTexture]) {
        lock.lock()
        for buf in buffers { unpinLocked(buf) }
        for tex in textures { unpinLocked(tex) }
        lock.unlock()
    }

    // MARK: - Telemetry

    public func stats() -> VRAM16Stats {
        lock.lock()
        defer { lock.unlock() }
        let resBufs = buffers.values.filter { $0.privateResident != nil }.count
        let resTexs = textures.values.filter { $0.privateResident != nil }.count
        let total = buffers.count + textures.count
        let pinnedBufs = buffers.values.filter { $0.pinCount > 0 }.count
        let pinnedTexs = textures.values.filter { $0.pinCount > 0 }.count
        return VRAM16Stats(
            deviceName: device.name,
            hotCapacityBytes: hotCapacityBytes,
            hotUsedBytes: hotPool.usedBytes,
            logicalCapacityBytes: logicalCapacityBytes,
            logicalAllocatedBytes: logicalAllocatedBytes,
            residentCount: resBufs + resTexs,
            coldCount: total - (resBufs + resTexs),
            pinnedCount: pinnedBufs + pinnedTexs,
            cacheHits: cacheHits,
            cacheMisses: cacheMisses,
            evictionsFree: evictionsFree,
            evictionsDirty: evictionsDirty,
            bytesUploaded: bytesUploaded,
            bytesDownloaded: bytesDownloaded,
            metalReportedAllocatedBytes: Int(device.currentAllocatedSize)
        )
    }

    // MARK: - Internal Residency Engine

    private func prepareResidentAndPin(
        _ targets: [VRAMBuffer],
        mutable: Set<UInt64>
    ) throws -> [MTLBuffer] {
        // Validate mutable permissions & pin upfront so targets don't evict each other
        lock.lock()
        tick += 1
        let now = tick
        var pendingCmds: [MTLCommandBuffer] = []

        for buf in targets {
            guard !buf.isReleased else {
                lock.unlock()
                throw VRAM16Error.invalidAccess("Buffer \(buf.label) has been released.")
            }
            if mutable.contains(buf.id) && buf.accessMode == .readOnly {
                lock.unlock()
                throw VRAM16Error.invalidAccess("Buffer \(buf.label) is .readOnly but marked mutable.")
            }
            buf.lastUsedTick = now
            buf.pinCount += 1
            if let cmd = buf.pendingPrefetchCmd {
                pendingCmds.append(cmd)
            }
        }
        lock.unlock()

        var keepPinned = false
        defer {
            if !keepPinned {
                unpin(targets)
            }
        }

        // Wait on any in-flight async prefetches outside lock
        for cmd in pendingCmds {
            cmd.waitUntilCompleted()
            if cmd.status != .completed {
                throw VRAM16Error.gpuCommandFailed("Prefetch failed: \(String(describing: cmd.error))")
            }
        }

        var uploadsNeeded: [(VRAMBuffer, MTLBuffer)] = []
        var uploadIDs: Set<UInt64> = []
        var result: [MTLBuffer] = []
        result.reserveCapacity(targets.count)

        for buf in targets {
            lock.lock()
            let existing = buf.privateResident
            let valid = buf.isPrivateValid
            lock.unlock()

            if let priv = existing {
                if !valid {
                    if uploadIDs.insert(buf.id).inserted {
                        uploadsNeeded.append((buf, priv))
                    }
                    lock.lock()
                    cacheMisses += 1
                    lock.unlock()
                } else {
                    lock.lock()
                    cacheHits += 1
                    lock.unlock()
                }
                result.append(priv)
            } else {
                let priv = try allocateHotWithEviction(for: buf)
                if uploadIDs.insert(buf.id).inserted {
                    uploadsNeeded.append((buf, priv))
                }
                lock.lock()
                cacheMisses += 1
                lock.unlock()
                result.append(priv)
            }
        }

        if !uploadsNeeded.isEmpty {
            guard let cmd = transferQueue.makeCommandBuffer(),
                  let blit = cmd.makeBlitCommandEncoder() else {
                throw VRAM16Error.gpuCommandFailed("Failed to create demand upload blit.")
            }
            cmd.label = "VRAM16.DemandUpload"
            var uploaded: UInt64 = 0
            for (buf, priv) in uploadsNeeded {
                blit.copy(
                    from: buf.sharedBacking,
                    sourceOffset: 0,
                    to: priv,
                    destinationOffset: 0,
                    size: buf.size
                )
                uploaded += UInt64(buf.size)
            }
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            if cmd.status != .completed {
                throw VRAM16Error.gpuCommandFailed("Demand upload failed: \(String(describing: cmd.error))")
            }

            lock.lock()
            bytesUploaded += uploaded
            for (buf, _) in uploadsNeeded {
                buf.isPrivateValid = true
                buf.isPrivateDirty = false
            }
            lock.unlock()
        }

        lock.lock()
        for buf in targets where mutable.contains(buf.id) {
            buf.isPrivateDirty = true
        }
        lock.unlock()

        keepPinned = true
        return result
    }

    private func unpin(_ targets: [VRAMBuffer]) {
        lock.lock()
        for buf in targets {
            unpinLocked(buf)
        }
        lock.unlock()
    }

    private func prepareResidentTextureMipsAndPin(
        _ requests: [(texture: VRAMTexture, targetMip: Int, allowLowerMipFallback: Bool)],
        mutable: Set<UInt64>
    ) throws -> [MTLTexture] {
        let targets = requests.map(\.texture)
        lock.lock()
        tick += 1
        let now = tick
        var pendingToWait: [MTLCommandBuffer] = []

        for (tex, rawMip, allowFallback) in requests {
            guard !tex.isReleased else {
                lock.unlock()
                throw VRAM16Error.invalidAccess("Texture \(tex.label) has been released.")
            }
            if mutable.contains(tex.id) && tex.accessMode == .readOnly {
                lock.unlock()
                throw VRAM16Error.invalidAccess("Texture \(tex.label) is .readOnly but marked mutable.")
            }
            tex.lastUsedTick = now
            tex.pinCount += 1

            let targetMip = tex.clampedMipLevel(rawMip)
            if let cmd = tex.pendingPrefetchCmd {
                // Only wait on in-flight prefetch if we have NO valid resident fallback or fallback is disallowed
                let hasValidFallback = allowFallback && tex.privateResident != nil && tex.isPrivateValid
                let alreadyAtTarget = tex.privateResident != nil && tex.isPrivateValid && (tex.residentMipLevel ?? Int.max) <= targetMip
                if !hasValidFallback && !alreadyAtTarget {
                    pendingToWait.append(cmd)
                }
            }
        }
        lock.unlock()

        var keepPinned = false
        defer {
            if !keepPinned {
                unpinTextures(targets)
            }
        }

        for cmd in pendingToWait {
            waitForPending(cmd)
            if cmd.status != .completed {
                throw VRAM16Error.gpuCommandFailed("Texture prefetch failed: \(String(describing: cmd.error))")
            }
        }

        var uploadsNeeded: [(VRAMTexture, MTLTexture, Int, (texture: MTLTexture, mip: Int)?)] = []
        var uploadIDs: Set<UInt64> = []
        var result: [MTLTexture] = []
        result.reserveCapacity(requests.count)

        for (tex, rawMip, allowFallback) in requests {
            let targetMip = tex.clampedMipLevel(rawMip)
            lock.lock()
            let existing = tex.privateResident
            let curMip = tex.residentMipLevel
            let valid = tex.isPrivateValid
            lock.unlock()

            if let priv = existing, valid {
                if (curMip ?? Int.max) <= targetMip || allowFallback {
                    lock.lock()
                    cacheHits += 1
                    lock.unlock()
                    result.append(priv)
                    continue
                }
                // Resident mip is too coarse and fallback disallowed: upgrade synchronously
                let alloc = try allocateHotTextureSlotWithEviction(for: tex, startMip: targetMip)
                lock.lock()
                tex.retiredTextures.append((priv, tex.fromHeapIndex, tex.privateAllocatedBytes))
                tex.privateResident = alloc.texture
                tex.fromHeapIndex = alloc.heapIndex
                tex.privateAllocatedBytes = alloc.allocatedBytes
                tex.residentMipLevel = targetMip
                tex.isPrivateValid = false
                cacheMisses += 1
                lock.unlock()
                // The old coarse texture is retired but stays alive while this scope pins `tex`,
                // so its levels can be copied GPU-to-GPU instead of re-sent over PCIe.
                let reuse: (texture: MTLTexture, mip: Int)? = curMip.map { (priv, $0) }
                if uploadIDs.insert(tex.id).inserted {
                    uploadsNeeded.append((tex, alloc.texture, targetMip, reuse))
                }
                result.append(alloc.texture)
            } else {
                // Cold or host-dirtied
                let priv: MTLTexture
                if let e = existing, curMip == targetMip {
                    priv = e
                } else {
                    if let old = existing {
                        lock.lock()
                        tex.retiredTextures.append((old, tex.fromHeapIndex, tex.privateAllocatedBytes))
                        tex.privateResident = nil
                        tex.fromHeapIndex = nil
                        tex.privateAllocatedBytes = 0
                        tex.residentMipLevel = nil
                        lock.unlock()
                    }
                    let alloc = try allocateHotTextureSlotWithEviction(for: tex, startMip: targetMip)
                    lock.lock()
                    tex.privateResident = alloc.texture
                    tex.fromHeapIndex = alloc.heapIndex
                    tex.privateAllocatedBytes = alloc.allocatedBytes
                    tex.residentMipLevel = targetMip
                    lock.unlock()
                    priv = alloc.texture
                }
                if uploadIDs.insert(tex.id).inserted {
                    uploadsNeeded.append((tex, priv, targetMip, nil))
                }
                lock.lock()
                cacheMisses += 1
                lock.unlock()
                result.append(priv)
            }
        }

        if !uploadsNeeded.isEmpty {
            guard let cmd = transferQueue.makeCommandBuffer(),
                  let blit = cmd.makeBlitCommandEncoder() else {
                throw VRAM16Error.gpuCommandFailed("Failed to create texture demand upload blit.")
            }
            cmd.label = "VRAM16.DemandTextureUpload"
            var uploaded: UInt64 = 0
            for (tex, priv, startMip, reuse) in uploadsNeeded {
                let sent = encodeTextureUpload(blit: blit, texture: tex, destination: priv, startMip: startMip, reuse: reuse)
                uploaded += UInt64(sent)
            }
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            if cmd.status != .completed {
                throw VRAM16Error.gpuCommandFailed("Texture demand upload failed: \(String(describing: cmd.error))")
            }

            lock.lock()
            bytesUploaded += uploaded
            for (tex, _, _, _) in uploadsNeeded {
                tex.isPrivateValid = true
                tex.isPrivateDirty = false
            }
            lock.unlock()
        }

        lock.lock()
        for tex in targets where mutable.contains(tex.id) {
            tex.isPrivateDirty = true
        }
        lock.unlock()

        keepPinned = true
        return result
    }

    private func unpinTextures(_ targets: [VRAMTexture]) {
        lock.lock()
        for tex in targets {
            unpinLocked(tex)
            releaseRetiredIfUnpinnedLocked(tex)
        }
        lock.unlock()
    }

    /// Drops one pin. A resource released while pinned gets its VRAM freed here, at the last unpin,
    /// so a released heap range is never made aliasable while a scope or lease may still use it.
    private func unpinLocked(_ buffer: VRAMBuffer) {
        buffer.pinCount = max(0, buffer.pinCount - 1)
        if buffer.pinCount == 0 && buffer.isReleased {
            freeHotLocked(buffer)
        }
    }

    private func unpinLocked(_ texture: VRAMTexture) {
        texture.pinCount = max(0, texture.pinCount - 1)
        releaseRetiredIfUnpinnedLocked(texture)
        if texture.pinCount == 0 && texture.isReleased {
            freeHotLocked(texture)
        }
    }

    private func freeHotLocked(_ buffer: VRAMBuffer) {
        if let priv = buffer.privateResident {
            hotPool.release(buffer: priv, heapIndex: buffer.fromHeapIndex)
            buffer.privateResident = nil
            buffer.fromHeapIndex = nil
        }
    }

    private func freeHotLocked(_ texture: VRAMTexture) {
        if let priv = texture.privateResident {
            hotPool.releaseTexture(texture: priv, heapIndex: texture.fromHeapIndex, allocatedBytes: texture.privateAllocatedBytes)
            texture.privateResident = nil
            texture.fromHeapIndex = nil
            texture.privateAllocatedBytes = 0
            texture.residentMipLevel = nil
        }
        if let pendingTex = texture.pendingUpgradeTexture {
            hotPool.releaseTexture(texture: pendingTex, heapIndex: texture.pendingUpgradeHeapIndex, allocatedBytes: texture.pendingUpgradeAllocatedBytes)
            texture.pendingUpgradeTexture = nil
            texture.pendingUpgradeHeapIndex = nil
            texture.pendingUpgradeAllocatedBytes = 0
            texture.pendingUpgradeMipLevel = nil
        }
        for ret in texture.retiredTextures {
            hotPool.releaseTexture(texture: ret.texture, heapIndex: ret.heapIndex, allocatedBytes: ret.allocatedBytes)
        }
        texture.retiredTextures.removeAll()
    }

    private func releaseRetiredIfUnpinnedLocked(_ tex: VRAMTexture) {
        guard tex.pinCount == 0, !tex.retiredTextures.isEmpty else { return }
        for ret in tex.retiredTextures {
            hotPool.releaseTexture(texture: ret.texture, heapIndex: ret.heapIndex, allocatedBytes: ret.allocatedBytes)
        }
        tex.retiredTextures.removeAll()
    }

    // MARK: - Unified Hot-Tier Allocation & Eviction (Buffers + Textures)

    private enum EvictionCandidate {
        case buffer(VRAMBuffer)
        case texture(VRAMTexture)

        var priority: VRAMResidencyPriority {
            switch self {
            case let .buffer(b): return b.priority
            case let .texture(t): return t.priority
            }
        }

        var lastUsedTick: UInt64 {
            switch self {
            case let .buffer(b): return b.lastUsedTick
            case let .texture(t): return t.lastUsedTick
            }
        }

        var isPrivateDirty: Bool {
            switch self {
            case let .buffer(b): return b.isPrivateDirty
            case let .texture(t): return t.isPrivateDirty
            }
        }
    }

    private func evictOneVictim(
        excludingID: UInt64,
        neededBytes: Int,
        maxVictimPriority: VRAMResidencyPriority = .sticky
    ) throws {
        lock.lock()
        var candidates: [EvictionCandidate] = []
        for b in buffers.values where !b.isReleased && b.privateResident != nil && b.pinCount == 0 && b.id != excludingID && b.priority <= maxVictimPriority {
            candidates.append(.buffer(b))
        }
        for t in textures.values where !t.isReleased && t.privateResident != nil && t.pinCount == 0 && t.id != excludingID && t.priority <= maxVictimPriority {
            candidates.append(.texture(t))
        }

        guard let victim = candidates.min(by: {
            ($0.priority, $0.lastUsedTick) < ($1.priority, $1.lastUsedTick)
        }) else {
            let pinnedBufBytes = buffers.values
                .filter { $0.privateResident != nil && $0.pinCount > 0 }
                .reduce(0) { $0 + $1.size }
            let pinnedTexBytes = textures.values
                .filter { $0.privateResident != nil || $0.pendingUpgradeTexture != nil || !$0.retiredTextures.isEmpty }
                .reduce(0) { acc, t in
                    let retired = t.retiredTextures.reduce(0) { $0 + $1.allocatedBytes }
                    return acc + t.privateAllocatedBytes + t.pendingUpgradeAllocatedBytes + retired
                }
            let cap = hotCapacityBytes
            lock.unlock()
            throw VRAM16Error.hotPoolExhausted(
                needed: neededBytes,
                hotCapacity: cap,
                pinnedBytes: pinnedBufBytes + pinnedTexBytes
            )
        }

        switch victim {
        case let .buffer(b):
            if !b.isPrivateDirty {
                if let priv = b.privateResident {
                    hotPool.release(buffer: priv, heapIndex: b.fromHeapIndex)
                }
                b.privateResident = nil
                b.fromHeapIndex = nil
                b.isPrivateValid = false
                evictionsFree += 1
                lock.unlock()
                return
            }
            guard let victimPriv = b.privateResident else {
                lock.unlock()
                return
            }
            b.pinCount += 1
            lock.unlock()

            do {
                try performBlitSync(from: victimPriv, to: b.sharedBacking, size: b.size)
            } catch {
                lock.lock()
                unpinLocked(b)
                lock.unlock()
                throw error
            }

            lock.lock()
            unpinLocked(b)
            if b.pinCount == 0, let priv = b.privateResident {
                b.isPrivateDirty = false
                b.isPrivateValid = false
                hotPool.release(buffer: priv, heapIndex: b.fromHeapIndex)
                b.privateResident = nil
                b.fromHeapIndex = nil
                evictionsDirty += 1
                bytesDownloaded += UInt64(b.size)
            }
            lock.unlock()

        case let .texture(t):
            if !t.isPrivateDirty {
                if let priv = t.privateResident {
                    hotPool.releaseTexture(texture: priv, heapIndex: t.fromHeapIndex, allocatedBytes: t.privateAllocatedBytes)
                }
                t.privateResident = nil
                t.fromHeapIndex = nil
                t.privateAllocatedBytes = 0
                t.residentMipLevel = nil
                t.isPrivateValid = false
                evictionsFree += 1
                lock.unlock()
                return
            }
            guard let victimPriv = t.privateResident else {
                lock.unlock()
                return
            }
            t.pinCount += 1
            lock.unlock()

            do {
                try performTextureDownloadSync(from: victimPriv, to: t)
            } catch {
                lock.lock()
                unpinLocked(t)
                lock.unlock()
                throw error
            }

            lock.lock()
            unpinLocked(t)
            if t.pinCount == 0, let priv = t.privateResident {
                t.isPrivateDirty = false
                t.isPrivateValid = false
                hotPool.releaseTexture(texture: priv, heapIndex: t.fromHeapIndex, allocatedBytes: t.privateAllocatedBytes)
                t.privateResident = nil
                t.fromHeapIndex = nil
                t.privateAllocatedBytes = 0
                t.residentMipLevel = nil
                evictionsDirty += 1
                bytesDownloaded += UInt64(t.byteSize)
            }
            lock.unlock()
        }
    }

    private func allocateHotWithEviction(for target: VRAMBuffer) throws -> MTLBuffer {
        while true {
            lock.lock()
            if let existing = target.privateResident {
                lock.unlock()
                return existing
            }
            if let alloc = hotPool.allocate(size: target.size, label: target.label) {
                target.privateResident = alloc.buffer
                target.fromHeapIndex = alloc.heapIndex
                lock.unlock()
                return alloc.buffer
            }
            lock.unlock()
            try evictOneVictim(excludingID: target.id, neededBytes: target.size)
        }
    }

    private func allocateHotTextureSlotWithEviction(
        for target: VRAMTexture,
        startMip: Int,
        maxVictimPriority: VRAMResidencyPriority = .sticky
    ) throws -> (texture: MTLTexture, heapIndex: Int?, allocatedBytes: Int) {
        let clampedMip = target.clampedMipLevel(startMip)
        let baseLayout = target.mipLayouts[clampedMip]
        let hasMips = (target.mipCount - clampedMip) > 1
        let mtlDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: target.pixelFormat,
            width: baseLayout.width,
            height: baseLayout.height,
            mipmapped: hasMips
        )
        mtlDesc.usage = target.usage
        if textureUploadPath == .compute, uploadPipelines?.uploadPipeline(for: target.pixelFormat) != nil {
            mtlDesc.usage.insert(.shaderWrite) // compute uploads write the texture directly
        }
        mtlDesc.storageMode = .private

        while true {
            lock.lock()
            if let alloc = hotPool.allocateTexture(descriptor: mtlDesc, label: "\(target.label)_m\(clampedMip)") {
                lock.unlock()
                return alloc
            }
            lock.unlock()
            let needed = target.mipLayouts[clampedMip..<target.mipCount].reduce(0) { $0 + $1.byteSize }
            try evictOneVictim(excludingID: target.id, neededBytes: needed, maxVictimPriority: maxVictimPriority)
        }
    }

    /// Bytes that must cross PCIe to fill `startMip..<mipCount` when levels `reuseMip...` are
    /// already resident in VRAM (pass nil when nothing is resident).
    private func pcieUploadBytes(_ texture: VRAMTexture, startMip: Int, reuseMip: Int?) -> Int {
        let end = min(texture.mipCount, max(startMip, reuseMip ?? texture.mipCount))
        return texture.mipLayouts[startMip..<end].reduce(0) { $0 + $1.byteSize }
    }

    /// Encodes the fill of `destination` (whose level 0 is `startMip`).
    /// With `reuse`, levels at or coarser than `reuse.mip` are copied GPU-to-GPU from the already
    /// resident texture (whose level 0 is `reuse.mip`) instead of being re-sent over PCIe.
    /// Returns the bytes encoded from the shared (system RAM) backing.
    @discardableResult
    private func encodeTextureUpload(
        blit: MTLBlitCommandEncoder,
        texture: VRAMTexture,
        destination: MTLTexture,
        startMip: Int,
        reuse: (texture: MTLTexture, mip: Int)? = nil
    ) -> Int {
        let levels = min(destination.mipmapLevelCount, texture.mipCount - startMip)
        var pcieBytes = 0
        for lvl in 0..<levels {
            let absLevel = startMip + lvl
            let layout = texture.mipLayouts[absLevel]
            if let reuse, absLevel >= reuse.mip, absLevel - reuse.mip < reuse.texture.mipmapLevelCount {
                blit.copy(
                    from: reuse.texture,
                    sourceSlice: 0,
                    sourceLevel: absLevel - reuse.mip,
                    sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                    sourceSize: MTLSize(width: layout.width, height: layout.height, depth: 1),
                    to: destination,
                    destinationSlice: 0,
                    destinationLevel: lvl,
                    destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
                )
                continue
            }
            pcieBytes += layout.byteSize
            blit.copy(
                from: texture.sharedBacking,
                sourceOffset: layout.offset,
                sourceBytesPerRow: layout.bytesPerRow,
                sourceBytesPerImage: layout.byteSize,
                sourceSize: MTLSize(width: layout.width, height: layout.height, depth: 1),
                to: destination,
                destinationSlice: 0,
                destinationLevel: lvl,
                destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
            )
        }
        return pcieBytes
    }

    private func performTextureDownloadSync(from src: MTLTexture, to texture: VRAMTexture) throws {
        guard let cmd = transferQueue.makeCommandBuffer(),
              let blit = cmd.makeBlitCommandEncoder() else {
            throw VRAM16Error.gpuCommandFailed("Failed to create texture download blit.")
        }
        cmd.label = "VRAM16.SyncTexDownload"
        let startMip = texture.residentMipLevel ?? 0
        let levels = min(src.mipmapLevelCount, texture.mipCount - startMip)
        for lvl in 0..<levels {
            let layout = texture.mipLayouts[startMip + lvl]
            blit.copy(
                from: src,
                sourceSlice: 0,
                sourceLevel: lvl,
                sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                sourceSize: MTLSize(width: layout.width, height: layout.height, depth: 1),
                to: texture.sharedBacking,
                destinationOffset: layout.offset,
                destinationBytesPerRow: layout.bytesPerRow,
                destinationBytesPerImage: layout.byteSize
            )
        }
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if cmd.status != .completed {
            throw VRAM16Error.gpuCommandFailed("Texture download blit failed: \(String(describing: cmd.error))")
        }
    }

    private func performBlitSync(from src: MTLBuffer, to dst: MTLBuffer, size: Int) throws {
        guard let cmd = transferQueue.makeCommandBuffer(),
              let blit = cmd.makeBlitCommandEncoder() else {
            throw VRAM16Error.gpuCommandFailed("Failed to create blit command buffer.")
        }
        cmd.label = "VRAM16.SyncBlit"
        blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: size)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if cmd.status != .completed {
            throw VRAM16Error.gpuCommandFailed("Sync blit failed: \(String(describing: cmd.error))")
        }
    }
}

/// Pins returned by `VRAM16Manager.acquireResident`. See that method for the guarantees.
/// A lease that is never released keeps its resources pinned (safe, but their VRAM stays used).
public final class VRAM16ResidencyLease: @unchecked Sendable {
    /// Private `MTLBuffer`s, in request order
    public let buffers: [MTLBuffer]
    /// Private `MTLTexture`s, in request order (level 0 is the texture's resident start mip)
    public let textures: [MTLTexture]

    private let manager: VRAM16Manager
    private let bufferTargets: [VRAMBuffer]
    private let textureTargets: [VRAMTexture]
    private let stateLock = NSLock()
    private var released = false

    fileprivate init(manager: VRAM16Manager, buffers: [MTLBuffer], textures: [MTLTexture],
                     bufferTargets: [VRAMBuffer], textureTargets: [VRAMTexture]) {
        self.manager = manager
        self.buffers = buffers
        self.textures = textures
        self.bufferTargets = bufferTargets
        self.textureTargets = textureTargets
    }

    public var isReleased: Bool {
        stateLock.lock(); defer { stateLock.unlock() }
        return released
    }

    /// Ends the lease now. Only call this once all GPU work using the resources has completed.
    /// Calling it more than once is harmless.
    public func release() {
        stateLock.lock()
        let first = !released
        released = true
        stateLock.unlock()
        if first {
            manager.endLease(buffers: bufferTargets, textures: textureTargets)
        }
    }

    /// Ends the lease when `commandBuffer` finishes (completed or failed). Call it before committing
    /// that command buffer, or after; if it has already finished, the lease ends immediately.
    /// Do not race it against a `commit()` on another thread.
    public func release(after commandBuffer: MTLCommandBuffer) {
        switch commandBuffer.status {
        case .notEnqueued, .enqueued:
            commandBuffer.addCompletedHandler { [self] _ in release() }
        case .completed, .error:
            release()
        default:
            // Already committed: completion handlers can no longer be added
            DispatchQueue.global(qos: .userInitiated).async { [self] in
                commandBuffer.waitUntilCompleted()
                release()
            }
        }
    }
}

/// How async texture prefetches move data (see `VRAM16Manager.textureUploadPath`).
public enum VRAMTextureUploadPath: Sendable {
    /// Blit encoder copies (renders committed meanwhile wait for them on this driver)
    case blit
    /// Compute kernels read system RAM over PCIe (renders overlap them). BC formats use a compute
    /// copy to VRAM staging plus a short VRAM-local blit; other formats fall back to blits.
    case compute
}

fileprivate enum TextureUploadClass: Hashable { case compute, bcHybrid, blit }

fileprivate struct TextureUploadJob {
    let tex: VRAMTexture
    let dest: MTLTexture
    let targetMip: Int
    let isUpgrade: Bool
    let bytes: Int
    /// Resident coarser texture whose levels are copied GPU-to-GPU instead of re-uploaded
    let reuse: (texture: MTLTexture, mip: Int)?
}

/// Compute kernels for uploads. Each writes the exact source bytes: unorm8 values round-trip
/// exactly through float, and half/float formats are written unconverted.
fileprivate final class TextureUploadPipelines {
    let rgba8: MTLComputePipelineState
    let bgra8: MTLComputePipelineState
    let rgba16f: MTLComputePipelineState
    let rgba32f: MTLComputePipelineState
    let copyTexture: MTLComputePipelineState
    let copyBytes: MTLComputePipelineState

    init(device: MTLDevice) throws {
        let lib = try device.makeLibrary(source: """
            #include <metal_stdlib>
            using namespace metal;
            // params: x = row pitch in elements, y = width, z = height
            kernel void up_rgba8(const device uint* src [[buffer(0)]], constant uint3& p [[buffer(1)]],
                                 texture2d<float, access::write> dst [[texture(0)]], uint2 g [[thread_position_in_grid]]) {
                if (g.x >= p.y || g.y >= p.z) return;
                dst.write(unpack_unorm4x8_to_float(src[g.y * p.x + g.x]), g);
            }
            kernel void up_bgra8(const device uint* src [[buffer(0)]], constant uint3& p [[buffer(1)]],
                                 texture2d<float, access::write> dst [[texture(0)]], uint2 g [[thread_position_in_grid]]) {
                if (g.x >= p.y || g.y >= p.z) return;
                dst.write(unpack_unorm4x8_to_float(src[g.y * p.x + g.x]).zyxw, g); // memory order is B,G,R,A
            }
            kernel void up_rgba16f(const device ushort4* src [[buffer(0)]], constant uint3& p [[buffer(1)]],
                                   texture2d<half, access::write> dst [[texture(0)]], uint2 g [[thread_position_in_grid]]) {
                if (g.x >= p.y || g.y >= p.z) return;
                dst.write(as_type<half4>(src[g.y * p.x + g.x]), g);
            }
            kernel void up_rgba32f(const device float4* src [[buffer(0)]], constant uint3& p [[buffer(1)]],
                                   texture2d<float, access::write> dst [[texture(0)]], uint2 g [[thread_position_in_grid]]) {
                if (g.x >= p.y || g.y >= p.z) return;
                dst.write(src[g.y * p.x + g.x], g);
            }
            kernel void copy_texture(texture2d<float, access::read> s [[texture(0)]],
                                     texture2d<float, access::write> d [[texture(1)]], uint2 g [[thread_position_in_grid]]) {
                if (g.x >= d.get_width() || g.y >= d.get_height()) return;
                d.write(s.read(g), g);
            }
            kernel void copy_bytes(const device uint4* src [[buffer(0)]], device uint4* dst [[buffer(1)]],
                                   uint i [[thread_position_in_grid]]) {
                dst[i] = src[i];
            }
            """, options: nil)
        func pso(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw VRAM16Error.gpuCommandFailed("Missing upload kernel \(name)")
            }
            return try device.makeComputePipelineState(function: fn)
        }
        rgba8 = try pso("up_rgba8")
        bgra8 = try pso("up_bgra8")
        rgba16f = try pso("up_rgba16f")
        rgba32f = try pso("up_rgba32f")
        copyTexture = try pso("copy_texture")
        copyBytes = try pso("copy_bytes")
    }

    /// Kernel that writes `format` exactly, or nil if this format must use blits
    func uploadPipeline(for format: MTLPixelFormat) -> MTLComputePipelineState? {
        switch format {
        case .rgba8Unorm: return rgba8
        case .bgra8Unorm: return bgra8
        case .rgba16Float: return rgba16f
        case .rgba32Float: return rgba32f
        default: return nil
        }
    }
}
