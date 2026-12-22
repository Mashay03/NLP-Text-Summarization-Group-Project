import Foundation
@preconcurrency import Metal

// MARK: - C ABI Stats Struct (layout-compatible with VRAM16StatsC in vram16.h)

public struct VRAM16StatsC {
    public var hot_capacity_bytes: UInt64
    public var hot_used_bytes: UInt64
    public var logical_capacity_bytes: UInt64
    public var logical_allocated_bytes: UInt64
    public var resident_count: UInt32
    public var cold_count: UInt32
    public var pinned_count: UInt32
    public var cache_hits: UInt64
    public var cache_misses: UInt64
    public var evictions_free: UInt64
    public var evictions_dirty: UInt64
    public var bytes_uploaded: UInt64
    public var bytes_downloaded: UInt64
    public var metal_allocated_bytes: UInt64
}

public typealias VRAM16RenderCallbackC = @convention(c) (
    UnsafeMutableRawPointer?,
    UnsafePointer<UnsafeMutableRawPointer?>?,
    UInt32,
    UnsafePointer<UnsafeMutableRawPointer?>?,
    UInt32
) -> Void

private final class ErrorStore: @unchecked Sendable {
    static let shared = ErrorStore()
    private let lock = NSLock()
    private var lastCStr: UnsafeMutablePointer<CChar>? = strdup("")

    func set(_ message: String) {
        lock.lock()
        if let old = lastCStr {
            free(old)
        }
        lastCStr = strdup(message)
        lock.unlock()
    }

    func get() -> UnsafePointer<CChar>? {
        lock.lock()
        defer { lock.unlock() }
        return UnsafePointer(lastCStr)
    }
}

private func parseAccess(_ raw: Int32) -> VRAMAccessMode {
    raw == 0 ? .readOnly : .readWrite
}

private func parsePriority(_ raw: Int32) -> VRAMResidencyPriority {
    switch raw {
    case 0: return .streaming
    case 2: return .sticky
    default: return .normal
    }
}

// MARK: - Lifecycle

@_cdecl("vram16_create")
public func vram16_create(
    _ hotBudgetBytes: UInt64,
    _ logicalBudgetBytes: UInt64,
    _ heapSliceBytes: UInt64,
    _ preferDiscreteGPU: Bool
) -> UnsafeMutableRawPointer? {
    do {
        var config = VRAM16Config()
        if hotBudgetBytes > 0 { config.requestedHotBudgetBytes = Int(hotBudgetBytes) }
        if logicalBudgetBytes > 0 { config.requestedLogicalBudgetBytes = Int(logicalBudgetBytes) }
        if heapSliceBytes > 0 { config.heapSliceBytes = Int(heapSliceBytes) }
        config.preferDiscreteGPU = preferDiscreteGPU
        let mgr = try VRAM16Manager(config: config)
        return Unmanaged.passRetained(mgr).toOpaque()
    } catch {
        ErrorStore.shared.set("\(error)")
        return nil
    }
}

@_cdecl("vram16_destroy")
public func vram16_destroy(_ rawMgr: UnsafeMutableRawPointer?) {
    guard let rawMgr else { return }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeRetainedValue()
    mgr.shutdown()
}

@_cdecl("vram16_get_mtl_device")
public func vram16_get_mtl_device(_ rawMgr: UnsafeMutableRawPointer?) -> UnsafeMutableRawPointer? {
    guard let rawMgr else { return nil }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    return Unmanaged.passUnretained(mgr.device as AnyObject).toOpaque()
}

@_cdecl("vram16_get_compute_queue")
public func vram16_get_compute_queue(_ rawMgr: UnsafeMutableRawPointer?) -> UnsafeMutableRawPointer? {
    guard let rawMgr else { return nil }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    return Unmanaged.passUnretained(mgr.computeQueue as AnyObject).toOpaque()
}

// MARK: - Buffers

@_cdecl("vram16_buffer_alloc")
public func vram16_buffer_alloc(
    _ rawMgr: UnsafeMutableRawPointer?,
    _ size: UInt64,
    _ accessMode: Int32,
    _ priority: Int32,
    _ label: UnsafePointer<CChar>?,
    _ zeroInit: Bool
) -> UnsafeMutableRawPointer? {
    guard let rawMgr else { return nil }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    let lbl = label.map { String(cString: $0) } ?? "c_buffer"
    do {
        let buf = try mgr.allocate(
            size: Int(size),
            access: parseAccess(accessMode),
            priority: parsePriority(priority),
            label: lbl,
            zeroInitialize: zeroInit
        )
        return Unmanaged.passRetained(buf).toOpaque()
    } catch {
        ErrorStore.shared.set("\(error)")
        return nil
    }
}

@_cdecl("vram16_buffer_release")
public func vram16_buffer_release(_ rawMgr: UnsafeMutableRawPointer?, _ rawBuf: UnsafeMutableRawPointer?) {
    guard let rawMgr, let rawBuf else { return }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    let buf = Unmanaged<VRAMBuffer>.fromOpaque(rawBuf).takeRetainedValue()
    mgr.release(buf)
}

@_cdecl("vram16_buffer_id")
public func vram16_buffer_id(_ rawBuf: UnsafeMutableRawPointer?) -> UInt64 {
    guard let rawBuf else { return 0 }
    return Unmanaged<VRAMBuffer>.fromOpaque(rawBuf).takeUnretainedValue().id
}

@_cdecl("vram16_buffer_write_host")
public func vram16_buffer_write_host(
    _ rawMgr: UnsafeMutableRawPointer?,
    _ rawBuf: UnsafeMutableRawPointer?,
    _ src: UnsafeRawPointer?,
    _ size: UInt64,
    _ offset: UInt64
) -> Int32 {
    guard let rawMgr, let rawBuf, let src else { return -1 }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    let buf = Unmanaged<VRAMBuffer>.fromOpaque(rawBuf).takeUnretainedValue()
    guard Int(offset + size) <= buf.size else {
        ErrorStore.shared.set("Buffer write out of bounds.")
        return -1
    }
    do {
        try mgr.writeHostData(buf) { dst in
            memcpy(dst.advanced(by: Int(offset)), src, Int(size))
        }
        return 0
    } catch {
        ErrorStore.shared.set("\(error)")
        return -1
    }
}

@_cdecl("vram16_buffer_read_host")
public func vram16_buffer_read_host(
    _ rawMgr: UnsafeMutableRawPointer?,
    _ rawBuf: UnsafeMutableRawPointer?,
    _ dst: UnsafeMutableRawPointer?,
    _ size: UInt64,
    _ offset: UInt64
) -> Int32 {
    guard let rawMgr, let rawBuf, let dst else { return -1 }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    let buf = Unmanaged<VRAMBuffer>.fromOpaque(rawBuf).takeUnretainedValue()
    guard Int(offset + size) <= buf.size else {
        ErrorStore.shared.set("Buffer read out of bounds.")
        return -1
    }
    do {
        try mgr.readHostData(buf) { src in
            memcpy(dst, src.advanced(by: Int(offset)), Int(size))
        }
        return 0
    } catch {
        ErrorStore.shared.set("\(error)")
        return -1
    }
}

@_cdecl("vram16_buffer_prefetch")
public func vram16_buffer_prefetch(
    _ rawMgr: UnsafeMutableRawPointer?,
    _ rawBufs: UnsafePointer<UnsafeMutableRawPointer?>?,
    _ count: UInt32
) -> Int32 {
    guard let rawMgr, let rawBufs, count > 0 else { return 0 }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    var bufs: [VRAMBuffer] = []
    bufs.reserveCapacity(Int(count))
    for i in 0..<Int(count) {
        if let p = rawBufs[i] {
            bufs.append(Unmanaged<VRAMBuffer>.fromOpaque(p).takeUnretainedValue())
        }
    }
    do {
        try mgr.prefetch(bufs)
        return 0
    } catch {
        ErrorStore.shared.set("\(error)")
        return -1
    }
}

@_cdecl("vram16_commit_then_prefetch")
public func vram16_commit_then_prefetch(
    _ rawMgr: UnsafeMutableRawPointer?,
    _ rawCommandBuffer: UnsafeMutableRawPointer?,
    _ rawBufs: UnsafePointer<UnsafeMutableRawPointer?>?,
    _ count: UInt32
) -> Int32 {
    guard let rawMgr, let rawCommandBuffer,
          let cmd = Unmanaged<AnyObject>.fromOpaque(rawCommandBuffer).takeUnretainedValue() as? MTLCommandBuffer else {
        ErrorStore.shared.set("vram16_commit_then_prefetch: NULL manager, or command buffer is NULL or not an MTLCommandBuffer")
        return -1
    }
    if count > 0 && rawBufs == nil {
        ErrorStore.shared.set("vram16_commit_then_prefetch: NULL array with non-zero count")
        return -1
    }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    var bufs: [VRAMBuffer] = []
    if let rawBufs {
        for i in 0..<Int(count) {
            if let p = rawBufs[i] { bufs.append(Unmanaged<VRAMBuffer>.fromOpaque(p).takeUnretainedValue()) }
        }
    }
    do {
        try mgr.commit(cmd, thenPrefetch: bufs)
        return 0
    } catch {
        ErrorStore.shared.set("\(error)")
        return -1
    }
}

// MARK: - Textures & Mipmap Streaming

@_cdecl("vram16_texture_alloc")
public func vram16_texture_alloc(
    _ rawMgr: UnsafeMutableRawPointer?,
    _ width: UInt32,
    _ height: UInt32,
    _ mtlPixelFormat: UInt32,
    _ mtlUsage: UInt32,
    _ accessMode: Int32,
    _ priority: Int32,
    _ mipmapped: Bool,
    _ label: UnsafePointer<CChar>?
) -> UnsafeMutableRawPointer? {
    guard let rawMgr else { return nil }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    guard let fmt = MTLPixelFormat(rawValue: UInt(mtlPixelFormat)) else {
        ErrorStore.shared.set("Invalid MTLPixelFormat raw value \(mtlPixelFormat).")
        return nil
    }
    let desc = VRAMTextureDescriptor(
        width: Int(width),
        height: Int(height),
        pixelFormat: fmt,
        usage: MTLTextureUsage(rawValue: UInt(mtlUsage)),
        accessMode: parseAccess(accessMode),
        priority: parsePriority(priority),
        mipmapped: mipmapped,
        label: label.map { String(cString: $0) } ?? "c_texture"
    )
    do {
        let tex = try mgr.allocateTexture(desc)
        return Unmanaged.passRetained(tex).toOpaque()
    } catch {
        ErrorStore.shared.set("\(error)")
        return nil
    }
}

@_cdecl("vram16_texture_release")
public func vram16_texture_release(_ rawMgr: UnsafeMutableRawPointer?, _ rawTex: UnsafeMutableRawPointer?) {
    guard let rawMgr, let rawTex else { return }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    let tex = Unmanaged<VRAMTexture>.fromOpaque(rawTex).takeRetainedValue()
    mgr.release(tex)
}

@_cdecl("vram16_texture_id")
public func vram16_texture_id(_ rawTex: UnsafeMutableRawPointer?) -> UInt64 {
    guard let rawTex else { return 0 }
    return Unmanaged<VRAMTexture>.fromOpaque(rawTex).takeUnretainedValue().id
}

@_cdecl("vram16_texture_mip_count")
public func vram16_texture_mip_count(_ rawTex: UnsafeMutableRawPointer?) -> UInt32 {
    guard let rawTex else { return 0 }
    return UInt32(Unmanaged<VRAMTexture>.fromOpaque(rawTex).takeUnretainedValue().mipCount)
}

@_cdecl("vram16_texture_get_resident_mip")
public func vram16_texture_get_resident_mip(_ rawTex: UnsafeMutableRawPointer?) -> Int32 {
    guard let rawTex else { return -1 }
    let tex = Unmanaged<VRAMTexture>.fromOpaque(rawTex).takeUnretainedValue()
    return tex.residentMipLevel.map { Int32($0) } ?? -1
}

@_cdecl("vram16_texture_write_mip")
public func vram16_texture_write_mip(
    _ rawMgr: UnsafeMutableRawPointer?,
    _ rawTex: UnsafeMutableRawPointer?,
    _ mipLevel: UInt32,
    _ src: UnsafeRawPointer?,
    _ srcBytesPerRow: UInt32
) -> Int32 {
    guard let rawMgr, let rawTex, let src else { return -1 }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    let tex = Unmanaged<VRAMTexture>.fromOpaque(rawTex).takeUnretainedValue()
    do {
        try mgr.writeHostTextureMip(tex, mipLevel: Int(mipLevel)) { dst, dstBpr, width, height in
            let rowCopy = min(Int(srcBytesPerRow), dstBpr)
            if Int(srcBytesPerRow) == dstBpr {
                memcpy(dst, src, dstBpr * height)
            } else {
                for y in 0..<height {
                    memcpy(dst.advanced(by: y * dstBpr), src.advanced(by: y * Int(srcBytesPerRow)), rowCopy)
                }
            }
        }
        return 0
    } catch {
        ErrorStore.shared.set("\(error)")
        return -1
    }
}

@_cdecl("vram16_texture_read_mip0")
public func vram16_texture_read_mip0(
    _ rawMgr: UnsafeMutableRawPointer?,
    _ rawTex: UnsafeMutableRawPointer?,
    _ dst: UnsafeMutableRawPointer?,
    _ dstBytesPerRow: UInt32
) -> Int32 {
    guard let rawMgr, let rawTex, let dst else { return -1 }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    let tex = Unmanaged<VRAMTexture>.fromOpaque(rawTex).takeUnretainedValue()
    do {
        try mgr.readHostTexture(tex) { src, srcBpr in
            let rowCopy = min(Int(dstBytesPerRow), srcBpr)
            if Int(dstBytesPerRow) == srcBpr {
                memcpy(dst, src, srcBpr * tex.mipLayouts[0].rowCount)
            } else {
                // Rows of pixels, or rows of 4×4 blocks for BC formats
                for y in 0..<tex.mipLayouts[0].rowCount {
                    memcpy(dst.advanced(by: y * Int(dstBytesPerRow)), src.advanced(by: y * srcBpr), rowCopy)
                }
            }
        }
        return 0
    } catch {
        ErrorStore.shared.set("\(error)")
        return -1
    }
}

@_cdecl("vram16_texture_prefetch_mips")
public func vram16_texture_prefetch_mips(
    _ rawMgr: UnsafeMutableRawPointer?,
    _ rawTexs: UnsafePointer<UnsafeMutableRawPointer?>?,
    _ targetMips: UnsafePointer<UInt32>?,
    _ count: UInt32
) -> Int32 {
    guard let rawMgr, let rawTexs, let targetMips, count > 0 else { return 0 }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    var reqs: [(VRAMTexture, Int)] = []
    reqs.reserveCapacity(Int(count))
    for i in 0..<Int(count) {
        if let p = rawTexs[i] {
            let tex = Unmanaged<VRAMTexture>.fromOpaque(p).takeUnretainedValue()
            reqs.append((tex, Int(targetMips[i])))
        }
    }
    do {
        try mgr.prefetchTextureMips(reqs)
        return 0
    } catch {
        ErrorStore.shared.set("\(error)")
        return -1
    }
}

@_cdecl("vram16_texture_demote_mips")
public func vram16_texture_demote_mips(
    _ rawMgr: UnsafeMutableRawPointer?,
    _ rawTexs: UnsafePointer<UnsafeMutableRawPointer?>?,
    _ targetMips: UnsafePointer<UInt32>?,
    _ count: UInt32
) -> Int32 {
    guard let rawMgr, let rawTexs, let targetMips, count > 0 else { return 0 }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    var reqs: [(VRAMTexture, Int)] = []
    reqs.reserveCapacity(Int(count))
    for i in 0..<Int(count) {
        if let p = rawTexs[i] {
            let tex = Unmanaged<VRAMTexture>.fromOpaque(p).takeUnretainedValue()
            reqs.append((tex, Int(targetMips[i])))
        }
    }
    do {
        // The C ABI keeps blocking semantics: memory is freed when this call returns.
        try mgr.demoteTextureMips(reqs, waitUntilCompleted: true)
        return 0
    } catch {
        ErrorStore.shared.set("\(error)")
        return -1
    }
}

/// Parses parallel texture-handle / target-mip arrays (NULL entries are skipped).
private func mipRequests(
    _ rawTexs: UnsafePointer<UnsafeMutableRawPointer?>,
    _ targetMips: UnsafePointer<UInt32>,
    _ count: UInt32
) -> [(VRAMTexture, Int)] {
    (0..<Int(count)).compactMap { i in
        rawTexs[i].map { (Unmanaged<VRAMTexture>.fromOpaque($0).takeUnretainedValue(), Int(targetMips[i])) }
    }
}

@_cdecl("vram16_texture_prefetch_mips_budgeted")
public func vram16_texture_prefetch_mips_budgeted(
    _ rawMgr: UnsafeMutableRawPointer?,
    _ rawTexs: UnsafePointer<UnsafeMutableRawPointer?>?,
    _ targetMips: UnsafePointer<UInt32>?,
    _ count: UInt32,
    _ maxBatchBytes: UInt64
) -> Int64 {
    guard let rawMgr else { return -1 }
    guard count > 0 else { return 0 }
    guard let rawTexs, let targetMips else {
        ErrorStore.shared.set("vram16_texture_prefetch_mips_budgeted: NULL array with non-zero count")
        return -1
    }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    let budget: Int? = maxBatchBytes == 0 ? nil : Int(clamping: maxBatchBytes)
    do {
        return Int64(try mgr.prefetchTextureMips(mipRequests(rawTexs, targetMips, count), maxBatchBytes: budget))
    } catch {
        ErrorStore.shared.set("\(error)")
        return -1
    }
}

@_cdecl("vram16_texture_demote_mips_async")
public func vram16_texture_demote_mips_async(
    _ rawMgr: UnsafeMutableRawPointer?,
    _ rawTexs: UnsafePointer<UnsafeMutableRawPointer?>?,
    _ targetMips: UnsafePointer<UInt32>?,
    _ count: UInt32
) -> Int32 {
    guard let rawMgr else { return -1 }
    guard count > 0 else { return 0 }
    guard let rawTexs, let targetMips else {
        ErrorStore.shared.set("vram16_texture_demote_mips_async: NULL array with non-zero count")
        return -1
    }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    do {
        return Int32(try mgr.demoteTextureMips(mipRequests(rawTexs, targetMips, count), waitUntilCompleted: false))
    } catch {
        ErrorStore.shared.set("\(error)")
        return -1
    }
}

// MARK: - Unified Residency Scope

@_cdecl("vram16_with_resident_resources")
public func vram16_with_resident_resources(
    _ rawMgr: UnsafeMutableRawPointer?,
    _ rawBufs: UnsafePointer<UnsafeMutableRawPointer?>?,
    _ bufCount: UInt32,
    _ rawTexs: UnsafePointer<UnsafeMutableRawPointer?>?,
    _ targetMips: UnsafePointer<UInt32>?,
    _ allowFallback: UnsafePointer<Bool>?,
    _ texCount: UInt32,
    _ mutableIDs: UnsafePointer<UInt64>?,
    _ mutableCount: UInt32,
    _ callback: VRAM16RenderCallbackC?,
    _ userCtx: UnsafeMutableRawPointer?
) -> Int32 {
    guard let rawMgr, let callback else { return -1 }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()

    var buffers: [VRAMBuffer] = []
    if let rawBufs, bufCount > 0 {
        buffers.reserveCapacity(Int(bufCount))
        for i in 0..<Int(bufCount) {
            if let p = rawBufs[i] {
                buffers.append(Unmanaged<VRAMBuffer>.fromOpaque(p).takeUnretainedValue())
            }
        }
    }

    var texReqs: [(texture: VRAMTexture, targetMip: Int, allowLowerMipFallback: Bool)] = []
    if let rawTexs, texCount > 0 {
        texReqs.reserveCapacity(Int(texCount))
        for i in 0..<Int(texCount) {
            if let p = rawTexs[i] {
                let tex = Unmanaged<VRAMTexture>.fromOpaque(p).takeUnretainedValue()
                let mip = targetMips.map { Int($0[i]) } ?? 0
                let fb = allowFallback.map { $0[i] } ?? false
                texReqs.append((tex, mip, fb))
            }
        }
    }

    var mutSet: Set<UInt64> = []
    if let mutableIDs, mutableCount > 0 {
        for i in 0..<Int(mutableCount) {
            mutSet.insert(mutableIDs[i])
        }
    }

    do {
        try mgr.withResidentTextureMips(texReqs, buffers: buffers, mutableIDs: mutSet) { privBufs, privTexs in
            let bufPtrs: [UnsafeMutableRawPointer?] = privBufs.map { Unmanaged.passUnretained($0 as AnyObject).toOpaque() }
            let texPtrs: [UnsafeMutableRawPointer?] = privTexs.map { Unmanaged.passUnretained($0 as AnyObject).toOpaque() }
            bufPtrs.withUnsafeBufferPointer { bSpan in
                texPtrs.withUnsafeBufferPointer { tSpan in
                    callback(userCtx, bSpan.baseAddress, UInt32(bSpan.count), tSpan.baseAddress, UInt32(tSpan.count))
                }
            }
        }
        return 0
    } catch {
        ErrorStore.shared.set("\(error)")
        return -1
    }
}

// MARK: - Residency Leases (record now, submit later)

@_cdecl("vram16_acquire_resident_resources")
public func vram16_acquire_resident_resources(
    _ rawMgr: UnsafeMutableRawPointer?,
    _ rawBufs: UnsafePointer<UnsafeMutableRawPointer?>?,
    _ bufCount: UInt32,
    _ rawTexs: UnsafePointer<UnsafeMutableRawPointer?>?,
    _ targetMips: UnsafePointer<UInt32>?,
    _ allowFallback: UnsafePointer<Bool>?,
    _ texCount: UInt32,
    _ mutableIDs: UnsafePointer<UInt64>?,
    _ mutableCount: UInt32,
    _ outBuffers: UnsafeMutablePointer<UnsafeMutableRawPointer?>?,
    _ outTextures: UnsafeMutablePointer<UnsafeMutableRawPointer?>?
) -> UnsafeMutableRawPointer? {
    guard let rawMgr else {
        ErrorStore.shared.set("vram16_acquire_resident_resources: manager is NULL")
        return nil
    }
    guard bufCount == 0 || (rawBufs != nil && outBuffers != nil),
          texCount == 0 || (rawTexs != nil && outTextures != nil) else {
        ErrorStore.shared.set("vram16_acquire_resident_resources: non-zero count with a NULL array")
        return nil
    }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()

    var buffers: [VRAMBuffer] = []
    for i in 0..<Int(bufCount) {
        guard let p = rawBufs![i] else {
            ErrorStore.shared.set("vram16_acquire_resident_resources: buffer \(i) is NULL")
            return nil
        }
        buffers.append(Unmanaged<VRAMBuffer>.fromOpaque(p).takeUnretainedValue())
    }
    var texReqs: [(texture: VRAMTexture, targetMip: Int, allowLowerMipFallback: Bool)] = []
    for i in 0..<Int(texCount) {
        guard let p = rawTexs![i] else {
            ErrorStore.shared.set("vram16_acquire_resident_resources: texture \(i) is NULL")
            return nil
        }
        let tex = Unmanaged<VRAMTexture>.fromOpaque(p).takeUnretainedValue()
        texReqs.append((tex, targetMips.map { Int($0[i]) } ?? 0, allowFallback.map { $0[i] } ?? false))
    }
    var mutSet: Set<UInt64> = []
    if let mutableIDs {
        for i in 0..<Int(mutableCount) { mutSet.insert(mutableIDs[i]) }
    }

    do {
        let lease = try mgr.acquireResident(textures: texReqs, buffers: buffers, mutableIDs: mutSet)
        // The lease holds these objects strongly, so the unretained pointers stay valid until it ends
        for (i, b) in lease.buffers.enumerated() { outBuffers![i] = Unmanaged.passUnretained(b as AnyObject).toOpaque() }
        for (i, t) in lease.textures.enumerated() { outTextures![i] = Unmanaged.passUnretained(t as AnyObject).toOpaque() }
        return Unmanaged.passRetained(lease).toOpaque()
    } catch {
        ErrorStore.shared.set("\(error)")
        return nil
    }
}

@_cdecl("vram16_lease_release")
public func vram16_lease_release(_ rawLease: UnsafeMutableRawPointer?) {
    guard let rawLease else { return }
    Unmanaged<VRAM16ResidencyLease>.fromOpaque(rawLease).takeRetainedValue().release()
}

@_cdecl("vram16_lease_release_after")
public func vram16_lease_release_after(_ rawLease: UnsafeMutableRawPointer?, _ rawCommandBuffer: UnsafeMutableRawPointer?) -> Int32 {
    guard let rawLease else { return -1 }
    let lease = Unmanaged<VRAM16ResidencyLease>.fromOpaque(rawLease).takeRetainedValue()
    guard let rawCommandBuffer,
          let cmd = Unmanaged<AnyObject>.fromOpaque(rawCommandBuffer).takeUnretainedValue() as? MTLCommandBuffer else {
        // Without a valid command buffer we cannot know when the GPU is done: keep the pins (safe) and report it
        ErrorStore.shared.set("vram16_lease_release_after: command buffer is NULL or not an MTLCommandBuffer; lease left pinned")
        _ = Unmanaged.passRetained(lease)
        return -1
    }
    lease.release(after: cmd)
    return 0
}

// MARK: - Telemetry & Errors

@_cdecl("vram16_get_stats")
public func vram16_get_stats(_ rawMgr: UnsafeMutableRawPointer?, _ outStatsRaw: UnsafeMutableRawPointer?) {
    guard let rawMgr, let outStatsRaw else { return }
    let mgr = Unmanaged<VRAM16Manager>.fromOpaque(rawMgr).takeUnretainedValue()
    let s = mgr.stats()
    let out = outStatsRaw.assumingMemoryBound(to: UInt64.self)
    out[0]  = UInt64(s.hotCapacityBytes)
    out[1]  = UInt64(s.hotUsedBytes)
    out[2]  = UInt64(s.logicalCapacityBytes)
    out[3]  = UInt64(s.logicalAllocatedBytes)
    out[4]  = UInt64(s.residentCount)
    out[5]  = UInt64(s.coldCount)
    out[6]  = UInt64(s.pinnedCount)
    out[7]  = s.cacheHits
    out[8]  = s.cacheMisses
    out[9]  = s.evictionsFree
    out[10] = s.evictionsDirty
    out[11] = s.bytesUploaded
    out[12] = s.bytesDownloaded
    out[13] = UInt64(s.metalReportedAllocatedBytes)
}

@_cdecl("vram16_last_error")
public func vram16_last_error() -> UnsafePointer<CChar>? {
    ErrorStore.shared.get()
}
