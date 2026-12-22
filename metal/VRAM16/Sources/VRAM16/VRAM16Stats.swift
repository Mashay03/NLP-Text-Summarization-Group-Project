import Foundation

public struct VRAM16Stats: Sendable, CustomStringConvertible {
    public let deviceName: String
    public let hotCapacityBytes: Int
    public let hotUsedBytes: Int
    public let logicalCapacityBytes: Int
    public let logicalAllocatedBytes: Int
    public let residentCount: Int
    public let coldCount: Int
    public let pinnedCount: Int
    public let cacheHits: UInt64
    public let cacheMisses: UInt64
    public let evictionsFree: UInt64
    public let evictionsDirty: UInt64
    public let bytesUploaded: UInt64
    public let bytesDownloaded: UInt64
    public let metalReportedAllocatedBytes: Int

    public var hitRate: Double {
        let total = cacheHits + cacheMisses
        return total > 0 ? Double(cacheHits) / Double(total) : 0.0
    }

    public var description: String {
        func fmtMB(_ b: Int) -> String { String(format: "%.1f MB", Double(b) / 1_048_576.0) }
        func fmtGB(_ b: UInt64) -> String { String(format: "%.2f GB", Double(b) / 1_073_741_824.0) }
        return """
        [VRAM16 Stats — \(deviceName)]
          Logical: \(fmtMB(logicalAllocatedBytes)) / \(fmtMB(logicalCapacityBytes)) (\(residentCount) resident, \(coldCount) cold, \(pinnedCount) pinned)
          Hot Tier: \(fmtMB(hotUsedBytes)) / \(fmtMB(hotCapacityBytes)) (Metal allocated: \(fmtMB(metalReportedAllocatedBytes)))
          Cache: \(cacheHits) hits / \(cacheMisses) misses (\(String(format: "%.1f%%", hitRate * 100.0)))
          Evictions: \(evictionsFree) free (read-only/clean), \(evictionsDirty) dirty (PCIe writeback)
          PCIe Traffic: ↑ \(fmtGB(bytesUploaded)) uploaded | ↓ \(fmtGB(bytesDownloaded)) downloaded
        """
    }
}
