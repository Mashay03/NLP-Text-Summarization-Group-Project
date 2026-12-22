import Foundation
import Metal

public enum VRAMAccessMode: Sendable {
    /// Host writes once (or infrequently); GPU only reads. Eviction is free (no PCIe download).
    case readOnly
    /// GPU writes to this buffer. Dirty eviction flushes Private -> Shared over PCIe.
    case readWrite
}

public enum VRAMResidencyPriority: Int, Comparable, Sendable {
    /// Streamed once or infrequently; evicted first before normal or sticky buffers.
    case streaming = 0
    /// Standard LRU residency.
    case normal = 1
    /// Hot working set; kept resident in GDDR6 unless memory pressure requires evicting it.
    case sticky = 2

    public static func < (lhs: VRAMResidencyPriority, rhs: VRAMResidencyPriority) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

public enum VRAMResidencyState: Sendable {
    /// Only system-RAM (.storageModeShared) backing exists.
    case cold
    /// Resident in Private GDDR6 (.storageModePrivate) as well as Shared backing.
    case resident
}

/// Logical handle representing a GPU-accessible allocation up to the 16 GB logical budget.
public final class VRAMBuffer: @unchecked Sendable, Identifiable {
    public let id: UInt64
    public let label: String
    public let size: Int
    public let accessMode: VRAMAccessMode
    public var priority: VRAMResidencyPriority

    /// Canonical cold-tier backing in system RAM (.storageModeShared).
    public let sharedBacking: MTLBuffer

    /// Hot-tier private buffer in GDDR6 (.storageModePrivate), nil when cold.
    internal var privateResident: MTLBuffer?
    /// Whether this buffer's private copy came from an MTLHeap slice (for tracking).
    internal var fromHeapIndex: Int?

    /// True if GPU has modified `privateResident` and `sharedBacking` is stale.
    internal var isPrivateDirty: Bool = false
    /// True if `privateResident` currently holds valid, up-to-date contents.
    internal var isPrivateValid: Bool = false

    internal var pinCount: Int = 0
    internal var lastUsedTick: UInt64 = 0
    internal var isReleased: Bool = false

    /// In-flight async prefetch command buffer (if any), waited on before compute uses it.
    internal var pendingPrefetchCmd: MTLCommandBuffer?

    public var state: VRAMResidencyState {
        privateResident != nil ? .resident : .cold
    }

    internal init(
        id: UInt64,
        label: String,
        size: Int,
        accessMode: VRAMAccessMode,
        priority: VRAMResidencyPriority,
        sharedBacking: MTLBuffer
    ) {
        self.id = id
        self.label = label
        self.size = size
        self.accessMode = accessMode
        self.priority = priority
        self.sharedBacking = sharedBacking
    }
}
