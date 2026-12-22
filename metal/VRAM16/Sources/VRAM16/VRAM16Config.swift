import Foundation
import Metal

public enum VRAM16Error: Error, CustomStringConvertible {
    case noCompatibleDevice
    case logicalBudgetExceeded(requested: Int, available: Int, limit: Int)
    case bufferTooLargeForDevice(requested: Int, maxBufferLength: Int)
    case allocationFailed(reason: String)
    case hotPoolExhausted(needed: Int, hotCapacity: Int, pinnedBytes: Int)
    case gpuCommandFailed(String)
    case invalidAccess(String)

    public var description: String {
        switch self {
        case .noCompatibleDevice:
            return "No compatible Metal GPU device found."
        case let .logicalBudgetExceeded(requested, available, limit):
            return "Logical VRAM budget exceeded: requested \(requested / 1_048_576) MB, available \(available / 1_048_576) MB (limit \(limit / 1_048_576) MB)."
        case let .bufferTooLargeForDevice(requested, maxLen):
            return "Buffer size \(requested / 1_048_576) MB exceeds GPU maxBufferLength \(maxLen / 1_048_576) MB."
        case let .allocationFailed(reason):
            return "Allocation failed: \(reason)"
        case let .hotPoolExhausted(needed, cap, pinned):
            return "Hot VRAM pool exhausted: needed \(needed / 1_048_576) MB, capacity \(cap / 1_048_576) MB, pinned \(pinned / 1_048_576) MB."
        case let .gpuCommandFailed(msg):
            return "GPU command failed: \(msg)"
        case let .invalidAccess(msg):
            return "Invalid VRAM access: \(msg)"
        }
    }
}

public struct VRAM16Config: Sendable {
    /// Target hot-tier size in private GDDR6 (will be safely clamped to <= 75% of recommendedMaxWorkingSetSize).
    public var requestedHotBudgetBytes: Int
    /// Maximum logical allocation capacity across hot + cold tiers (default 16 GB, safely clamped to <= 50% of system RAM).
    public var requestedLogicalBudgetBytes: Int
    /// Size of each private MTLHeap slice inside the hot pool (must be <= maxBufferLength).
    public var heapSliceBytes: Int
    /// Prefer discrete non-low-power GPU (e.g. Radeon Pro 5500M).
    public var preferDiscreteGPU: Bool

    public init(
        requestedHotBudgetBytes: Int = 3_072 * 1024 * 1024,      // 3.0 GB
        requestedLogicalBudgetBytes: Int = 16 * 1024 * 1024 * 1024, // 16.0 GB
        heapSliceBytes: Int = 512 * 1024 * 1024,                 // 512 MB slices
        preferDiscreteGPU: Bool = true
    ) {
        self.requestedHotBudgetBytes = requestedHotBudgetBytes
        self.requestedLogicalBudgetBytes = requestedLogicalBudgetBytes
        self.heapSliceBytes = heapSliceBytes
        self.preferDiscreteGPU = preferDiscreteGPU
    }

    /// Computes safe hardware-clamped budgets so macOS WindowServer and host RAM stay healthy.
    public func resolvedBudgets(for device: MTLDevice) -> (hotBytes: Int, logicalBytes: Int, sliceBytes: Int) {
        let recommendedWorkingSet = Int(device.recommendedMaxWorkingSetSize)
        // Leave at least 25% of recommended working set (~1 GB on 4 GB GPU) for macOS WindowServer & driver overhead.
        let safeHotCeiling = max(256 * 1024 * 1024, Int(Double(recommendedWorkingSet) * 0.75))
        let clampedHot = min(requestedHotBudgetBytes, safeHotCeiling)

        let physicalRAM = Int(ProcessInfo.processInfo.physicalMemory)
        // Never allow logical allocations beyond 50% of system RAM.
        let safeRAMCeiling = max(512 * 1024 * 1024, physicalRAM / 2)
        let clampedLogical = min(requestedLogicalBudgetBytes, safeRAMCeiling)

        let maxBuf = Int(device.maxBufferLength)
        let clampedSlice = min(heapSliceBytes, maxBuf, clampedHot)

        return (clampedHot, clampedLogical, clampedSlice)
    }
}
