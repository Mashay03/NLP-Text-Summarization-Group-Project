import Foundation
import Metal

public struct VRAMMipLayout: Sendable {
    public let level: Int
    public let width: Int
    public let height: Int
    public let bytesPerRow: Int
    /// Rows stored in the linear backing: pixel rows, or rows of 4×4 blocks for BC formats.
    public let rowCount: Int
    public let byteSize: Int
    public let offset: Int
}

/// Storage unit of a pixel format: 1×1 for ordinary formats, 4×4 blocks for BC formats.
public struct VRAMFormatLayout: Sendable, Equatable {
    public let blockWidth: Int
    public let blockHeight: Int
    public let bytesPerBlock: Int
    public var isBlockCompressed: Bool { blockWidth > 1 || blockHeight > 1 }
}

public struct VRAMTextureDescriptor: Sendable {
    public var width: Int
    public var height: Int
    public var pixelFormat: MTLPixelFormat
    public var usage: MTLTextureUsage
    public var accessMode: VRAMAccessMode
    public var priority: VRAMResidencyPriority
    public var mipmapped: Bool
    public var label: String

    public init(
        width: Int,
        height: Int,
        pixelFormat: MTLPixelFormat = .rgba8Unorm,
        usage: MTLTextureUsage = .shaderRead,
        accessMode: VRAMAccessMode = .readOnly,
        priority: VRAMResidencyPriority = .normal,
        mipmapped: Bool = false,
        label: String = "texture"
    ) {
        self.width = width
        self.height = height
        self.pixelFormat = pixelFormat
        self.usage = usage
        self.accessMode = accessMode
        self.priority = priority
        self.mipmapped = mipmapped
        self.label = label
    }

    public static func bytesPerPixel(for format: MTLPixelFormat) -> Int? {
        switch format {
        case .r8Unorm, .r8Snorm, .r8Uint, .r8Sint, .a8Unorm:
            return 1
        case .r16Unorm, .r16Snorm, .r16Uint, .r16Sint, .r16Float,
             .rg8Unorm, .rg8Snorm, .rg8Uint, .rg8Sint:
            return 2
        case .r32Uint, .r32Sint, .r32Float,
             .rg16Unorm, .rg16Snorm, .rg16Uint, .rg16Sint, .rg16Float,
             .rgba8Unorm, .rgba8Unorm_srgb, .rgba8Snorm, .rgba8Uint, .rgba8Sint,
             .bgra8Unorm, .bgra8Unorm_srgb, .rgb10a2Unorm, .rg11b10Float:
            return 4
        case .rg32Uint, .rg32Sint, .rg32Float,
             .rgba16Unorm, .rgba16Snorm, .rgba16Uint, .rgba16Sint, .rgba16Float:
            return 8
        case .rgba32Uint, .rgba32Sint, .rgba32Float:
            return 16
        default:
            return nil
        }
    }

    /// Block-compressed (BC1–BC7) formats store 4×4 pixel blocks of 8 or 16 bytes.
    public static func blockCompressedLayout(for format: MTLPixelFormat) -> VRAMFormatLayout? {
        switch format {
        case .bc1_rgba, .bc1_rgba_srgb, .bc4_rUnorm, .bc4_rSnorm:
            return VRAMFormatLayout(blockWidth: 4, blockHeight: 4, bytesPerBlock: 8)
        case .bc2_rgba, .bc2_rgba_srgb, .bc3_rgba, .bc3_rgba_srgb,
             .bc5_rgUnorm, .bc5_rgSnorm, .bc6H_rgbFloat, .bc6H_rgbuFloat,
             .bc7_rgbaUnorm, .bc7_rgbaUnorm_srgb:
            return VRAMFormatLayout(blockWidth: 4, blockHeight: 4, bytesPerBlock: 16)
        default:
            return nil
        }
    }

    /// Storage layout of any supported format (ordinary formats are 1×1 "blocks" of one pixel).
    public static func formatLayout(for format: MTLPixelFormat) -> VRAMFormatLayout? {
        if let bc = blockCompressedLayout(for: format) { return bc }
        return bytesPerPixel(for: format).map { VRAMFormatLayout(blockWidth: 1, blockHeight: 1, bytesPerBlock: $0) }
    }

    public static func buildMipLayouts(width: Int, height: Int, bytesPerPixel: Int, mipmapped: Bool) -> [VRAMMipLayout] {
        buildMipLayouts(width: width, height: height,
                        format: VRAMFormatLayout(blockWidth: 1, blockHeight: 1, bytesPerBlock: bytesPerPixel),
                        mipmapped: mipmapped)
    }

    public static func buildMipLayouts(width: Int, height: Int, format: VRAMFormatLayout, mipmapped: Bool) -> [VRAMMipLayout] {
        var layouts: [VRAMMipLayout] = []
        var w = width
        var h = height
        var offset = 0
        var level = 0
        while true {
            // Mips smaller than a block still occupy one whole block
            let blocksWide = (w + format.blockWidth - 1) / format.blockWidth
            let blocksHigh = (h + format.blockHeight - 1) / format.blockHeight
            let rawRow = blocksWide * format.bytesPerBlock
            let alignedRow = ((rawRow + 255) / 256) * 256
            let size = alignedRow * blocksHigh
            layouts.append(VRAMMipLayout(
                level: level,
                width: w,
                height: h,
                bytesPerRow: alignedRow,
                rowCount: blocksHigh,
                byteSize: size,
                offset: offset
            ))
            offset += size
            if !mipmapped || (w == 1 && h == 1) {
                break
            }
            w = max(1, w >> 1)
            h = max(1, h >> 1)
            level += 1
        }
        return layouts
    }
}

/// Logical texture handle backed by a .storageModeShared linear pixel buffer in system RAM
/// (holding all mip levels) and streamed on demand at a chosen mip-level floor into GDDR6.
public final class VRAMTexture: @unchecked Sendable, Identifiable {
    public let id: UInt64
    public let label: String
    public let width: Int
    public let height: Int
    public let pixelFormat: MTLPixelFormat
    public let usage: MTLTextureUsage
    /// Bytes per pixel, or per 4×4 block for BC formats (see `formatLayout`).
    public let bytesPerPixel: Int
    public let formatLayout: VRAMFormatLayout
    public let bytesPerRow: Int
    public let byteSize: Int
    public let mipmapped: Bool
    public let mipCount: Int
    public let mipLayouts: [VRAMMipLayout]
    public let accessMode: VRAMAccessMode
    public var priority: VRAMResidencyPriority

    /// Canonical cold-tier backing in system RAM (.storageModeShared linear buffer).
    public let sharedBacking: MTLBuffer

    /// Hot-tier private texture in GDDR6 (.storageModePrivate), nil when cold.
    internal var privateResident: MTLTexture?
    internal var fromHeapIndex: Int?
    internal var privateAllocatedBytes: Int = 0
    /// Coarsest-to-finest resident start level (0 = full resolution; nil = cold).
    public internal(set) var residentMipLevel: Int?

    /// Pending async mip promotion/replacement staged in GDDR6 while `privateResident` remains valid.
    internal var pendingUpgradeTexture: MTLTexture?
    internal var pendingUpgradeHeapIndex: Int?
    internal var pendingUpgradeAllocatedBytes: Int = 0
    internal var pendingUpgradeMipLevel: Int?

    /// Old textures superseded during an upgrade while pinned by an active pass; freed on unpin.
    internal var retiredTextures: [(texture: MTLTexture, heapIndex: Int?, allocatedBytes: Int)] = []

    internal var isPrivateDirty: Bool = false
    internal var isPrivateValid: Bool = false
    internal var pinCount: Int = 0
    internal var lastUsedTick: UInt64 = 0
    internal var isReleased: Bool = false
    internal var pendingPrefetchCmd: MTLCommandBuffer?

    public var state: VRAMResidencyState {
        privateResident != nil ? .resident : .cold
    }

    internal init(
        id: UInt64,
        descriptor: VRAMTextureDescriptor,
        formatLayout: VRAMFormatLayout,
        mipLayouts: [VRAMMipLayout],
        totalByteSize: Int,
        sharedBacking: MTLBuffer
    ) {
        self.id = id
        self.label = descriptor.label
        self.width = descriptor.width
        self.height = descriptor.height
        self.pixelFormat = descriptor.pixelFormat
        self.usage = descriptor.usage
        self.bytesPerPixel = formatLayout.bytesPerBlock
        self.formatLayout = formatLayout
        self.bytesPerRow = mipLayouts[0].bytesPerRow
        self.byteSize = totalByteSize
        self.mipmapped = descriptor.mipmapped
        self.mipCount = mipLayouts.count
        self.mipLayouts = mipLayouts
        self.accessMode = descriptor.accessMode
        self.priority = descriptor.priority
        self.sharedBacking = sharedBacking
    }

    public func clampedMipLevel(_ requested: Int) -> Int {
        min(max(0, requested), mipCount - 1)
    }
}
