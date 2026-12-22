#ifndef VRAM16_H
#define VRAM16_H

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handles
typedef void* VRAM16Handle;
typedef void* VRAM16BufferHandle;
typedef void* VRAM16TextureHandle;

// Access modes (matches VRAMAccessMode)
enum VRAM16AccessMode {
    VRAM16_ACCESS_READ_ONLY  = 0,
    VRAM16_ACCESS_READ_WRITE = 1
};

// Residency priorities (matches VRAMResidencyPriority)
enum VRAM16Priority {
    VRAM16_PRIORITY_STREAMING = 0,
    VRAM16_PRIORITY_NORMAL    = 1,
    VRAM16_PRIORITY_STICKY    = 2
};

// Telemetry snapshot (all uint64_t fields for guaranteed C/Swift ABI alignment)
typedef struct VRAM16StatsC {
    uint64_t hot_capacity_bytes;
    uint64_t hot_used_bytes;
    uint64_t logical_capacity_bytes;
    uint64_t logical_allocated_bytes;
    uint64_t resident_count;
    uint64_t cold_count;
    uint64_t pinned_count;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t evictions_free;
    uint64_t evictions_dirty;
    uint64_t bytes_uploaded;
    uint64_t bytes_downloaded;
    uint64_t metal_allocated_bytes;
} VRAM16StatsC;

// Callback invoked while all requested buffers & textures are pinned in Private GDDR6.
// In Objective-C++, bridge elements via `(__bridge id<MTLBuffer>)mtl_buffers[i]`
// and `(__bridge id<MTLTexture>)mtl_textures[i]`.
typedef void (*VRAM16RenderCallback)(
    void* user_ctx,
    void* const* mtl_buffers,
    uint32_t buffer_count,
    void* const* mtl_textures,
    uint32_t texture_count
);

// Lifecycle
VRAM16Handle vram16_create(
    uint64_t hot_budget_bytes,
    uint64_t logical_budget_bytes,
    uint64_t heap_slice_bytes,
    bool prefer_discrete_gpu
);
void vram16_destroy(VRAM16Handle mgr);

// Unretained Metal device / queue pointers (bridge via __bridge id<MTLDevice> / id<MTLCommandQueue>)
void* vram16_get_mtl_device(VRAM16Handle mgr);
void* vram16_get_compute_queue(VRAM16Handle mgr);

// Buffers
VRAM16BufferHandle vram16_buffer_alloc(
    VRAM16Handle mgr,
    uint64_t size,
    int32_t access_mode,
    int32_t priority,
    const char* label,
    bool zero_init
);
void vram16_buffer_release(VRAM16Handle mgr, VRAM16BufferHandle buf);
uint64_t vram16_buffer_id(VRAM16BufferHandle buf);
int32_t vram16_buffer_write_host(
    VRAM16Handle mgr,
    VRAM16BufferHandle buf,
    const void* src,
    uint64_t size,
    uint64_t offset
);
int32_t vram16_buffer_read_host(
    VRAM16Handle mgr,
    VRAM16BufferHandle buf,
    void* dst,
    uint64_t size,
    uint64_t offset
);
int32_t vram16_buffer_prefetch(
    VRAM16Handle mgr,
    const VRAM16BufferHandle* bufs,
    uint32_t count
);
// Commits mtl_command_buffer (a bridged id<MTLCommandBuffer>), then prefetches bufs. Prefer this to
// calling vram16_buffer_prefetch before committing: on this driver, GPU work committed after a blit
// waits for the blit, while a blit committed after the work runs alongside it. Buffers the command
// buffer uses must still be pinned (scope or lease). count may be 0 (commit only).
// Returns -1 on error; the command buffer is committed unless the manager or command buffer is invalid.
int32_t vram16_commit_then_prefetch(
    VRAM16Handle mgr,
    void* mtl_command_buffer,
    const VRAM16BufferHandle* bufs,
    uint32_t count
);

// Textures & Mipmap Streaming
VRAM16TextureHandle vram16_texture_alloc(
    VRAM16Handle mgr,
    uint32_t width,
    uint32_t height,
    uint32_t mtl_pixel_format,
    uint32_t mtl_usage,
    int32_t access_mode,
    int32_t priority,
    bool mipmapped,
    const char* label
);
void vram16_texture_release(VRAM16Handle mgr, VRAM16TextureHandle tex);
uint64_t vram16_texture_id(VRAM16TextureHandle tex);
uint32_t vram16_texture_mip_count(VRAM16TextureHandle tex);
int32_t vram16_texture_get_resident_mip(VRAM16TextureHandle tex);

// For BC1-BC7 formats, data is pre-encoded 4x4 blocks: a "row" is one row of blocks and
// src_bytes_per_row / dst_bytes_per_row are bytes per block row.
int32_t vram16_texture_write_mip(
    VRAM16Handle mgr,
    VRAM16TextureHandle tex,
    uint32_t mip_level,
    const void* src,
    uint32_t src_bytes_per_row
);
int32_t vram16_texture_read_mip0(
    VRAM16Handle mgr,
    VRAM16TextureHandle tex,
    void* dst,
    uint32_t dst_bytes_per_row
);
int32_t vram16_texture_prefetch_mips(
    VRAM16Handle mgr,
    const VRAM16TextureHandle* texs,
    const uint32_t* target_mips,
    uint32_t count
);
// Blocking demotion: memory is freed when this returns.
int32_t vram16_texture_demote_mips(
    VRAM16Handle mgr,
    const VRAM16TextureHandle* texs,
    const uint32_t* target_mips,
    uint32_t count
);

// Async prefetch with a per-call PCIe budget (0 = no budget). The in-flight window still applies:
// queued-but-unfinished uploads are capped at a quarter of the hot tier, clamped to 128-512 MB.
// List requests most important first. A request that does not fit is skipped (the first one is always
// allowed) and smaller ones later in the list still fill the remainder; re-request skipped ones next
// frame. On drivers where rendering waits behind queued uploads, the budget bounds that wait.
// Returns the PCIe bytes queued (0 if nothing needed or fit, or the window is full), or -1 on error.
int64_t vram16_texture_prefetch_mips_budgeted(
    VRAM16Handle mgr,
    const VRAM16TextureHandle* texs,
    const uint32_t* target_mips,
    uint32_t count,
    uint64_t max_batch_bytes
);
// Non-blocking GPU-to-GPU demotion on VRAM16's demote queue (0 PCIe bytes). The finer texture stays
// resident and usable until the copy lands, then the coarser copy is swapped in and memory is freed.
// Textures that are pinned (a scope or lease), dirty, or busy with an upload or demotion are skipped.
// Returns how many textures were queued, or -1 on error.
int32_t vram16_texture_demote_mips_async(
    VRAM16Handle mgr,
    const VRAM16TextureHandle* texs,
    const uint32_t* target_mips,
    uint32_t count
);

// Unified Residency Scope (returns 0 on success, -1 on error).
// The resources are pinned only while `callback` runs: GPU work that uses them must have COMPLETED
// before the callback returns. Engines that record now and submit later must use a lease (below).
int32_t vram16_with_resident_resources(
    VRAM16Handle mgr,
    const VRAM16BufferHandle* bufs,
    uint32_t buf_count,
    const VRAM16TextureHandle* texs,
    const uint32_t* target_mips,
    const bool* allow_fallback,
    uint32_t tex_count,
    const uint64_t* mutable_ids,
    uint32_t mutable_count,
    VRAM16RenderCallback callback,
    void* user_ctx
);

// Residency Leases: pin resources until the GPU is done with them.
// Makes the resources resident and pins them; writes the bridged id<MTLBuffer> / id<MTLTexture>
// pointers (in request order) to out_buffers[buf_count] / out_textures[tex_count].
// While the lease is held the resources are never evicted and their VRAM is never reused, even if
// they are released, and the returned Metal objects stay valid. Returns NULL on error.
typedef void* VRAM16LeaseHandle;
VRAM16LeaseHandle vram16_acquire_resident_resources(
    VRAM16Handle mgr,
    const VRAM16BufferHandle* bufs,
    uint32_t buf_count,
    const VRAM16TextureHandle* texs,
    const uint32_t* target_mips,
    const bool* allow_fallback,
    uint32_t tex_count,
    const uint64_t* mutable_ids,
    uint32_t mutable_count,
    void** out_buffers,
    void** out_textures
);
// Ends the lease when the command buffer (a bridged id<MTLCommandBuffer>) finishes. Call before or
// after committing it, but not racing a commit on another thread. Consumes the handle.
// Returns -1 (and leaves the resources pinned) if the command buffer is invalid.
int32_t vram16_lease_release_after(VRAM16LeaseHandle lease, void* mtl_command_buffer);
// Ends the lease now. Only call once all GPU work using the resources has completed. Consumes the handle.
void vram16_lease_release(VRAM16LeaseHandle lease);

// Telemetry & Error Info
void vram16_get_stats(VRAM16Handle mgr, VRAM16StatsC* out_stats);
const char* vram16_last_error(void);

#ifdef __cplusplus
}
#endif

#endif // VRAM16_H
