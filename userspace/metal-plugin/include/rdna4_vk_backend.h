/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * High-performance Vulkan 1.4 backend for RDNA4MTLDriver.bundle targeting
 * AMD Radeon RX 9060 XT 16GB (Navi 44 / GFX1200 / RDNA 4) via RADV + ACO.
 *
 * Key performance guarantees:
 *   - 100% GPU-resident MTLStorageModePrivate allocations in 16 GiB VRAM
 *     (zero CPU readbacks between render passes).
 *   - Async 3-frame-in-flight pipelined submission ring with dedicated
 *     completion watcher thread (commit NEVER stalls CPU synchronously).
 *   - Zero-alloc per-frame dynamic descriptor ring pool & UBO bump ring
 *     (O(1) reset on frame wrap).
 *   - Persistent RAM + disk SHA-256 AIR->SPIR-V cache & VkPipelineCache
 *     for ACO GFX1200 ISA reuse.
 *   - Complete 3D rasterization: 2x/4x/8x MSAA + HW resolve, MRT (8x),
 *     D32F/D24S8/D32FS8 depth-stencil, hardware tessellation (TCS/TES),
 *     BC1-BC7 textures, 16x anisotropy, shadow compare, provoking vertex,
 *     primitive restart, dedicated Transfer/SDMA queue.
 */

#ifndef RDNA4_VK_BACKEND_H
#define RDNA4_VK_BACKEND_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "rdna4_air.h"
#include "metallib_parser.h"

#ifdef __cplusplus
extern "C" {
#endif

#define RDNA4_FRAMES_IN_FLIGHT        3u
#define RDNA4_MAX_COLOR_ATTACHMENTS   8u
#define RDNA4_MAX_VERTEX_ATTRIBS      31u
#define RDNA4_MAX_VERTEX_BUFFERS      31u
#define RDNA4_MAX_STAGE_BUFFERS       31u
#define RDNA4_MAX_STAGE_TEXTURES      128u
#define RDNA4_MAX_STAGE_SAMPLERS      16u
#define RDNA4_UBO_RING_SIZE_BYTES     (8u * 1024u * 1024u) /* 8 MiB / frame */
#define RDNA4_DESC_RING_MAX_SETS      16384u

/* Storage mode matching MTLStorageMode */
enum rdna4_storage_mode {
    RDNA4_STORAGE_SHARED     = 0,
    RDNA4_STORAGE_MANAGED    = 1,
    RDNA4_STORAGE_PRIVATE    = 2,
    RDNA4_STORAGE_MEMORYLESS = 3
};

/* Load/store actions matching MTLLoadAction / MTLStoreAction */
enum rdna4_load_action {
    RDNA4_LOAD_DONT_CARE = 0,
    RDNA4_LOAD_LOAD      = 1,
    RDNA4_LOAD_CLEAR     = 2
};

enum rdna4_store_action {
    RDNA4_STORE_DONT_CARE                     = 0,
    RDNA4_STORE_STORE                         = 1,
    RDNA4_STORE_MULTISAMPLE_RESOLVE           = 2,
    RDNA4_STORE_STORE_AND_MULTISAMPLE_RESOLVE = 3
};

enum rdna4_prim_type {
    RDNA4_PRIM_POINT          = 0,
    RDNA4_PRIM_LINE           = 1,
    RDNA4_PRIM_LINE_STRIP     = 2,
    RDNA4_PRIM_TRIANGLE       = 3,
    RDNA4_PRIM_TRIANGLE_STRIP = 4,
    RDNA4_PRIM_PATCH_LIST     = 5
};

enum rdna4_cull_mode {
    RDNA4_CULL_NONE  = 0,
    RDNA4_CULL_FRONT = 1,
    RDNA4_CULL_BACK  = 2
};

enum rdna4_winding {
    RDNA4_WINDING_CW  = 0,
    RDNA4_WINDING_CCW = 1
};

enum rdna4_provoking_vertex {
    RDNA4_PROVOKING_FIRST = 0,
    RDNA4_PROVOKING_LAST  = 1
};

/* Opaque backend handle */
typedef struct rdna4_vk_ctx rdna4_vk_ctx_t;

/* GPU Buffer resource */
typedef struct rdna4_vk_buffer {
    uint64_t                id;
    size_t                  size;
    uint32_t                storage_mode; /* enum rdna4_storage_mode */
    VkBuffer                vk_buffer;
    VkDeviceMemory          vk_memory;
    uint64_t                mem_offset;
    uint64_t                mem_alloc_size;
    uint32_t                mem_type_index;
    uint32_t                mem_pool_kind; /* 0=direct, 1=slab, 2=whole-recycle, 3=host-import */
    uint32_t                mem_slab_id;
    uint32_t                mem_reserved;
    VkBuffer                vk_staging_buffer; /* Managed VRAM twin host staging */
    VkDeviceMemory          vk_staging_memory;
    uint64_t                staging_mem_offset;
    uint64_t                staging_alloc_size;
    uint32_t                staging_mt;
    uint32_t                staging_pool_kind;
    uint32_t                staging_slab_id;
    uint32_t                staging_reserved;
    uint64_t                device_address;
    void                   *mapped_ptr;   /* NULL for MTLStorageModePrivate */
    void                   *fallback_mem; /* CPU memory only in offline/shared mode */
    uint64_t                dirty_start;
    uint64_t                dirty_end;
    uint64_t                last_submit_ticket; /* Honest -isComplete / -waitUntilComplete */
    bool                    is_device_local;
    bool                    needs_staging_sync;
    bool                    has_vram_twin;
    bool                    is_host_imported;
} rdna4_vk_buffer_t;

/* Texture descriptor (supports 1D/2D/3D/Cube/Arrays/2DMS/Buffer + BC1-BC7) */
typedef struct rdna4_vk_texture_desc {
    uint32_t mtl_texture_type; /* MTLTextureType */
    uint32_t mtl_pixel_format; /* MTLPixelFormat */
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t mipmap_level_count;
    uint32_t sample_count;     /* 1, 2, 4, or 8 */
    uint32_t array_length;
    uint32_t usage;            /* MTLTextureUsage */
    uint32_t storage_mode;     /* enum rdna4_storage_mode */
    uint8_t  swizzle[4];       /* MTLTextureSwizzle (r,g,b,a) */
    uint32_t iosurface_id;     /* non-zero if backed by IOSurface */
    void    *iosurface_ref;    /* IOSurfaceRef if backed */
} rdna4_vk_texture_desc_t;

typedef struct rdna4_vk_texture {
    uint64_t                id;
    rdna4_vk_texture_desc_t desc;
    VkFormat                vk_format;
    VkImageType             vk_image_type;
    VkImageViewType         vk_view_type;
    VkImageAspectFlags      vk_aspect;
    VkSampleCountFlagBits   vk_samples;
    VkImage                 vk_image;
    VkDeviceMemory          vk_memory;
    VkImageView             vk_view;            /* sampling view (depth-only for D+S) */
    VkImageView             vk_attachment_view; /* full aspect view (D|S for framebuffer) */
    VkImageLayout           current_layout;
    uint32_t                base_mip;
    uint32_t                base_slice;
    bool                    is_view;
    bool                    is_device_local; /* true => 100% VRAM resident */
    bool                    owns_image;
    bool                    ios_zero_copy_linear; /* Path (a): direct linear VkImage over IOSurface */
    bool                    ios_shared_import;    /* Memory owned by P4 impcache */
    bool                    ios_has_vram_shadow;  /* >= 4 MiB VRAM shadow synced via IOSurfaceGetSeed */
    VkBuffer                ios_import_buf;       /* Staging/host-imported VkBuffer over IOSurface */
    VkDeviceMemory          ios_import_mem;       /* Shared or dedicated imported VkDeviceMemory */
    uint64_t                ios_import_size;
    uint32_t                ios_last_seed;
    uint32_t                ios_bpr;
    uint64_t                last_submit_ticket;   /* Honest -isComplete / -waitUntilComplete */
    uint8_t                *host_shadow;     /* NULL for Private VRAM textures! */
    size_t                  host_shadow_size;
    struct rdna4_vk_texture *parent;
} rdna4_vk_texture_t;

/* Sampler descriptor (up to 16x anisotropy + shadow compare) */
typedef struct rdna4_vk_sampler_desc {
    uint32_t min_filter;        /* 0=nearest, 1=linear */
    uint32_t mag_filter;        /* 0=nearest, 1=linear */
    uint32_t mip_filter;        /* 0=none, 1=nearest, 2=linear */
    uint32_t max_anisotropy;    /* 1..16 */
    uint32_t s_address_mode;    /* MTLSamplerAddressMode */
    uint32_t t_address_mode;
    uint32_t r_address_mode;
    uint32_t border_color;      /* MTLSamplerBorderColor */
    uint32_t compare_function;  /* MTLCompareFunction (0=never/off, 1..8) */
    float    lod_min_clamp;
    float    lod_max_clamp;
    bool     normalized_coords;
    bool     compare_enable;
} rdna4_vk_sampler_desc_t;

typedef struct rdna4_vk_sampler {
    uint64_t                id;
    rdna4_vk_sampler_desc_t desc;
    VkSampler               vk_sampler;
} rdna4_vk_sampler_t;

/* Depth/Stencil state description */
typedef struct rdna4_vk_stencil_op_state {
    uint32_t stencil_compare_fn; /* MTLCompareFunction */
    uint32_t stencil_fail_op;    /* MTLStencilOperation */
    uint32_t depth_fail_op;
    uint32_t depth_stencil_pass_op;
    uint32_t read_mask;
    uint32_t write_mask;
} rdna4_vk_stencil_op_state_t;

typedef struct rdna4_vk_depth_stencil_desc {
    uint32_t                    depth_compare_fn; /* MTLCompareFunction */
    bool                        depth_write_enabled;
    bool                        stencil_enabled;
    rdna4_vk_stencil_op_state_t front_face;
    rdna4_vk_stencil_op_state_t back_face;
} rdna4_vk_depth_stencil_desc_t;

/* Vertex input attribute & layout */
typedef struct rdna4_vk_vertex_attrib {
    uint32_t location;
    uint32_t buffer_index;
    uint32_t offset;
    uint32_t mtl_format;   /* MTLVertexFormat */
    uint32_t spirv_scalar; /* enum rdna4_air_scalar_type */
    bool     enabled;
} rdna4_vk_vertex_attrib_t;

typedef struct rdna4_vk_vertex_layout {
    uint32_t buffer_index;
    uint32_t stride;
    uint32_t step_function; /* 1=per-vertex, 2=per-instance, 3=per-patch, 4=per-patch-cp */
    uint32_t step_rate;
    bool     enabled;
} rdna4_vk_vertex_layout_t;

/* Per-MRT blend state */
typedef struct rdna4_vk_color_attach_state {
    uint32_t mtl_pixel_format;
    bool     blending_enabled;
    uint32_t src_rgb_factor;
    uint32_t dst_rgb_factor;
    uint32_t rgb_blend_op;
    uint32_t src_alpha_factor;
    uint32_t dst_alpha_factor;
    uint32_t alpha_blend_op;
    uint32_t write_mask; /* MTLColorWriteMask */
} rdna4_vk_color_attach_state_t;

/* Shader module (cached SPIR-V + reflection) */
typedef struct rdna4_vk_shader {
    uint8_t                  sha256[RDNA4_SHA256_BYTES];
    char                     sha256_hex[RDNA4_SHA256_HEX_LEN];
    uint32_t                 stage; /* enum rdna4_air_stage */
    uint32_t                 flags;
    char                     entry_name[128];
    uint32_t                *spirv_words;
    size_t                   spirv_word_count;
    VkShaderModule           vk_module;
    uint32_t                 local_size[3];
    uint32_t                 push_const_size;
    uint32_t                 num_bindings;
    struct rdna4_air_binding bindings[RDNA4_AIR_MAX_BINDINGS];
    /* Bit i set when bindings[i] is __buffer_address_table (vk_binding 640).
     * Precomputed at shader create / disk-cache load so the per-draw descriptor
     * signature loop never needs strcmp. */
    uint64_t                 table_bind_mask;
    uint32_t                 num_inputs;
    struct rdna4_air_vertex_input inputs[RDNA4_AIR_MAX_INPUTS];
    bool                     uses_tessellation;
    bool                     from_ram_cache;
    bool                     from_disk_cache;
} rdna4_vk_shader_t;

/* Render Pipeline State description (Graphics + Tessellation + MSAA + MRT) */
typedef struct rdna4_vk_render_pso_desc {
    const rdna4_vk_shader_t      *vertex_shader;
    const rdna4_vk_shader_t      *fragment_shader;
    const rdna4_vk_shader_t      *tess_ctl_shader; /* optional TCS */
    const rdna4_vk_shader_t      *tess_evl_shader; /* optional TES */
    uint32_t                      sample_count;    /* 1, 2, 4, 8 */
    bool                          alpha_to_coverage;
    bool                          alpha_to_one;
    bool                          rasterization_enabled;
    uint32_t                      color_attachment_count;
    rdna4_vk_color_attach_state_t color_attachments[RDNA4_MAX_COLOR_ATTACHMENTS];
    uint32_t                      depth_pixel_format;
    uint32_t                      stencil_pixel_format;
    uint32_t                      num_vertex_attribs;
    rdna4_vk_vertex_attrib_t      vertex_attribs[RDNA4_MAX_VERTEX_ATTRIBS];
    uint32_t                      num_vertex_layouts;
    rdna4_vk_vertex_layout_t      vertex_layouts[RDNA4_MAX_VERTEX_BUFFERS];
    /* Tessellation state */
    uint32_t                      max_tessellation_factor;
    uint32_t                      tess_partition_mode;
    uint32_t                      tess_output_winding;
    uint32_t                      tess_control_point_index_type;
    uint32_t                      patch_control_points;
    bool                          tess_factor_scale_enabled;
} rdna4_vk_render_pso_desc_t;

typedef struct rdna4_vk_render_pso {
    uint64_t                   id;
    uint64_t                   state_hash;
    rdna4_vk_render_pso_desc_t desc;
    VkDescriptorSetLayout      vs_set_layout;
    VkDescriptorSetLayout      fs_set_layout;
    VkPipelineLayout           pipeline_layout;
    uint64_t                   vs_dynamic_mask;
    uint64_t                   fs_dynamic_mask;
    uint32_t                   vs_dyn_count;
    uint32_t                   fs_dyn_count;
    uint8_t                    vs_dyn_idx[16];
    uint8_t                    fs_dyn_idx[16];
    uint32_t                   vs_static_buf_mask;
    uint32_t                   fs_static_buf_mask;
    bool                       has_blending;
    bool                       has_tessellation;
    /* Variant cache stored internally in C++ */
    void                      *variants_impl;
} rdna4_vk_render_pso_t;

typedef struct rdna4_vk_compute_pso {
    uint64_t                 id;
    const rdna4_vk_shader_t *shader;
    VkDescriptorSetLayout    set_layout;
    VkPipelineLayout         pipeline_layout;
    VkPipeline               pipeline;
    uint64_t                 dynamic_mask;
    uint32_t                 dyn_count;
    uint8_t                  dyn_idx[16];
    uint32_t                 static_buf_mask;
    uint32_t                 max_threads_per_threadgroup;
    uint32_t                 thread_execution_width; /* 32 or 64 on GFX1200 */
} rdna4_vk_compute_pso_t;

/* Dynamic descriptor ring & UBO ring statistics */
typedef struct rdna4_vk_ring_stats {
    uint32_t frames_in_flight;
    uint32_t current_frame_index;
    uint64_t total_frame_wraps;
    uint64_t total_desc_allocs;
    uint64_t total_desc_resets;
    uint64_t total_ubo_allocs;
    uint64_t total_ubo_bytes;
    uint64_t dynamic_heap_allocs_on_hot_path; /* MUST remain 0! */
} rdna4_vk_ring_stats_t;

/* Shader & Pipeline Cache statistics */
typedef struct rdna4_vk_cache_stats {
    uint64_t shader_ram_hits;
    uint64_t shader_disk_hits;
    uint64_t shader_misses;
    uint64_t pso_variant_hits;
    uint64_t pso_variant_misses;
    uint64_t vk_pipeline_cache_bytes;
    char     cache_dir[512];
} rdna4_vk_cache_stats_t;

/* Hardware & backend status summary */
typedef struct rdna4_vk_device_info {
    bool     vulkan_loaded;
    bool     vulkan_device_ready;
    bool     air2spirv_loaded;
    bool     has_transfer_queue;
    bool     has_timeline_semaphore;
    bool     has_provoking_vertex;
    bool     has_tessellation;
    bool     has_anisotropy_16x;
    bool     has_bc_compression;
    bool     has_external_memory_host;
    uint64_t min_host_import_align;
    uint32_t api_version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint64_t vram_bytes;
    uint32_t max_sample_count;
    int32_t  init_vk_result;
    char     init_error[256];
    char     device_name[256];
    char     driver_info[256];
} rdna4_vk_device_info_t;

/* Compact encoded command stream opcodes (flat arena, zero heap alloc per draw!) */
enum rdna4_cmd_opcode {
    RDNA4_CMD_NOP = 0,
    RDNA4_CMD_BEGIN_RENDER_PASS,
    RDNA4_CMD_END_RENDER_PASS,
    RDNA4_CMD_SET_RENDER_PSO,
    RDNA4_CMD_SET_DEPTH_STENCIL,
    RDNA4_CMD_SET_VIEWPORT,
    RDNA4_CMD_SET_SCISSOR,
    RDNA4_CMD_SET_CULL_MODE,
    RDNA4_CMD_SET_FRONT_FACING,
    RDNA4_CMD_SET_DEPTH_BIAS,
    RDNA4_CMD_SET_DEPTH_CLIP,
    RDNA4_CMD_SET_BLEND_COLOR,
    RDNA4_CMD_SET_STENCIL_REF,
    RDNA4_CMD_SET_PROVOKING_VERTEX,
    RDNA4_CMD_SET_PRIMITIVE_RESTART,
    RDNA4_CMD_SET_TESS_FACTOR_BUF,
    RDNA4_CMD_SET_TESS_FACTOR_SCALE,
    RDNA4_CMD_BIND_VERTEX_BUFFER,
    RDNA4_CMD_BIND_FRAGMENT_BUFFER,
    RDNA4_CMD_BIND_VERTEX_TEXTURE,
    RDNA4_CMD_BIND_FRAGMENT_TEXTURE,
    RDNA4_CMD_BIND_VERTEX_SAMPLER,
    RDNA4_CMD_BIND_FRAGMENT_SAMPLER,
    RDNA4_CMD_DRAW,
    RDNA4_CMD_DRAW_INDEXED,
    RDNA4_CMD_DRAW_INDIRECT,
    RDNA4_CMD_DRAW_INDEXED_INDIRECT,
    RDNA4_CMD_DRAW_PATCHES,
    RDNA4_CMD_DRAW_INDEXED_PATCHES,
    RDNA4_CMD_BEGIN_COMPUTE,
    RDNA4_CMD_SET_COMPUTE_PSO,
    RDNA4_CMD_BIND_COMPUTE_BUFFER,
    RDNA4_CMD_BIND_COMPUTE_TEXTURE,
    RDNA4_CMD_BIND_COMPUTE_SAMPLER,
    RDNA4_CMD_DISPATCH_THREADGROUPS,
    RDNA4_CMD_DISPATCH_THREADS,
    RDNA4_CMD_END_COMPUTE,
    RDNA4_CMD_BLIT_COPY_BUF_TO_BUF,
    RDNA4_CMD_BLIT_COPY_BUF_TO_TEX,
    RDNA4_CMD_BLIT_COPY_TEX_TO_BUF,
    RDNA4_CMD_BLIT_COPY_TEX_TO_TEX,
    RDNA4_CMD_BLIT_FILL_BUFFER,
    RDNA4_CMD_BLIT_GEN_MIPMAPS,
    RDNA4_CMD_BLIT_SYNC_RESOURCE,
    RDNA4_CMD_WAIT_EVENT,
    RDNA4_CMD_SIGNAL_EVENT,
    RDNA4_CMD_PRESENT_IOSURFACE
};

typedef struct rdna4_cmd_render_pass_attach {
    rdna4_vk_texture_t *texture;
    rdna4_vk_texture_t *resolve_texture;
    uint32_t            level;
    uint32_t            slice;
    uint32_t            load_action;
    uint32_t            store_action;
    double              clear_color[4];
} rdna4_cmd_render_pass_attach_t;

typedef struct rdna4_cmd_depth_attach {
    rdna4_vk_texture_t *texture;
    rdna4_vk_texture_t *resolve_texture;
    uint32_t            level;
    uint32_t            slice;
    uint32_t            load_action;
    uint32_t            store_action;
    double              clear_depth;
    uint32_t            clear_stencil;
} rdna4_cmd_depth_attach_t;

typedef struct rdna4_cmd_blit_region {
    uint64_t buffer_offset;
    uint32_t bytes_per_row;
    uint32_t bytes_per_image;
    uint32_t src_slice;
    uint32_t src_level;
    uint32_t src_x;
    uint32_t src_y;
    uint32_t src_z;
    uint32_t dst_slice;
    uint32_t dst_level;
    uint32_t dst_x;
    uint32_t dst_y;
    uint32_t dst_z;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
} rdna4_cmd_blit_region_t;

typedef struct rdna4_cmd_render_pass {
    uint32_t                       color_count;
    rdna4_cmd_render_pass_attach_t colors[RDNA4_MAX_COLOR_ATTACHMENTS];
    rdna4_cmd_depth_attach_t       depth;
    rdna4_cmd_depth_attach_t       stencil;
    uint32_t                       render_width;
    uint32_t                       render_height;
    uint32_t                       sample_count;
} rdna4_cmd_render_pass_t;

/* Fixed-size compact 64-byte command packet (zero malloc per draw!) */
typedef struct rdna4_cmd_packet {
    uint32_t opcode;
    uint32_t u0;
    uint32_t u1;
    uint32_t u2;
    uint64_t p0;
    uint64_t p1;
    uint64_t p2;
    uint64_t p3;
    float    f0;
    float    f1;
    float    f2;
    float    f3;
} rdna4_cmd_packet_t;

/* Completion callback fired asynchronously by watcher thread */
typedef void (*rdna4_completion_cb)(uint64_t ticket, int status, void *user_ctx);

typedef struct rdna4_submit_batch {
    const rdna4_cmd_packet_t      *packets;
    uint32_t                       packet_count;
    const rdna4_cmd_render_pass_t *render_passes;
    uint32_t                       render_pass_count;
    const uint8_t                 *inline_data;
    size_t                         inline_data_size;
    rdna4_completion_cb            scheduled_cb;
    rdna4_completion_cb            completed_cb;
    void                          *user_ctx;
    bool                           no_texture_binds;
} rdna4_submit_batch_t;

/* =========================================================================
 * Backend Lifecycle & Queries
 * ========================================================================= */
rdna4_vk_ctx_t *rdna4_vk_create(const char *cache_dir_override);
void            rdna4_vk_destroy(rdna4_vk_ctx_t *ctx);
void            rdna4_vk_set_require_live_vulkan(rdna4_vk_ctx_t *ctx, bool require_live);
const char     *rdna4_vk_get_last_error(rdna4_vk_ctx_t *ctx);
void            rdna4_vk_get_device_info(rdna4_vk_ctx_t *ctx, rdna4_vk_device_info_t *out);
void            rdna4_vk_get_ring_stats(rdna4_vk_ctx_t *ctx, rdna4_vk_ring_stats_t *out);
void            rdna4_vk_get_cache_stats(rdna4_vk_ctx_t *ctx, rdna4_vk_cache_stats_t *out);

/* CPU encode-path instrumentation hook (RDNA4_PERF_STATS=1; see rdna4_vk_backend.cpp).
 * Called by RDNA4MTLCommandBuffer -commit with the CPU ns spent inside
 * rdna4_vk_submit_async and the CB packet count; a no-op when disabled. */
bool            rdna4_perf_stats_enabled(void);
void            rdna4_perf_note_metal_commit(uint64_t ns, uint32_t packets);

/* Pixel & vertex format conversion helpers */
VkFormat rdna4_mtl_pixel_format_to_vk(uint32_t mtl_pixel_format);
uint32_t rdna4_mtl_pixel_format_bpp(uint32_t mtl_pixel_format);
bool     rdna4_mtl_pixel_format_is_bc(uint32_t mtl_pixel_format);
bool     rdna4_mtl_pixel_format_is_depth(uint32_t mtl_pixel_format);
bool     rdna4_mtl_pixel_format_is_stencil(uint32_t mtl_pixel_format);
VkFormat rdna4_mtl_vertex_format_to_vk(uint32_t mtl_vertex_format, uint32_t spirv_scalar_type);

/* =========================================================================
 * Resource Management (100% VRAM Private + Shared/Managed + Views)
 * ========================================================================= */
rdna4_vk_buffer_t *rdna4_vk_buffer_create(rdna4_vk_ctx_t *ctx, size_t size,
                                          uint32_t storage_mode, const void *initial_data);
rdna4_vk_buffer_t *rdna4_vk_buffer_create_nocopy(rdna4_vk_ctx_t *ctx, void *host_ptr,
                                                 size_t size, uint32_t storage_mode);
void               rdna4_vk_buffer_mark_dirty(rdna4_vk_buffer_t *buf, uint64_t offset, uint64_t length);
void               rdna4_vk_note_did_modify_range(rdna4_vk_ctx_t *ctx, rdna4_vk_buffer_t *buf,
                                                  uint64_t offset, uint64_t length);
void               rdna4_vk_buffer_destroy(rdna4_vk_ctx_t *ctx, rdna4_vk_buffer_t *buf);

rdna4_vk_texture_t *rdna4_vk_texture_create(rdna4_vk_ctx_t *ctx, const rdna4_vk_texture_desc_t *desc);
rdna4_vk_texture_t *rdna4_vk_texture_create_view(rdna4_vk_ctx_t *ctx, rdna4_vk_texture_t *parent,
                                                 uint32_t mtl_pixel_format, uint32_t mtl_texture_type,
                                                 uint32_t base_mip, uint32_t mip_count,
                                                 uint32_t base_slice, uint32_t slice_count,
                                                 const uint8_t swizzle[4]);
int                 rdna4_vk_texture_upload_region(rdna4_vk_ctx_t *ctx, rdna4_vk_texture_t *tex,
                                                   uint32_t mip, uint32_t slice,
                                                   uint32_t x, uint32_t y, uint32_t z,
                                                   uint32_t w, uint32_t h, uint32_t d,
                                                   const void *src_bytes, size_t bytes_per_row,
                                                   size_t bytes_per_image);
int                 rdna4_vk_texture_download_region(rdna4_vk_ctx_t *ctx, rdna4_vk_texture_t *tex,
                                                     uint32_t mip, uint32_t slice,
                                                     uint32_t x, uint32_t y, uint32_t z,
                                                     uint32_t w, uint32_t h, uint32_t d,
                                                     void *dst_bytes, size_t bytes_per_row,
                                                     size_t bytes_per_image);
void                rdna4_vk_texture_destroy(rdna4_vk_ctx_t *ctx, rdna4_vk_texture_t *tex);

rdna4_vk_sampler_t *rdna4_vk_sampler_create(rdna4_vk_ctx_t *ctx, const rdna4_vk_sampler_desc_t *desc);
void                rdna4_vk_sampler_destroy(rdna4_vk_ctx_t *ctx, rdna4_vk_sampler_t *smp);

/* =========================================================================
 * Shader Translation (AIR->SPIR-V via dlopen + Persistent RAM/Disk Cache)
 * ========================================================================= */
rdna4_vk_shader_t *rdna4_vk_shader_create_from_air(rdna4_vk_ctx_t *ctx,
                                                   const uint8_t *air_data, size_t air_size,
                                                   const char *entry_name, uint32_t stage,
                                                   uint32_t flags,
                                                   char *err_buf, size_t err_buf_len);

/* Direct cache-store/lookup helper (also supports precompiled SPIR-V + reflection) */
rdna4_vk_shader_t *rdna4_vk_shader_create_from_spirv(rdna4_vk_ctx_t *ctx,
                                                     const uint8_t air_sha256[RDNA4_SHA256_BYTES],
                                                     const uint32_t *spirv_words, size_t word_count,
                                                     const char *entry_name, uint32_t stage,
                                                     uint32_t flags,
                                                     const struct rdna4_air_binding *bindings,
                                                     uint32_t num_bindings,
                                                     const struct rdna4_air_vertex_input *inputs,
                                                     uint32_t num_inputs);

void rdna4_vk_shader_release(rdna4_vk_ctx_t *ctx, rdna4_vk_shader_t *shader);

/* =========================================================================
 * Pipeline States (Graphics + Tessellation + Compute + Persistent VkPipelineCache)
 * ========================================================================= */
rdna4_vk_render_pso_t  *rdna4_vk_render_pso_create(rdna4_vk_ctx_t *ctx,
                                                   const rdna4_vk_render_pso_desc_t *desc,
                                                   char *err_buf, size_t err_buf_len);
void                    rdna4_vk_render_pso_destroy(rdna4_vk_ctx_t *ctx, rdna4_vk_render_pso_t *pso);

rdna4_vk_compute_pso_t *rdna4_vk_compute_pso_create(rdna4_vk_ctx_t *ctx,
                                                    const rdna4_vk_shader_t *shader,
                                                    char *err_buf, size_t err_buf_len);
void                    rdna4_vk_compute_pso_destroy(rdna4_vk_ctx_t *ctx, rdna4_vk_compute_pso_t *pso);
void                    rdna4_vk_pipeline_cache_flush(rdna4_vk_ctx_t *ctx);

/* =========================================================================
 * Dynamic Descriptor & UBO Ring Allocator (O(1) per-frame reset)
 * ========================================================================= */
bool rdna4_vk_ring_begin_frame(rdna4_vk_ctx_t *ctx, uint32_t *out_frame_idx);
bool rdna4_vk_ring_alloc_ubo(rdna4_vk_ctx_t *ctx, uint32_t frame_idx,
                             size_t size, size_t alignment,
                             uint64_t *out_offset, void **out_cpu_ptr);
bool rdna4_vk_ring_alloc_descriptor_slot(rdna4_vk_ctx_t *ctx, uint32_t frame_idx,
                                         VkDescriptorSetLayout layout,
                                         VkDescriptorSet *out_set,
                                         uint32_t *out_slot_index);

/* =========================================================================
 * Async 3-Frame-In-Flight Pipelined Command Submission
 * ========================================================================= */
uint64_t rdna4_vk_submit_async(rdna4_vk_ctx_t *ctx, const rdna4_submit_batch_t *batch);
void     rdna4_vk_flush_pending(rdna4_vk_ctx_t *ctx);
bool     rdna4_vk_wait_ticket(rdna4_vk_ctx_t *ctx, uint64_t ticket, uint64_t timeout_ns);
bool     rdna4_vk_is_ticket_complete(rdna4_vk_ctx_t *ctx, uint64_t ticket);
int32_t  rdna4_vk_get_ticket_status(rdna4_vk_ctx_t *ctx, uint64_t ticket);
uint64_t rdna4_vk_get_ticket_gpu_duration_ns(rdna4_vk_ctx_t *ctx, uint64_t ticket);
bool     rdna4_vk_resource_is_complete(rdna4_vk_ctx_t *ctx, uint64_t last_ticket);
void     rdna4_vk_resource_wait_complete(rdna4_vk_ctx_t *ctx, uint64_t last_ticket);

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_VK_BACKEND_H */
