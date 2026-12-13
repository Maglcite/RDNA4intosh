/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Shared Kernel <-> Userspace ABI (UAPI) for RDNA4Core / RDNA4UserClient.
 * Consumed by:
 *   - kernel/core/rdna4_userclient.cpp (IOUserClient)
 *   - tests/sim_navi44/ (host-mode Virtual Navi 44 UAPI server)
 *   - userspace/mesa-bridge/ (ac_apple_iokit.c for Mesa RADV + ACO + Zink)
 *   - userspace/metal-plugin/ (RDNA4MTLDriver.bundle)
 *   - tools/rdna4ctl.cpp (diagnostics, telemetry, performance tuning CLI)
 */

#ifndef RDNA4_UAPI_H
#define RDNA4_UAPI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RDNA4_UAPI_VERSION_MAJOR    1u
#define RDNA4_UAPI_VERSION_MINOR    1u
#define RDNA4_UAPI_MAGIC            0x52443434u /* "RD44" */
#define RDNA4_SERVICE_NAME          "RDNA4Core"
#define RDNA4_ACCEL_SERVICE_NAME    "RDNA4Accel"
#define RDNA4_FB_SERVICE_NAME       "RDNA4FB"

/* =========================================================================
 * IOUserClient External Method Selectors
 * ========================================================================= */
enum rdna4_uc_selector {
    RDNA4_UC_GET_INFO            = 0,  /* Query Navi 44 HW/IP/VRAM/tiling/clock info */
    RDNA4_UC_BO_CREATE           = 1,  /* Allocate VRAM / WC-VRAM / GTT buffer object */
    RDNA4_UC_BO_DESTROY          = 2,  /* Destroy buffer object */
    RDNA4_UC_BO_GET_MMAP_TOKEN   = 3,  /* Get memoryType token for IOConnectMapMemory64 */
    RDNA4_UC_BO_IMPORT_IOSURFACE = 4,  /* Import macOS IOSurfaceID as GPU BO */
    RDNA4_UC_BO_GET_SCANOUT      = 5,  /* Export/acquire active DCN 4.0.1 scanout BO */
    RDNA4_UC_VA_OP               = 6,  /* 48-bit GPUVA map / unmap / replace / clear */
    RDNA4_UC_CTX_OP              = 7,  /* Create / destroy / query GPU context */
    RDNA4_UC_CS_SUBMIT           = 8,  /* Batched multi-IB GFX / Compute / SDMA submit */
    RDNA4_UC_SYNCOBJ_OP          = 9,  /* Timeline syncobj create/destroy/wait/signal/query */
    RDNA4_UC_SMU_PERF_OP         = 10, /* SMU 14.0.2 DPM profile / clocks / telemetry */
    RDNA4_UC_DISPLAY_FLIP        = 11, /* Tear-free DCN 4.0.1 VSYNC page flip */
    RDNA4_UC_RING_RESET          = 12, /* Per-queue MES soft reset */
    RDNA4_UC_FW_STAGE            = 13, /* Stage firmware binary blob from userland */
    RDNA4_UC_DEBUG_STATS         = 14, /* Ring ptrs, submit counts, VM faults, latency */
    RDNA4_UC_BO_IMPORT_HOST      = 15, /* Pin caller's page-aligned host VA as GTT/SYSTEM BO */
    RDNA4_UC_METHOD_COUNT        = 16
};

/* =========================================================================
 * Memory Domains & BO Flags
 * ========================================================================= */
#define RDNA4_DOMAIN_CPU             (1u << 0)
#define RDNA4_DOMAIN_GTT             (1u << 1)
#define RDNA4_DOMAIN_VRAM            (1u << 2)

#define RDNA4_BO_CPU_ACCESS_REQUIRED (1u << 0) /* CPU-visible WC VRAM or GTT */
#define RDNA4_BO_NO_CPU_ACCESS       (1u << 1) /* Pure device-local 16GB VRAM (8x MSAA/RTs!) */
#define RDNA4_BO_CPU_GTT_USWC        (1u << 2) /* Write-combined GTT */
#define RDNA4_BO_VRAM_CLEARED        (1u << 3) /* Zero-cleared on creation */
#define RDNA4_BO_GFX12_DCC           (1u << 4) /* GFX12 Delta Color Compression PTE bit */
#define RDNA4_BO_UNCACHED            (1u << 5) /* MTYPE_UC */
#define RDNA4_BO_SCANOUT             (1u << 6) /* DCN 4.0.1 displayable scanout */
#define RDNA4_BO_HUGE_PAGE_HINT      (1u << 7) /* Prefer 64KB/2MB superpage alignment */
#define RDNA4_BO_HOST_READONLY       (1u << 8) /* Imported host range wired read-only */

/* Capability bits reported in rdna4_uapi_hw_info::marketing_flags (UAPI 1.1+) */
#define RDNA4_CAP_BO_IMPORT_HOST     (1u << 0) /* RDNA4_UC_BO_IMPORT_HOST selector available */
#define RDNA4_CAP_LAZY_MEM_SYNC      (1u << 1) /* Per-submit L2/MALL rinse gated by RDNA4_CS_FLAG_EMIT_MEM_SYNC */
#define RDNA4_CAP_AUTO_BUSY_BOOST    (1u << 2) /* Kernel SMU 14.0.2 auto busy-boost active */
#define RDNA4_CAP_CS_COMPLETED_SEQNO (1u << 3) /* CS_SUBMIT_OUT returns retired completed_seqno when requested */

/* =========================================================================
 * GPUVA Mapping Operations & Flags
 * ========================================================================= */
enum rdna4_va_opcode {
    RDNA4_VA_OP_MAP     = 1,
    RDNA4_VA_OP_UNMAP   = 2,
    RDNA4_VA_OP_CLEAR   = 3,
    RDNA4_VA_OP_REPLACE = 4
};

#define RDNA4_VM_PAGE_READABLE       (1u << 0)
#define RDNA4_VM_PAGE_WRITEABLE      (1u << 1)
#define RDNA4_VM_PAGE_EXECUTABLE     (1u << 2)
#define RDNA4_VM_PAGE_PRT            (1u << 3)
#define RDNA4_VM_PAGE_NOALLOC        (1u << 4)
#define RDNA4_VM_MTYPE_DEFAULT       (0u << 5)
#define RDNA4_VM_MTYPE_NC            (1u << 5)
#define RDNA4_VM_MTYPE_UC            (2u << 5)
#define RDNA4_VM_MTYPE_MASK          (3u << 5)
#define RDNA4_VM_PAGE_DCC            (1u << 7) /* GFX12 DCC compression enabled */

/* =========================================================================
 * Hardware Ring / Engine Types
 * ========================================================================= */
enum rdna4_ip_type {
    RDNA4_HW_IP_GFX     = 0,
    RDNA4_HW_IP_COMPUTE = 1,
    RDNA4_HW_IP_DMA     = 2, /* SDMA 7.0.0 */
    RDNA4_HW_IP_VCN_DEC = 3,
    RDNA4_HW_IP_COUNT   = 4
};

/* =========================================================================
 * RDNA4_UC_GET_INFO Output Payload (matches Mesa ac_gpu_info for GFX1200!)
 * ========================================================================= */
struct rdna4_uapi_hw_info {
    uint32_t uapi_version_major;
    uint32_t uapi_version_minor;
    uint32_t vendor_id;              /* 0x1002 */
    uint32_t device_id;              /* 0x7590 (Navi 44 XT / RX 9060 XT) */
    uint32_t revision_id;
    uint32_t pci_domain;
    uint32_t pci_bus;
    uint32_t pci_dev;
    uint32_t pci_func;
    uint32_t family_id;              /* 152 (AMDGPU_FAMILY_GC_12_0_0) */
    uint32_t chip_external_rev;      /* 0x40+rev Navi 44 (GFX1200), 0x50+rev Navi 48 (GFX1201) */
    uint32_t marketing_flags;

    /* IP Versions (packed major<<16 | minor<<8 | rev) */
    uint32_t ip_gc_ver;              /* 0x000C0000 = 12.0.0 */
    uint32_t ip_sdma_ver;            /* 0x00070000 = 7.0.0 */
    uint32_t ip_psp_ver;             /* 0x000E0002 = 14.0.2 */
    uint32_t ip_smu_ver;             /* 0x000E0002 = 14.0.2 */
    uint32_t ip_dcn_ver;             /* 0x00040001 = 4.0.1 */
    uint32_t ip_vcn_ver;             /* 0x00050000 = 5.0.0 */
    uint32_t ip_mmhub_ver;           /* 0x00040100 = 4.1.0 */
    uint32_t ip_ih_ver;              /* 0x00070000 = 7.0.0 */

    /* Memory & Apertures */
    uint64_t vram_size;              /* 16 GiB (0x400000000) */
    uint64_t vram_cpu_visible_size;  /* 256 MiB or 16 GiB with ReBAR */
    uint64_t gtt_size;               /* Host GTT aperture size */
    uint64_t vram_usage;
    uint64_t gtt_usage;
    uint64_t va_start;               /* 0x0000000000200000 (2 MiB) */
    uint64_t va_end;                 /* 0x0000800000000000 (128 TiB, 47-bit user VA) */
    uint32_t vram_type;              /* 9 = GDDR6 */
    uint32_t vram_bit_width;         /* 128-bit on Navi 44 */
    uint32_t mall_size_bytes;        /* 32 MiB Infinity Cache (MALL) */
    uint32_t l2_cache_size_bytes;    /* 4 MiB L2 */

    /* Compute / Raster Geometry (Navi 44 XT: 2 SE, 2 SH/SE, 8 CU/SH = 32 CUs) */
    uint32_t num_se;                 /* 2 */
    uint32_t num_sh_per_se;          /* 2 */
    uint32_t num_cu_per_sh;          /* 8 */
    uint32_t num_active_cu;          /* 32 */
    uint32_t num_rb_pipes;           /* 8 (64 ROPs) */
    uint32_t cu_bitmap[4][4];        /* Active CU mask per [se][sh] */
    uint32_t enabled_rb_pipes_mask;
    uint32_t gb_addr_config;         /* GFX12 addrlib tiling config */
    uint32_t pa_sc_tile_steering_override;
    uint32_t max_wave64_per_simd;    /* 16 */
    uint32_t num_physical_sgprs_per_simd;
    uint32_t num_physical_wave64_vgprs_per_simd;
    uint32_t simds_per_cu;           /* 2 (WGP = 2 CUs, 4 SIMDs) */

    /* Clocks & Firmware Versions */
    uint32_t max_engine_clk_khz;     /* 3130000 kHz (3.13 GHz boost!) */
    uint32_t max_memory_clk_khz;     /* 2500000 kHz (20 Gbps GDDR6) */
    uint32_t cur_engine_clk_khz;
    uint32_t cur_memory_clk_khz;
    uint32_t gpu_counter_freq_khz;   /* 100000 kHz (100 MHz ref) */
    uint32_t pfp_fw_version;
    uint32_t me_fw_version;
    uint32_t mec_fw_version;
    uint32_t mes_fw_version;
    uint32_t sdma_fw_version;
    uint32_t smu_fw_version;
    uint32_t dmub_fw_version;

    /* Feature Flags */
    uint32_t has_gfx_queue;
    uint32_t has_compute_queues;     /* Number of compute queues (4) */
    uint32_t has_sdma_queues;        /* Number of SDMA queues (2) */
    uint32_t has_dcc;                /* 1 = GFX12 DCC supported */
    uint32_t has_huge_pages;         /* 1 = 64KB/2MB VM superpages */
    uint32_t has_display;            /* 1 = DCN 4.0.1 active, 0 = headless eGPU */
    uint32_t is_egpu_tunnel;         /* 1 = Thunderbolt PCIe tunnel */
    uint32_t is_simulated;           /* 1 = Virtual Navi 44 Simulator, 0 = real HW */

    char     device_name[64];        /* "AMD Radeon RX 9060 XT 16GB" */
};

/* =========================================================================
 * BO Create / Destroy / MMap / Import
 * ========================================================================= */
struct rdna4_uapi_bo_create_in {
    uint64_t size;
    uint64_t alignment;              /* 0 => auto (64KB for VRAM, 4KB for GTT) */
    uint32_t domains;                /* RDNA4_DOMAIN_* bitmask */
    uint32_t flags;                  /* RDNA4_BO_* bitmask */
};

struct rdna4_uapi_bo_create_out {
    uint32_t handle;
    uint32_t actual_domain;
    uint64_t allocated_size;
    uint64_t mmap_token;             /* Pass to IOConnectMapMemory64 / sim_mmap */
    uint64_t vram_offset;            /* Physical VRAM offset (0 for GTT) */
};

struct rdna4_uapi_bo_import_iosurface_in {
    uint32_t iosurface_id;
    uint32_t flags;
};

#define RDNA4_HOST_IMPORT_MAX_BO     (64ULL << 20)   /* 64 MiB max per imported host BO */
#define RDNA4_HOST_IMPORT_CLIENT_CAP (4096ULL << 20) /* 4 GiB max imported host bytes per client */

struct rdna4_uapi_bo_import_host_in {
    uint64_t host_va;                /* Page-aligned user VA in caller's task */
    uint64_t size;                   /* Page-aligned byte size (4 KiB .. 64 MiB) */
    uint32_t flags;                  /* 0, RDNA4_BO_UNCACHED, or RDNA4_BO_HOST_READONLY */
    uint32_t reserved;               /* Must be 0 */
};

struct rdna4_uapi_bo_import_host_out {
    uint32_t handle;                 /* BO handle (usable with VA_OP + BO_DESTROY) */
    uint32_t actual_domain;          /* RDNA4_DOMAIN_GTT */
    uint64_t allocated_size;         /* Page-aligned imported byte size */
    uint32_t out_flags;              /* RDNA4_BO_HOST_READONLY if wired read-only */
    uint32_t reserved;               /* 0 */
};

/* =========================================================================
 * GPUVA Map / Unmap
 * ========================================================================= */
struct rdna4_uapi_va_op_in {
    uint32_t bo_handle;
    uint32_t opcode;                 /* enum rdna4_va_opcode */
    uint32_t flags;                  /* RDNA4_VM_* */
    uint32_t reserved;
    uint64_t va_address;             /* 48-bit GPU VA (page-aligned) */
    uint64_t offset_in_bo;           /* Byte offset in BO */
    uint64_t map_size;               /* Byte size (page-aligned) */
};

/* =========================================================================
 * Context Create / Destroy
 * ========================================================================= */
enum rdna4_ctx_opcode {
    RDNA4_CTX_OP_ALLOC      = 1,
    RDNA4_CTX_OP_FREE       = 2,
    RDNA4_CTX_OP_QUERY_STATE = 3
};

struct rdna4_uapi_ctx_in {
    uint32_t opcode;
    uint32_t ctx_id;
    int32_t  priority;               /* 0=normal, 1=high, 2=realtime */
    uint32_t flags;
};

struct rdna4_uapi_ctx_out {
    uint32_t ctx_id;
    uint32_t reset_counter;
    uint32_t guilty_resets;
    uint32_t innocent_resets;
};

/* =========================================================================
 * Batched Multi-IB Command Submission (CS)
 * ========================================================================= */
#define RDNA4_CS_MAX_IBS             16u
#define RDNA4_CS_MAX_SYNCOBJS        16u

/* rdna4_uapi_cs_submit_in::flags */
#define RDNA4_CS_FLAG_EMIT_MEM_SYNC        (1u << 0) /* Force full GCR L2+MALL rinse before IBs */
#define RDNA4_CS_FLAG_RET_COMPLETED_SEQNO  (1u << 1) /* Return ring completed_seqno in cs_submit_out */

struct rdna4_uapi_ib_info {
    uint64_t gpu_addr;               /* GPU VA of IB (must be dword-aligned) */
    uint32_t dw_count;               /* Dword count (up to 20-bit HW limit) */
    uint32_t flags;                  /* 0=normal, 1=CE/preamble */
};

struct rdna4_uapi_syncobj_point {
    uint32_t handle;
    uint32_t flags;
    uint64_t point;                  /* Timeline value (0 for binary syncobj) */
};

struct rdna4_uapi_cs_submit_in {
    uint32_t ctx_id;
    uint32_t ip_type;                /* enum rdna4_ip_type */
    uint32_t ip_instance;            /* 0..3 for compute, 0..1 for SDMA */
    uint32_t ring_index;
    uint32_t num_ibs;
    uint32_t num_wait_syncobjs;
    uint32_t num_signal_syncobjs;
    uint32_t flags;
    struct rdna4_uapi_ib_info       ibs[RDNA4_CS_MAX_IBS];
    struct rdna4_uapi_syncobj_point wait_syncobjs[RDNA4_CS_MAX_SYNCOBJS];
    struct rdna4_uapi_syncobj_point signal_syncobjs[RDNA4_CS_MAX_SYNCOBJS];
};

struct rdna4_uapi_cs_submit_out {
    uint64_t seqno;                  /* Monotonic ring fence sequence number */
    union {
        uint64_t submit_time_ns;     /* Default: kernel submission timestamp */
        uint64_t completed_seqno;    /* When RDNA4_CS_FLAG_RET_COMPLETED_SEQNO set */
    };
};

#if defined(__cplusplus)
static_assert(sizeof(struct rdna4_uapi_cs_submit_out) == 16,
              "rdna4_uapi_cs_submit_out ABI size must remain 16 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(struct rdna4_uapi_cs_submit_out) == 16,
               "rdna4_uapi_cs_submit_out ABI size must remain 16 bytes");
#endif

/* =========================================================================
 * Syncobj Operations (Timeline + Binary)
 * ========================================================================= */
enum rdna4_syncobj_opcode {
    RDNA4_SYNCOBJ_CREATE  = 1,
    RDNA4_SYNCOBJ_DESTROY = 2,
    RDNA4_SYNCOBJ_WAIT    = 3,
    RDNA4_SYNCOBJ_SIGNAL  = 4,
    RDNA4_SYNCOBJ_RESET    = 5,
    RDNA4_SYNCOBJ_QUERY    = 6,
    RDNA4_SYNCOBJ_TRANSFER = 7  /* points[0]=src, points[1]=dst (async payload transfer) */
};

/* Syncobj operation flags (in rdna4_uapi_syncobj_in.flags) */
#define RDNA4_SYNCOBJ_FLAG_WAIT_ALL        (1u << 0) /* WAIT: wait for all handles */
#define RDNA4_SYNCOBJ_FLAG_CREATE_SIGNALED (1u << 1) /* CREATE: create pre-signaled */
#define RDNA4_SYNCOBJ_FLAG_WAIT_AVAILABLE  (1u << 1) /* WAIT: return once fence is submitted/materialized */

struct rdna4_uapi_syncobj_in {
    uint32_t opcode;
    uint32_t count;
    uint32_t flags;                  /* RDNA4_SYNCOBJ_FLAG_* */
    uint32_t reserved;
    uint64_t timeout_ns;
    struct rdna4_uapi_syncobj_point points[RDNA4_CS_MAX_SYNCOBJS];
};

struct rdna4_uapi_syncobj_out {
    uint32_t handle;                 /* Created handle or first signaled index */
    uint32_t signaled_count;
    uint64_t value;                  /* Queried timeline value */
};

/* =========================================================================
 * SMU 14.0.2 Power/Performance Profile & Telemetry
 * ========================================================================= */
enum rdna4_smu_perf_op {
    RDNA4_SMU_OP_GET_TELEMETRY = 0,
    RDNA4_SMU_OP_SET_PROFILE   = 1,  /* 0=auto, 1=3D_FULL_SCREEN, 2=HIGH_DPM */
    RDNA4_SMU_OP_SET_CLOCKS    = 2
};

struct rdna4_uapi_smu_in {
    uint32_t opcode;
    uint32_t profile;
    uint32_t min_gfxclk_mhz;
    uint32_t max_gfxclk_mhz;
};

struct rdna4_uapi_smu_out {
    uint32_t gfxclk_mhz;
    uint32_t uclk_mhz;
    uint32_t fclk_mhz;
    uint32_t socclk_mhz;
    uint32_t temp_edge_c;
    uint32_t temp_hotspot_c;
    uint32_t temp_mem_c;
    uint32_t power_mw;
    uint32_t fan_rpm;
    uint32_t gfx_busy_pct;
    uint32_t mem_busy_pct;
    uint32_t active_profile;
    uint32_t smu_fw_version;
    uint32_t gfxoff_enabled;
};

/* =========================================================================
 * Display Flip & Debug Stats
 * ========================================================================= */
struct rdna4_uapi_display_flip_in {
    uint32_t bo_handle;
    uint32_t pipe_index;
    uint32_t width;
    uint32_t height;
    uint32_t stride_bytes;
    uint32_t format;                 /* 0=BGRA8888, 1=RGBA1010102, 2=RGBA16F */
    uint32_t flags;                  /* bit 0: vsync, bit 1: immediate */
    uint32_t syncobj_handle;
};

struct rdna4_uapi_fw_stage_in {
    uint32_t fw_id;                  /* enum rdna4_fw_blob_id */
    uint32_t size_bytes;
    uint64_t user_ptr;
};

struct rdna4_uapi_debug_stats {
    uint64_t total_submits;
    uint64_t gfx_submits;
    uint64_t compute_submits;
    uint64_t sdma_submits;
    uint64_t total_fences_signaled;
    uint64_t total_irqs;
    uint64_t total_vm_faults;
    uint64_t last_vm_fault_addr;
    uint32_t last_vm_fault_status;
    uint32_t queue_resets;
    uint64_t gfx_wptr;
    uint64_t gfx_rptr;
    uint64_t sdma0_wptr;
    uint64_t sdma0_rptr;
    uint64_t vram_allocated_bytes;
    uint64_t vram_visible_allocated_bytes;
    uint64_t gtt_allocated_bytes;
    uint64_t avg_submit_latency_ns;
    uint32_t active_clients;
    uint32_t active_bos;
    uint32_t active_vmids;
    uint32_t display_flips;
};

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_UAPI_H */
