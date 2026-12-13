/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Core internal device structure & subsystem interfaces for RDNA4Core.
 * Shared across all kernel core modules (PCIe/NBIF/Discovery/VRAM,
 * PSP 14/SMU 14, GMC 12/VM/IH 7, GC 12/MES 12/SDMA 7/Sched, DCN 4.0.1/EDID,
 * UserClient) and the Virtual Navi 44 Silicon Simulator host harness.
 */

#ifndef RDNA4_DEVICE_H
#define RDNA4_DEVICE_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#include "rdna4_compat.h"
#include "rdna4_uapi.h"
#include "hw/ip_discovery.h"
#include "hw/amd_ucode_hdr.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants & Limits
 * ========================================================================= */
/* RDNA4_MAX_HWIP comes from enum rdna4_hwip in hw/ip_discovery.h */
#define RDNA4_MAX_INSTANCES         16u
#define RDNA4_MAX_SEGMENTS          8u
#define RDNA4_NUM_COMPUTE_RINGS     4u
#define RDNA4_NUM_SDMA_RINGS        2u
#define RDNA4_MAX_VMIDS             16u
#define RDNA4_KMD_VMID_LIMIT        8u   /* KMD user VMIDs 1..7; 0=GART, 8..15=MES */
#define RDNA4_SCHED_RING_SLOTS      7u   /* 0=GFX, 1..4=Compute0..3, 5..6=SDMA0..1 */
#define RDNA4_MAX_CLIENTS           64u
#define RDNA4_MAX_DISPLAY_MODES     32u

/* Firmware blob identifiers for Navi 44 / 48 */
enum rdna4_fw_blob_id {
    RDNA4_FW_PSP_SOS = 0,
    RDNA4_FW_PSP_TA,
    RDNA4_FW_SMU,
    RDNA4_FW_GC_TOC,
    RDNA4_FW_GC_IMU,
    RDNA4_FW_GC_RLC,
    RDNA4_FW_GC_PFP,
    RDNA4_FW_GC_ME,
    RDNA4_FW_GC_MEC,
    RDNA4_FW_GC_MES,
    RDNA4_FW_GC_MES1,
    RDNA4_FW_GC_UNI_MES,
    RDNA4_FW_SDMA0,
    RDNA4_FW_DCN_DMUB,
    RDNA4_FW_VCN0,
    RDNA4_FW_COUNT
};

/* =========================================================================
 * Firmware Staging & Parsed Header Metadata
 * ========================================================================= */
struct rdna4_fw_blob {
    const uint8_t *data;
    uint32_t       size;
    bool           owned;              /* True if heap-allocated */
    bool           valid;
    uint32_t       ucode_version;
    uint32_t       ucode_offset;
    uint32_t       ucode_size;
    uint16_t       hdr_ver_major;
    uint16_t       hdr_ver_minor;
    uint16_t       ip_ver_major;
    uint16_t       ip_ver_minor;
    struct rdna4_dma_buf gpu_buf;      /* Staging DMA buffer for PSP load */
};

/* =========================================================================
 * VRAM Allocator State (Buddy/TLSF segregated pools)
 * ========================================================================= */
struct rdna4_vram_region {
    uint64_t offset;
    uint64_t size;
    uint32_t flags;
    bool     visible;
};

struct rdna4_vram_allocator; /* Opaque implementation in rdna4_vram.cpp */

/* =========================================================================
 * Per-Client 48-bit 4-Level GPUVM State
 * ========================================================================= */
struct rdna4_vm_context;     /* Opaque implementation in rdna4_vm.cpp */

/* =========================================================================
 * Hardware Ring Structure (GFX12 / Compute / SDMA7 / MES12 / KIQ)
 * ========================================================================= */
struct rdna4_ring {
    const char          *name;
    enum rdna4_ip_type   ip_type;
    uint32_t             instance;
    uint32_t             ring_index;
    struct rdna4_dma_buf ring_buf;      /* Ring command buffer in GART/VRAM */
    struct rdna4_dma_buf mqd_buf;       /* MQD descriptor (2KB GFX/Comp, 512B SDMA) */
    struct rdna4_dma_buf eop_buf;       /* EOP/HDP scratch buffer */
    struct rdna4_dma_buf wb_buf;        /* Writeback / rptr / fence memory (MTYPE_UC!) */
    uint32_t             ring_size_dw;  /* Power-of-two dwords */
    uint32_t             buf_mask;      /* ring_size_dw - 1 */
    uint64_t             wptr;          /* Current software write pointer (dwords) */
    uint64_t             last_rptr;     /* Last observed hardware read pointer */
    uint32_t             doorbell_index;/* BAR2 64-bit doorbell QWORD index */
    uint32_t             nop_dword;     /* 0xFFFF1000 for GFX/MES, 0x0 for SDMA */
    uint32_t             align_mask;    /* 0xFF (256 dw) for KIQ/MES, 0x7 for GFX */
    uint64_t             last_seqno;
    uint64_t             completed_seqno;
    uint64_t             submit_count;
    uint32_t             reset_count;
    bool                 ready;
    rdna4_spinlock_t     lock;
    rdna4_event_t        fence_event;
};

/* =========================================================================
 * Display Mode & EDID Information (DCN 4.0.1)
 * ========================================================================= */
struct rdna4_display_mode {
    uint32_t width;
    uint32_t height;
    uint32_t refresh_hz;
    uint32_t pixel_clock_khz;
    uint32_t h_total;
    uint32_t h_blank_start;
    uint32_t h_blank_end;
    uint32_t h_sync_start;
    uint32_t h_sync_end;
    uint32_t v_total;
    uint32_t v_blank_start;
    uint32_t v_blank_end;
    uint32_t v_sync_start;
    uint32_t v_sync_end;
    bool     h_sync_pos;
    bool     v_sync_pos;
    bool     preferred;
};

struct rdna4_display_state {
    bool                      active;
    bool                      headless;
    bool                      dmub_ready;
    uint32_t                  num_modes;
    uint32_t                  active_mode_idx;
    struct rdna4_display_mode modes[RDNA4_MAX_DISPLAY_MODES];
    uint8_t                   edid[256];
    uint32_t                  edid_len;
    uint64_t                  scanout_vram_offset;
    uint64_t                  scanout_size;
    uint32_t                  scanout_stride;
    uint32_t                  scanout_format;
    uint64_t                  flip_count;
    uint64_t                  vblank_count;
    rdna4_event_t             vblank_event;
};

/* =========================================================================
 * PSP 14.0.2/14.0.3 & SMU 14.0.2/14.0.3 Subsystem State
 * ========================================================================= */
struct rdna4_psp_state {
    bool                 initialized;
    bool                 sos_loaded;
    bool                 tmr_ready;
    bool                 autoload_done;
    struct rdna4_dma_buf ring_buf;
    struct rdna4_dma_buf cmd_buf;
    struct rdna4_dma_buf fence_buf;
    uint64_t             tmr_vram_offset;
    uint64_t             tmr_size;
    bool                 tmr_vram_allocated;
    uint32_t             ring_wptr;
    uint32_t             fence_seq;
    uint32_t             loaded_fw_mask;
    rdna4_mutex_t        lock;
};

struct rdna4_smu_state {
    bool                 initialized;
    bool                 msg_sent;
    uint32_t             smu_version;
    uint32_t             active_profile;
    bool                 gfxoff_disabled;
    bool                 ds_disabled;        /* True when HIGH_DPM disabled SMU deep sleep */
    uint32_t             gfxoff_pause_count; /* Refcount for transient DisallowGfxOff */
    uint32_t             min_gfxclk_mhz;
    uint32_t             max_gfxclk_mhz;
    uint32_t             min_uclk_mhz;
    uint32_t             max_uclk_mhz;
    uint32_t             min_fclk_mhz;
    uint32_t             max_fclk_mhz;
    uint32_t             min_socclk_mhz;
    uint32_t             max_socclk_mhz;
    struct rdna4_dma_buf     metrics_buf;
    struct rdna4_vram_region metrics_vram;
    bool                     metrics_in_vram;
    void                    *metrics_cpu_ptr;
    uint64_t                 metrics_mc_addr;
    struct rdna4_uapi_smu_out last_telemetry;
    rdna4_mutex_t        lock;
};

/* =========================================================================
 * GMC 12.0 & IH 7.0.0 State
 * ========================================================================= */
struct rdna4_vmid_slot {
    uint64_t owner_vm_id;                         /* Unique VM ID currently bound (0 = free) */
    uint64_t owner_pd_addr;                       /* Root PDB2 address programmed for owner */
    uint64_t last_used_ns;                        /* LRU timestamp for eviction */
    uint64_t flushed_gen[RDNA4_SCHED_RING_SLOTS]; /* Last flushed VM map_generation per ring */
    uint64_t ring_fence[RDNA4_SCHED_RING_SLOTS];  /* Last emitted fence seqno per ring */
    uint32_t busy_count;                          /* Active submit emitters pinning this slot */
    bool     hw_initialized;                      /* True once CONTEXTx_CNTL/START/END programmed */
};

struct rdna4_gmc_state {
    bool                 initialized;
    bool                 gfxhub_ready;
    uint64_t             vram_start;        /* MC base (0x8000000000ULL on SOC24) */
    uint64_t             fb_offset;         /* Hardware FB_OFFSET for VRAM PTEs */
    uint64_t             vram_size;         /* 16 GiB */
    uint64_t             vram_visible_size; /* BAR0 size (256 MiB or 16 GiB ReBAR) */
    uint64_t             gart_start;        /* GART MC base */
    uint64_t             gart_size;         /* 512 MiB GART window */
    struct rdna4_dma_buf     gart_ptb;          /* Host DMA fallback GART 4KB page table */
    struct rdna4_vram_region gart_ptb_vram;     /* VRAM-backed GART 4KB page table (real HW) */
    bool                     gart_ptb_in_vram;  /* True when GART PTB lives in BAR0 VRAM */
    void                    *gart_ptb_cpu_ptr;  /* Active CPU pointer to GART PTB (VRAM or DMA) */
    uint64_t                 gart_ptb_mc_addr;  /* Encoded pt_base written to CONTEXT0_PTB */
    struct rdna4_dma_buf     dummy_page;        /* 4KB host fault default page */
    struct rdna4_vram_region scratch_vram;      /* 4KB VRAM scratch page for SYSTEM_APERTURE_DEFAULT */
    bool                     scratch_in_vram;
    uint64_t             gart_next_offset;  /* Bump/free GART allocator cursor */
    uint32_t             vmid_in_use_mask;  /* Bitmask: bit 0=GART, bits 1..7=active user VMIDs */
    uint64_t             next_vm_id;        /* Monotonic unique ID for rdna4_vm_context */
    struct rdna4_vmid_slot vmid_slots[RDNA4_KMD_VMID_LIMIT]; /* Dynamic pool for VMIDs 1..7 */
    uint64_t             total_vm_faults;
    uint64_t             last_fault_addr;
    uint32_t             last_fault_status;
    rdna4_mutex_t        lock;
    rdna4_spinlock_t     tlb_lock;          /* Serializes CPU ENG17 TLB invalidation */
};

struct rdna4_ih_state {
    bool                 initialized;
    struct rdna4_dma_buf ring0_buf;
    struct rdna4_dma_buf wptr_buf;
    uint32_t             ring_size_bytes;
    uint32_t             rptr;
    uint64_t             total_irqs;
    uint64_t             gfx_eop_irqs;
    uint64_t             sdma_trap_irqs;
    uint64_t             vm_fault_irqs;
    uint64_t             dcn_vblank_irqs;
    rdna4_spinlock_t     lock;
};

/* =========================================================================
 * MES 12.0 State
 * ========================================================================= */
struct rdna4_mes_state {
    bool                 initialized;
    struct rdna4_dma_buf shared_buf;        /* GART host buffer (MTYPE_UC!): ring+log+scratch */
    struct rdna4_dma_buf event_log_buf;     /* >= 0x44000 bytes (hard-won requirement!) */
    struct rdna4_ring    sched_ring;
    struct rdna4_ring    kiq_ring;
    uint32_t             mes_version;
    uint32_t             mapped_queues_mask;
    rdna4_mutex_t        lock;
};

/* =========================================================================
 * Boot-arg Configuration Flags
 * ========================================================================= */
struct rdna4_config {
    bool     enable_hw_init;      /* rdna4_enable=1 */
    bool     safe_mode;           /* -rdna4_safe (probe + discovery only) */
    bool     enable_fb;           /* rdna4_fb=1 */
    bool     enable_accel;        /* rdna4_accel=1 */
    bool     disable_gfxoff;      /* rdna4_gfxoff=0 (default true for perf) */
    uint32_t dpm_profile;         /* 0=auto, 1=3D_FULL_SCREEN (default), 2=HIGH */
    uint32_t hang_timeout_ms;     /* rdna4_hang_ms=2000 */
    bool     force_headless;      /* rdna4_headless=1 */
    bool     allow_scanout_export;/* rdna4_scanout_export=0 (admin-only BO_GET_SCANOUT) */
};

/* =========================================================================
 * Top-Level Device Structure (struct rdna4_device)
 * ========================================================================= */
struct rdna4_device {
    struct rdna4_bus_ops  bus;
    struct rdna4_config   cfg;

    /* PCI Identification */
    uint16_t vendor_id;
    uint16_t device_id;
    uint8_t  revision_id;
    uint32_t pci_domain;
    uint32_t pci_bus;
    uint32_t pci_dev;
    uint32_t pci_func;
    bool     is_egpu_tunnel;
    bool     is_simulated;
    bool     device_lost;          /* Set if MMIO returns 0xFFFFFFFF (hot-unplug!) */

    /*
     * Teardown / hot-unplug coordination state (P0-1/P0-2/P0-3/P1-2 hardening).
     *
     * dev_state:    RDNA4_DEV_{LIVE,QUIESCING,DEAD} gate. rdna4_client_dispatch()
     *               only runs while LIVE; RDNA4Core::stop() / rdna4_device_teardown()
     *               move it QUIESCING -> drain -> DEAD. Bus ops do NOT consult it
     *               (teardown MMIO must still reach hardware during quiesce).
     * active_ops:   device-global in-flight rdna4_client_dispatch() counter. Teardown
     *               drains it to 0 before freeing rings/locks/allocator (P0-2).
     * dma_quarantined: set by rdna4_device_quarantine_dma() when a ring reset fails
     *               on a still-alive GPU. While set, rdna4_vram_free /
     *               rdna4_dma_free_guarded intentionally leak (stat-counted) instead
     *               of freeing memory a live DMA engine may still write (P1-2).
     */
    int32_t  dev_state;
    int32_t  active_ops;
    bool     dma_quarantined;
    uint64_t quarantined_free_count;
    uint64_t quarantined_free_bytes;

    /* BAR metadata */
    uint64_t bar0_phys;
    uint64_t bar0_size;
    uint64_t bar2_phys;
    uint64_t bar2_size;
    uint64_t bar5_phys;
    uint64_t bar5_size;

    /* IP Discovery Tables */
    uint32_t ip_versions[RDNA4_MAX_HWIP][RDNA4_MAX_INSTANCES];
    uint32_t reg_offset[RDNA4_MAX_HWIP][RDNA4_MAX_INSTANCES][RDNA4_MAX_SEGMENTS];
    bool     discovery_valid;

    /* Hardware Info Cache (returned by RDNA4_UC_GET_INFO) */
    struct rdna4_uapi_hw_info hw_info;

    /* Subsystems */
    struct rdna4_fw_blob         fw[RDNA4_FW_COUNT];
    struct rdna4_vram_allocator *vram_alloc;
    struct rdna4_psp_state       psp;
    struct rdna4_smu_state       smu;
    struct rdna4_gmc_state       gmc;
    struct rdna4_ih_state        ih;
    struct rdna4_mes_state       mes;
    struct rdna4_display_state   display;

    /* Execution Rings */
    struct rdna4_ring gfx_ring;
    struct rdna4_ring compute_rings[RDNA4_NUM_COMPUTE_RINGS];
    struct rdna4_ring sdma_rings[RDNA4_NUM_SDMA_RINGS];

    /* Per-device ring VMID/PD cache & reset serialization (slots 0..6) */
    uint32_t          ring_vmid_cache[8];
    uint64_t          ring_pd_cache[8];
    rdna4_mutex_t     ring_reset_lock[8];
    bool              ring_resetting[8];

    /*
     * Per-ring hang-progress state (protected by ring->lock) and GPU-busy start timestamps for
     * wait-free SMU auto busy-boost accounting. These are per device: with two GPUs in the system,
     * process-wide copies would let one device's ring activity clobber the other's, producing false
     * hang resets or lost boost accounting.
     */
    uint64_t          ring_hang_rptr[8];
    uint64_t          ring_hang_fence[8];
    uint64_t          ring_hang_last_ns[8];
    uint64_t          ring_busy_start_ns[8];

    /* Runtime Telemetry / Stats */
    struct rdna4_uapi_debug_stats stats;
    uint64_t                      total_submit_latency_ns;
    rdna4_mutex_t                 global_lock;
    rdna4_spinlock_t              mmio_indirect_lock; /* Serializes RSMU/PCIE_INDEX indirect MMIO & SMN */
};

/* =========================================================================
 * Register Access Helpers (IP Discovery dynamic base + hot-unplug guard)
 * =========================================================================
 *
 * device_lost is stored/loaded with RELEASE/ACQUIRE ordering at the teardown
 * boundary so a stop() store is observed by every bus-op recheck before BARs are
 * unmapped (P0-1). Ordinary plain reads elsewhere remain benign on x86_64.
 */
enum rdna4_dev_gate {
    RDNA4_DEV_LIVE      = 0,
    RDNA4_DEV_QUIESCING = 1,
    RDNA4_DEV_DEAD      = 2
};

static inline bool rdna4_device_is_lost(const struct rdna4_device *adev) {
    return __atomic_load_n((bool *)&adev->device_lost, __ATOMIC_ACQUIRE);
}

static inline void rdna4_device_mark_lost(struct rdna4_device *adev) {
    __atomic_store_n(&adev->device_lost, true, __ATOMIC_RELEASE);
}

static inline int32_t rdna4_dev_state_get(const struct rdna4_device *adev) {
    return __atomic_load_n((int32_t *)&adev->dev_state, __ATOMIC_ACQUIRE);
}

static inline void rdna4_dev_state_set(struct rdna4_device *adev, int32_t state) {
    __atomic_store_n(&adev->dev_state, state, __ATOMIC_RELEASE);
}

static inline uint32_t rdna4_reg_addr(const struct rdna4_device *adev,
                                      enum rdna4_hwip hwip, uint32_t inst,
                                      uint32_t seg, uint32_t reg) {
    return adev->reg_offset[hwip][inst][seg] + reg;
}

static inline uint32_t rdna4_rreg32(struct rdna4_device *adev, uint32_t dword_off) {
    if (RDNA4_UNLIKELY(rdna4_device_is_lost(adev) || !adev->bus.mmio_read32))
        return 0xFFFFFFFFu;
    return adev->bus.mmio_read32(adev->bus.ctx, dword_off);
}

static inline void rdna4_wreg32(struct rdna4_device *adev, uint32_t dword_off, uint32_t val) {
    if (RDNA4_UNLIKELY(rdna4_device_is_lost(adev) || !adev->bus.mmio_write32))
        return;
    adev->bus.mmio_write32(adev->bus.ctx, dword_off, val);
}

#define RREG32_SOC24(adev, hwip, inst, reg_sym) \
    rdna4_rreg32((adev), rdna4_reg_addr((adev), (hwip), (inst), reg_sym##_BASE_IDX, reg_sym))

#define WREG32_SOC24(adev, hwip, inst, reg_sym, val) \
    rdna4_wreg32((adev), rdna4_reg_addr((adev), (hwip), (inst), reg_sym##_BASE_IDX, reg_sym), (val))

static inline void rdna4_ring_doorbell64(struct rdna4_device *adev, uint32_t idx, uint64_t val) {
    if (RDNA4_LIKELY(!rdna4_device_is_lost(adev) && adev->bus.doorbell_write64)) {
        rdna4_wmb();
        adev->bus.doorbell_write64(adev->bus.ctx, idx, val);
    }
}

/* =========================================================================
 * Subsystem Lifecycle & Operation Prototypes
 * ========================================================================= */

/* PCIe / NBIF / IP Discovery / VRAM (Subagent 1) */
int  rdna4_pci_init(struct rdna4_device *adev);
void rdna4_pci_fini(struct rdna4_device *adev);
bool rdna4_pci_check_alive(struct rdna4_device *adev);
uint32_t rdna4_smn_rreg32(struct rdna4_device *adev, uint32_t smn_addr);
void rdna4_smn_wreg32(struct rdna4_device *adev, uint32_t smn_addr, uint32_t val);

int  rdna4_nbif_init(struct rdna4_device *adev);
void rdna4_nbif_gc_doorbell_init(struct rdna4_device *adev);
void rdna4_nbif_hdp_flush(struct rdna4_device *adev);
uint64_t rdna4_nbif_get_vram_size(struct rdna4_device *adev);
int  rdna4_nbif_read_vram_indirect(struct rdna4_device *adev, uint64_t vram_off, void *dst, uint32_t len);

int  rdna4_discovery_init(struct rdna4_device *adev);
uint32_t rdna4_ip_version(const struct rdna4_device *adev, enum rdna4_hwip hwip, uint32_t inst);

int  rdna4_vram_init(struct rdna4_device *adev, uint64_t total_size, uint64_t visible_size);
void rdna4_vram_fini(struct rdna4_device *adev);
int  rdna4_vram_alloc(struct rdna4_device *adev, uint64_t size, uint64_t align,
                      bool cpu_visible, struct rdna4_vram_region *out);
void rdna4_vram_free(struct rdna4_device *adev, const struct rdna4_vram_region *reg);
void rdna4_vram_get_usage(struct rdna4_device *adev, uint64_t *total_used, uint64_t *visible_used);

/* Reset-failure quarantine (P1-2): marks device_lost and blocks all future
 * rdna4_vram_free / rdna4_dma_free_guarded from releasing memory to the host
 * while a wedged-but-alive GPU may still DMA into it (intentional leak,
 * counted in adev->quarantined_free_{count,bytes}). */
void rdna4_device_quarantine_dma(struct rdna4_device *adev);
void rdna4_dma_free_guarded(struct rdna4_device *adev, struct rdna4_dma_buf *buf);

/* Firmware / PSP 14 / SMU 14 (Subagent 2) */
int  rdna4_fw_stage_blob(struct rdna4_device *adev, enum rdna4_fw_blob_id id,
                         const uint8_t *data, uint32_t size, bool copy);
int  rdna4_fw_load_from_dir(struct rdna4_device *adev, const char *dir_path); /* Host sim helper */
void rdna4_fw_fini(struct rdna4_device *adev);

int  rdna4_psp14_init(struct rdna4_device *adev);
int  rdna4_psp14_load_ip_fw(struct rdna4_device *adev, enum rdna4_fw_blob_id id);
int  rdna4_psp14_boot_all_fw(struct rdna4_device *adev);
void rdna4_psp14_fini(struct rdna4_device *adev);

int  rdna4_smu14_init(struct rdna4_device *adev);
int  rdna4_smu14_enable_gfx_features(struct rdna4_device *adev);
int  rdna4_smu14_set_perf_profile(struct rdna4_device *adev, uint32_t profile);
int  rdna4_smu14_set_clocks(struct rdna4_device *adev, uint32_t min_mhz, uint32_t max_mhz);
int  rdna4_smu14_set_gfxoff(struct rdna4_device *adev, bool enable);
void rdna4_smu14_gfxoff_pause(struct rdna4_device *adev);
void rdna4_smu14_gfxoff_resume(struct rdna4_device *adev);
int  rdna4_smu14_get_telemetry(struct rdna4_device *adev, struct rdna4_uapi_smu_out *out);
void rdna4_smu14_log_telemetry(struct rdna4_device *adev, const char *tag);
void rdna4_smu14_fini(struct rdna4_device *adev);

/* GMC 12 / 4-Level GPUVM / IH 7.0 (Subagent 3) */
int  rdna4_gmc12_init(struct rdna4_device *adev);
void rdna4_gmc12_enable_gfxhub(struct rdna4_device *adev);
void rdna4_gmc12_fini(struct rdna4_device *adev);
int  rdna4_gmc12_gart_map(struct rdna4_device *adev, struct rdna4_dma_buf *buf, uint64_t pte_flags);
int  rdna4_gmc12_gart_map_aligned(struct rdna4_device *adev, struct rdna4_dma_buf *buf,
                                  uint64_t pte_flags, uint64_t align_bytes);
void rdna4_gmc12_gart_unmap(struct rdna4_device *adev, struct rdna4_dma_buf *buf);
void rdna4_gmc12_flush_tlb(struct rdna4_device *adev, uint32_t vmid, uint32_t flush_type);
int  rdna4_gmc12_alloc_vmid(struct rdna4_device *adev, uint32_t *out_vmid);
void rdna4_gmc12_free_vmid(struct rdna4_device *adev, uint32_t vmid);
int  rdna4_gmc12_grab_vmid(struct rdna4_device *adev,
                           struct rdna4_vm_context *vm,
                           uint32_t ring_slot,
                           uint32_t *out_vmid,
                           bool *out_need_flush,
                           uint64_t *out_flushed_gen);
void rdna4_gmc12_commit_vmid(struct rdna4_device *adev,
                             uint32_t vmid,
                             uint32_t ring_slot,
                             uint64_t fence_seqno,
                             bool emitted_flush,
                             uint64_t flushed_gen);
void rdna4_gmc12_release_vm(struct rdna4_device *adev, uint64_t vm_id);
void rdna4_gmc12_flush_vm_if_active(struct rdna4_device *adev, uint64_t vm_id, bool wait_idle);

struct rdna4_vm_context *rdna4_vm_create(struct rdna4_device *adev);
void rdna4_vm_destroy(struct rdna4_vm_context *vm);
int  rdna4_vm_map_vram(struct rdna4_vm_context *vm, uint64_t gpu_va, uint64_t vram_offset,
                       uint64_t size, uint32_t uapi_vm_flags);
int  rdna4_vm_map_dma(struct rdna4_vm_context *vm, uint64_t gpu_va,
                      const struct rdna4_dma_buf *dma_buf, uint64_t bo_offset,
                      uint64_t size, uint32_t uapi_vm_flags);
int  rdna4_vm_unmap(struct rdna4_vm_context *vm, uint64_t gpu_va, uint64_t size);
uint64_t rdna4_vm_get_pd_addr(const struct rdna4_vm_context *vm);
uint32_t rdna4_vm_get_vmid(const struct rdna4_vm_context *vm);
uint64_t rdna4_vm_get_id(const struct rdna4_vm_context *vm);
uint64_t rdna4_vm_get_generation(const struct rdna4_vm_context *vm);
uint32_t rdna4_vm_get_last_vmid(const struct rdna4_vm_context *vm);
void     rdna4_vm_set_last_vmid(struct rdna4_vm_context *vm, uint32_t vmid);
void     rdna4_vm_program_hw_context(struct rdna4_device *adev, uint32_t vmid,
                                     uint64_t pd_addr, bool enable);

int  rdna4_ih7_init(struct rdna4_device *adev);
void rdna4_ih7_fini(struct rdna4_device *adev);
uint32_t rdna4_ih7_process_irqs(struct rdna4_device *adev); /* Returns # IV entries handled */

/* GC 12.0.0 / MES 12.0 / SDMA 7.0.0 / Scheduler (Subagent 4) */
int  rdna4_gfx12_init(struct rdna4_device *adev);
void rdna4_gfx12_fini(struct rdna4_device *adev);
int  rdna4_mes12_init(struct rdna4_device *adev);
void rdna4_mes12_fini(struct rdna4_device *adev);
int  rdna4_mes12_add_queue(struct rdna4_device *adev, struct rdna4_ring *ring, uint32_t vmid);
int  rdna4_mes12_remove_queue(struct rdna4_device *adev, struct rdna4_ring *ring);
int  rdna4_mes12_reset_queue(struct rdna4_device *adev, struct rdna4_ring *ring);

int  rdna4_sdma7_init(struct rdna4_device *adev);
void rdna4_sdma7_fini(struct rdna4_device *adev);
int  rdna4_sdma7_copy_buffer(struct rdna4_device *adev, uint32_t inst,
                             uint64_t src_gpu_addr, uint64_t dst_gpu_addr,
                             uint64_t byte_count, uint64_t *out_seqno);
int  rdna4_sdma7_const_fill(struct rdna4_device *adev, uint32_t inst,
                            uint64_t dst_gpu_addr, uint64_t byte_count,
                            uint32_t fill_value, uint64_t *out_seqno);

int  rdna4_sched_init(struct rdna4_device *adev);
void rdna4_sched_fini(struct rdna4_device *adev);
int  rdna4_sched_submit(struct rdna4_device *adev, struct rdna4_vm_context *vm,
                        const struct rdna4_uapi_cs_submit_in *in,
                        struct rdna4_uapi_cs_submit_out *out);
int  rdna4_sched_wait_fence(struct rdna4_device *adev, enum rdna4_ip_type ip_type,
                            uint32_t inst, uint64_t seqno, uint64_t timeout_ms);
void rdna4_sched_signal_fence(struct rdna4_device *adev, enum rdna4_ip_type ip_type,
                              uint32_t inst, uint64_t seqno);
int  rdna4_sched_reset_ring(struct rdna4_device *adev, enum rdna4_ip_type ip_type, uint32_t inst);
void rdna4_sched_invalidate_vmid_cache(struct rdna4_device *adev, uint32_t vmid);

/* DCN 4.0.1 Display & EDID (Subagent 5) */
int  rdna4_edid_parse(const uint8_t *edid, uint32_t len,
                      struct rdna4_display_mode *modes, uint32_t max_modes,
                      uint32_t *out_count);
int  rdna4_dcn401_init(struct rdna4_device *adev);
void rdna4_dcn401_fini(struct rdna4_device *adev);
int  rdna4_dcn401_modeset(struct rdna4_device *adev, uint32_t mode_idx);
int  rdna4_dcn401_flip(struct rdna4_device *adev, const struct rdna4_uapi_display_flip_in *in,
                       uint64_t vram_offset);
int  rdna4_dcn401_set_cursor(struct rdna4_device *adev, uint64_t vram_offset,
                             int32_t x, int32_t y, uint32_t width, uint32_t height, bool enable);
void rdna4_dcn401_handle_vblank_irq(struct rdna4_device *adev);

/*
 * Two-phase teardown quiesce helpers (P0-3): each *_quiesce() performs ONLY the
 * hardware-stopping MMIO of its subsystem (ring stops, MES queue removal,
 * VM-context / TLB disables, interrupt disables). The matching *_fini() calls its
 * own quiesce first and then frees memory/locks. rdna4_device_quiesce() runs all
 * of them while device_lost is still false so the MMIO actually reaches the GPU
 * before any ring buffer / GART PTB / dummy page is freed.
 */
void rdna4_gfx12_quiesce(struct rdna4_device *adev);
void rdna4_sdma7_quiesce(struct rdna4_device *adev);
void rdna4_mes12_quiesce(struct rdna4_device *adev);
void rdna4_gmc12_quiesce(struct rdna4_device *adev);
void rdna4_ih7_quiesce(struct rdna4_device *adev);
void rdna4_dcn401_quiesce(struct rdna4_device *adev);
void rdna4_smu14_quiesce(struct rdna4_device *adev);
void rdna4_psp14_quiesce(struct rdna4_device *adev);
void rdna4_sched_quiesce(struct rdna4_device *adev);
void rdna4_sched_drain_fences(struct rdna4_device *adev, uint64_t timeout_ms);

/* Top-level cold-boot / teardown orchestrator (implemented in rdna4_pci.cpp) */
int  rdna4_device_cold_boot(struct rdna4_device *adev);
void rdna4_device_quiesce(struct rdna4_device *adev);
void rdna4_device_drain_ops(struct rdna4_device *adev);
void rdna4_device_teardown(struct rdna4_device *adev);

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_DEVICE_H */
