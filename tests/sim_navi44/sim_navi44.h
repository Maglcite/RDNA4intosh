/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Virtual Navi 44 (AMD Radeon RX 9060 XT 16GB, PCI 1002:7590, GC 12.0.0)
 * Register-Level Silicon Simulator.
 *
 * Implements struct rdna4_bus_ops with:
 *   - Sparse 16 GiB VRAM backing (lazy 2 MiB chunks)
 *   - PCIe config space + hot-unplug (0xFFFFFFFF) fault injection
 *   - Checksummed binary IP Discovery v4 + GC v2.1 + MALL v2.0 tables
 *   - PSP 14.0.2 state machine with real AMD common_firmware_header validation
 *   - SMU 14.0.2 DPM clock scaling (500 MHz -> 3130 MHz GFXCLK / 2500 MHz UCLK)
 *   - GMC 12.0 4-level GFX12 GPUVM page-table walker (4KB, 64KB, 2MB, DCC, MTYPE)
 *   - IH 7.0.0 32-byte IV ring delivery + IRQ callback
 *   - MES 12.0 scheduler packet validator (rejects 0x00000000 padding!)
 *   - GFX 12.0.0 / Compute PM4 parser + recursive IB + shader exec verification
 *   - SDMA 7.0.0 byte-for-byte COPY / CONST_FILL / FENCE / TRAP executor
 *   - DCN 4.0.1 DMUB + DP AUX 0x50 128B EDID + OTG/HUBP flip + VBLANK IRQ
 */

#ifndef RDNA4_SIM_NAVI44_H
#define RDNA4_SIM_NAVI44_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#include "rdna4_compat.h"
#include "hw/ip_discovery.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Hardware-level simulator validation statistics (C ABI compatible) */
struct rdna4_sim_stats {
    /* VRAM / Bus */
    uint64_t vram_chunks_allocated;
    uint64_t vram_bytes_allocated;
    uint64_t mmio_reads;
    uint64_t mmio_writes;
    uint64_t doorbell_writes;
    uint64_t hdp_flushes;

    /* PSP 14.0.2 */
    uint32_t psp_cmds_processed;
    uint32_t psp_fw_loaded_count;
    uint32_t psp_fw_loaded_mask;
    uint32_t psp_tmr_setup_count;

    /* SMU 14.0.2 */
    uint32_t smu_msgs_processed;
    uint32_t smu_gfxclk_mhz;
    uint32_t smu_uclk_mhz;
    uint32_t smu_metrics_transfers;

    /* GMC 12.0 / 4-Level GPUVM */
    uint64_t vm_translations;
    uint64_t vm_huge_64k_translations;
    uint64_t vm_huge_2m_translations;
    uint64_t vm_dcc_translations;
    uint64_t vm_tlb_flushes;
    uint64_t vm_faults;
    uint64_t last_vm_fault_addr;
    uint32_t last_vm_fault_status;

    /* IH 7.0.0 */
    uint64_t ih_ivs_injected;
    uint64_t ih_gfx_eop_ivs;
    uint64_t ih_sdma_trap_ivs;
    uint64_t ih_vm_fault_ivs;
    uint64_t ih_dcn_vblank_ivs;

    /* MES 12.0 */
    uint32_t mes_cmds_processed;
    uint32_t mes_queues_added;
    uint32_t mes_queues_removed;
    uint32_t mes_resets;
    uint32_t mes_zero_dword_rejections;

    /* GFX 12.0.0 / Compute PM4 */
    uint64_t pm4_packets_parsed;
    uint64_t pm4_ibs_executed;
    uint64_t pm4_draws;
    uint64_t pm4_dispatches;
    uint64_t pm4_shader_fetches_verified;
    uint64_t pm4_fences_written;
    uint64_t pm4_errors;

    /* SDMA 7.0.0 */
    uint64_t sdma_packets_executed;
    uint64_t sdma_copies;
    uint64_t sdma_copy_bytes;
    uint64_t sdma_const_fills;
    uint64_t sdma_const_fill_bytes;
    uint64_t sdma_fences_written;
    uint64_t sdma_traps;

    /* DCN 4.0.1 */
    uint32_t dcn_aux_transactions;
    uint32_t dcn_modesets;
    uint32_t dcn_flips;
    uint32_t dcn_vblanks;
    uint64_t dcn_active_scanout_addr;
};

#ifdef __cplusplus
} /* extern "C" */

#include <array>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rdna4 {

/* =========================================================================
 * Non-Overlapping BAR5 Segment Base Map (all fit inside 1 MiB = 0x40000 dw)
 * Real-silicon fixed offsets preserved:
 *   NBIF seg2 (0x0D20) + regRCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE (0x00C3) = 0x0DE3
 *   MP0  seg0 (0x16000) + regMPASP_SMN_C2PMSG_33 (0x0061)             = 0x16061
 * ========================================================================= */
namespace bar5_base {
    static constexpr uint32_t kNbifSeg0   = 0x00000200u;
    static constexpr uint32_t kNbifSeg1   = 0x00000400u;
    static constexpr uint32_t kNbifSeg2   = 0x00000D20u; /* +0x00C3 = 0x0DE3 */
    static constexpr uint32_t kNbifSeg3   = 0x00001200u;
    static constexpr uint32_t kNbifSeg4   = 0x00001400u;
    static constexpr uint32_t kNbifSeg5   = 0x00030000u; /* +0xD102 = 0x3D102 */

    static constexpr uint32_t kHdpSeg0    = 0x00001600u;
    static constexpr uint32_t kOsssysSeg0 = 0x00001800u;

    static constexpr uint32_t kGcSeg0     = 0x00002000u; /* 0x2000..0x3FFF */
    static constexpr uint32_t kGcSeg1     = 0x00004000u; /* 0x4000..0x9FFF */
    static constexpr uint32_t kGcSeg2     = 0x0000A000u;
    static constexpr uint32_t kGcSeg3     = 0x0000B000u;
    static constexpr uint32_t kGcSeg4     = 0x0000C000u;

    static constexpr uint32_t kMmhubSeg0  = 0x00010000u; /* 0x10000..0x10FFF */
    static constexpr uint32_t kMp0Seg0    = 0x00016000u; /* +0x0061 = 0x16061 */

    static constexpr uint32_t kMp1Seg0    = 0x00017000u;
    static constexpr uint32_t kMp1Seg1    = 0x00017400u; /* C2PMSG 66/82/90 */

    static constexpr uint32_t kSmuioSeg0  = 0x00018000u;
    static constexpr uint32_t kSmuioSeg1  = 0x00018400u;

    static constexpr uint32_t kDmuSeg0    = 0x00019000u;
    static constexpr uint32_t kDmuSeg1    = 0x00019400u; /* DCCG */
    static constexpr uint32_t kDmuSeg2    = 0x0001A000u; /* OTG/HUBP/AUX/DMCUB */
    static constexpr uint32_t kDmuSeg3    = 0x0001E000u; /* MPCC */

    static constexpr uint32_t kVcnSeg0    = 0x00020000u;
    static constexpr uint32_t kVcnSeg1    = 0x00021000u;

    static constexpr uint32_t kSdma0Seg0  = 0x00022000u;
    static constexpr uint32_t kSdma0Seg1  = 0x00024000u;
}

/* GPUVM access flags for GMC 12.0 page-table walker */
enum SimVmAccess : uint32_t {
    SIM_VM_ACCESS_READ  = (1u << 0),
    SIM_VM_ACCESS_WRITE = (1u << 1),
    SIM_VM_ACCESS_EXEC  = (1u << 2)
};

struct GmcTranslation {
    uint64_t phys_addr;
    bool     is_system;     /* True => host DMA memory, False => VRAM offset */
    bool     is_prt;        /* True => Partially Resident Texture (zero/drop) */
    bool     is_huge_64k;
    bool     is_huge_2m;
    bool     dcc_enabled;
    uint8_t  mtype;         /* GFX12 MTYPE [55:54]: 0=NC, 3=UC */
    uint8_t  frag;          /* PTE_FRAG [11:7] */
};

struct SimNavi44Config {
    uint16_t vendor_id       = 0x1002u;
    uint16_t device_id       = 0x7590u; /* Navi 44 XT / RX 9060 XT 16GB */
    uint8_t  revision_id     = 0xC0u;
    uint64_t vram_size       = 16ULL * 1024ULL * 1024ULL * 1024ULL; /* 16 GiB */
    uint64_t bar0_size       = 16ULL * 1024ULL * 1024ULL * 1024ULL; /* ReBAR 16 GiB (or 256 MiB) */
    uint64_t bar2_size       = 8ULL * 1024ULL * 1024ULL;            /* 8 MiB Doorbell */
    uint64_t bar5_size       = 1ULL * 1024ULL * 1024ULL;            /* 1 MiB MMIO */
    bool     display_connected = true;
};

using SimIrqCallback = void (*)(void *ctx);

/* =========================================================================
 * Sub-block state structures (implemented in dedicated sim_*.cpp files)
 * ========================================================================= */

struct SimDmaRegion {
    uint64_t phys_addr;
    uint8_t *cpu_ptr;
    uint64_t size;
};

struct SimPsp14State {
    uint32_t c2pmsg_33 = 0x10000001u;       /* IFWI ready */
    uint32_t c2pmsg_35 = 0x80000000u;       /* PSP_BL_READY_FLAG */
    uint32_t c2pmsg_36 = 0u;
    uint32_t c2pmsg_64 = 0x80000000u;       /* Ring ready */
    uint32_t c2pmsg_67 = 0u;                /* KM ring wptr */
    uint32_t c2pmsg_69 = 0u;                /* KM ring base lo */
    uint32_t c2pmsg_70 = 0u;                /* KM ring base hi */
    uint32_t c2pmsg_71 = 0u;                /* KM ring size bytes */
    uint32_t c2pmsg_73 = 0u;                /* KM ring rptr */
    uint32_t c2pmsg_81 = 0x00000001u;       /* Sign-of-Life (SOL) */
    uint32_t c2pmsg_101 = 0u;
    uint32_t c2pmsg_102 = 0u;
    uint32_t c2pmsg_103 = 0u;
    uint32_t c2pmsg_115 = 0u;
    uint32_t c2pmsg_116 = 0u;

    bool     sos_loaded       = false;
    bool     ring_created     = false;
    bool     tmr_active       = false;
    bool     rlc_autoloaded   = false;
    uint64_t tmr_phys_addr    = 0;
    uint32_t tmr_size         = 0;
    uint32_t wptr_unit_bytes  = 0;          /* Auto-detected: 4 (dw), 1 (byte), 64 (frame) */
    uint32_t rptr_raw         = 0;
};

struct SimSmu14State {
    uint32_t msg_reg        = 0u;
    uint32_t arg_reg        = 0u;
    uint32_t resp_reg       = 1u;           /* PPSMC_Result_OK */
    uint32_t dbg_param_reg  = 0u;
    uint32_t dbg_resp_reg   = 1u;
    uint32_t dbg_msg_reg    = 0u;

    uint32_t smu_version    = 0x00664700u;  /* Matches real smu_14_0_2.bin */
    uint64_t features_mask  = 0ULL;
    uint32_t workload_mask  = 1u;           /* DEFAULT */
    bool     gfxoff_allowed = true;

    uint32_t gfxclk_mhz     = 500u;
    uint32_t uclk_mhz       = 1000u;
    uint32_t fclk_mhz       = 1200u;
    uint32_t socclk_mhz     = 800u;

    uint32_t soft_min_gfxclk = 500u;
    uint32_t hard_max_gfxclk = 3130u;
    uint32_t soft_min_uclk   = 1000u;
    uint32_t hard_max_uclk   = 2500u;

    uint64_t driver_dram_addr = 0ULL;
    uint64_t tools_dram_addr  = 0ULL;
    uint64_t sys_dram_addr    = 0ULL;
    uint32_t metrics_counter  = 0u;
};

struct SimVmContextReg {
    uint32_t cntl       = 0u;
    uint64_t pt_base    = 0ULL;
    uint64_t start_page = 0ULL;
    uint64_t end_page   = 0ULL;
    bool     bound_by_mes = false;
};

struct SimGmc12State {
    uint64_t vram_mc_base     = 0x8000000000ULL;
    uint64_t vram_mc_top      = 0x83FFFFFFFFULL;
    uint64_t fb_offset        = 0ULL;
    uint64_t sys_aper_low     = 0ULL;
    uint64_t sys_aper_high    = 0ULL;
    uint64_t default_page_addr = 0ULL;
    uint32_t l2_cntl          = 0u;
    uint32_t l2_cntl2         = 0u;
    uint32_t l2_cntl3         = 0u;
    uint32_t l2_cntl4         = 0u;
    uint32_t l2_cntl5         = 0u;
    uint32_t fault_cntl       = 0u;
    uint32_t fault_cntl2      = 0u;
    uint32_t fault_status_lo  = 0u;
    uint32_t inv_eng_ack[18]{};
    uint32_t mm_inv_eng_ack[18]{};
    uint32_t ctx_disable_mask = 0u;

    SimVmContextReg gc_ctx[16];
    SimVmContextReg mm_ctx[16];
};

struct SimIh7State {
    uint32_t rb_cntl       = 0u;
    uint32_t rb_base       = 0u;
    uint32_t rb_base_hi    = 0u;
    uint32_t rb_rptr       = 0u;
    uint32_t rb_wptr       = 0u;
    uint32_t wptr_addr_lo  = 0u;
    uint32_t wptr_addr_hi  = 0u;
    uint32_t doorbell_rptr = 0u;
    uint64_t timestamp     = 1000ULL;
};

enum class SimQueueKind : uint8_t {
    kNone = 0,
    kMes,
    kKiq,
    kGfx,
    kCompute,
    kSdma
};

struct SimQueueState {
    SimQueueKind kind             = SimQueueKind::kNone;
    bool         active           = false;
    bool         hung             = false;
    uint32_t     doorbell_qword   = 0u;
    uint32_t     ring_id          = 0u;
    uint32_t     vmid             = 0u;
    uint64_t     ring_base_addr   = 0ULL; /* GPU VA or DMA addr */
    uint32_t     ring_size_bytes  = 0u;
    uint64_t     rptr_report_addr = 0ULL;
    uint64_t     wptr_poll_addr   = 0ULL;
    uint64_t     mqd_addr         = 0ULL;
    uint64_t     rptr             = 0ULL; /* Dwords for GFX/Comp/MES; Bytes for SDMA */
    uint64_t     wptr             = 0ULL;

    /* Shadowed GFX12 shader program addresses (256B-shifted in HW, stored as full VA) */
    uint64_t     sh_pgm_ps_va     = 0ULL;
    uint64_t     sh_pgm_es_va     = 0ULL; /* Merged NGG VS/TES/GS shader PC (0x089/0x086) */
    uint64_t     sh_pgm_ls_va     = 0ULL; /* Merged HS/TCS shader PC (0x109/0x106) */
    uint64_t     sh_pgm_cs_va     = 0ULL;
    uint32_t     sh_pgm_ps_lo     = 0u;
    uint32_t     sh_pgm_ps_hi     = 0u;
    uint32_t     sh_pgm_es_lo     = 0u;
    uint32_t     sh_pgm_es_hi     = 0u;
    uint32_t     sh_pgm_ls_lo     = 0u;
    uint32_t     sh_pgm_ls_hi     = 0u;
    uint32_t     sh_pgm_cs_lo     = 0u;
    uint32_t     sh_pgm_cs_hi     = 0u;
};

struct SimEnginesState {
    /* Staged register writes before activating HQD / RB / SDMA */
    uint32_t grbm_gfx_index       = 0u;
    uint32_t grbm_gfx_cntl        = 0u;
    uint32_t cp_rb0_base          = 0u;
    uint32_t cp_rb0_base_hi       = 0u;
    uint32_t cp_rb0_cntl          = 0u;
    uint32_t cp_rb0_rptr_addr     = 0u;
    uint32_t cp_rb0_rptr_addr_hi  = 0u;
    uint32_t cp_rb0_doorbell_cntl = 0u;
    uint32_t cp_rb0_wptr_poll_lo  = 0u;
    uint32_t cp_rb0_wptr_poll_hi  = 0u;
    uint32_t cp_rb0_vmid          = 0u;

    uint32_t cp_hqd_pq_base          = 0u;
    uint32_t cp_hqd_pq_base_hi       = 0u;
    uint32_t cp_hqd_pq_control       = 0u;
    uint32_t cp_hqd_pq_doorbell_cntl = 0u;
    uint32_t cp_hqd_pq_rptr_addr     = 0u;
    uint32_t cp_hqd_pq_rptr_addr_hi  = 0u;
    uint32_t cp_hqd_pq_wptr_poll_lo  = 0u;
    uint32_t cp_hqd_pq_wptr_poll_hi  = 0u;
    uint32_t cp_hqd_vmid             = 0u;

    uint32_t cp_gfx_hqd_base         = 0u;
    uint32_t cp_gfx_hqd_base_hi      = 0u;
    uint32_t cp_gfx_hqd_cntl         = 0u;
    uint32_t cp_gfx_hqd_vmid         = 0u;
    uint32_t cp_gfx_mqd_base         = 0u;
    uint32_t cp_gfx_mqd_base_hi      = 0u;

    struct SdmaRegStaging {
        uint32_t rb_cntl         = 0u;
        uint32_t rb_base         = 0u;
        uint32_t rb_base_hi      = 0u;
        uint32_t rb_rptr         = 0u;
        uint32_t rb_rptr_hi      = 0u;
        uint32_t rb_wptr         = 0u;
        uint32_t rb_wptr_hi      = 0u;
        uint32_t rb_rptr_addr_lo = 0u;
        uint32_t rb_rptr_addr_hi = 0u;
        uint32_t doorbell        = 0u;
        uint32_t doorbell_offset = 0u;
        uint32_t wptr_poll_lo    = 0u;
        uint32_t wptr_poll_hi    = 0u;
        uint32_t ib_cntl         = 0u;
    } sdma_regs[2];

    bool     mes_fence_int_enabled = false;
    uint32_t mapped_queues_mask    = 0u;

    /* Active queues indexed by BAR2 QWORD doorbell index */
    std::unordered_map<uint32_t, SimQueueState> queues;
    /* Map MES process_context_addr -> VMID for UPDATE_ROOT_PAGE_TABLE */
    std::unordered_map<uint64_t, uint32_t> proc_ctx_vmid;
};

struct SimDcn401State {
    bool     display_connected  = true;
    bool     dmub_enabled       = false;
    uint32_t dmub_cntl          = 0u;
    uint32_t dmub_cntl2         = 0u;
    uint32_t dmub_scratch0      = 0x00000001u; /* DMUB boot complete */
    uint32_t dmub_scratch15     = 0x00000001u;
    uint32_t dmub_inbox1_wptr   = 0u;
    uint32_t dmub_inbox1_rptr   = 0u;

    /* DP AUX0 transaction buffers & EDID state */
    uint8_t  edid[128]{};
    uint8_t  edid_offset        = 0u;
    uint8_t  aux_tx_buf[32]{};
    uint8_t  aux_rx_buf[32]{};
    uint32_t aux_tx_idx         = 0u;
    uint32_t aux_rx_idx         = 0u;
    uint32_t aux_rx_len         = 0u;
    uint32_t aux_sw_status      = 0u;
    uint32_t aux_control        = 0u;
    uint32_t aux_arb_control    = 0u;

    /* OTG0 / HUBP0 timing & scanout state */
    uint32_t otg_control        = 0u;
    uint32_t otg_h_total        = 0u;
    uint32_t otg_v_total        = 0u;
    uint32_t otg_h_blank        = 0u;
    uint32_t otg_v_blank        = 0u;
    uint32_t otg_h_sync         = 0u;
    uint32_t otg_v_sync         = 0u;
    uint32_t otg_update_lock    = 0u;
    uint32_t otg_frame_count    = 0u;
    uint32_t otg_vint0_ctrl     = 0u;

    uint32_t hubp_surf_cfg      = 0u;
    uint32_t hubp_viewport_dim  = 0u;
    uint32_t hubp_pitch         = 0u;
    uint32_t hubp_addr_lo       = 0u;
    uint32_t hubp_addr_hi       = 0u;
    uint32_t hubp_inuse_lo      = 0u;
    uint32_t hubp_inuse_hi      = 0u;
    uint32_t hubp_flip_ctrl     = 0u;
    uint32_t hubp_cursor_cfg    = 0u;
    bool     flip_pending       = false;
};

/* =========================================================================
 * Top-Level Virtual Navi 44 Silicon Simulator Class
 * ========================================================================= */
class SimNavi44 {
public:
    static constexpr uint64_t kVramChunkShift = 21u; /* 2 MiB sparse chunks */
    static constexpr uint64_t kVramChunkSize  = (1ULL << kVramChunkShift);
    static constexpr uint64_t kVramChunkMask  = kVramChunkSize - 1ULL;

    explicit SimNavi44(const SimNavi44Config &cfg = SimNavi44Config{});
    ~SimNavi44();

    SimNavi44(const SimNavi44 &) = delete;
    SimNavi44 &operator=(const SimNavi44 &) = delete;

    /* Populate struct rdna4_bus_ops to plug directly into struct rdna4_device */
    struct rdna4_bus_ops get_bus_ops();

    /* IRQ delivery callback (e.g., invokes rdna4_ih7_process_irqs(adev)) */
    void set_irq_callback(SimIrqCallback cb, void *ctx);

    /* Fault / Recovery Injection Controls */
    void inject_hot_unplug(bool unplugged);
    bool is_hot_unplugged() const { return hot_unplugged_; }
    void inject_hang(uint32_t doorbell_qword, bool hung);
    void inject_gfx_hang(bool hung);
    void trigger_vblank(uint32_t pipe = 0u);

    /* Direct bus ops (also called via C trampolines) */
    uint32_t pci_read32(uint32_t offset);
    void     pci_write32(uint32_t offset, uint32_t val);
    uint32_t mmio_read32(uint32_t dword_offset);
    void     mmio_write32(uint32_t dword_offset, uint32_t val);
    void     doorbell_write64(uint32_t qword_index, uint64_t val);
    void     doorbell_write32(uint32_t dword_index, uint32_t val);
    int      vram_read(uint64_t vram_offset, void *dst, uint64_t len);
    int      vram_write(uint64_t vram_offset, const void *src, uint64_t len);
    void    *vram_cpu_ptr(uint64_t vram_offset, uint64_t len);

    /* Host DMA memory registration for GPU page-table walk & ring fetches */
    void register_dma(uint64_t phys_addr, void *cpu_ptr, uint64_t size);
    void unregister_dma(uint64_t phys_addr);
    bool dma_read(uint64_t phys_addr, void *dst, uint64_t len);
    bool dma_write(uint64_t phys_addr, const void *src, uint64_t len);

    /* Unified physical/GPU address access helpers for sub-engines */
    bool read_phys_or_gpu(uint32_t vmid, uint64_t addr, void *dst, uint64_t len,
                          uint32_t access_mask = SIM_VM_ACCESS_READ);
    bool write_phys_or_gpu(uint32_t vmid, uint64_t addr, const void *src, uint64_t len);

    /* GMC 12.0 4-level page-table walker (implemented in sim_gmc12.cpp) */
    bool gmc_translate(uint32_t vmid, uint64_t gpu_va, uint32_t access_mask,
                       GmcTranslation *out);
    bool gmc_read(uint32_t vmid, uint64_t gpu_va, void *dst, uint64_t len,
                  uint32_t access_mask = SIM_VM_ACCESS_READ);
    bool gmc_write(uint32_t vmid, uint64_t gpu_va, const void *src, uint64_t len);
    void gmc_bind_vmid_root(uint32_t vmid, uint64_t pd_addr, uint32_t depth = 3u);
    void gmc_record_fault(uint32_t vmid, uint64_t gpu_va, uint32_t status_bits, bool is_write);

    /* IH 7.0.0 Interrupt Vector Injection (32-byte IV entry) */
    void inject_ih_iv(uint8_t client_id, uint8_t src_id, uint8_t ring_id,
                      uint8_t vmid, uint16_t pasid,
                      uint32_t d0 = 0u, uint32_t d1 = 0u,
                      uint32_t d2 = 0u, uint32_t d3 = 0u);

    /* Direct queue registration helper (for unit tests or MES ADD_QUEUE) */
    void register_queue(const SimQueueState &q);
    void unregister_queue(uint32_t doorbell_qword);

    /* Telemetry / Validation Snapshot */
    struct rdna4_sim_stats get_stats() const;
    const SimNavi44Config &config() const { return cfg_; }
    const uint8_t *edid_bytes() const { return dcn_.edid; }

    /* Sub-block state accessors for simulator modules */
    SimPsp14State   &psp()     { return psp_; }
    SimSmu14State   &smu()     { return smu_; }
    SimGmc12State   &gmc()     { return gmc_; }
    SimIh7State     &ih()      { return ih_; }
    SimEnginesState &engines() { return engines_; }
    SimDcn401State  &dcn()     { return dcn_; }
    rdna4_sim_stats &stats_mut() { return stats_; }

    /* Subsystem handlers (implemented in sim_*.cpp) */
    void build_ip_discovery_tmr();

    bool psp_mmio_read(uint32_t reg_off, uint32_t *out);
    bool psp_mmio_write(uint32_t reg_off, uint32_t val);

    bool smu_mmio_read(uint32_t seg, uint32_t reg_off, uint32_t *out);
    bool smu_mmio_write(uint32_t seg, uint32_t reg_off, uint32_t val);

    bool gmc_gc_mmio_read(uint32_t reg_off, uint32_t *out);
    bool gmc_gc_mmio_write(uint32_t reg_off, uint32_t val);
    bool gmc_mmhub_mmio_read(uint32_t reg_off, uint32_t *out);
    bool gmc_mmhub_mmio_write(uint32_t reg_off, uint32_t val);

    bool engines_gc_mmio_read(uint32_t seg, uint32_t reg_off, uint32_t *out);
    bool engines_gc_mmio_write(uint32_t seg, uint32_t reg_off, uint32_t val);
    bool engines_sdma_mmio_read(uint32_t seg, uint32_t reg_off, uint32_t *out);
    bool engines_sdma_mmio_write(uint32_t seg, uint32_t reg_off, uint32_t val);
    void engines_doorbell(uint32_t qword_index, uint64_t val);

    void dcn_init_edid();
    bool dcn_mmio_read(uint32_t seg, uint32_t reg_off, uint32_t *out);
    bool dcn_mmio_write(uint32_t seg, uint32_t reg_off, uint32_t val);

private:
    void     mark_vram_chunks_touched(uint64_t vram_offset, uint64_t len);
    void     init_pci_config();
    void     init_default_regs();

    bool ih_mmio_read(uint32_t reg_off, uint32_t *out);
    bool ih_mmio_write(uint32_t reg_off, uint32_t val);
    bool nbif_mmio_read(uint32_t seg, uint32_t reg_off, uint32_t *out);
    bool nbif_mmio_write(uint32_t seg, uint32_t reg_off, uint32_t val);

    SimNavi44Config cfg_;
    mutable std::recursive_mutex mtx_;

    /* Contiguous demand-paged 16 GiB VRAM virtual reservation (zero-copy across 2 MiB!) */
    uint8_t *vram_base_ = nullptr;
    std::unordered_set<uint64_t> vram_touched_chunks_;

    /* Registered host DMA memory regions */
    std::vector<SimDmaRegion> dma_regions_;

    /* PCIe config space (4 KiB extended) */
    std::array<uint32_t, 1024> pci_cfg_{};

    /* Generic MMIO register shadow for unspecialized registers */
    std::unordered_map<uint32_t, uint32_t> reg_shadow_;

    /* Indirect MM_INDEX / MM_INDEX_HI state */
    uint32_t mm_index_    = 0u;
    uint32_t mm_index_hi_ = 0u;

    /* NBIF state */
    uint32_t hdp_flush_done_    = 0u;
    bool     doorbell_aper_en_  = false;

    /* Sub-engines */
    SimPsp14State   psp_;
    SimSmu14State   smu_;
    SimGmc12State   gmc_;
    SimIh7State     ih_;
    SimEnginesState engines_;
    SimDcn401State  dcn_;

    /* Fault injection & asynchronous MSI-X IRQ delivery thread */
    bool                    hot_unplugged_ = false;
    std::mutex              irq_mtx_;
    std::condition_variable irq_cv_;
    SimIrqCallback          irq_cb_        = nullptr;
    void                   *irq_ctx_       = nullptr;
    uint64_t                irq_pending_   = 0ULL;
    bool                    irq_stop_      = false;
    std::thread             irq_thread_;

    void irq_worker_loop();

    /* Counters */
    struct rdna4_sim_stats stats_{};
};

} /* namespace rdna4 */

#endif /* __cplusplus */

#endif /* RDNA4_SIM_NAVI44_H */
